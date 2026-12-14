"""The chemostat model: one agent-based simulation (Results; Methods; Extended Data Fig. 1).

Each cell has a trait A (allocation to Task A; Task B gets 1 - A) and an energy store E.
One time step:
    1  inflow        M1 enters the shared medium
    2  Task A        M1 -> M2, yields 1 energy per unit
    3  Task B        M2 -> waste, yields Y energy per unit
    4  energy        E += taskA + Y * taskB - maintenance cost
    5  death         probability depends on the death rule
    6  reproduction  probability depends on the reproduction rule; parent and offspring split E
    7  mutation      offspring only
    8  outflow       each cell leaves with probability phi; medium is scaled by (1 - phi)

The order and size of every random draw is fixed. Changing it changes individual runs, so the code keeps the draw
order of the lab's full simulation package (MCCP_Enzymes), which ran the paper's simulations;
tests/compare_with_full_code.py checks that both give identical runs. That package also has settings the paper does
not use (cell and chemostat volumes, diffusion, facilitation, independent traits); this file has only the paper's model.
"""
# AI-WRITTEN (Claude Code, 2026-12), condensed from MCCP_Enzymes simulation/core.py and helpers.py.
from dataclasses import dataclass, field

import numpy as np

# Figure 2: each model variant is a death rule combined with a reproduction rule.
# Changed 2026-12-14: variant names in sentence case, 'energy-graded'/'graded' for 'differential', as in the
#   paper.
VARIANTS = {  # panel: (name, death rule, reproduction rule)
    "a": ("Null model", "none", "constant"),
    "b": ("Energy-graded reproduction", "none", "graded"),
    "c": ("Threshold reproduction", "none", "threshold"),
    "d": ("Energy-graded death", "graded", "constant"),
    "e": ("Energy-graded model", "graded", "graded"),
    "f": ("Graded death + thr. repro.", "graded", "threshold"),
    "g": ("Threshold death", "threshold", "constant"),
    "h": ("Thr. death + graded repro.", "threshold", "graded"),
    "i": ("Hard-threshold model", "threshold", "threshold"),
}


@dataclass
class Params:
    death: str                # "none", "graded" or "threshold"
    reproduction: str         # "constant", "graded" or "threshold"
    Y: float                  # energy per unit of Task B, relative to Task A
    phi: float                # outflow probability per time step
    cost: float               # maintenance cost c_m per time step
    A0: float                 # initial trait, the same for every cell
    E0: float                 # initial energy
    mu: float                 # mutation probability per offspring
    sigma: float              # mutation scale
    lam: float = None         # death decay (graded death)
    eps: float = None         # reproduction steepness (graded reproduction)
    omega: float = None       # reproduction midpoint or threshold
    p_const: float = None     # constant reproduction probability (variants d and g)
    N0: int = 100             # starting population
    inflow: float = 100.0     # M1 added per time step
    steps: int = 1000         # time steps G


@dataclass
class Result:
    extinct: bool             # population was empty at the start of some time step
    A: np.ndarray             # final traits
    task_a: np.ndarray        # each cell's Task A amount in the last step
    task_b: np.ndarray        # each cell's Task B amount in the last step
    pools: tuple              # (M1, M2) in the medium when the last step's metabolism began
    events: list              # per step: (deaths, births, mutations, washed out)
    history: list = field(default_factory=list)  # per step, only if record=True
    states: dict = field(default_factory=dict)   # step -> State, for the steps in save_at


@dataclass
class State:
    """Everything a run carries into time step `step` (after `step` steps have run).

    Restarting from it with a new seed is a restart in Fig. 4. Restarting with the run's own seed would not
    repeat the run: to continue a run exactly, simulate it again for longer."""
    step: int
    A: np.ndarray
    E: np.ndarray
    m1: float
    m2: float
    events: list              # events of the steps already run; the drift runs replay them from step 0


def metabolize(A, m1, m2):
    """Steps 2-3: Task A, then Task B (Methods, Metabolism and vital rates, equations task-A and task-B).

    Each cell takes a share of the medium in proportion to its capacity: A for M1, 1 - A for M2. M2 made by Task A
    joins the medium before Task B. Returns (task_a, task_b, M1 left, M2 left). Also used by the drift runs.
    """
    cap_a, cap_b = A, 1.0 - A
    total_a = float(np.sum(cap_a))
    converted = min(total_a, m1)
    task_a = (cap_a / total_a) * converted if total_a > 0 else np.zeros_like(cap_a)
    m1 = max(m1 - converted, 0.0)

    m2 = max(m2 + float(np.sum(task_a)), 0.0)  # all M2 is released into the shared medium
    total_b = float(np.sum(cap_b))
    if total_b > 0 and m2 > 0:
        scale = min(1.0, m2 / total_b)
        task_b = cap_b * scale
        m2 = m2 - total_b * scale
    else:
        task_b = np.zeros_like(cap_b)
    return task_a, task_b, m1, m2


def death_probability(E, p):
    """Step 5, per cell: 1 at E <= 0; above 0, exp(-lam E) (graded, Eq. primary-death) or 0 (threshold)."""
    if p.death == "none":
        return np.zeros_like(E)
    prob = np.ones_like(E)  # E <= 0 is always fatal
    alive = E > 0
    prob[alive] = np.exp(-p.lam * E[alive]) if p.death == "graded" else 0.0
    return prob


def reproduction_probability(E, p):
    """Step 6, per cell: 0 at E <= 0; above 0, the logistic 1 / (1 + exp(-eps (E - omega))) (graded,
    Eq. primary-repro) or 1 from E >= omega (threshold). Constant rules ignore E (below)."""
    if p.reproduction == "constant":
        # Null model (no death): phi / (1 - phi), so births balance outflow (Methods, Eq. const-repro).
        # Variants d and g (with death): the sampled p_const.
        prob = p.phi / (1.0 - p.phi) if p.death == "none" else p.p_const
        return np.full_like(E, min(max(prob, 0.0), 1.0))
    prob = np.zeros_like(E)  # no reproduction at E <= 0
    alive = E > 0
    if p.reproduction == "graded":
        prob[alive] = 1.0 / (1.0 + np.exp(-p.eps * (E[alive] - p.omega)))
    else:
        prob[alive & (E >= p.omega)] = 1.0
    return prob


def redraw_traits(traits, mutates, sigma, rng):
    """Step 7: redraw the selected traits uniformly on [max(0, A - sigma), min(1, A + sigma)] (Methods, Trait
    mutation). One random number per selected trait, in order."""
    out = traits.copy()
    parent = traits[mutates]
    if parent.size:
        low, high = np.maximum(0.0, parent - sigma), np.minimum(1.0, parent + sigma)
        out[mutates] = low + rng.random(parent.size) * (high - low)
    return out


def simulate(p, seed, *, reproduction_first=False, record=False, save_at=(), start=None):
    """Run one simulation with parameters p and random seed `seed`.

    reproduction_first: swap steps 5 and 6-7 (Extended Data Table 3).
    record: keep each step's traits, throughputs and medium in Result.history.
    save_at: steps at whose start to save the State (p.steps saves the final one).
    start: a State to begin from instead of N0 identical cells; the run still ends at step p.steps.
    """
    rng = np.random.default_rng(seed)
    if start is None:                     # N0 identical cells in an empty medium
        first_step, events = 0, []
        A = np.full(p.N0, p.A0, dtype=float)
        E = np.full(p.N0, p.E0, dtype=float)
        m1 = m2 = 0.0
    else:                                 # a saved state (restarts, Fig. 4)
        first_step, events = start.step, list(start.events)
        A, E, m1, m2 = start.A.copy(), start.E.copy(), start.m1, start.m2
    history, states, save_at = [], {}, set(save_at)
    task_a = task_b = pools = None

    for step in range(first_step, p.steps):
        if len(A) == 0:
            return Result(True, A, task_a, task_b, pools, events, history, states)
        if step in save_at:
            states[step] = State(step, A.copy(), E.copy(), m1, m2, list(events))
        m1 += p.inflow                                                  # 1
        pools = (m1, m2)
        task_a, task_b, m1, m2 = metabolize(A, m1, m2)                  # 2-3
        E += (task_a + p.Y * task_b) - p.cost                           # 4

        deaths = births = mutations = washed_out = 0
        for phase in (("birth", "death") if reproduction_first else ("death", "birth")):
            if phase == "death":                                        # 5
                dies = rng.random(len(E)) < death_probability(E, p)
                deaths = int(dies.sum())
                A, E = A[~dies], E[~dies]
                if deaths:
                    m2 = max(m2, 0.0)  # clears rounding error (about -1e-14); kept to repeat runs exactly
            else:                                                       # 6-7
                divides = rng.random(len(E)) < reproduction_probability(E, p)
                births = int(divides.sum())
                if births:
                    E[divides] /= 2.0                                   # parent and offspring split E
                    parents = A[divides]
                    offspring = redraw_traits(parents, rng.random(births) < p.mu, p.sigma, rng)
                    changed = np.abs(offspring - parents) > 1e-12     # a redraw can land on the parent's value
                    mutations = int(changed.sum())
                    A = np.concatenate((A, np.where(changed, offspring, parents)))
                    E = np.concatenate((E, E[divides]))
        if p.phi > 0:                                                   # 8
            if len(A):
                leaves = rng.random(len(A)) < p.phi
                washed_out = int(leaves.sum())
                A, E = A[~leaves], E[~leaves]
            m1 *= 1.0 - p.phi
            m2 *= 1.0 - p.phi
        events.append((deaths, births, mutations, washed_out))
        if record:
            history.append({"A": A.copy(), "task_a": task_a, "task_b": task_b, "pools": pools})
    if p.steps in save_at and len(A):
        states[p.steps] = State(p.steps, A.copy(), E.copy(), m1, m2, list(events))
    return Result(False, A, task_a, task_b, pools, events, history, states)
