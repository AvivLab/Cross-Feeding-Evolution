"""Cross-feeding score of a finished simulation (Methods, Cross-feeding scoring).

A simulation is a hit if it passes all three tests:
    persistence      final population N_G > 50
    specialization   S > 0.3
    exchange         P_nr > 95: more exchange than in over 95% of R = 100 matched drift runs

All three use the last time step: its throughputs (Result.task_a, task_b) and the medium when its metabolism began.
"""
# AI-WRITTEN (Claude Code, 2026-12), condensed from MCCP_Enzymes gui/metrics/calculators.py and neutral_replay.py.
import numpy as np

from model import metabolize, redraw_traits

N_MIN = 50          # persistence: final population N must exceed this (50 k at population scale k)
S_MIN = 0.3         # specialization: S must exceed this
P_MIN = 95.0        # exchange: P_nr (percent) must exceed this
R = 100             # matched drift runs per scored simulation, seeds 0 .. R-1


def specialization(task_a, task_b):
    """S = 2 * mean |s_i - 0.5|, where s_i is Task B's share of cell i's total throughput (Eq. specialization).

    Cells with no throughput have no share and are left out; S = 0 if no cell has any."""
    total = task_a + task_b
    active = total > 1e-10
    if not active.any():
        return 0.0
    return float(2.0 * np.mean(np.abs(task_b[active] / total[active] - 0.5)))


def exchange_percent(task_a, task_b):
    """X = 100 * sum max(0, B_i - A_i) / sum B_i: the percentage of all Task B throughput that exceeds what each
    cell made itself by Task A (Eq. exchange). NaN if no M2 was consumed."""
    total = float(np.sum(task_b))
    if total <= 1e-12:
        return float("nan")
    return 100.0 * float(np.sum(np.maximum(0.0, task_b - task_a))) / total


def remove_random(A, k, rng):
    """A without k cells chosen uniformly at random without replacement (all of them if k >= len(A))."""
    if k <= 0 or len(A) == 0:
        return A
    if k >= len(A):
        return A[:0]
    keep = np.ones(len(A), dtype=bool)
    keep[rng.choice(len(A), size=k, replace=False)] = False
    return A[keep]


def drift_path(p, events, seed):
    """One matched drift run (Methods, Exchange versus drift, steps 1-2): starting from N0 cells with trait A0,
    replay each step's numbers of deaths, births, mutations and washouts on cells chosen at random, with no energy
    and no selection. Yields the traits at the start of each step, before that step's events."""
    rng = np.random.default_rng(seed)
    A = np.full(p.N0, p.A0, dtype=float)
    for deaths, births, mutations, washed_out in events:
        yield A
        A = remove_random(A, deaths, rng)
        if births and len(A):
            offspring = A[rng.integers(0, len(A), size=births)]          # parents drawn with replacement
            if mutations and p.sigma > 0:
                mutates = np.zeros(births, dtype=bool)
                mutates[rng.choice(births, size=mutations, replace=False)] = True
                offspring = redraw_traits(offspring, mutates, p.sigma, rng)
            A = np.concatenate((A, offspring))
        A = remove_random(A, washed_out, rng)


def drift_exchange(A, pools):
    """Exchange X of a drift run's cells, metabolising the simulation's medium (M1, M2) as it was when the
    simulation's metabolism began (Methods, Exchange versus drift, steps 3-4)."""
    task_a, task_b, _, _ = metabolize(A, pools[0], max(pools[1], 0.0))
    return exchange_percent(task_a, task_b)


def percentile(observed, null):
    """P_nr = 100 K / R: the percentage of drift runs with exchange below the observed X (Eqs. exchange-count and
    exchange-neutral). Drift runs in which no M2 is consumed have no X and are left out of both K and R."""
    null = np.asarray(null)
    null = null[np.isfinite(null)]
    if not np.isfinite(observed) or len(null) == 0:
        return float("nan")
    return 100.0 * int(np.sum(null < observed)) / len(null)


def drift_percentile(p, result, r=R):
    """P_nr of the last step, from r drift runs. The simulation's throughputs come from before that step's deaths,
    births and outflow, so each drift run is compared at the same point: the start of the last step."""
    null = []
    for seed in range(r):
        *_, A = drift_path(p, result.events, seed)
        null.append(drift_exchange(A, result.pools))
    return percentile(exchange_percent(result.task_a, result.task_b), null)


def drift_percentile_series(p, result):
    """P_nr at every time step, for a simulation run with record=True (Extended Data Fig. 3)."""
    null = []                                          # null[seed][step]: each drift run followed step by step
    for seed in range(R):
        path = drift_path(p, result.events, seed)
        null.append([drift_exchange(A, h["pools"]) for A, h in zip(path, result.history)])
    by_step = np.transpose(null)                       # by_step[step][seed]
    return [percentile(exchange_percent(h["task_a"], h["task_b"]), x) for h, x in zip(result.history, by_step)]


def score(p, result, n_min=N_MIN, s_min=S_MIN, p_min=P_MIN, r=R):
    """Score a finished simulation: {"extinct", "N", "S", "P_nr", "hit"}.

    The tests run in order; P_nr is slow, so it is computed only if the first two pass (otherwise NaN).
    n_min is 50, or 50 k when N0 and inflow are scaled by k. The tools change the thresholds and the number of
    drift runs r to explore; the defaults are the paper's."""
    out = {"extinct": result.extinct, "N": len(result.A), "S": float("nan"), "P_nr": float("nan"), "hit": False}
    if result.extinct or len(result.A) == 0:
        return out
    out["S"] = specialization(result.task_a, result.task_b)
    if out["N"] > n_min and out["S"] > s_min:
        out["P_nr"] = drift_percentile(p, result, r)
    out["hit"] = bool(out["N"] > n_min and out["S"] > s_min and out["P_nr"] > p_min)
    return out
