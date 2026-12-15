"""Figure 4: restarts from saved states, and runs continued to 10,000 steps (Methods, Restart and continuation
experiments). One parameter vector per condition (data/path_points.csv); runs differ only in seed.

    python simulation/path_dependence.py --condition graded_Y10 --out results/

writes, for that condition,
    fresh.csv       the 200 fresh runs: seed, hit at step 1000 (the fresh-run rate in Fig. 4)
    restarts.csv    rows of data/path_restarts.csv: k of n = 100 restarts from each saved step were hits
    continued.csv   rows of data/path_continued.csv: each continued run's hit at 1000-10,000 steps

Steps:
1. Fresh runs: 200 seeds. The restarted runs are the first 5 hits and the first 5 non-hits that did not die out.
2. Reference step: for a hit, the first step on a grid of 5% of 1000 at which the run, stopped there, is a hit;
   for a non-hit, 1000.
3. Saved steps: 0, 5, 10, 20, 40, 60, 80 and 100% of the reference step, the first step at which some cell's A
   differs from the starting A by more than 0.25, and the first at which over 1% of cells do.
4. Restarts: from each saved state before step 1000, 100 runs to step 1000 with new seeds.
5. Continued: the first 100 hits and 100 non-hits still alive at step 1000, run on with their own seed. Running
   on from the saved state with the saved random state is the same as running the seed for longer, which is
   what is done here. When the 200 fresh runs hold fewer than 100 of either, further fresh seeds of the same
   formula (i = 200, 201, ...) are run until they do (more_fresh); they are used only to pick continued runs.
Seeds follow the cluster scripts that made the recorded data (HPC/path_dependence/ in the paper repository).
"""
# Changed 2026-12-14: 100 continued runs of each kind (was 10, the recorded first 10 are among them);
#   more_fresh supplies the extra fresh seeds this needs.
# Condensed from the cluster scripts HPC/path_dependence/{pd_common,stability,
#   contingency}.py, which ran the lab code; seeds, step grids and run selection are theirs.
import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace

import numpy as np

from model import VARIANTS, Params, simulate
from scoring import score

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

T = 1000                              # length of a fresh run; a run's outcome is its hit at step 1000
N_FRESH = 200                         # fresh runs per condition
N_FOCAL = 5                           # restarted runs: this many hits and this many non-hits
N_RESTARTS = 100                      # restarts from each saved step
N_CONTINUED = 100                     # continued runs: this many hits and this many non-hits
FRACTIONS = (0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1)    # saved steps, as fractions of the reference step
HIT_GRID = tuple(x / 20 for x in range(1, 21))       # 5%, 10%, ..., 100% of T: where a hit's reference step is sought
DELTA, SHARE = 0.25, 0.01             # trait divergence: |A - A0| > 0.25 in any cell, and in over 1% of cells
LENGTHS = (1000, 2000, 3000, 5000, 10000)            # lengths of the continued runs


@dataclass(frozen=True)
class Options:
    """The settings above, changeable for exploration (tools/restarts.py). scoring: () for the paper's thresholds,
    or (n_min, s_min, p_min, drift runs). The run length T is p.steps."""
    n_fresh: int = N_FRESH
    n_focal: int = N_FOCAL
    n_restarts: int = N_RESTARTS
    n_continued: int = N_CONTINUED
    fractions: tuple = FRACTIONS
    hit_grid: tuple = HIT_GRID
    delta: float = DELTA
    share: float = SHARE
    lengths: tuple = LENGTHS
    scoring: tuple = ()


PAPER = Options()


def load_points():
    """{condition: (index, Params)} from data/path_points.csv; index enters the seeds below."""
    out = {}
    with open(os.path.join(DATA, "path_points.csv"), newline="") as f:
        for r in csv.DictReader(f):
            _, death, reproduction = VARIANTS[r["variant"]]
            given = {k: float(r[k]) for k in ("Y", "cost", "lam", "eps", "omega", "A0", "E0", "mu", "sigma") if r[k]}
            p = Params(death=death, reproduction=reproduction, phi=float(r["phi_percent"]) / 100.0, N0=int(r["N0"]),
                       **given)
            out[r["condition"]] = (int(r["index"]), p)
    return out


# ---- seeds (the cluster scripts' formulas) ----------------------------------------------------------------------

def seed_base(index, offset):
    """50,000,000 + 1,000,000 offset + 100,003 index; offset 1 for fresh runs, 3 for restarts."""
    return 50_000_000 + 1_000_000 * offset + index * 100_003


def fresh_seeds(index, n=N_FRESH):
    """Seeds of the fresh runs: seed_base(index, 1) + 7919 i, i = 0 .. n - 1."""
    return [seed_base(index, 1) + i * 7919 for i in range(n)]


def restart_seed(index, run, checkpoint, j):
    """Seed of restart j from a saved step: seed_base(index, 3) + 1,000,003 run + 10,007 checkpoint + 7919 j.
    run: position among the restarted runs (hits first); checkpoint: position in that run's list of saved steps."""
    return seed_base(index, 3) + run * 1_000_003 + checkpoint * 10_007 + j * 7919


# ---- runs -------------------------------------------------------------------------------------------------------

def run_fresh(job):
    """job (p, seed, steps[, scoring]): one run of `steps` steps. Returns (seed, steps, hit, extinct, N)."""
    p, seed, steps, *scoring = job
    q = replace(p, steps=steps)
    res = simulate(q, seed)
    return seed, steps, score(q, res, *(scoring[0] if scoring else ()))["hit"], res.extinct, len(res.A)


def more_fresh(index, p, fresh, n, workers, steps=T, scoring=(), batch=200, cap=20000):
    """fresh (rows of run_fresh, seeds fresh_seeds(index) in order) extended by the next seeds of the same formula,
    batch at a time, until it holds n hits and n non-hits with cells at the end (or cap runs). Only continued runs
    are picked from the extra runs; the fresh-run rate and the restarted runs use the first N_FRESH."""
    fresh = list(fresh)
    while len(fresh) < cap and (sum(1 for r in fresh if r[2]) < n or
                                sum(1 for r in fresh if not r[2] and r[4] > 0) < n):
        seeds = [seed_base(index, 1) + i * 7919 for i in range(len(fresh), len(fresh) + batch)]
        fresh += pmap(run_fresh, [(p, s, steps, scoring) for s in seeds], workers)
    return fresh


def pmap(fn, jobs, workers):
    """fn over jobs in worker processes; results in job order."""
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(fn, jobs, chunksize=1))


def pick(fresh, n):
    """Step 1: (seed, hit) of the first n hits, then of the first n non-hits that did not die out."""
    hits = [(s, 1) for s, _, h, _, _ in fresh if h][:n]
    rest = [(s, 0) for s, _, h, extinct, _ in fresh if not h and not extinct][:n]
    return hits + rest


def saved_steps(job):
    """Steps 2 and 3 for one restarted run. job (p, seed, hit[, Options]).

    Returns [(label, step, State or None)], in the order the restart seeds number them (checkpoint position)."""
    p, seed, hit, *rest = job
    opt = rest[0] if rest else PAPER
    n_steps = p.steps

    # first step at which any cell, and then over `share` of the cells, differ from A0 by more than delta
    first_deviant = share_deviant = None
    for i, h in enumerate(simulate(p, seed, record=True).history):     # history[i]: the state after step i + 1
        deviates = np.abs(h["A"] - p.A0) > opt.delta if len(h["A"]) else np.array([False])
        if first_deviant is None and deviates.any():
            first_deviant = i + 1
        if share_deviant is None and deviates.mean() > opt.share:
            share_deviant = i + 1
            break

    # reference step: for a hit, the first grid step at which the run, stopped there, is a hit
    reference = n_steps
    if hit:
        for f in opt.hit_grid:
            t = max(1, int(round(f * n_steps)))
            if run_fresh((p, seed, t, opt.scoring))[2]:
                reference = t
                break

    labels_at = {}                        # step -> its labels; one step can carry several
    for f in opt.fractions:
        labels_at.setdefault(int(round(f * reference)), []).append(f"frac_{f:g}")
    for label, s in (("event_first_deviant", first_deviant), ("event_share", share_deviant)):
        if s is not None and s <= n_steps:
            labels_at.setdefault(s, []).append(label)
    steps = sorted(labels_at)
    states = simulate(p, seed, save_at=steps).states       # None for a step after the run died out
    return [(label, s, states.get(s)) for s in steps for label in labels_at[s]]


def run_restart(job):
    """job (p, State, seed[, scoring]): one restart from the saved state to step p.steps. Returns its hit."""
    p, state, seed, *scoring = job
    return score(p, simulate(p, seed, start=state), *(scoring[0] if scoring else ()))["hit"]


def restarts(index, p, focal, workers, only=None, opt=PAPER):
    """Step 4. Rows (seed, hit_at_1000, step, n, k): k of the n restarts from that saved step were hits.

    focal: [(seed, hit)] from pick(). only: a set of (seed, step) to restart, for tests. A step that carries two
    labels is restarted twice, with different seeds, as in the cluster scripts; it gives two rows.
    Also returns the saved steps of each run."""
    checkpoints = pmap(saved_steps, [(p, s, h, opt) for s, h in focal], workers)
    jobs, keys = [], []
    for run_position, ((seed, hit), saved) in enumerate(zip(focal, checkpoints)):
        for checkpoint, (_, step, state) in enumerate(saved):
            if state is None or step >= p.steps or (only is not None and (seed, step) not in only):
                continue
            for j in range(opt.n_restarts):
                jobs.append((p, state, restart_seed(index, run_position, checkpoint, j), opt.scoring))
                keys.append((seed, hit, step, checkpoint))
    hits = pmap(run_restart, jobs, workers)
    tally = {}
    for key, h in zip(keys, hits):
        tally[key] = tally.get(key, 0) + h
    return [(seed, hit, step, opt.n_restarts, k) for (seed, hit, step, _), k in tally.items()], checkpoints


def continued(p, fresh, workers, lengths=LENGTHS, n=N_CONTINUED, scoring=()):
    """Step 5. Rows (seed, hit_at_1000, length, hit) for the first n hits and n non-hits.

    Non-hits must have cells left at step 1000 (size > 0). pick() instead asks that the run did not die out, which
    also admits a run that emptied in its last step; the two follow the two cluster scripts."""
    hits = [(s, 1) for s, _, h, _, size in fresh if h][:n]
    rest = [(s, 0) for s, _, h, _, size in fresh if not h and size > 0][:n]
    runs = hits + rest
    jobs = [(p, seed, length, scoring) for seed, _ in runs for length in lengths]
    hit_at_1000 = [first for _, first in runs for _ in lengths]          # one per job
    out = pmap(run_fresh, jobs, workers)
    return [(seed, first, length, hit) for first, (seed, length, hit, _, _) in zip(hit_at_1000, out)]


def write(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--condition", required=True, choices=sorted(load_points()))
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", required=True, help="folder")
    a = ap.parse_args()
    index, p = load_points()[a.condition]
    os.makedirs(a.out, exist_ok=True)

    fresh = pmap(run_fresh, [(p, s, T) for s in fresh_seeds(index)], a.workers)
    write(os.path.join(a.out, "fresh.csv"), ["condition", "seed", "hit"],
          [(a.condition, s, int(h)) for s, _, h, _, _ in fresh])
    print(f"{a.condition}: {sum(r[2] for r in fresh)} of {N_FRESH} fresh runs are hits")

    rows, _ = restarts(index, p, pick(fresh, N_FOCAL), a.workers)
    write(os.path.join(a.out, "restarts.csv"), ["condition", "seed", "hit_at_1000", "step", "n", "k"],
          [(a.condition, *r) for r in rows])
    write(os.path.join(a.out, "continued.csv"), ["condition", "seed", "hit_at_1000", "length", "hit"],
          [(a.condition, s, c, L, int(h)) for s, c, L, h in
           continued(p, more_fresh(index, p, fresh, N_CONTINUED, a.workers), a.workers)])
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
