"""Figure 4: restarts from saved states, and runs continued to 10,000 steps (Methods, Restart and continuation
experiments). One parameter vector per condition (data/path_points.csv); runs differ only in seed.

    python simulation/path_dependence.py --condition graded_Y10 --out results/

writes, for that condition,
    fresh.csv       the 200 fresh runs: seed, hit at step 1000 (the fresh-run rate in Fig. 4)
    restarts.csv    rows of data/path_restarts.csv: k of n = 100 restarts from each saved step were hits
    continued.csv   rows of data/path_continued.csv: each continued run's hit at 1000-10,000 steps

Steps:
1. Fresh runs: 200 seeds. The restarted runs are the first 5 hits and the first 5 non-hits that did not die out.
2. Restarts: every restarted run is saved at the same 12 steps (RESTART_STEPS), and from each saved state 100 runs
   with new seeds go on to step 1000.
3. Continued: the first 100 hits and 100 non-hits still alive at step 1000, run on with their own seed. Running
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
RESTART_STEPS = (0, 2, 5, 10, 20, 50, 100, 200, 400, 600, 800, 900)     # every restarted run is saved at these steps
LENGTHS = (1000, 2000, 3000, 5000, 10000)            # lengths of the continued runs


@dataclass(frozen=True)
class Options:
    """The settings above, changeable for exploration (tools/restarts.py). scoring: () for the paper's thresholds,
    or (n_min, s_min, p_min, drift runs). The run length T is p.steps."""
    n_fresh: int = N_FRESH
    n_focal: int = N_FOCAL
    n_restarts: int = N_RESTARTS
    n_continued: int = N_CONTINUED
    restart_steps: tuple = RESTART_STEPS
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
    run: position among the restarted runs (hits first); checkpoint: position in the list of saved steps."""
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


def saved_states(job):
    """job (p, seed, steps): {step: the run's State at that step}; a step after the run died out is missing."""
    p, seed, steps = job
    return simulate(p, seed, save_at=steps).states


def run_restart(job):
    """job (p, State, seed[, scoring]): one restart from the saved state to step p.steps. Returns its hit."""
    p, state, seed, *scoring = job
    return score(p, simulate(p, seed, start=state), *(scoring[0] if scoring else ()))["hit"]


def restarts(index, p, focal, workers, only=None, opt=PAPER):
    """Step 2. Rows (seed, hit_at_1000, step, n, k): k of the n restarts from that saved step were hits.

    focal: [(seed, hit)] from pick(). only: a set of (seed, step) to restart, for tests. Steps at or past the end of
    the run are left out."""
    steps = [s for s in opt.restart_steps if s < p.steps]
    saved = pmap(saved_states, [(p, seed, steps) for seed, _ in focal], workers)
    jobs, keys = [], []
    for run_position, ((seed, hit), states) in enumerate(zip(focal, saved)):
        for checkpoint, step in enumerate(steps):
            if step not in states or (only is not None and (seed, step) not in only):
                continue
            for j in range(opt.n_restarts):
                jobs.append((p, states[step], restart_seed(index, run_position, checkpoint, j), opt.scoring))
                keys.append((seed, hit, step))
    tally = {}
    for key, h in zip(keys, pmap(run_restart, jobs, workers)):
        tally[key] = tally.get(key, 0) + h
    return [(seed, hit, step, opt.n_restarts, k) for (seed, hit, step), k in tally.items()]


def continued(p, fresh, workers, lengths=LENGTHS, n=N_CONTINUED, scoring=()):
    """Step 3. Rows (seed, hit_at_1000, length, hit) for the first n hits and n non-hits.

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

    rows = restarts(index, p, pick(fresh, N_FOCAL), a.workers)
    write(os.path.join(a.out, "restarts.csv"), ["condition", "seed", "hit_at_1000", "step", "n", "k"],
          [(a.condition, *r) for r in rows])
    write(os.path.join(a.out, "continued.csv"), ["condition", "seed", "hit_at_1000", "length", "hit"],
          [(a.condition, s, c, L, int(h)) for s, c, L, h in
           continued(p, more_fresh(index, p, fresh, N_CONTINUED, a.workers), a.workers)])
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
