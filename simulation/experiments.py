"""Run the paper's simulations and write one CSV row per simulation.

    python simulation/experiments.py main  --variant e --Y 1 --blocks 0-99     Fig. 3a, b; Extended Data Table 4
    python simulation/experiments.py main  --variant a --Y 1 --N0 1000         null baseline; Extended Data Fig. 5a
    python simulation/experiments.py rerun --variant e --Y 1 --hits FILE.csv   Fig. 3c; Extended Data Fig. 2
    python simulation/experiments.py order --Y 10                              Extended Data Table 3
    python simulation/experiments.py size  --N0 1000 --draws 2000              Extended Data Fig. 5a
    python simulation/experiments.py scale --variant e --Y 10 --k 10 --blocks 0-9   Extended Data Fig. 5c
    (Fig. 4: simulation/path_dependence.py)

Variants are the panel letters of Figure 2. Seeds follow Methods (Parameter sampling and reproducibility), so these
commands repeat the reported simulations exactly. The full main set is 100,000 simulations per variant and Y and was
run on a cluster; use --blocks to split it up.
"""
# Sampling and seeds follow the lab code's batch, re-run and test scripts.
# Changed 2026-12-14: usage lines name the panels the null baseline and size runs feed.
import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from model import VARIANTS, Params, simulate
from scoring import N_MIN, score

# ---- seeds (Methods, Parameter sampling and reproducibility) ----------------------------------------------------

BLOCK = 1000                       # simulations per seeding block; run index = block * 1000 + r
BASE_SEED = 1                      # s_0
STRIDE_X, STRIDE_Y = 10_007, 7_919  # strides x (between blocks or re-run points) and y (within them)
RERUN_BASE = 900_000_001           # s_0^re, base seed of the re-runs
N_RERUNS = 20                      # re-run trials per hit
NEW_SEED_SHIFT = 7_777_777         # Extended Data Table 3, "new seeds" arm: each run's seed plus this
Y_GRID = [10 ** (k / 2) for k in range(-8, 3)]   # the paper's 11 values of Y, 10^-4 to 10


def block_seed(b):
    """s_b = s_0 + 19 + b x (= 20 + 10007 b): seeds the parameter draws of block b."""
    return BASE_SEED + 19 + b * STRIDE_X


def run_seed(b, r):
    """s_b,r = s_b + 19 + r y: seeds the dynamics of simulation r of block b."""
    return block_seed(b) + 19 + r * STRIDE_Y


def rerun_seed(h, t):
    """s^re_h,t = s_0^re + h x + t y: seeds re-run trial t of hit h (hits numbered in order of run index)."""
    return RERUN_BASE + h * STRIDE_X + t * STRIDE_Y


# ---- parameter draws (Extended Data Table 1) --------------------------------------------------------------------

def sampled_bounds(variant):
    """[(parameter, low, high)] in draw order: the ranges of Extended Data Table 1 (phi in percent).

    Which of lam, eps, omega and p_const a variant draws depends on its death and reproduction rules (Fig. 2)."""
    _, death, reproduction = VARIANTS[variant]
    bounds = [("cost", 0.001, 0.05)]
    if death == "graded":
        bounds.append(("lam", 0.1, 20.0))
    if reproduction == "graded":
        bounds.append(("eps", 0.0, 10.0))
    if reproduction != "constant":
        bounds.append(("omega", 0.0, 5.0))
    bounds += [("phi", 0.0, 50.0), ("A0", 0.0, 1.0), ("E0", 0.0, 20.0), ("mu", 0.0, 0.005), ("sigma", 0.0, 1.0)]
    if reproduction == "constant" and death != "none":
        bounds.append(("p_const", 0.001, 0.5))
    return bounds


def draw_params(variant, Y, n, b=0, bounds=None, **fixed):
    """The first n parameter vectors of block b: each parameter uniform on its range, in the fixed draw order.

    bounds: {parameter: (low, high)} to change ranges (low = high fixes a value). Every parameter is still drawn,
    in the same order, so the others keep the paper's values. fixed: Params fields set as given (N0, inflow, steps).
    """
    _, death, reproduction = VARIANTS[variant]
    changed = bounds or {}
    ranges = [(name, *changed.get(name, (low, high))) for name, low, high in sampled_bounds(variant)]
    rng = np.random.default_rng(block_seed(b))
    out = []
    for _ in range(n):
        v = {name: float(rng.uniform(low, high)) for name, low, high in ranges}
        v["phi"] /= 100.0  # sampled as a percentage
        out.append(Params(death=death, reproduction=reproduction, Y=Y, **v, **fixed))
    return out


# ---- the sets of simulations: each job is (labels for the CSV row, Params, seed, simulate options) --------------

def jobs_main(variant, Y, blocks, N0=100):
    """The main set: 1000 simulations per block. N0 changes only the starting population (same parameters and
    seeds at every N0)."""
    for b in blocks:
        for r, p in enumerate(draw_params(variant, Y, BLOCK, b, N0=N0)):
            yield {"variant": variant, "Y": Y, "N0": N0, "run": b * BLOCK + r}, p, run_seed(b, r), {}


def jobs_scale(variant, Y, k, blocks):
    """Population scale k: N0, inflow and the persistence threshold all times k; same parameters and seeds."""
    for b in blocks:
        for r, p in enumerate(draw_params(variant, Y, BLOCK, b, N0=100 * k, inflow=100.0 * k)):
            yield {"variant": variant, "Y": Y, "k": k, "run": b * BLOCK + r}, p, run_seed(b, r), {"n_min": N_MIN * k}


def jobs_rerun(variant, Y, hit_runs, N0=100):
    """Each hit again with its own parameters and 20 new seeds. Hits are numbered h in order of run index."""
    blocks = {}
    for h, run in enumerate(sorted(hit_runs)):
        b, r = divmod(run, BLOCK)
        if b not in blocks:
            blocks[b] = draw_params(variant, Y, BLOCK, b, N0=N0)
        for t in range(N_RERUNS):
            yield {"variant": variant, "Y": Y, "run": run, "trial": t}, blocks[b][r], rerun_seed(h, t), {}


def jobs_order(Y, first=1000, last=1500):
    """Extended Data Table 3: block 0's vectors 1000-1499 (beyond the main set's 1000), energy-graded model, each run
    three ways: death first (as in the main set), reproduction first, and death first with new seeds."""
    arms = (("death_first", 0, False), ("reproduction_first", 0, True), ("new_seeds", NEW_SEED_SHIFT, False))
    for r, p in enumerate(draw_params("e", Y, last)):
        if r >= first:
            for arm, shift, reverse in arms:
                yield {"Y": Y, "arm": arm, "run": r}, p, run_seed(0, r) + shift, {"reproduction_first": reverse}


def jobs_size(N0, draws):
    """Null model with only the starting population changed; same parameters and seeds at every size."""
    for r, p in enumerate(draw_params("a", 1.0, draws, N0=N0)):
        yield {"N0": N0, "run": r}, p, run_seed(0, r), {}


def run_one(job):
    """Simulate and score one job: its labels, seed and score as one CSV row."""
    labels, p, seed, options = job
    n_min = options.pop("n_min", N_MIN)
    return {**labels, "seed": seed, **score(p, simulate(p, seed, **options), n_min)}


def execute(jobs, workers):
    """Rows of the jobs, in job order, run in worker processes."""
    with ProcessPoolExecutor(workers) as pool:
        yield from pool.map(run_one, jobs, chunksize=4)


# ---- command line -----------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", choices=["main", "rerun", "order", "size", "scale"])
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="e")
    ap.add_argument("--Y", type=float, default=1.0, help="for 10^(k/2) give full precision, e.g. 0.31622776601683794")
    ap.add_argument("--blocks", default="0-99", help="blocks of 1000 simulations, e.g. 0-99 or 5")
    ap.add_argument("--hits", help="rerun: CSV written by the main experiment")
    ap.add_argument("--N0", type=int, default=100)
    ap.add_argument("--k", type=int, default=10, help="scale: population scale (10 or 100)")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    low, _, high = a.blocks.partition("-")
    if not (low.isdigit() and (high.isdigit() or not high)) or int(high or low) < int(low):
        ap.error(f"--blocks {a.blocks}: give one block (5) or a range (0-99)")
    blocks = range(int(low), int(high or low) + 1)
    if a.experiment == "rerun" and not a.hits:
        ap.error("rerun needs --hits, the CSV written by the main experiment")
    if a.workers < 1:
        ap.error("--workers must be at least 1")
    near = [g for g in Y_GRID if g != a.Y and abs(a.Y - g) < 0.01 * g]     # e.g. 0.316 for 10^-0.5
    if near:
        print(f"warning: --Y {a.Y:g} is close to, but not, the paper's value {near[0]!r}. The simulations will "
              f"differ from the recorded ones; give --Y {near[0]!r} to repeat them.", file=sys.stderr)

    if a.experiment == "main":
        jobs = jobs_main(a.variant, a.Y, blocks, a.N0)
    elif a.experiment == "scale":
        jobs = jobs_scale(a.variant, a.Y, a.k, blocks)
    elif a.experiment == "rerun":
        with open(a.hits) as f:
            hit_runs = [int(row["run"]) for row in csv.DictReader(f) if row["hit"] == "True"]
        jobs = list(jobs_rerun(a.variant, a.Y, hit_runs, a.N0))
    elif a.experiment == "order":
        jobs = jobs_order(a.Y)
    else:
        jobs = jobs_size(a.N0, a.draws)

    n = hits = 0
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as f:
        writer = None
        for row in execute(jobs, a.workers):
            if writer is None:                 # columns come from the first row
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            n, hits = n + 1, hits + row["hit"]
    print(f"{hits} hits in {n} simulations; wrote {a.out}")


if __name__ == "__main__":
    main()
