"""Population sizes reached when inflow, N0 and the persistence threshold are all multiplied by k (Extended Data
Fig. 5c legend; the Results sentence on scale).

    python figures/scale_sizes.py          # writes output/scale_sizes.txt (or CF_OUT/scale_sizes.txt)

The scaled runs on the cluster stored only hit counts, so this simulates again the first 200 runs of block 0 for each
condition of Extended Data Fig. 5c, with the same parameters and seeds (experiments.jobs_scale). A run's population
size is followed from its event counts; the table reports, over runs that did not die out, the median and the largest
final size (and, for comparison, the mean size over time steps). The persistence threshold affects only scoring, not
the dynamics, so it is not needed here. k = 100 at Y = 10 takes about half an hour on 10 cores; the rest, minutes.
"""
# AI-WRITTEN (Claude Code, 2026-12), new.
import os
from multiprocessing import Pool

import numpy as np

from common import OUT, sizes_after_steps
from experiments import draw_params, run_seed
from model import simulate

N_RUNS = 200   # the first 200 runs of block 0
# The grid values 10^(-1/2) and 10^(1/2) that the cluster ran (labelled 0.316 and 3.16 in data/popsize_test.csv);
# the rounded values give different parameter draws. Null model: outcomes do not depend on Y.
CONDITIONS = [("a", 10 ** 0.5), ("e", 10 ** -0.5), ("e", 10 ** 0.5), ("e", 10.0)]
KS = (1, 10, 100)   # scale factors k


def run_sizes(job):
    """(extinct, mean N over the time steps, final N) of run r of block 0 at scale k, as in experiments.jobs_scale."""
    variant, Y, k, r = job
    p = draw_params(variant, Y, r + 1, 0, N0=100 * k, inflow=100.0 * k)[r]   # main simulations: N0 = inflow = 100
    result = simulate(p, run_seed(0, r))
    N = sizes_after_steps(p, result)
    return result.extinct, N.mean(), N[-1]


def main():
    lines = [f"Population size of surviving runs among the first {N_RUNS} of block 0",
             f"{'condition':<16}{'k':>5}{'surviving':>11}{'median final':>14}{'largest final':>15}"
             f"{'mean over time':>16}"]
    with Pool() as pool:
        for variant, Y in CONDITIONS:
            for k in KS:
                runs = pool.map(run_sizes, [(variant, Y, k, r) for r in range(N_RUNS)])
                alive = [(mean, final) for extinct, mean, final in runs if not extinct]
                name = "null" if variant == "a" else f"graded Y={Y:.3g}"
                final = [f for _, f in alive]
                lines.append(f"{name:<16}{k:>5}{len(alive):>11}{np.median(final):>14.0f}{max(final):>15.0f}"
                             f"{np.mean([m for m, _ in alive]):>16.0f}")
                print(lines[-1], flush=True)
    with open(os.path.join(OUT, "scale_sizes.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
