"""Extended Data Fig. 6: distribution of the trait A within populations.

    python figures/ed_fig7.py       # reads block0_hits.csv and size_test.csv; writes ed_fig7.pdf

Each of the first 1000 simulations at Y = 1 (block 0) that ended with more than 50 organisms, one row each,
centred on its own mean A and sorted by the spread of A. The null model starts with 1000 organisms, the baseline of
Fig. 3a, b; the energy-graded model with 100, as in the main simulations.
The traits are kept in output/ed_fig7_null1000.npz; delete that file to simulate again (under a minute on 10 cores).
"""
# AI-WRITTEN (Claude Code, 2026-12), new.
import os
from concurrent.futures import ProcessPoolExecutor

from common import NULL_N0, OUT, read
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import numpy as np

from experiments import BLOCK, draw_params, run_seed
from model import simulate
from scoring import N_MIN

Y = 1.0
HALF = 0.9                          # A minus the mean is shown from -HALF to HALF (null-model organisms reach 0.86)
EDGES = np.linspace(-HALF, HALF, 91)  # bins of 0.02
NEAR = 0.05                         # "near the mean": within 0.05 of the population's mean A (printed summary)


def final_traits(job):
    """Final traits of block-0 simulation r; empty if the population died out."""
    r, p = job
    result = simulate(p, run_seed(0, r))
    return np.array([]) if result.extinct else result.A


def simulate_all(cache):
    """Simulate block 0 of both models and keep every final trait, with each run's size, in cache."""
    out = {}
    with ProcessPoolExecutor() as pool:
        for v, fixed in (("e", {}), ("a", {"N0": NULL_N0})):
            finals = list(pool.map(final_traits, enumerate(draw_params(v, Y, BLOCK, **fixed)), chunksize=10))
            out[f"{v}_sizes"] = np.array([len(A) for A in finals])
            out[f"{v}_traits"] = np.concatenate(finals)
    np.savez_compressed(cache, **out)


def per_run(data, v):
    """List of final trait arrays, one per block-0 simulation."""
    return np.split(data[f"{v}_traits"], np.cumsum(data[f"{v}_sizes"])[:-1])


def centred_rows(traits):
    """One row per population: share of its organisms in each bin of A minus its mean, least spread first."""
    traits = sorted(traits, key=np.std)
    assert max(np.abs(A - A.mean()).max() for A in traits) < HALF, "an organism lies outside the plotted range"
    return np.array([np.histogram(A - A.mean(), bins=EDGES)[0] / len(A) for A in traits])


def near(A):
    """Share of the organisms within NEAR of the population's mean A."""
    return np.mean(np.abs(A - A.mean()) <= NEAR)


def print_summary(groups):
    """How concentrated the populations are around their mean, and the null-model hits among the same runs."""
    hit_near = [near(A) for A in groups[0][1]]
    concentrated = "; ".join(f"{name}: {100 * np.mean([near(A) > 0.5 for A in traits]):.0f}% with most organisms "
                             "within 0.05" for name, traits in groups[1:])
    print(f"hits: at most {100 * max(hit_near):.0f}% (median {100 * np.median(hit_near):.0f}%) within 0.05 of the "
          "mean; " + concentrated)
    null_hits = sum(r["hit"] == "True" for r in read("size_test.csv")
                    if int(r["N0"]) == NULL_N0 and int(r["run"]) < BLOCK)
    print(f"null-model hits among the first {BLOCK} simulations at N0 = {NULL_N0}: {null_hits}")


def main():
    cache = os.path.join(OUT, "ed_fig7_null1000.npz")  # new name: the earlier cache held the null model at N0 = 100
    if not os.path.exists(cache):
        simulate_all(cache)
    data = np.load(cache)

    hits = {int(r["run"]) for r in read("block0_hits.csv") if r["variant"] == "e" and float(r["Y"]) == Y}
    graded, null = per_run(data, "e"), per_run(data, "a")
    groups = [("Energy-graded model, hits", [A for r, A in enumerate(graded) if r in hits]),
              ("Energy-graded model, not hits", [A for r, A in enumerate(graded) if r not in hits and len(A) > N_MIN]),
              ("Null model, started with 1000", [A for A in null if len(A) > N_MIN])]
    print_summary(groups)

    fig = plt.figure(figsize=(8.5, 5.2))
    grid = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.05], wspace=0.28,
                            left=0.11, right=0.90, top=0.88, bottom=0.11)
    norm = PowerNorm(gamma=0.5, vmin=0, vmax=1)
    for j, (name, traits) in enumerate(groups):
        ax = fig.add_subplot(grid[0, j])
        image = ax.imshow(centred_rows(traits), aspect="auto", cmap="Blues", norm=norm, interpolation="nearest",
                          extent=[-HALF, HALF, len(traits), 0])
        ax.set_title(f"{name}\n({len(traits)} simulations)", fontsize=8.5, pad=4)
        ax.set_xlabel("A minus the population's mean A", fontsize=8)
        ax.set_xticks([-0.8, -0.4, 0, 0.4, 0.8])
        ax.tick_params(labelsize=7, length=2.5, pad=1.5)
        if j == 0:
            ax.set_ylabel("Simulations, sorted by spread of A\n(least spread at top)", fontsize=8)
        for spine in ax.spines.values():
            spine.set_linewidth(0.6)
    bar = fig.colorbar(image, cax=fig.add_subplot(grid[0, 3]), ticks=[0, 0.05, 0.25, 0.5, 1])
    bar.set_label("Fraction of organisms", fontsize=8)
    bar.ax.tick_params(labelsize=7)
    fig.savefig(os.path.join(OUT, "ed_fig7.pdf"))


if __name__ == "__main__":
    main()
