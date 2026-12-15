"""Population over time, with dead cells: how large are populations as runs go on, and how many dead cells would
there be? (Extended Data Fig. 4; dead cells as in simulation/dead_cells.py)

Each run's size is followed from its event counts at every time step (as in figures/ed_fig5.py). Dead cells are
counted as if they stayed in the chemostat until washed out: each step adds that step's deaths and removes a fraction
phi (as in simulation/dead_cells.py). The ratio compares mean dead with mean living cells over the last steps (the
window). Neither count affects the simulation. Sizes are saved in sizes.npz (one row per run, steps + 1 columns;
0 once extinct). The summary also gives each condition's extinct share and its mean size averaged over the steps
each run was alive (up to extinction), for the runs that survived and for all runs
(presets sizes_by_Y_graded and sizes_by_Y_null: population sizes at every Y).

    python tools/population_time.py preset dead_cells --to my.json
    python tools/population_time.py run my.json --out results/population_time
"""
# Changed 2026-12-14: mean size up to extinction (column mean_N_alive), extinct share and all-runs mean in the
# summary, and two presets for population sizes by Y.
import os
import sys

import numpy as np

import toolkit as kit
from model import simulate

NAME = "population_time"
TITLE = "Population over time"
QUESTION = "How large do populations get over a run, and how many dead organisms would accumulate?"
DEFAULTS = {"simulations": dict(kit.SIMULATIONS, variant="e", Y="1.0, 10.0", count=1000),
            "dead_cells": {"window": 500}, "plot": {"examples": 50}}
SOURCES = list(kit.SOURCES)
FORM = [("Simulations", "simulations"),
        ("Dead organisms and plots", [
            ("dead_cells.window", "Last steps averaged", "int", "the dead/living ratio window"),
            ("plot.examples", "Runs drawn individually", "int", "the first runs, not selected")])]
PRESETS = {
    "ed_fig4_graded": {"name": "Energy-graded model at Y = 0.0001, 1 and 10, one block (3000 runs, a few minutes)",
                      "label": "Extended Data Fig. 4: energy-graded model at Y = 0.0001, 1 and 10, block 0 "
                                "(3000 runs, a few minutes)",
                       "settings": {"simulations": {"variant": "e", "Y": "0.0001, 1.0, 10.0", "N0": 100}}},
    "ed_fig4_null": {"name": "Null model started with 1000 organisms, one block (1000 runs)",
                    "label": "Extended Data Fig. 4: null model started with 1000, block 0 (1000 runs)",
                     "settings": {"simulations": {"variant": "a", "Y": "1.0", "N0": 1000}}},
    "sizes_by_Y_graded": {"name": "Population sizes by Y: energy-graded model at 11 values of Y, one block "
                                     "(11,000 runs, about 10 min)",
                            "label": "Population sizes by Y: energy-graded model "
                                     "at all 11 Y, block 0 (11,000 runs, about 10 min)",
                            "settings": {"simulations": {"variant": "e", "Y": "grid", "N0": 100}}},
    "sizes_by_Y_null": {"name": "Population sizes by Y: null model started with 100 organisms, one block (1000 runs)",
                          "label": "Population sizes by Y: null model started with "
                                   "100, block 0 (1000 runs)",
                          "settings": {"simulations": {"variant": "a", "Y": "1.0", "N0": 100}}},
    "dead_cells": {"name": "Dead organisms: energy-graded model at Y = 1 and 10, one block (2000 runs)",
                  "label": "Dead organisms: energy-graded model at Y = 1 and 10, block 0 (2000 runs)",
                   "settings": {"simulations": {"variant": "e", "Y": "1.0, 10.0", "N0": 100}}},
}


def sizes_over_time(job):
    """One simulation: (row, N), N the population size at the start and after every step, and the row with the
    mean living and dead cells over the last `window` steps and their ratio (blank if the run died out)."""
    labels, p, seed, window = job
    result = simulate(p, seed)
    N, dead = np.zeros(p.steps + 1, dtype=np.int64), np.zeros(p.steps + 1)
    N[0] = p.N0
    for g, (deaths, births, _, washed_out) in enumerate(result.events, 1):
        N[g] = N[g - 1] + births - deaths - washed_out
        dead[g] = (dead[g - 1] + deaths) * (1.0 - p.phi)
    survived = not result.extinct and len(result.A) > 0
    lived = len(result.events) if result.extinct else p.steps + 1      # extinct: the steps before N reached 0
    if survived:
        living, dead_mean = float(N[-window:].mean()), float(dead[-window:].mean())
    else:
        living, dead_mean = "", ""
    row = {"survived": survived, "final_N": len(result.A), "mean_N": float(N.mean()),
           "mean_N_alive": float(N[:lived].mean()), "living": living,
           "dead": dead_mean, "ratio": dead_mean / living if survived else ""}
    return row, N


def run(settings, out, workers):
    """Follow every run: runs.csv and sizes.npz."""
    window = int(settings["dead_cells"]["window"])
    pts = kit.points(settings["simulations"])
    results = kit.run_parallel(sizes_over_time, [(labels, p, seed, window) for labels, p, seed in pts], workers)
    kit.write_csv(os.path.join(out, "runs.csv"),
                  [{**kit.described(labels, p, seed), **row} for (labels, p, seed), (row, _) in zip(pts, results)])
    width = max(len(N) for _, N in results)
    sizes = np.zeros((len(results), width), dtype=np.int64)
    for i, (_, N) in enumerate(results):
        sizes[i, :len(N)] = N
    np.savez_compressed(os.path.join(out, "sizes.npz"), sizes=sizes)


def summary(folder):
    """summary.txt: by condition, final and mean sizes of the runs that survived, and their dead/living ratios."""
    rows = kit.read_csv(os.path.join(folder, "runs.csv"))
    lines = ["Population size over runs that did not die out; dead/living = mean dead over mean living organisms in "
             "the window", f"{'condition':<34}{'runs':>6}{'alive':>7}{'median final':>14}{'mean N':>9}"
             f"{'dead/living median':>20}{'< 0.1':>8}{'> 1':>7}"]
    sizes = ["", "Mean size averaged over the steps each run was alive (up to extinction), as in the response "
                 "letter's population-size table", f"{'condition':<34}{'runs':>6}{'extinct':>9}{'surviving':>11}"
                 f"{'all runs':>10}"]
    for name, group in kit.groups(rows).items():
        if not group[0].get("mean_N_alive"):            # results saved before this column existed
            sizes = []
            break
        alive = [float(r["mean_N_alive"]) for r in group if kit.true(r["survived"])]
        every = [float(r["mean_N_alive"]) for r in group]
        sizes.append(f"{name:<34}{len(group):>6}{100 * (1 - len(alive) / len(group)):>8.1f}%"
                     f"{(np.mean(alive) if alive else 0):>11.0f}{np.mean(every):>10.0f}")
    for name, group in kit.groups(rows).items():
        alive = [r for r in group if kit.true(r["survived"])]
        if not alive:
            lines.append(f"{name:<34}{len(group):>6}{0:>7}")
            continue
        ratio = np.array([float(r["ratio"]) for r in alive])
        final = np.median([int(r["final_N"]) for r in alive])
        mean_N = np.mean([float(r["mean_N"]) for r in alive])
        lines.append(f"{name:<34}{len(group):>6}{len(alive):>7}{final:>14.0f}{mean_N:>9.0f}{np.median(ratio):>20.5f}"
                     f"{100 * np.mean(ratio < 0.1):>7.1f}%{100 * np.mean(ratio > 1):>6.1f}%")
    return "\n".join(lines + sizes) + "\n"


def plots(folder):
    """[(title, Figure)]: size over time, one panel per condition (Extended Data Fig. 4); dead/living ratios."""
    settings = kit.saved_settings(sys.modules[__name__], folder)
    rows = kit.read_csv(os.path.join(folder, "runs.csv"))
    sizes = np.load(os.path.join(folder, "sizes.npz"))["sizes"]
    by = kit.groups(list(enumerate(rows)), lambda ir: kit.short(ir[1]))         # {condition: [(row index, row)]}
    examples = int(settings["plot"]["examples"])
    fig, axes = kit.figure(len(by), width=min(3.0 * len(by), 12), height=3.4, sharey=True)
    for i, (ax, (name, group)) in enumerate(zip(axes, by.items())):
        index = [j for j, _ in group]
        color = kit.COLORS[i % len(kit.COLORS)]
        for j in index[:examples]:
            ax.plot(np.maximum(sizes[j], 0.8), color=color, linewidth=0.6, alpha=0.35)     # 0 drawn at 0.8: log axis
        ax.plot(np.maximum(np.median(sizes[index], axis=0), 0.8), color=kit.INK, linewidth=2,
                label="median of all runs (0 once extinct)")
        ax.set_yscale("log")
        ax.set_title(name, fontsize=9, loc="left")
        ax.set_xlabel("Time step")
    axes[0].set_ylabel("Population size")
    axes[0].legend(frameon=False, fontsize=7)

    fig2, (ax2,) = kit.figure()
    for i, (name, group) in enumerate(by.items()):
        ratio = [float(r["ratio"]) for _, r in group if kit.true(r["survived"])]
        if ratio:
            ax2.hist(np.log10(np.maximum(ratio, 1e-6)), bins=40, histtype="step", linewidth=2,
                     color=kit.COLORS[i % len(kit.COLORS)], label=name)
    ax2.axvline(-1, color=kit.MUTED, linewidth=1, linestyle=":")
    ax2.set_xlabel("log10 of dead / living organisms (window mean)")
    ax2.set_ylabel("Runs")
    ax2.legend(frameon=False, fontsize=7)
    ax2.set_title("Dead organisms relative to living organisms", fontsize=10, loc="left")
    return [("Population size over time", fig), ("Dead organisms", fig2)]


if __name__ == "__main__":
    kit.main(sys.modules[__name__])
