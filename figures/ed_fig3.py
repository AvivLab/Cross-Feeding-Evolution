"""Extended Data Fig. 3: five energy-graded hits, simulated again from their seeds: how their trait
distributions change and how cross-feeding evolves.

    python figures/ed_fig3.py       # reads test_counts.csv and rerun_success.csv; writes ed_fig3.pdf and ed_fig3.npz

The five are drawn at random (random seed 0) from all energy-graded hits in the main set, at any Y and with no
condition on their parameters: each draw picks Y with probability proportional to its number of hits
(test_counts.csv), then a hit at that Y from those re-run for Fig. 3c (all hits, except the first 5000 only for the
energy-graded model at Y = 3.16 and 10 and the hard-threshold model at Y >= 1; runs are independent draws, so these
are a random sample). Columns are in order of Y.
(a) The distribution of the Task A trait A at every time step, one heatmap per run.
(b) Population size N. (c) Drift percentile P_nr of the exchange fraction.
(d) Energy return per unit of capacity of each task at every step: Task A, M1 converted / sum of A; Task B, Y times
    M2 converted / sum of (1 - A). An organism gains A r_A + (1 - A) r_B, so lower A pays when r_B > r_A.

The simulated data are kept in output/ed_fig3.npz; delete that file to simulate again.
"""
# AI-WRITTEN (Claude Code, 2026-12), condensed from scripts/plot_trajectory_pair_supplementary.py; now simulates its
# own data.
# Changed 2026-12-14: docstring states which sets were capped at 5000 re-run hits (consistency check CC-010).
import os
from concurrent.futures import ProcessPoolExecutor

from common import OUT, read
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, PowerNorm

from experiments import BLOCK, draw_params, run_seed
from model import simulate
from scoring import drift_percentile_series, score

N_RUNS = 5           # hits drawn
STEPS = 1000         # time steps per simulation
BINS = np.linspace(0, 1, 26)  # A in bins of 0.04
N_RANGE = (35, 1e5)  # shared logarithmic population axis, so sizes compare across runs (the smallest is 51)
R_RANGE = (1e-4, 20)  # shared logarithmic axis for the returns; zero returns are drawn at the bottom
INK = "#191919"
TASK_A_INK, TASK_B_INK = INK, "#d55e00"
# One-hue sequential ramp (light to dark blue, monotone in lightness); empty bins stay white.
RAMP = LinearSegmentedColormap.from_list(
    "share", ["#f3f8fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
RAMP.set_under("white")


def chosen_runs(seed=0):
    """N_RUNS energy-graded hits drawn at random from all hits (any Y): sorted [(Y, run)]."""
    rng = np.random.default_rng(seed)
    total = {float(r["Y"]): int(r["exchange"]) for r in read("test_counts.csv")
             if r["variant"] == "e" and r["N0"] == "100"}   # hits per Y in the main set
    rows = [r for r in read("rerun_success.csv") if r["set"] == "revision" and r["variant"] == "e"]
    Ys = sorted(total)
    rerun = {Y: sorted(int(r["run"]) for r in rows if np.isclose(float(r["Y"]), Y)) for Y in Ys}
    weights = np.array([total[Y] for Y in Ys], float)
    out = set()
    while len(out) < N_RUNS:   # a hit drawn twice is drawn again
        Y = Ys[rng.choice(len(Ys), p=weights / weights.sum())]
        out.add((Y, rerun[Y][rng.integers(len(rerun[Y]))]))
    return sorted(out)


def params(Y, run):
    """Parameters of energy-graded run number run at Y (block run // BLOCK, run run % BLOCK within it)."""
    b, r = divmod(run, BLOCK)
    return draw_params("e", Y, r + 1, b)[r]


def trajectory(job):
    """Histogram of A (fraction of organisms per bin), N, P_nr and the two tasks' returns at every time step."""
    Y, run = job
    b, r = divmod(run, BLOCK)
    p = params(Y, run)
    result = simulate(p, run_seed(b, r), record=True)
    if not score(p, result)["hit"]:
        raise SystemExit(f"run {run} at Y = {Y:g} is not a hit when simulated again")
    A = [h["A"] for h in result.history]
    hist = np.array([np.histogram(a, BINS)[0] / max(len(a), 1) for a in A])
    # The organisms that metabolize in step t are those recorded at the end of step t - 1 (all at A0 in step 0).
    before = [np.full(p.N0, p.A0)] + A[:-1]
    r_a = np.array([h["task_a"].sum() / a.sum() for h, a in zip(result.history, before)])
    r_b = np.array([p.Y * h["task_b"].sum() / (1 - a).sum() for h, a in zip(result.history, before)])
    return (hist, np.array([len(a) for a in A]), np.array(drift_percentile_series(p, result)), r_a, r_b)


def load(runs):
    """The arrays of every run in runs, from OUT/ed_fig3.npz; runs not in it are simulated and added."""
    cache = os.path.join(OUT, "ed_fig3.npz")
    data = dict(np.load(cache)) if os.path.exists(cache) else {}
    missing = [(Y, run) for Y, run in runs if f"r_b_{run}" not in data]
    if missing:
        with ProcessPoolExecutor() as pool:
            for (Y, run), res in zip(missing, pool.map(trajectory, missing)):
                data.update({f"{k}_{run}": v for k, v in zip(("hist", "N", "P_nr", "r_a", "r_b"), res)})
        np.savez(cache, **data)
    return data


def plot(runs, data):
    """Small multiples: one column per run; rows (a) distribution of A, (b) N, (c) P_nr, (d) the tasks' returns."""
    fig = plt.figure(figsize=(6.8, 7.6))  # drawn at the Extended Data text width, so font sizes are final
    grid = fig.add_gridspec(4, len(runs) + 1, height_ratios=[2.2, 1, 1, 1.2], width_ratios=[1] * len(runs) + [0.05],
                            hspace=0.22, wspace=0.17, left=0.115, right=0.895, top=0.9, bottom=0.07)
    norm = PowerNorm(gamma=0.5, vmin=1e-9, vmax=1)   # vmin above 0: empty bins fall under it and are drawn white
    for j, (Y, run) in enumerate(runs):
        p = params(Y, run)
        hist, N, P_nr = data[f"hist_{run}"], data[f"N_{run}"], data[f"P_nr_{run}"]
        ax_a, ax_n, ax_p, ax_r = (fig.add_subplot(grid[i, j]) for i in range(4))
        for key, ink, name in (("r_a", TASK_A_INK, "Task A"), ("r_b", TASK_B_INK, "Task B")):
            returns = np.clip(data[f"{key}_{run}"], R_RANGE[0], None)
            ax_r.plot(np.arange(STEPS), returns, color=ink, lw=0.9, label=name)
        ax_r.set_yscale("log")
        ax_r.set_ylim(*R_RANGE)
        ax_r.set_yticks([1e-4, 1e-2, 1], ["$10^{-4}$", "$10^{-2}$", "1"])
        ax_r.minorticks_off()
        image = ax_a.imshow(hist.T, origin="lower", aspect="auto", cmap=RAMP, norm=norm,
                            interpolation="nearest", extent=[0, len(hist), 0, 1])
        ax_a.set_ylim(-0.03, 1.03)
        ax_a.set_title(rf"$Y$ = {Y:.3g}", fontsize=9, fontweight="bold", pad=29)
        mutation = rf"$\mu_{{\mathrm{{m}}}}$ = {p.mu:.2g}" + "\n" + rf"$\sigma_{{\mathrm{{m}}}}$ = {p.sigma:.2g}"
        ax_a.text(0.5, 1.02, f"run {run}\n" + mutation,
                  transform=ax_a.transAxes, ha="center", va="bottom", fontsize=6.5, color="0.3", linespacing=1.1)
        ax_n.plot(np.arange(len(N)), N, color=INK, lw=1.0)
        ax_n.set_yscale("log")
        ax_n.set_ylim(*N_RANGE)
        ax_p.plot(np.arange(len(P_nr)), P_nr, color=INK, lw=1.0)
        ax_p.axhline(95, color="0.45", ls="--", lw=0.7)   # P_nr > 95: the exchange test (Methods, Scoring)
        ax_p.set_ylim(-5, 105)
        ax_p.set_yticks([0, 50, 100])
        ax_n.set_yticks([1e2, 1e3, 1e4, 1e5], ["$10^2$", "$10^3$", "$10^4$", "$10^5$"])
        ax_n.minorticks_off()
        for ax in (ax_n, ax_p, ax_r):
            ax.grid(axis="y", color="0.88", lw=0.5)
            ax.set_axisbelow(True)
        if j == len(runs) - 1:
            ax_p.text(STEPS * 0.97, 88, "95th percentile:\nexchange test", ha="right", va="top", fontsize=6.5,
                      color="0.35")
            ax_r.legend(frameon=False, fontsize=6.5, loc="lower right", handlelength=1.2, borderaxespad=0.2)
        for ax in (ax_a, ax_n, ax_p, ax_r):
            ax.set_xlim(0, STEPS)
            ax.set_xticks([0, 500, 1000])
            for spine in ax.spines.values():
                spine.set_linewidth(0.6)
                spine.set_color("0.4")
            ax.tick_params(labelsize=7, length=2.5, pad=1.5, width=0.6, labelbottom=(ax is ax_r))
        ax_r.set_xticks([0, 500, 1000], ["0" if j == 0 else "", "500", "1000"])
        ax_r.get_xticklabels()[-1].set_horizontalalignment("right")  # "1000" ends at its axis, clear of the next one
        if j == 0:
            ax_a.set_ylabel("Task A trait $A$", fontsize=8)
            ax_n.set_ylabel("Population\nsize $N$", fontsize=8)
            ax_p.set_ylabel("Drift\npercentile $P_{\\mathrm{nr}}$", fontsize=8)
            ax_r.set_ylabel("Energy return per\nunit of capacity", fontsize=8)
            for ax, letter in ((ax_a, "a"), (ax_n, "b"), (ax_p, "c"), (ax_r, "d")):
                ax.text(-0.62, 1.0, f"({letter})", transform=ax.transAxes, fontsize=10, fontweight="bold",
                        va="bottom", ha="left")   # above the row, clear of its top tick label
        else:
            for ax in (ax_a, ax_n, ax_p, ax_r):
                ax.tick_params(labelleft=False)
    fig.text(0.5 * (0.115 + 0.875), 0.018, "Time step", ha="center", fontsize=8)   # centred under the run columns
    bar = fig.colorbar(image, cax=fig.add_subplot(grid[0, len(runs)]), ticks=[0.01, 0.05, 0.25, 0.5, 1], extend="min",
                       extendfrac=0.04)
    bar.ax.set_yticklabels(["1%", "5%", "25%", "50%", "100%"])
    bar.set_label("Share of the population's organisms (white: none)", fontsize=7.5)
    bar.ax.tick_params(labelsize=7)
    return fig


if __name__ == "__main__":
    runs = chosen_runs()
    fig = plot(runs, load(runs))
    fig.savefig(os.path.join(OUT, "ed_fig3.pdf"))
