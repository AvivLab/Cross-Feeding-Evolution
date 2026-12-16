"""Extended Data Fig. 3: three energy-graded hits at each Y from 0.1 to 10, simulated again from their seeds: how
their trait distributions change and how cross-feeding evolves.

    python figures/ed_fig3.py       # reads rerun_success.csv; writes ed_fig3.pdf, ed_fig3.npz and ed_fig3.txt

The three are drawn at random (random seed 0), with no condition on their parameters, from the hits at that Y re-run
for Fig. 3c (all hits; at Y = 3.16 and 10 the first 5000, which are a random sample because runs are independent
draws). One column per Y; each run keeps its colour from its heatmap to the curves below.
(a) The distribution of the Task A trait A at every time step, one heatmap per run, headed by its run number, mutation
    rate mu_m and mutation scale sigma_m.
(b) Population size N. (c) Drift percentile P_nr of the exchange fraction.
(d) Task B's energy return per unit of capacity over Task A's at every step: r_A, M1 converted / sum of A; r_B, Y times
    M2 converted / sum of (1 - A). An organism gains A r_A + (1 - A) r_B, so lower A pays when r_B / r_A > 1.
ed_fig3.txt: the numbers quoted in the Results and the legend.

The simulated data are kept in output/ed_fig3.npz; delete that file to simulate again (about 1 minute).
"""
# Condensed from scripts/plot_trajectory_pair_supplementary.py; now simulates its
# own data.
# Changed 2026-12-14: docstring states which sets were capped at 5000 re-run hits.
import os
from concurrent.futures import ProcessPoolExecutor

from common import OUT, read, tee
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.transforms import ScaledTranslation

from experiments import BLOCK, draw_params, run_seed
from model import simulate
from scoring import drift_percentile_series, score

N_RUNS = 3           # hits drawn at each Y
Y_FROM = 0.1         # the lowest Y shown
STEPS = 1000         # time steps per simulation
BINS = np.linspace(0, 1, 26)  # A in bins of 0.04
N_RANGE = (50, 1e5)  # shared logarithmic population axis, so sizes compare across runs
R_RANGE = (0.02, 50)  # shared logarithmic axis for the ratio of the returns
LAST = 100           # time steps averaged for the returns at the end of a run
NAMES = ("hist", "N", "P_nr", "r_a", "r_b", "mean_A")   # arrays kept per run
RUN_INKS = ("#1757ac", "#d55e00", "#1b9e77")   # the runs at each Y, in order of run number
# One-hue sequential ramp (light to dark blue, monotone in lightness); empty bins stay white.
RAMP = LinearSegmentedColormap.from_list(
    "share", ["#f3f8fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
RAMP.set_under("white")


def chosen_runs(seed=0):
    """N_RUNS energy-graded hits drawn at random at each Y from Y_FROM up: sorted [(Y, run)]."""
    rng = np.random.default_rng(seed)
    hits = {}
    for r in read("rerun_success.csv"):
        if r["set"] == "revision" and r["variant"] == "e" and float(r["Y"]) > 0.99 * Y_FROM:
            hits.setdefault(float(r["Y"]), []).append(int(r["run"]))
    return sorted((Y, int(run)) for Y in sorted(hits) for run in rng.choice(sorted(hits[Y]), N_RUNS, replace=False))


def key(name, Y, run):
    """Name of a run's array in ed_fig3.npz."""
    return f"{name}_{Y:.3g}_{run}"


def params(Y, run):
    """Parameters of energy-graded run number run at Y (block run // BLOCK, run run % BLOCK within it)."""
    b, r = divmod(run, BLOCK)
    return draw_params("e", Y, r + 1, b)[r]


def trajectory(job):
    """At every time step: histogram of A (fraction of organisms per bin), N, P_nr, the two tasks' returns and mean A
    (as NAMES)."""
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
    return (hist, np.array([len(a) for a in A]), np.array(drift_percentile_series(p, result)), r_a, r_b,
            np.array([a.mean() for a in A]))


def load(runs):
    """The arrays of every run in runs, from OUT/ed_fig3.npz; runs not in it are simulated and added."""
    cache = os.path.join(OUT, "ed_fig3.npz")
    data = dict(np.load(cache)) if os.path.exists(cache) else {}
    missing = [(Y, run) for Y, run in runs if key(NAMES[-1], Y, run) not in data]
    if missing:
        with ProcessPoolExecutor() as pool:
            for (Y, run), res in zip(missing, pool.map(trajectory, missing)):
                data.update({key(k, Y, run): v for k, v in zip(NAMES, res)})
        np.savez(cache, **data)
    return data


def plot(runs, data):
    """One column per Y: (a) a heatmap of A for each run, then the runs together in (b) N, (c) P_nr, (d) the ratio
    of the returns."""
    Ys = sorted({Y for Y, _ in runs})
    fig = plt.figure(figsize=(6.8, 7.9))  # drawn at the Extended Data text width, so font sizes are final
    grid = fig.add_gridspec(2, 1, height_ratios=[1.3, 1], hspace=0.09, left=0.115, right=0.895, top=0.93, bottom=0.057)
    widths = [1] * len(Ys) + [0.05]
    maps = grid[0].subgridspec(N_RUNS, len(Ys) + 1, width_ratios=widths, hspace=0.29, wspace=0.14)
    lines = grid[1].subgridspec(3, len(Ys) + 1, width_ratios=widths, hspace=0.16, wspace=0.14)
    norm = PowerNorm(gamma=0.5, vmin=1e-9, vmax=1)   # vmin above 0: empty bins fall under it and are drawn white
    axes = {}
    for j, Y in enumerate(Ys):
        here = [run for y, run in runs if y == Y]
        for i, (run, ink) in enumerate(zip(here, RUN_INKS)):
            ax = axes[i, j] = fig.add_subplot(maps[i, j])
            hist = data[key("hist", Y, run)]
            image = ax.imshow(hist.T, origin="lower", aspect="auto", cmap=RAMP, norm=norm, interpolation="nearest",
                              extent=[0, len(hist), 0, 1])
            ax.set_ylim(-0.03, 1.03)
            ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
            p = params(Y, run)                  # header: the run's colour in (b) to (d), its number and mutation
            name, mutation = (ax.transAxes + ScaledTranslation(0, pt / 72, fig.dpi_scale_trans) for pt in (13, 5))
            ax.plot([0, 0.13], [1, 1], transform=name, color=ink, lw=2, clip_on=False, solid_capstyle="butt")
            ax.text(0.18, 1, f"run {run}", transform=name, fontsize=6.5, va="center", color="0.15")
            ax.text(0, 1, rf"$\mu_{{\mathrm{{m}}}}$ {p.mu:#.2g},  $\sigma_{{\mathrm{{m}}}}$ {p.sigma:#.2g}",
                    transform=mutation, fontsize=6.2, va="center", color="0.25")
        axes[0, j].set_title(rf"$Y$ = {Y:.3g}", fontsize=9, fontweight="bold", pad=21)
        ax_n, ax_p, ax_r = (fig.add_subplot(lines[i, j]) for i in range(3))
        axes["n", j], axes["p", j], axes["r", j] = ax_n, ax_p, ax_r
        t = np.arange(STEPS)
        ax_p.axhline(95, color="0.45", ls="--", lw=0.7)   # P_nr > 95: the exchange test (Methods, Scoring)
        ax_r.axhline(1, color="0.45", ls="--", lw=0.7)    # above: lower A pays; below: higher A pays
        for run, ink in zip(here, RUN_INKS):
            ax_n.plot(t, data[key("N", Y, run)], color=ink, lw=0.9)
            ax_p.plot(t, data[key("P_nr", Y, run)], color=ink, lw=0.9)
            ax_r.plot(t, data[key("r_b", Y, run)] / data[key("r_a", Y, run)], color=ink, lw=0.9)
        ax_n.set_yscale("log")
        ax_n.set_ylim(*N_RANGE)
        ax_n.set_yticks([1e2, 1e3, 1e4, 1e5], ["$10^2$", "$10^3$", "$10^4$", "$10^5$"])
        ax_p.set_ylim(-5, 105)
        ax_p.set_yticks([0, 50, 100])
        ax_r.set_yscale("log")
        ax_r.set_ylim(*R_RANGE)
        ax_r.set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
        for ax in (ax_n, ax_p, ax_r):
            ax.minorticks_off()
            ax.grid(axis="y", color="0.9", lw=0.5)
            ax.set_axisbelow(True)
    for (i, j), ax in axes.items():
        ax.set_xlim(0, STEPS)
        ax.set_xticks([0, 500, 1000])
        for spine in ax.spines.values():
            spine.set_linewidth(0.6)
            spine.set_color("0.4")
        ax.tick_params(labelsize=7, length=2, pad=1.5, width=0.6, labelbottom=i == "r", labelleft=j == 0)
        if i == "r":
            ax.set_xticks([0, 500, 1000], ["0" if j == 0 else "", "500", "1000"])
            ax.get_xticklabels()[-1].set_horizontalalignment("right")  # "1000" ends at its axis, clear of the next one
    for i, text, letter in ((0, None, "a"), ("n", "Population\nsize $N$", "b"),
                            ("p", "Drift\npercentile $P_{\\mathrm{nr}}$", "c"),
                            ("r", "Return ratio\n(Task B / A)", "d")):
        ax = axes[i, 0]
        if text:
            ax.set_ylabel(text, fontsize=8)
            ax.yaxis.set_label_coords(-0.28, 0.5)
        ax.text(-0.66, 1.0, f"({letter})", transform=ax.transAxes, fontsize=10, fontweight="bold", va="center")
    axes[N_RUNS // 2, 0].set_ylabel("Task A trait $A$", fontsize=8)
    axes[N_RUNS // 2, 0].yaxis.set_label_coords(-0.28, 0.5)
    last = axes["r", len(Ys) - 1]
    last.text(STEPS * 0.96, R_RANGE[1] * 0.75, "lower $A$ pays", ha="right", va="top", fontsize=6.5, color="0.35")
    last.text(STEPS * 0.96, R_RANGE[0] * 1.35, "higher $A$ pays", ha="right", va="bottom", fontsize=6.5, color="0.35")
    fig.text(0.5 * (0.115 + 0.875), 0.014, "Time step", ha="center", fontsize=8)   # centred under the columns
    bar = fig.colorbar(image, cax=fig.add_subplot(maps[:, len(Ys)]), ticks=[0.01, 0.05, 0.25, 0.5, 1], extend="min",
                       extendfrac=0.04)
    bar.ax.set_yticklabels(["1%", "5%", "25%", "50%", "100%"])
    bar.set_label("Share of the population's organisms (white: none)", fontsize=7.5)
    bar.ax.tick_params(labelsize=7)
    return fig


def report(runs, data):
    """The numbers quoted in the text, one line per run:
    Task B's return / Task A's in the first step, over the first 50, the largest, and over the last LAST steps; the
    first step in which the two are within 15% of each other;
    mean A at the start, at the end, and its change over the last LAST steps;
    the share of organisms in the most common interval of A at the end (the darkest bin of panel a)."""
    print(f"{'Y':>6} {'run':>6} | B/A: {'first':>6} {'first 50':>8} {'largest':>8} {'end':>6} "
          f"{'within 15%':>10} | mean A: {'start':>5} {'end':>6} {'change':>7} | most common interval")
    for Y, run in runs:
        r_a, r_b, mean_A, hist = (data[key(k, Y, run)] for k in ("r_a", "r_b", "mean_A", "hist"))
        near = np.abs(np.log(r_b / r_a)) < np.log(1.15)
        print(f"{Y:6.3g} {run:6d} |      {r_b[0] / r_a[0]:6.2f} {r_b[:50].sum() / r_a[:50].sum():8.2f} "
              f"{(r_b / r_a).max():8.2f} {r_b[-LAST:].sum() / r_a[-LAST:].sum():6.3f} {np.argmax(near):10d} | "
              f"        {params(Y, run).A0:5.2f} {mean_A[-1]:6.3f} {mean_A[-1] - mean_A[-1 - LAST]:+7.3f} | "
              f"{100 * hist[-1].max():.0f}%")


if __name__ == "__main__":
    tee("ed_fig3.txt")
    runs = chosen_runs()
    data = load(runs)
    plot(runs, data).savefig(os.path.join(OUT, "ed_fig3.pdf"))
    report(runs, data)
