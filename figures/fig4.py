"""Figure 4: when a run's outcome is decided (restarts from saved states) and whether cross-feeding lasts (runs
continued to 10,000 steps). One parameter vector per condition; runs differ only in their seed.

    python figures/fig4.py      # reads path_fresh.csv, path_restarts.csv and path_continued.csv; writes fig4.pdf
                                # and fig4_dispersion.txt (the between-run test quoted in Results)

a  The restart test, drawn on a made-up example run.
b  For each restarted run, the share of its 100 restarts that cross-feed at step 1000, by restart step.
c  Each run's share at restart steps 0, 10, 50 and 200, against the range 100 restarts give if all runs had the same odds.
d  Runs continued to 10,000 steps: the share still cross-feeding at each length; state at 1000 against 10,000.

fig4_dispersion.txt: at each restart step, the dispersion index D and its chi-squared P value (Methods, Between-run
spread), computed while every run of the condition is still restarted.
"""
# AI-WRITTEN (Claude Code, 2026-12), condensed from scripts/plot_path_dependence_options.py (option K).
# Changed 2026-12-14: writes fig4_dispersion.txt, the dispersion-index test quoted in Results (was computed by no
#   script here); panel c title: null model's runs alike to step 200; panel d axis without commas in four-digit
#   numbers.
# Changed 2026-12-13: panel c is a beeswarm of the runs at steps 0, 10, 50 and 200 against the range chance gives
#   (was the dispersion index by restart step; the test itself is reported in the text), as in the paper script.
import os
from collections import defaultdict

from common import OUT, read, tee, wilson
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

CONDITIONS = ["graded_Y0.316", "graded_Y3.16", "graded_Y10", "null_Y1"]   # as in data/path_points.csv
NAMES = ["$Y = 0.316$", "$Y = 3.16$", "$Y = 10$", "Null, $Y = 1$"]          # null_Y1: a hit of the N0 = 1000 baseline
COLORS = ["#e08214", "#2166ac", "#762a83", "#1b7837"]                       # one per condition, panel d
BLUE, GREY = "#2f6db3", "#8c8c8c"   # runs that cross-fed at step 1000, and runs that did not
MM = 1 / 25.4                       # inches per mm
FS = 7                              # font size (pt)
HI, LO = 0.9, 0.1                   # committed: Wilson interval stays >= 0.9 / <= 0.1
RESTARTS = 100                      # restarts per saved state (column n of path_restarts.csv)
LENGTHS = [1000, 2000, 3000, 5000, 10000]                   # lengths of the continued runs (time steps)
SWARM_STEPS = [0, 10, 50, 200]      # restart steps of panel c
CHANCE = "#f2e2a6"                  # panel c: the range if every run had the same odds


# ---- data ----

def load():
    """Per condition, in the order of CONDITIONS, a dict with
    name, fresh: the share of the 200 fresh runs that cross-feed at step 1000 (path_fresh.csv),
    runs: the restarted runs (see restarted_run), hits first, then by commitment step, then by seed,
    ext: the continued runs, {seed: (hit at 1000, [hit at 2000, 3000, 5000, 10,000])} (path_continued.csv)."""
    restarts = defaultdict(lambda: defaultdict(list))
    for r in read("path_restarts.csv"):
        restarts[r["condition"]][(r["seed"], int(r["hit_at_1000"]))].append((int(r["step"]), int(r["k"]), int(r["n"])))
    lengths = defaultdict(lambda: defaultdict(dict))
    for r in read("path_continued.csv"):
        lengths[r["condition"]][(r["seed"], int(r["hit_at_1000"]))][int(r["length"])] = int(r["hit"])
    fresh_runs = defaultdict(list)
    for r in read("path_fresh.csv"):
        fresh_runs[r["condition"]].append(int(r["hit"]))
    data = []
    for cond, name in zip(CONDITIONS, NAMES):
        fresh = sum(fresh_runs[cond]) / len(fresh_runs[cond])
        runs = [restarted_run(seed, cls, rows) for (seed, cls), rows in restarts[cond].items()]
        runs.sort(key=run_order)
        ext = {}
        for (seed, cls), hit_at in sorted(lengths[cond].items()):
            ext[seed] = (cls, [hit_at[L] for L in LENGTHS[1:]])
        data.append(dict(name=name, fresh=fresh, runs=runs, ext=ext))
    return data


def restarted_run(seed, cls, rows):
    """One restarted run, from its rows (step, k, n): (seed, cls, restart steps, share k / n of restarts that
    cross-feed, Wilson low, Wilson high). cls: 1 if the run itself cross-fed at step 1000."""
    rows = sorted(rows)
    steps = np.array([s for s, _, _ in rows], float)
    share = np.array([k / n for _, k, n in rows])
    ci = np.array([wilson(k, n)[1:] for _, k, n in rows])
    return seed, cls, steps, share, ci[:, 0], ci[:, 1]


def commit(run):
    """(step, direction) of the first checkpoint after which the Wilson interval stays >= HI (cross-feeds)
    or <= LO (does not), in the direction of the run's own outcome; (None, None) if never."""
    _, cls, st, p, lo, hi = run
    for i in range(len(st)):
        if cls and np.all(lo[i:] >= HI):
            return st[i], 1
        if not cls and np.all(hi[i:] <= LO):
            return st[i], 0
    return None, None


def run_order(run):
    """Sort key of the restarted runs: hits first, then by commitment step (never committed last), then by seed."""
    step, _ = commit(run)
    return -run[1], step if step is not None else 1e9, run[0]


def value_at(run, s):
    """Share at restart step s (last checkpoint at or before s); NaN past the run's last restart."""
    st, p = run[2], run[3]
    if s > st[-1]:
        return np.nan
    return p[np.searchsorted(st, s, side="right") - 1]


def swarm(y, ax, half=0.42, ms=2.3):
    """Sideways offsets (x data units) so dots of diameter ms points do not overlap, nearest the centre first."""
    bb = ax.get_window_extent().transformed(ax.figure.dpi_scale_trans.inverted())
    sx = bb.width / np.diff(ax.get_xlim())[0]     # inches per x unit
    sy = bb.height / np.diff(ax.get_ylim())[0]
    d = ms / 72 * 1.05                            # dot diameter (inches), with a hair of space
    placed, out = [], np.zeros(len(y))
    for i in np.argsort(y, kind="stable"):
        off = 0.0
        for k in range(1, 40):
            if all(((off - px) * sx) ** 2 + ((y[i] - py) * sy) ** 2 >= d * d for px, py in placed):
                break
            off = ((k + 1) // 2) * (d / sx) * (1 if k % 2 else -1)
            if abs(off) > half:
                off = float(np.clip(off, -half, half))
                break
        placed.append((off, y[i]))
        out[i] = off
    return out


# ---- drawing helpers ----

def setup():
    """Font sizes and line widths for a figure drawn at its printed size."""
    plt.rcParams.update({"font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS, "xtick.labelsize": FS - 0.5,
                         "ytick.labelsize": FS - 0.5, "legend.fontsize": FS - 0.5, "pdf.fonttype": 42,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False})


def symlog(ax):
    """Restart-step axis from 0 to 1000: linear below 1, logarithmic above."""
    ax.set_xscale("symlog", linthresh=1, linscale=0.45)
    ax.set_xlim(-0.1, 1000)
    ax.set_xticks([0, 1, 10, 100, 1000])
    ax.set_xticklabels(["0", "1", "10", "100", "1000"])
    ax.xaxis.set_minor_locator(plt.NullLocator())


def label(fig, x, y, s):
    """Panel letter s at figure coordinates (x, y)."""
    fig.text(x, y, s, fontsize=8, fontweight="bold", va="top")


# ---- panel a: the restart test, on a made-up example run ----

def run_path(t):
    """The example run's state (0, does not cross-feed; 1, cross-feeds) at step 1000 * t: a made-up curve."""
    return 0.47 + 0.05 * np.sin(11 * t) + 0.3 * t ** 1.5


def restart_fan(ax, base, t0, ends):
    """The run up to its save at t0 (open circle) and one restart per entry of ends (1: cross-feeds at 1000),
    drawn from height base; returns the height of the save."""
    y0 = run_path(t0)
    n_up = sum(ends)
    tops = iter(np.linspace(0.98, 0.64, n_up))                 # end heights of restarts that cross-feed
    bottoms = iter(np.linspace(0.34, 0.02, len(ends) - n_up))  # and of those that do not
    xs = np.linspace(t0, 1, 80)
    u = (xs - t0) / (1 - t0)
    for k, e in enumerate(ends):
        yt = next(tops) if e else next(bottoms)
        # a smooth step from the save to the end height, with a small wiggle that vanishes at both ends
        ys = y0 + (yt - y0) * (3 * u ** 2 - 2 * u ** 3) + 0.015 * np.sin(30 * xs + 2.1 * k) * np.sin(np.pi * u)
        c = BLUE if e else GREY
        ax.plot(xs, base + ys, color=c, lw=0.6, zorder=2)
        ax.plot(1, base + yt, "o", color=c, ms=2.2, zorder=3)
    x = np.linspace(0, t0, 100)
    ax.plot(x, base + run_path(x), color="black", lw=1.4, zorder=4, solid_capstyle="round")
    ax.plot(t0, base + y0, "o", ms=4.2, mfc="white", mec="black", mew=1.0, zorder=5)
    return base + y0


def restart_panel(fig):
    """Panel a: one run restarted early (3 of 6 restarts cross-feed) and late (6 of 6), then the two shares
    against restart step, which is one line of panel b. All three parts share the x axis (step / 1000)."""
    ink = "#222222"
    t_early, t_late = 0.12, 0.6                  # where the run is saved and restarted
    s1, s2, h, top = 2.66, 1.24, 1.0, 0.8        # bases and height of the two strips; height of 100% below
    label(fig, 0.012, 0.975, "a")
    fig.text(0.04, 0.975, "The restart test", fontsize=FS + 0.5, fontweight="bold", va="top")
    fig.text(0.04, 0.953, "Restart a run's saved state\n100× with new seeds (6 drawn)\nand score each at step 1000",
             fontsize=FS, va="top", color="#333333", linespacing=1.15)
    ax = fig.add_axes([0.03, 0.532, 0.205, 0.352])
    ax.set_xlim(-0.2, 1.3)
    ax.set_ylim(-0.55, 3.91)
    ax.axis("off")
    head = dict(fontsize=FS - 0.5, va="bottom", color=ink, linespacing=1.1,
                bbox=dict(fc="white", ec="none", pad=0.3), zorder=6)
    small = dict(fontsize=FS - 1, color=ink)
    ax.plot([1, 1], [0, s1 + h + 0.02], color="#aaaaaa", lw=0.5, ls=(0, (2, 2)), zorder=0)
    ax.text(-0.13, s1 + h + 0.1, "Restart early: 3 of 6 cross-feed", **head)
    y_early = restart_fan(ax, s1, t_early, [1, 0, 1, 0, 1, 0])
    ax.text(1.05, s1 + 0.81, "cross-\nfeeds", va="center", linespacing=0.9, **small)
    ax.text(1.05, s1 + 0.18, "does\nnot", va="center", linespacing=0.9, **small)
    ax.text(-0.13, s2 + h + 0.1, "Restart late: 6 of 6 cross-feed", **head)
    y_late = restart_fan(ax, s2, t_late, [1] * 6)
    # the two shares against restart step: one line of panel b
    ax.text(-0.13, top + 0.16, "Commitment probability by\nrestart step: one line in b", **head)
    ax.plot([0, 1.02], [0, 0], color="black", lw=0.6)
    ax.plot([0, 0], [0, top], color="black", lw=0.6)
    for v, s in [(0, "0"), (1, "100")]:
        ax.plot([-0.02, 0], [v * top] * 2, color="black", lw=0.6)
        ax.text(-0.04, v * top, s, fontsize=FS - 1, ha="right", va="center")
    for v, s in [(0, "0"), (1, "1000")]:
        ax.plot([v, v], [0, -0.04], color="black", lw=0.6)
        ax.text(v, -0.08, s, fontsize=FS - 1, ha="center", va="top")
    ax.text(0.5, -0.08, "restart step", va="top", ha="center", **small)
    for t, y in [(t_early, y_early), (t_late, y_late)]:
        ax.plot([t, t], [y - 0.08, 0], color="#bbbbbb", lw=0.4, ls=(0, (1, 1.5)), zorder=0)
    ax.plot([t_early, t_late], [0.5 * top, top], color=ink, lw=0.8, zorder=3)
    ax.plot([t_early, t_late], [0.5 * top, top], "o", ms=3, color=ink, mec="white", mew=0.4, zorder=4)
    ax.text(t_early + 0.04, 0.5 * top - 0.04, "50%", ha="left", va="top", **small)
    ax.text(t_late + 0.05, top, "100%", ha="left", va="center", **small)


# ---- panels b to d ----

def commitment_panel(fig, data):
    """Panel b: one small panel per condition; one line per restarted run, with the point where it commits."""
    label(fig, 0.255, 0.975, "b")
    fig.text(0.275, 0.975, "Outcomes are committed by step 100 (most by 50) at $Y = 3.16$ and 10;\n"
             "late or never at $Y = 0.316$; null-model restarts rarely cross-feed",
             fontsize=FS + 0.5, fontweight="bold", va="top")
    w, gap, x0 = 0.152, 0.016, 0.32
    for j, d in enumerate(data):
        ax = fig.add_axes([x0 + j * (w + gap), 0.585, w, 0.26])
        ax.axhline(100 * d["fresh"], color="black", lw=0.6, ls=(0, (1, 1.5)), zorder=1)
        ax.axvline(50, color="#bbbbbb", lw=0.5, zorder=0)    # step 50, quoted in the title
        for run in d["runs"]:
            _, cls, st, p, lo, hi = run
            c = BLUE if cls else GREY
            ax.fill_between(st, 100 * lo, 100 * hi, color=c, alpha=0.10, lw=0)
            ax.plot(st, 100 * p, color=c, lw=0.7, alpha=0.95)
            ax.plot(st, 100 * p, "o", color=c, ms=1.6, mew=0, alpha=0.95, zorder=3, clip_on=False)  # each restart point
            t, _ = commit(run)
            if t is not None:
                ax.plot(t, 100 * p[st == t][0], "o", color=c, ms=3.2, mec="white", mew=0.4, zorder=5, clip_on=False)
            else:
                ax.plot(st[-1], 100 * p[-1], "o", ms=3.2, mfc="white", mec=c, mew=0.8, zorder=5, clip_on=False)
        symlog(ax)
        ax.set_xticklabels(["0", "1", "10", "100", "1000" if j == 3 else ""])   # "1000" only on the last panel
        ax.set_ylim(-3, 103)
        ax.set_yticks([0, 25, 50, 75, 100])
        if j:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("Restarts cross-feeding\n(of 100; band: 95% CI)")
        ax.set_title(d["name"], pad=2)
        ax.set_xlabel("Restart step" if j == 1 else "", labelpad=1)
        ax.xaxis.set_label_coords(1.05, -0.15)   # centred under the four panels
    fig.legend(handles=[Line2D([], [], color=BLUE, lw=0.8, label="run cross-fed at 1000"),
                        Line2D([], [], color=GREY, lw=0.8, label="did not"),
                        Line2D([], [], color="black", lw=0.6, ls=(0, (1, 1.5)), label="fresh-run rate"),
                        Line2D([], [], ls="none", marker="o", ms=1.8, mew=0, color="black",
                               label="restart point (100 restarts)"),
                        Line2D([], [], ls="none", marker="o", ms=3.4, color="black",
                               label="committed (CI then stays ≥90% / ≤10%)"),
                        Line2D([], [], ls="none", marker="o", ms=3.4, mfc="white", mec="black",
                               label="not committed (last restart)")],
               loc="upper left", bbox_to_anchor=(0.27, 0.935), ncol=3, frameon=False, handlelength=1.4,
               columnspacing=0.9, handletextpad=0.4)


def swarm_panel(fig, data):
    """Panel c: each run's share at a few restart steps, against the 95% range 100 restarts give if every run had the
    condition's mean share. A step where a hit is no longer restarted is marked '-'."""
    label(fig, 0.012, 0.505, "c")
    fig.text(0.04, 0.505, "Runs start alike and end far apart at $Y = 3.16$\nand 10; slowly at 0.316; null alike to "
             "step 200", fontsize=FS + 0.5, fontweight="bold", va="top")
    fig.text(0.04, 0.455, "Each dot a run, restarted from steps 0, 10, 50 and 200;\nyellow, the range if every run "
             "had the same odds", fontsize=FS, va="top", color="#333333")
    ax = fig.add_axes([0.085, 0.11, 0.33, 0.25])
    n = len(SWARM_STEPS)
    gap = n + 0.8                                 # x distance between conditions
    ax.set_xlim(-0.75, 3 * gap + n - 0.25)        # limits first: swarm() needs the final scale
    ax.set_ylim(0, 100)
    for j, d in enumerate(data):
        for k, s in enumerate(SWARM_STEPS):
            x0 = j * gap + k
            v = np.array([value_at(r, s) for r in d["runs"]])
            if np.isnan(v).any():                 # a hit is no longer restarted at this step
                ax.text(x0, 3, "\u2013", ha="center", va="bottom", fontsize=FS - 1, color="#999999")
                continue
            pbar = v.mean()
            h = 1.96 * np.sqrt(pbar * (1 - pbar) / RESTARTS)
            lo, hi = max(pbar - h, 0), min(pbar + h, 1)
            ax.add_patch(Rectangle((x0 - 0.44, 100 * lo), 0.88, 100 * (hi - lo), fc=CHANCE, ec="none", zorder=1))
            for dx, y, run in zip(swarm(100 * v, ax), 100 * v, d["runs"]):
                ax.plot(x0 + dx, y, "o", ms=2.3, mew=0, color=BLUE if run[1] else GREY, zorder=3, clip_on=False)
        ax.text(j * gap + (n - 1) / 2, -21, d["name"].replace("Null, $Y = 1$", "Null model"), ha="center", va="top",
                fontsize=FS - 0.5)
    ax.set_xticks([j * gap + k for j in range(len(data)) for k in range(n)])
    ax.set_xticklabels([str(s) for _ in data for s in SWARM_STEPS], fontsize=FS - 2)
    ax.tick_params(axis="x", length=1.5, pad=1)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Commitment\nprobability (%)")
    ax.text(-0.75, -9.5, "step", fontsize=FS - 1.5, ha="right", va="top", color="#666666")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=3, color=BLUE, label="hit at step 1000"),
                       Line2D([], [], marker="o", ls="", ms=3, color=GREY, label="not"),
                       Patch(fc=CHANCE, label="range if runs were alike")], frameon=False, fontsize=FS - 1,
              loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, handlelength=1.0, columnspacing=0.8,
              handletextpad=0.3, borderaxespad=0.2)


def persistence_panel(fig, data):
    """Panel d: share of the runs that cross-fed at step 1000 still cross-feeding at each length (95% Wilson
    interval), and the share of the others cross-feeding anew; below, a table of state at 1000 against 10,000."""
    label(fig, 0.45, 0.505, "d")
    fig.text(0.47, 0.505, "Cross-feeding lasts to 5000 steps at $Y = 3.16$ (half to\n10,000), in about half "
             "the runs at $Y = 10$; comes and goes\nat $Y = 0.316$; lost by all 10 null-model runs",
             fontsize=FS + 0.5, fontweight="bold", va="top")
    ax = fig.add_axes([0.53, 0.205, 0.45, 0.17])
    xs = np.arange(len(LENGTHS))
    later = range(len(LENGTHS) - 1)                      # indices of 2000 ... 10,000 in each run's list
    for j, (d, c) in enumerate(zip(data, COLORS)):
        crossfed = [h for cls, h in d["ext"].values() if cls]
        others = [h for cls, h in d["ext"].values() if not cls]
        n = len(crossfed)
        still = np.array([n] + [sum(h[i] for h in crossfed) for i in later])   # cross-feeding at each length
        lo, hi = np.array([wilson(k, n)[1:] for k in still]).T
        off = (j - 1.5) * 0.12                                                 # conditions side by side
        yerr = np.clip([100 * (still / n - lo), 100 * (hi - still / n)], 0, None)
        ax.errorbar(xs + off, 100 * still / n, yerr=yerr, fmt="-o", color=c, ms=2.8, lw=1.0, elinewidth=0.6,
                    capsize=0)
        new = np.array([0] + [sum(h[i] for h in others) for i in later])
        if new.any():
            ax.plot(xs + off, 100 * new / len(others), ls=(0, (2, 1.5)), marker="x", ms=2.8, color=c, lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{v:,}" if v >= 10000 else str(v) for v in LENGTHS])   # commas only from five digits
    ax.set_xlim(-0.4, len(LENGTHS) - 0.6)
    ax.set_ylim(-4, 104)
    ax.set_ylabel("Cross-feeding at this\nrun length (%, 95% CI)")
    ax.set_xlabel("Run length (time steps)", labelpad=1)
    ax.legend(handles=[Line2D([], [], color="black", marker="o", ms=2.8, lw=1, label="cross-fed at step 1000"),
                       Line2D([], [], color="black", marker="x", ms=2.8, lw=0.8, ls=(0, (2, 1.5)),
                              label="did not (newly cross-feeding)")],
              frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, handlelength=2)
    transition_table(fig, data)


def transition_table(fig, data):
    """Number of continued runs by state at step 1000 and at 10,000, per condition; changes in bold."""
    y0, dy = 0.115, 0.017
    fig.text(0.47, y0 + 0.012, "Runs by state at step 1000 → at 10,000 (none stopped early)", fontsize=FS - 0.5,
             va="bottom", color="#333333")
    rows = [("cross-feeding → cross-feeding", (1, 1)), ("cross-feeding → not", (1, 0)),
            ("not → cross-feeding", (0, 1)), ("not → not", (0, 0))]
    columns = [0.685, 0.77, 0.855, 0.94]                 # x of each condition's column
    for x, d, c in zip(columns, data, COLORS):
        fig.text(x, y0, d["name"], fontsize=FS - 0.5, va="top", ha="center", color=c, fontweight="bold")
    for i, (name, states) in enumerate(rows):
        y = y0 - (i + 1) * dy
        fig.text(0.47, y, name, fontsize=FS - 0.5, va="top", color="#333333")
        for x, d in zip(columns, data):
            m = sum(1 for cls, h in d["ext"].values() if (cls, h[-1]) == states)
            fig.text(x, y, str(m), fontsize=FS - 0.5, va="top", ha="center",
                     fontweight="bold" if states in ((1, 0), (0, 1)) and m else "normal")


def dispersion_tests(data):
    """Print, per condition and restart step, D = var(p_i) / [pbar (1 - pbar) / 100] over the runs' commitment
    probabilities p_i (each from its last saved state at or before the step) and P = chi2.sf((m - 1) D, m - 1).
    Stops at the first step at which a run is no longer restarted; D is undefined if pbar is 0 or 1."""
    print("Between-run spread of commitment probabilities (Methods, Between-run spread; P values quoted in Results)")
    for d in data:
        print(f"\n{d['name'].replace('$', '')} ({len(d['runs'])} runs)\nstep        D           P")
        for s in sorted({s for run in d["runs"] for s in run[2]}):
            p = np.array([value_at(run, s) for run in d["runs"]])
            if np.isnan(p).any():
                break
            m, pbar = len(p), p.mean()
            if pbar in (0, 1):
                print(f"{int(s):>4}        -           -")
                continue
            D = p.var(ddof=1) / (pbar * (1 - pbar) / RESTARTS)
            print(f"{int(s):>4}  {D:9.3f}  {chi2.sf((m - 1) * D, m - 1):10.2g}")


def main():
    setup()
    data = load()
    fig = plt.figure(figsize=(180 * MM, 150 * MM))
    restart_panel(fig)
    commitment_panel(fig, data)
    swarm_panel(fig, data)
    persistence_panel(fig, data)
    fig.savefig(os.path.join(OUT, "fig4.pdf"))
    tee("fig4_dispersion.txt")
    dispersion_tests(data)


if __name__ == "__main__":
    main()
