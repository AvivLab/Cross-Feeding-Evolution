"""Extended Data Fig. 7: does cross-feeding last? Randomly drawn simulations of the main sets, continued past step 1000.

    python figures/ed_persistence.py    # reads persistence.csv and persistence_exchange.csv; writes ed_persistence.pdf
                                        # and ed_persistence.txt (the numbers quoted in Results)

a  Per condition, 300 hits and 100 simulations that were neither hits nor extinct at step 1000, each with its own
   parameter vector: the share that passes the persistence and specialization tests at each step, and the share that
   also passes the exchange test (is a hit).
b  Exchange X of the first 100 of those hits that were still alive at step 10,000, at steps 1000 and 10,000, beside
   the median X of 10 of each run's matched drift runs.
The exchange test compares a run with drift runs of its own length, so it gets harder to pass as drift spreads A: a run
can stop being a hit while its exchange stays the same. Panel b shows the two apart.
"""
import os
from collections import defaultdict

from common import OUT, pct, read, tee
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from scoring import N_MIN, S_MIN

CONDITIONS = {"graded_Y0.316": "$Y = 0.316$", "graded_Y3.16": "$Y = 3.16$", "graded_Y10": "$Y = 10$",
              "null_Y1": "Null model"}
LENGTHS = [1000, 2000, 3000, 5000, 10000]
BLUE, GREY, DRIFT = "#2f6db3", "#8c8c8c", "#d9a400"     # hits at step 1000, other runs (as in Fig. 4); drift runs
MM, FS = 1 / 25.4, 7


def passing():
    """{(condition, hit at 1000, length): [runs, runs passing persistence and specialization, hits]}"""
    out = defaultdict(lambda: [0, 0, 0])
    for r in read("persistence.csv"):
        two = float(r["N"]) > N_MIN and r["S"] != "" and float(r["S"]) > S_MIN
        row = out[r["condition"], int(r["hit_at_1000"]), int(r["length"])]
        row[0] += 1
        row[1] += two
        row[2] += int(r["hit"])
    return out


def exchange():
    """{condition: array of (X at 1000, X of drift at 1000, X at 10,000, X of drift at 10,000), one row per run}"""
    runs = defaultdict(dict)
    for r in read("persistence_exchange.csv"):
        runs[r["condition"], r["run"]][int(r["length"])] = float(r["X"]), float(r["X_drift"])
    out = defaultdict(list)
    for (condition, _), at in runs.items():
        out[condition].append(at[1000] + at[10000])
    return {c: np.array(rows) for c, rows in out.items()}


def panel_a(axes, counts):
    """Share of runs passing two or all three tests, by step; hits at step 1000 in blue, the others in grey."""
    for ax, (cond, name) in zip(axes, CONDITIONS.items()):
        for first, color in ((0, GREY), (1, BLUE)):
            for tests, style in ((1, dict(ls=(0, (3, 1.5)), mfc="white")), (2, dict(ls="-"))):
                p, lo, hi = np.array([pct(counts[cond, first, L][tests], counts[cond, first, L][0])
                                      for L in LENGTHS]).T
                ax.errorbar(LENGTHS, p, yerr=np.clip([p - lo, hi - p], 0, None), color=color, marker="o", ms=3,
                            lw=1, elinewidth=0.6, clip_on=False, **style)
        ax.set_title(name, pad=6)
        ax.set_xlim(500, 10300)
        ax.set_ylim(0, 100)
        ax.set_xticks([1000, 5000, 10000], ["1000", "5000", "10,000"])
        ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100"] if ax is axes[0] else [])
    axes[0].set_ylabel("Runs passing (%)")


def panel_b(axes, X):
    """Exchange of each run (blue) and of drift alone (yellow) at steps 1000 and 10,000; bars are medians."""
    rng = np.random.default_rng(0)                      # sideways scatter of the dots only
    for ax, cond in zip(axes, CONDITIONS):
        for k, (x, color) in enumerate([(0, BLUE), (1, DRIFT), (2.6, BLUE), (3.6, DRIFT)]):
            v = X[cond][:, k]
            ax.plot(x + rng.uniform(-0.28, 0.28, len(v)), v, "o", ms=2, mew=0, color=color, alpha=0.45, clip_on=False)
            ax.plot([x - 0.4, x + 0.4], [np.median(v)] * 2, color="black", lw=1.4, zorder=4)
        ax.set_xlim(-0.6, 4.2)
        ax.set_ylim(0, 100)
        ax.set_xticks([0.5, 3.1], ["1000", "10,000"])
        ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100"] if ax is axes[0] else [])
        ax.text(0.98, 1.0, f"n = {len(X[cond])}", transform=ax.transAxes, ha="right", va="bottom", fontsize=FS - 1,
                color="#555555")
    axes[0].set_ylabel("Exchange $X$ (%)")


def report(counts, X):
    print("Runs passing, % (95% Wilson interval): persistence and specialization; all three tests (hits)")
    for cond in CONDITIONS:
        for first in (1, 0):
            print(f"\n{cond}, {'hits' if first else 'others, alive'} at step 1000")
            for L in LENGTHS:
                n, two, three = counts[cond, first, L]
                a, b = pct(two, n), pct(three, n)
                print(f"{L:>6}  {two:>3}/{n}  {a[0]:5.1f} ({a[1]:.1f}-{a[2]:.1f})   {three:>3}/{n}  "
                      f"{b[0]:5.1f} ({b[1]:.1f}-{b[2]:.1f})")
    print("\nMedian exchange X (%), run and drift, at 1000 and 10,000; runs keeping at least half their X")
    graded = np.concatenate([X[c] for c in CONDITIONS if c != "null_Y1"])
    for name, v in [*((c, X[c]) for c in CONDITIONS), ("energy-graded, all", graded)]:
        m = np.median(v, axis=0)
        kept = int((v[:, 2] >= v[:, 0] / 2).sum())
        print(f"{name:<19} n {len(v):>3}   1000: {m[0]:.1f}, drift {m[1]:.1f}   10,000: {m[2]:.1f}, drift {m[3]:.1f}   "
              f"kept {kept}/{len(v)}")


def main():
    plt.rcParams.update({"font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS, "xtick.labelsize": FS - 0.5,
                         "ytick.labelsize": FS - 0.5, "legend.fontsize": FS - 0.5, "pdf.fonttype": 42,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False})
    counts, X = passing(), exchange()
    fig = plt.figure(figsize=(180 * MM, 128 * MM))
    w, gap, x0 = 0.19, 0.048, 0.075
    rows = [[fig.add_axes([x0 + j * (w + gap), y, w, 0.29]) for j in range(4)] for y in (0.565, 0.085)]
    panel_a(rows[0], counts)
    panel_b(rows[1], X)
    for y, letter, title in ((0.985, "a", "Most energy-graded hits keep their size and specialization; fewer still "
                                           "exchange more than drift does"),
                             (0.475, "b", "In the energy-graded model exchange changes little; what drift alone gives "
                                          "rises towards it")):
        fig.text(0.012, y, letter, fontsize=8, fontweight="bold", va="top")
        fig.text(0.035, y, title, fontsize=FS + 0.5, fontweight="bold", va="top")
    for y in (0.495, 0.012):
        fig.text(0.53, y, "Time step", ha="center", va="bottom")
    black = dict(color="black", marker="o", ms=3, lw=1)
    fig.legend(handles=[Line2D([], [], color=BLUE, lw=2, label="hits at step 1000 (300)"),
                        Line2D([], [], color=GREY, lw=2, label="other runs alive at step 1000 (100)"),
                        Line2D([], [], ls=(0, (3, 1.5)), mfc="white", label="pass persistence and specialization",
                               **black),
                        Line2D([], [], label="pass all three tests", **black)],
               loc="upper left", bbox_to_anchor=(0.028, 0.96), ncol=4, frameon=False, columnspacing=1.2)
    fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=3, color=BLUE, label="the run (hits at step 1000)"),
                        Line2D([], [], ls="", marker="o", ms=3, color=DRIFT, label="its matched drift runs (median of 10)"),
                        Line2D([], [], color="black", lw=1.4, label="median over runs")],
               loc="upper left", bbox_to_anchor=(0.028, 0.45), ncol=3, frameon=False, columnspacing=1.2)
    fig.savefig(os.path.join(OUT, "ed_persistence.pdf"))
    tee("ed_persistence.txt")
    report(counts, X)


if __name__ == "__main__":
    main()
