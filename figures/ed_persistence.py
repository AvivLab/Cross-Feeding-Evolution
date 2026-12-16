"""Extended Data Fig. 7: does cross-feeding last? Randomly drawn simulations of the main sets, continued past step 1000.

    python figures/ed_persistence.py    # reads persistence.csv and persistence_exchange.csv; writes ed_persistence.pdf
                                        # and ed_persistence.txt (the numbers quoted in Results)

a  Per condition, 300 hits at each scored step and 100 non-hits (neither hits nor extinct at step 1000) at steps 1000
   and 10,000, each with its own parameter vector: the share that passes all three tests (is a hit), passes only
   persistence and specialization, is alive but fails one of these two, or has died out.
b  Exchange X of the first 100 of those hits that were still alive at step 10,000, at steps 1000 and 10,000, beside
   the median X of 10 of each run's matched drift runs. Lines join the medians over runs.
The exchange test compares a run with drift runs of its own length, so it gets harder to pass as drift spreads A: a run
can stop being a hit while its exchange stays the same. Panel b shows the two apart.
"""
import os
from collections import defaultdict

from common import OUT, pct, read, tee
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.patheffects import withStroke

from scoring import N_MIN, S_MIN

CONDITIONS = {"graded_Y0.316": "$Y = 0.316$", "graded_Y3.16": "$Y = 3.16$", "graded_Y10": "$Y = 10$",
              "null_Y1": "Null model"}
LENGTHS = [1000, 2000, 3000, 5000, 10000]
BLUE, DRIFT = "#2f6db3", "#d9a400"                      # the runs (hits, as in Fig. 4); their matched drift runs
FATES = [("passes all three tests (a hit)", BLUE), ("passes persistence and specialization only", "#9cc5f0"),
         ("alive, fails persistence or specialization", "#9a958c"), ("died out", "#e0dcd4")]   # panel a, bottom to top
MM, FS = 1 / 25.4, 7


def passing():
    """{(condition, hit at 1000, length): [runs, runs passing persistence and specialization, hits, runs alive]}"""
    out = defaultdict(lambda: [0, 0, 0, 0])
    for r in read("persistence.csv"):
        two = float(r["N"]) > N_MIN and r["S"] != "" and float(r["S"]) > S_MIN
        row = out[r["condition"], int(r["hit_at_1000"]), int(r["length"])]
        row[0] += 1
        row[1] += two
        row[2] += int(r["hit"])
        row[3] += float(r["N"]) > 0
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


def panel_a(ax, counts, cond):
    """Fate of the 300 hits at each scored step (five bars) and of the 100 non-hits at steps 1000 and 10,000 (last two).

    Error bars: 95% Wilson intervals of the two boundaries the text quotes, hits and runs passing two tests.
    """
    bars = [(x, L, counts[cond, 1, L]) for x, L in enumerate(LENGTHS)]
    bars += [(x, L, counts[cond, 0, L]) for x, L in ((6, LENGTHS[0]), (7, LENGTHS[-1]))]
    for x, _, (n, two, hits, alive) in bars:
        edges = 100 * np.array([0, hits, two, alive, n]) / n
        for (_, color), low, high in zip(FATES, edges, edges[1:]):
            ax.bar(x, high - low, bottom=low, width=0.84, facecolor=color, edgecolor="white", lw=0.7)
        for k in (hits, two):
            p, low, high = pct(k, n)
            if 0 < k < n:
                ax.errorbar(x, p, [[p - low], [high - p]], color="0.1", elinewidth=0.7, zorder=4,
                            path_effects=[withStroke(linewidth=1.8, foreground="white")])
            if x == 4:                                  # the hits at step 10,000, as quoted in Results
                ax.text(x + 0.5, p, f"{p:.0f}", ha="left", va="center", fontsize=FS - 0.5)
    ax.set_xlim(-0.55, 7.5)
    ax.set_xticks([x for x, *_ in bars], [f"{L // 1000}" for _, L, _ in bars])
    ax.tick_params(axis="x", length=0, pad=2)
    ax.spines["bottom"].set_visible(False)
    for x, label in ((2, "300 hits"), (6.5, "100 non-hits")):
        ax.text(x, -0.12, label, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=FS - 0.5)


def panel_b(ax, v):
    """Exchange of each run (blue) and of drift alone (yellow) at steps 1000 and 10,000; lines join the medians."""
    rng = np.random.default_rng(0)                      # sideways scatter of the dots only
    for first, color in ((1, DRIFT), (0, BLUE)):
        for column, x in ((first, 0), (first + 2, 1)):
            ax.plot(x + rng.uniform(-0.2, 0.2, len(v)), v[:, column], "o", ms=2, mew=0, color=color,
                    alpha=0.5, clip_on=False)
        ax.plot([0, 1], np.median(v[:, [first, first + 2]], axis=0), "o-", color=color, lw=1.8, ms=5,
                mec="white", mew=0.8, zorder=4, path_effects=[withStroke(linewidth=2.8, foreground="white")])
    ax.set_xlim(-0.5, 1.5)
    ax.set_xticks([0, 1], ["1000", "10,000"])
    ax.grid(axis="y", color="0.92", lw=0.5)
    ax.set_axisbelow(True)
    ax.text(0.5, 1.02, f"{len(v)} of 100 runs alive", transform=ax.transAxes, ha="center", va="bottom",
            fontsize=FS - 0.5, color="0.35")


def report(counts, X):
    print("Runs passing, % (95% Wilson interval): persistence and specialization; all three tests (hits); "
          "died out")
    for cond in CONDITIONS:
        for first in (1, 0):
            print(f"\n{cond}, {'hits' if first else 'others, alive'} at step 1000")
            for L in LENGTHS:
                n, two, three, alive = counts[cond, first, L]
                a, b = pct(two, n), pct(three, n)
                print(f"{L:>6}  {two:>3}/{n}  {a[0]:5.1f} ({a[1]:.1f}-{a[2]:.1f})   {three:>3}/{n}  "
                      f"{b[0]:5.1f} ({b[1]:.1f}-{b[2]:.1f})   {n - alive:>3}/{n}")
    print("\nMedian exchange X (%), run and drift, at 1000 and 10,000; runs keeping at least half their X")
    graded = np.concatenate([X[c] for c in CONDITIONS if c != "null_Y1"])
    for name, v in [*((c, X[c]) for c in CONDITIONS), ("energy-graded, all", graded)]:
        m = np.median(v, axis=0)
        kept = int((v[:, 2] >= v[:, 0] / 2).sum())
        print(f"{name:<19} n {len(v):>3}   1000: {m[0]:.1f}, drift {m[1]:.1f}   10,000: {m[2]:.1f}, drift {m[3]:.1f}   "
              f"kept {kept}/{len(v)}")


def main():
    plt.rcParams.update({"font.size": FS, "axes.titlesize": FS + 0.5, "axes.labelsize": FS, "xtick.labelsize": FS - 0.5,
                         "ytick.labelsize": FS - 0.5, "legend.fontsize": FS - 0.5, "pdf.fonttype": 42,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False})
    counts, X = passing(), exchange()
    fig = plt.figure(figsize=(180 * MM, 128 * MM))
    w, gap, x0 = 0.208, 0.02, 0.068
    for j, (cond, name) in enumerate(CONDITIONS.items()):
        x = x0 + j * (w + gap) + 0.015 * (cond == "null_Y1")             # the null model stands a little apart
        top, bottom = fig.add_axes([x, 0.59, w, 0.28]), fig.add_axes([x, 0.085, w, 0.29])
        panel_a(top, counts, cond)
        panel_b(bottom, X[cond])
        top.set_title(name, pad=6)
        for ax, label in ((top, "Runs (%)"), (bottom, "Exchange $X$ (%)")):
            ax.set_ylim(0, 100)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.tick_params(axis="y", left=j == 0, labelleft=j == 0)
            ax.spines["left"].set_visible(j == 0)
            ax.set_ylabel(label if j == 0 else "")
    for y, letter, title in ((0.988, "a", "Most energy-graded hits stay specialized but many stop exceeding drift; "
                                           "most null-model hits die out"),
                             (0.472, "b", "In the energy-graded model exchange changes little; what drift alone gives "
                                          "rises towards it")):
        fig.text(0.008, y, letter, fontsize=8, fontweight="bold", va="top")
        fig.text(0.03, y, title, fontsize=FS + 0.5, fontweight="bold", va="top")
    fig.text(0.52, 0.498, "Time step (thousands); hits and non-hits as scored at step 1000", ha="center", va="bottom")
    fig.text(0.52, 0.008, "Time step", ha="center", va="bottom")
    fig.legend(handles=[Patch(facecolor=color, label=label) for label, color in FATES], loc="upper left",
               bbox_to_anchor=(0.021, 0.966), ncol=4, frameon=False, columnspacing=1.4, handlelength=1.1,
               handleheight=1)
    fig.legend(handles=[Line2D([], [], color=color, marker="o", lw=2, ms=5, mec="white", mew=0.8, label=label)
                        for color, label in ((BLUE, "the runs (hits at step 1000)"),
                                             (DRIFT, "drift alone (median of 10 matched drift runs)"))]
               + [Line2D([], [], ls="", label="dots, single runs; lines join their medians")],
               loc="upper left", bbox_to_anchor=(0.021, 0.45), ncol=3, frameon=False, columnspacing=1.4)
    fig.savefig(os.path.join(OUT, "ed_persistence.pdf"))
    tee("ed_persistence.txt")
    report(counts, X)


if __name__ == "__main__":
    main()
