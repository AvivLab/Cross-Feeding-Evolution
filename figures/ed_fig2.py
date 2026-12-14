"""Extended Data Fig. 2: distribution of re-run success (0 to 20) over all hits.

    python figures/ed_fig2.py       # reads rerun_success.csv (sets revision, revision_null_N0_1000); writes ed_fig2.png

a, null model (one set of hits, drawn at every Y); b, energy-graded and c, hard-threshold model, per Y.
"""
# AI-WRITTEN (Claude Code, 2026-12), condensed from scripts/plot_hit_rescreen_panel.py.
import os
import shutil
from collections import defaultdict

from common import GREEN, ORANGE, OUT, PURPLE, ROOT, panel_letter, read
import matplotlib.pyplot as plt
import numpy as np

from experiments import N_RERUNS

SPACING, HEIGHT = 0.42, 0.36   # distance between ridge baselines, and the height of the tallest ridge (axis units)
PANELS = [("e", "Energy-graded model", PURPLE, "b"), ("i", "Hard-threshold model", ORANGE, "c")]
# The paper's own copy, refreshed when this runs inside the paper's repository on the recorded data.
PAPER_COPY = os.path.join(os.path.dirname(ROOT), "figures", "Used", "supplementary_rescreen_ridgelines.png")


def load():
    """(counts, null): counts[variant, Y][s] = number of hits with s of 20 re-runs that were hits again (set
    revision); null[s] the same for the null model's N0 = 1000 baseline, one set for every Y."""
    counts = defaultdict(lambda: np.zeros(N_RERUNS + 1))
    null = np.zeros(N_RERUNS + 1)
    for r in read("rerun_success.csv"):
        if r["set"] == "revision" and r["variant"] != "a":
            counts[r["variant"], float(r["Y"])][int(r["successes"])] += 1
        elif r["set"] == "revision_null_N0_1000":   # null model: hits of the N0 = 1000 baseline
            null[int(r["successes"])] += 1
    return counts, null


def y_label(Y):
    """'Y=0.316' down to 0.1; below, a power of ten ('10^{-2}', '10^{-2.5}')."""
    k = round(2 * np.log10(Y))   # Y in half powers of ten
    if k >= -2:
        return f"$Y={Y:.3g}$"
    if k % 2 == 0:
        return f"$Y=10^{{{k // 2}}}$"
    return f"$Y=10^{{{k / 2:g}}}$"


def ridges(ax, rows, title, color, letter):
    """One ridge per row (label, counts, colour), each scaled to the same peak, first row at the top."""
    x = np.arange(N_RERUNS + 1.0)
    for i, (_, c, col) in enumerate(rows):
        ridge = c / c.max()                      # each ridge scaled to the same peak
        top = i * SPACING - HEIGHT * ridge       # the y axis is inverted, so minus is up
        ax.fill_between(x, i * SPACING, top, color=col, alpha=0.78, linewidth=0, zorder=2)
        ax.plot(x, top, color="black", linewidth=0.65, alpha=0.9, marker="o", markersize=2.5, zorder=3)
    ax.set_xlim(-0.35, 20.85)
    ax.set_ylim((len(rows) - 1) * SPACING + 0.22, -HEIGHT - 0.08)
    ax.set_xticks(range(0, N_RERUNS + 1, 5))
    ax.set_yticks([i * SPACING for i in range(len(rows))])
    ax.set_yticklabels([label for label, _, _ in rows])
    ax.set_xlabel("Re-run successes per hit (out of 20)")
    ax.grid(axis="x", alpha=0.25, linewidth=0.8)
    ax.set_title(title, fontsize=10.5, fontweight="bold", color=color, pad=6)
    panel_letter(ax, letter, x=-0.22, y=1.0 + 0.02 * 12 / len(rows))


def main():
    counts, null = load()
    fig, grid = plt.subplots(2, 2, figsize=(11.0, 12.4))
    fig.subplots_adjust(left=0.12, right=0.97, top=0.97, bottom=0.05, wspace=0.34, hspace=0.16)
    axes = grid.ravel()
    axes[3].axis("off")                          # three panels in a 2 x 2 grid; the last cell is empty
    # a: null-model outcomes do not depend on Y (one set of hits), so the same ridge is drawn at every Y
    graded_Ys = sorted(Y for v, Y in counts if v == "e")
    ridges(axes[0], [(y_label(Y), null, GREEN) for Y in graded_Ys], "Null model", GREEN, "a")
    for ax, (variant, name, color, letter) in zip(axes[1:3], PANELS):
        Ys = sorted(Y for v, Y in counts if v == variant)
        ridges(ax, [(y_label(Y), counts[variant, Y], color) for Y in Ys], name, color, letter)
    out = os.path.join(OUT, "ed_fig2.png")
    fig.savefig(out, dpi=180, bbox_inches="tight", pad_inches=0.08)
    custom = os.environ.get("CF_DATA") or os.environ.get("CF_OUT")
    if os.path.isdir(os.path.dirname(PAPER_COPY)) and not custom:   # only from the recorded data into output/
        shutil.copy2(out, PAPER_COPY)


if __name__ == "__main__":
    main()
