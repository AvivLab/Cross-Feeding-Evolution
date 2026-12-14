"""Figure 3: (a) energy-graded, hard-threshold and null models, (b) all nine variants, (c) re-run success of hits.

    python figures/fig3.py          # reads hit_counts.csv and rerun_success.csv; writes fig3.pdf
"""
# AI-WRITTEN (Claude Code, 2026-12), condensed from scripts/plot_figure3_revision.py.
# Changed 2026-12-14: panel a also draws the hard-threshold model.
import os
from collections import defaultdict

from common import GREEN, NULL_N0, ORANGE, OUT, PURPLE, Z95, panel_letter, pct, read
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter

from experiments import BLOCK, N_RERUNS
from model import VARIANTS

COLOR = {"constant": GREEN, "graded": PURPLE, "threshold": ORANGE}                             # reproduction rule
STYLE = {"none": ((0, (1, 1.5)), "s"), "graded": ("-", "o"), "threshold": ((0, (6, 2.5)), "^")}  # death rule
PANEL_B_Y = [10 ** -0.5, 1.0, 10 ** 0.5, 10.0]   # the Y values shown in panel b, for every variant
PANEL_B_BLOCKS = 20  # panel b: blocks 0-19 of every variant, so all points rest on 20,000 simulations
XLABEL = "Fixed task energy yield ratio $Y$"
BAR = dict(markersize=6, linewidth=2.0, capsize=3, capthick=1.0, elinewidth=1.0,
           markeredgecolor="black", markeredgewidth=0.6)
# The null model is drawn from its N0 = 1000 baseline (NULL_N0), in panel c from that baseline's re-runs;
# every other variant started with N0 = 100.


# ---- data ----

def hit_rates(blocks_used=None):
    """rates[variant][Y] = (percentage of simulations that are hits, 95% low, 95% high), Y in increasing order.
    blocks_used: keep only blocks 0 .. blocks_used - 1 (default: all)."""
    blocks = defaultdict(lambda: defaultdict(list))   # hits per block (one row of hit_counts.csv each)
    for r in read("hit_counts.csv"):
        if int(r["N0"]) != (NULL_N0 if r["variant"] == "a" else 100):
            continue
        if blocks_used is not None and int(r["block"]) >= blocks_used:
            continue
        blocks[r["variant"]][float(r["Y"])].append(int(r["hits"]))
    rates = {}
    for v, by_y in blocks.items():
        rates[v] = {Y: pct(sum(h), BLOCK * len(h)) for Y, h in sorted(by_y.items())}
    return rates


def rerun_rates(which):
    """Mean over hits of the percentage of their 20 re-runs that were hits again, with 95% normal interval.
    which: the set in rerun_success.csv."""
    values = defaultdict(lambda: defaultdict(list))
    for r in read("rerun_success.csv"):
        if r["set"] == which:
            values[r["variant"]][float(r["Y"])].append(int(r["successes"]) / N_RERUNS)
    out = defaultdict(dict)
    for v, by_y in values.items():
        for Y, s in sorted(by_y.items()):
            mean, half = np.mean(s), Z95 * np.std(s, ddof=1) / np.sqrt(len(s))
            out[v][Y] = (100 * mean, 100 * (mean - half), 100 * (mean + half))
    return out


# ---- drawing helpers ----

def curve(ax, rates, x_shift=1.0, ls="-", **kw):
    """rates {Y: (p, low, high)} as points with error bars joined by a line; x_shift multiplies Y."""
    m, low, high = np.array(list(rates.values())).T
    bar = ax.errorbar(np.array(list(rates)) * x_shift, m, yerr=[m - low, high - m], **BAR, **kw)
    bar.lines[0].set_linestyle(ls)


def flat_line(ax, rate, label, ls="-"):
    """The null model does not depend on Y: one estimate, drawn across the panel."""
    ax.axhspan(rate[1], rate[2], color=GREEN, alpha=0.18, linewidth=0, zorder=1)
    ax.axhline(rate[0], color=GREEN, linewidth=2.0, linestyle=ls, label=label, zorder=2)


def style(ax, letter, ylabel):
    """Axis labels, grid, tick size and panel letter shared by the three panels."""
    ax.set_xlabel(XLABEL, size=12)
    ax.set_ylabel(ylabel, size=12)
    ax.grid(axis="y", alpha=0.25, linewidth=0.8)
    ax.tick_params(axis="both", which="major", labelsize=11)
    panel_letter(ax, letter)


def wide_log_axis(ax):
    """Log Y axis from 10^-4 to 10, labelled at powers of ten, minor ticks at the half powers."""
    ax.set_xscale("log")
    ax.set_xlim(10 ** -4.35, 10 ** 1.35)
    ax.xaxis.set_major_locator(FixedLocator([1e-4, 1e-3, 1e-2, 1e-1, 1, 10]))
    ax.xaxis.set_minor_locator(FixedLocator([10 ** (k / 2) for k in range(-7, 2, 2)]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticklabels([r"$10^{-4}$", r"$10^{-3}$", r"$10^{-2}$", "0.1", "1", "10"])


# ---- panels ----

def panel_a(ax, rates):
    flat_line(ax, rates["a"][1.0], "Null model")
    curve(ax, rates["e"], color=PURPLE, marker="o", label="Energy-graded model")
    curve(ax, rates["i"], color=ORANGE, marker="o", label="Hard-threshold model")   # 2026-12-14
    ax.set_ylim(0, 1.08 * max(r[2] for v in "ei" for r in rates[v].values()))
    wide_log_axis(ax)
    ax.legend(loc="upper left", frameon=False, fontsize=10)
    style(ax, "a", "Simulations scored as\ncross-feeding (%)")


def panel_b(ax, rates):
    shifts = dict(zip("bcdefghi", np.linspace(-0.05, 0.05, 8)))   # small shifts in log10 Y keep error bars apart
    top = 0
    handles = {}
    for v, (name, death, reproduction) in VARIANTS.items():
        ls, marker = STYLE[death]
        shown = {Y: r for Y, r in rates.get(v, {}).items() if np.isclose(Y, PANEL_B_Y).any()}
        if v == "a":
            flat_line(ax, rates["a"][1.0], name, ls)
        elif shown:
            curve(ax, shown, 10 ** shifts[v], ls, color=COLOR[reproduction], marker=marker)
            top = max(top, max(r[2] for r in shown.values()))
        if v != "a" and len(shown) < len(PANEL_B_Y):
            print(f"panel b: variant {v} has data at {len(shown)} of {len(PANEL_B_Y)} Y values")
        handles[v] = Line2D([], [], color=COLOR[reproduction], linestyle=ls, linewidth=2.2, markersize=6,
                            marker=None if v == "a" else marker, markeredgecolor="black", markeredgewidth=0.6,
                            label=name + ("" if shown else " (pending)"))
    ax.set_xscale("log")
    ax.set_xlim(10 ** -0.72, 10 ** 1.22)
    ax.set_ylim(0, 1.45 * top)
    ax.xaxis.set_major_locator(FixedLocator(PANEL_B_Y))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.set_xticklabels(["0.316", "1", "3.16", "10"])
    ax.legend(handles=[handles[v] for v in "adgbehcfi"], loc="upper left", ncol=3, frameon=False, fontsize=9,
              columnspacing=1.4, handlelength=4.2, numpoints=1)  # laid out like Figure 2
    style(ax, "b", "Simulations scored as\ncross-feeding (%)")


def panel_c(ax):
    rates = rerun_rates("revision")
    flat_line(ax, rerun_rates("revision_null_N0_1000")["a"][1.0], "Null model")  # hits of the N0 = 1000 baseline
    curve(ax, rates["e"], color=PURPLE, marker="o", label="Energy-graded model")
    curve(ax, rates["i"], color=ORANGE, marker="o", label="Hard-threshold model")
    ax.set_ylim(0, 100)
    wide_log_axis(ax)
    ax.legend(loc="upper left", frameon=False, fontsize=9, ncol=3)
    style(ax, "c", "Re-run success of\ncross-feeding hits (%)")


def main():
    fig, axes = plt.subplots(3, 1, figsize=(10.0, 11.2))
    panel_a(axes[0], hit_rates())
    panel_b(axes[1], hit_rates(PANEL_B_BLOCKS))
    panel_c(axes[2])
    fig.subplots_adjust(left=0.13, right=0.97, top=0.96, bottom=0.06, hspace=0.30)
    fig.savefig(os.path.join(OUT, "fig3.pdf"), bbox_inches="tight", pad_inches=0.04)


if __name__ == "__main__":
    main()
