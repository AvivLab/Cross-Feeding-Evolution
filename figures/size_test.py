"""Extended Data Fig. 5: starting population size.

    python figures/size_test.py     # writes size_test.pdf, size_test.png and the printed numbers, size_test.txt

In a and b only the starting population N0 changes; inflow, scoring and all other settings are the main
simulations'.
a  Null model at N0 = 30 to 100,000 (size_test.csv), with the two 100,000-simulation null-model runs at
   N0 = 100 (the main simulations) and N0 = 1000 (the baseline of Figure 3a, b) from hit_counts.csv.
b  Energy-graded model at N0 = 100 and 1000, Y = 0.1, 1 and 10: the start-size runs (hit_counts.csv, N0 = 1000)
   reuse the parameters and seeds of main blocks 0-9, so they are compared with those same 10,000 runs.
c  Inflow, N0 and persistence threshold all multiplied by k = 10 and 100 (popsize_test.csv), from the same
   parameters and seeds as main blocks 0-9; k = 1 is those main blocks (hit_counts.csv, N0 = 100).
"""
# Changed 2026-12-14: docstring no longer names an Extended Data Table 5, which does not exist.
import os

from common import GREEN, OUT, pct, read, tee
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter
import numpy as np

from experiments import BLOCK
from scoring import N_MIN   # persistence threshold, 50 (Methods, Scoring): the "N > 50" column of the size sweep

# Shades of the energy-graded model's purple by Y (Y rounded to 3 decimals, as the keys of block_totals).
SHADE = {0.1: "#dcc3d6", 0.316: "#d2b0c9", 1.0: "#b07aa1", 3.162: "#8c5a80", 10.0: "#5e3456"}
Y_SHADE = {y: SHADE[y] for y in (0.1, 1.0, 10.0)}   # panel b
K_Y = (0.316, 3.162, 10.0)                          # panel c: the Y values run at scale k
TEXT_PALE = "#9a6f8f"   # label colour in place of the two palest shades, which are hard to read as text


# ---- data ----

def size_sweep():
    """Panel a's null-model runs at each N0 (size_test.csv): print their table; return [(N0, p, low, high)], in %."""
    sizes = {}
    for r in read("size_test.csv"):
        sizes.setdefault(int(r["N0"]), {})[int(r["run"])] = r
    print("a  null model, size sweep")
    print("     N0  runs  extinct  N > 50  hits  hit rate [95% CI]    among survivors")
    rates = []
    for N0, runs in sizes.items():
        alive = [r for r in runs.values() if r["extinct"] == "False"]
        hits = sum(r["hit"] == "True" for r in runs.values())
        large = sum(float(r["N"]) > N_MIN for r in alive)
        p, low, high = pct(hits, len(runs))
        rates.append((N0, p, low, high))
        extinct = 100 - 100 * len(alive) / len(runs)
        print(f"{N0:7d} {len(runs):5d}  {extinct:5.1f}%  {100 * large / len(runs):5.1f}%  {hits:4d}"
              f"  {p:.2f}% [{low:.2f}, {high:.2f}]  {100 * hits / len(alive):.1f}%")
    return rates


def counted(v, y, n0, block):
    """Rows of hit_counts.csv used here: the null model at Y = 1 (every N0 and block), and the energy-graded model at
    the Y of panels b and c, at N0 = 1000 (every block) or N0 = 100 (blocks 0-9, whose seeds the other runs reuse)."""
    if v == "a":
        return y == 1.0
    if v == "e":
        return (y in Y_SHADE or round(y, 3) in K_Y) and (n0 == 1000 or block < 10)
    return False


def block_totals():
    """(variant, Y rounded to 3 decimals, N0) -> (hits, simulations), summed over the blocks counted()."""
    totals = {}
    for r in read("hit_counts.csv"):
        v, y, n0 = r["variant"], float(r["Y"]), int(r["N0"])
        if counted(v, y, n0, int(r["block"])):
            y = round(y, 3)
            k, n = totals.get((v, y, n0), (0, 0))
            totals[(v, y, n0)] = (k + int(r["hits"]), n + BLOCK)
    return totals


def null_first_10_blocks():
    """(hits, simulations) of the null model at N0 = 100 in blocks 0-9: panel c's k = 1 (its outcomes do not depend
    on Y, so the Y = 1 runs stand for Y = 3.16)."""
    hits = sum(int(r["hits"]) for r in read("hit_counts.csv")
               if r["variant"] == "a" and r["N0"] == "100" and int(r["block"]) < 10)
    return hits, 10 * BLOCK


def nearest_k_y(y):
    """The value of K_Y closest to y (popsize_test.csv labels Y as 0.316, 3.16 and 10)."""
    return min(K_Y, key=lambda t: abs(t - y))


def scaled_totals():
    """(variant, Y in K_Y, k) -> (hits, simulations) at scale k, summed over the blocks of popsize_test.csv."""
    scaled = {}
    for r in read("popsize_test.csv"):
        key = (r["variant"], nearest_k_y(float(r["Y"])), int(r["k"]))
        k, n = scaled.get(key, (0, 0))
        scaled[key] = (k + int(r["hits"]), n + BLOCK)
    return scaled


def points_text(name, points):
    """'name = x: p% [low, high]' for each point (x, p, low, high), as printed for panels b and c."""
    return "   ".join(f"{name} = {int(x)}: {q:.2f}% [{lo:.2f}, {hi:.2f}]" for x, q, lo, hi in points)


# ---- panels ----

def panel_a(ax, rates, totals):
    N0, p, low, high = np.array(rates).T
    ax.plot(N0, p, color=GREEN, lw=1.2, zorder=2)
    ax.errorbar(N0, p, yerr=[p - low, high - p], fmt="o", ms=6, color=GREEN, mec="white", mew=1, elinewidth=1.2,
                zorder=3)
    print("a  null model, 100,000 simulations")
    for n0 in (100, 1000):
        k, n = totals[("a", 1.0, n0)]
        q, lo, hi = pct(k, n)
        ax.errorbar([n0], [q], yerr=[[q - lo], [hi - q]], fmt="D", ms=6.5, color=GREEN, mec="black", mew=0.8,
                    elinewidth=1.0, zorder=4)
        print(f"{n0:7d} {n:6d}  {k:5d}  {q:.2f}% [{lo:.2f}, {hi:.2f}]")
    ax.set_xscale("log")
    ax.set_xlim(20, 1.5e5)
    ax.xaxis.set_major_locator(LogLocator(base=10))                       # ticks at powers of ten,
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))  # so the log scale is visible
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(0, 4.5)
    ax.set_xlabel("Starting population size $N_0$ (log scale)")
    ax.set_ylabel("Null-model simulations scored\nas cross-feeding (%)")
    ax.legend(handles=[
        Line2D([], [], color=GREEN, marker="o", ms=6, mec="white", lw=1.2, label="1000–2000 runs per size"),
        Line2D([], [], color=GREEN, marker="D", ms=6, mec="black", mew=0.8, ls="none", label="100,000 runs"),
    ], loc="upper right", bbox_to_anchor=(1.03, 1.06), frameon=False, fontsize=8)


def panel_b(ax, totals):
    print("b  energy-graded model, the same 10,000 parameter sets and seeds at both sizes")
    for y, c in Y_SHADE.items():
        points = [(n0, *pct(*totals[("e", y, n0)])) for n0 in (100, 1000)]
        x, q, lo, hi = np.array(points).T
        ax.plot(x, q, color=c, lw=1.2, zorder=2)
        ax.errorbar(x, q, yerr=[q - lo, hi - q], fmt="s", ms=6, color=c, mec="black", mew=0.6, elinewidth=1.0,
                    capsize=2, zorder=3)
        ax.text(1250, q[1], f"Y = {y:g}", va="center", ha="left", fontsize=8, color=c if y > 0.1 else TEXT_PALE)
        print(f"  Y = {y:<4g}  " + points_text("N0", points))
    ax.set_xscale("log")
    ax.set_xlim(70, 3000)
    ax.set_xticks([100, 1000])
    ax.set_xticklabels(["100", "1000"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(0, 35)
    ax.set_xlabel("Starting population size $N_0$")
    ax.set_ylabel("Energy-graded simulations\nscored as cross-feeding (%)")


def panel_c(ax, totals):
    print("c  inflow, N0 and persistence threshold x k (k = 1: main simulations, the same parameters and seeds)")
    scaled = scaled_totals()
    null_k1 = null_first_10_blocks()
    series = [("a", 3.162, GREEN, "o", "white", "Null model")]   # variant, Y, colour, marker, marker edge, label
    series += [("e", y, SHADE[y], "s", "black", f"Y = {y:.3g}") for y in K_Y]
    for v, y, c, marker, edge, label in series:
        base = null_k1 if v == "a" else totals[("e", y, 100)]
        points = [(1, *pct(*base))] + [(k, *pct(*scaled[(v, y, k)])) for k in (10, 100) if (v, y, k) in scaled]
        x, q, lo, hi = np.array(points).T
        ax.plot(x, q, color=c, lw=1.2, zorder=2)
        ax.errorbar(x, q, yerr=[q - lo, hi - q], fmt=marker, ms=6, color=c, mec=edge,
                    mew=0.6 if edge == "black" else 1, elinewidth=1.0, capsize=2, zorder=3)
        ax.text(x[-1] * 1.25, q[-1], label, va="center", ha="left", fontsize=7.5,
                color=c if c != SHADE[0.316] else TEXT_PALE)
        print(f"  {label:<11} " + points_text("k", points))
    ax.set_xscale("log")
    ax.set_xlim(0.7, 150)
    ax.set_xticks([1, 10, 100])
    ax.set_xticklabels(["1", "10", "100"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(0, 55)
    ax.set_xlabel("Scale factor $k$ (inflow, $N_0$ and\npersistence threshold $\\times k$)")
    ax.set_ylabel("Simulations scored\nas cross-feeding (%)")


def main():
    rates = size_sweep()
    totals = block_totals()

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9})
    fig = plt.figure(figsize=(7.2, 5.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.55, wspace=0.55)
    ax, bx, cx = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    panel_a(ax, rates, totals)
    panel_b(bx, totals)
    panel_c(cx, totals)

    for a in (ax, bx, cx):
        a.grid(axis="y", color="#e6e6e6", lw=0.6)
        a.set_axisbelow(True)
        a.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(left=0.1, right=0.86, top=0.95, bottom=0.11)
    for a, letter in ((ax, "a"), (bx, "b"), (cx, "c")):   # letters level with each row, clear of the axis labels
        box = a.get_position()
        x = box.x0 - 0.1 if a is cx else 0.005
        fig.text(x, box.y1 + 0.015, letter, fontsize=11, fontweight="bold", ha="left", va="bottom")
    fig.savefig(os.path.join(OUT, "size_test.pdf"))
    fig.savefig(os.path.join(OUT, "size_test.png"), dpi=200)


if __name__ == "__main__":
    tee("size_test.txt")
    main()
