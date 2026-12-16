"""Print the hit rates of Fig. 3a and b, Extended Data Tables 3 and 4, and the hit rates by steepness of the death and
reproduction curves; also written to output/tables.txt.

    python figures/tables.py        # reads hit_counts.csv, order_test.csv, test_counts.csv and rerun_success.csv
"""
# Same statistics as the order-test and test-count scripts.
from common import mcnemar, pct, read, tee
from fig3 import PANEL_B_BLOCKS, PANEL_B_Y, hit_rates
from experiments import BLOCK, draw_params
from model import VARIANTS

ARMS = ("death_first", "reproduction_first", "new_seeds")   # Extended Data Table 3; death_first is the main order

STEEPNESS_Y = {0.1: "revision", 10 ** -0.5: "revision", 1.0: "revision", 10.0: "original"}   # Y: set listing all hits
STEEPNESS_BINS = {"lam": (0.1, 1, 2, 5, 10, 20), "eps": (0, 0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10)}


def rate(k, n):
    """'p% [low, high]': k of n with its 95% Wilson interval, one decimal."""
    return "{:.1f}% [{:.1f}, {:.1f}]".format(*pct(k, n))


def hit_rate_table(title, variants, blocks_used=None, shown_Y=None):
    """Hit rates of the variants, from their first blocks_used blocks (default: all), at shown_Y (default: every Y).
    The null model has one row, at Y = 1: its rate does not depend on Y."""
    print(title)
    rates = hit_rates(blocks_used)
    for v in variants:
        for Y, (p, low, high) in rates.get(v, {}).items():
            if v == "a" or shown_Y is None or any(abs(Y - y) < 1e-9 for y in shown_Y):
                print(f"  {v}  {VARIANTS[v][0]:26s} Y = {Y:<9.4g} {p:6.2f}% [{low:.2f}, {high:.2f}]")


def order_table():
    """Each arm's hit rate; McNemar test against death_first on the same runs (b, c: the discordant pairs)."""
    print("\nExtended Data Table 3: order of death and reproduction")
    rows = read("order_test.csv")
    for Y in ("10", "1"):
        hit = {}   # arm -> {run: hit}
        for arm in ARMS:
            hit[arm] = {r["run"]: r["hit"] == "True" for r in rows if r["Y"] == Y and r["arm"] == arm}
        base = hit["death_first"]
        for arm, h in hit.items():
            b = sum(base[i] and not h[i] for i in h)
            c = sum(h[i] and not base[i] for i in h)
            p = "" if arm == "death_first" else f"  p = {mcnemar(b, c):.2f}"
            print(f"  Y = {Y:3s} {arm:19s} {rate(sum(h.values()), len(h))}{p}")


def test_count_table():
    print("\nExtended Data Table 4: simulations passing each test in sequence")
    print("  variant  Y        N0          all   survived persistence specialization exchange")
    for r in read("test_counts.csv"):
        counts = " ".join(f"{int(r[k]):>10,}" for k in ("all", "survived", "persistence", "specialization", "exchange"))
        print(f"  {r['variant']:8s} {float(r['Y']):<8.4g} {r['N0']:>5s} " + counts)


def steepness_table():
    """Energy-graded model, all 100,000 simulations: hit rate by steepness of the death curve (lam) and of the
    reproduction curve (eps). Each simulation's parameters are drawn again from its seed; they do not depend on Y."""
    print("\nHit rate (%) of the energy-graded model by curve steepness")
    drawn = [p for b in range(100) for p in draw_params("e", 1.0, BLOCK, b)]
    rows = [r for r in read("rerun_success.csv") if r["variant"] == "e"]
    hits = {Y: {int(r["run"]) for r in rows if r["set"] == s and abs(float(r["Y"]) - Y) < 1e-9}
            for Y, s in STEEPNESS_Y.items()}
    for name, edges in STEEPNESS_BINS.items():
        print(f"  {name:12s}{'runs':>8}" + "".join(f"{f'Y = {Y:.3g}':>11}" for Y in hits))
        pooled = (1, 20) if name == "lam" else (5, 10)            # last row: several of the ranges above together
        bins = [*zip(edges, edges[1:]), pooled]
        for low, high in bins:
            runs = {i for i, p in enumerate(drawn) if low <= getattr(p, name) < high}
            print(f"  {f'{low:g} to {high:g}':12s}{len(runs):>8,}"
                  + "".join(f"{100 * len(runs & h) / len(runs):>11.1f}" for h in hits.values()))


if __name__ == "__main__":
    tee("tables.txt")
    hit_rate_table("Fig. 3a: percentage of simulations scored as cross-feeding (all simulations)", "aei")
    hit_rate_table(f"\nFig. 3b: the same, first {PANEL_B_BLOCKS * BLOCK:,} simulations of every variant "
                   f"(blocks 0-{PANEL_B_BLOCKS - 1})", VARIANTS, PANEL_B_BLOCKS, PANEL_B_Y)
    order_table()
    test_count_table()
    steepness_table()
