"""Print Extended Data Tables 3 and 4 and the hit rates quoted in the Results; also written to output/tables.txt.

    python figures/tables.py        # reads hit_counts.csv, order_test.csv and test_counts.csv
"""
# AI-WRITTEN (Claude Code, 2026-12), same statistics as the order-test and test-count scripts.
from common import mcnemar, pct, read, tee
from fig3 import hit_rates
from model import VARIANTS

ARMS = ("death_first", "reproduction_first", "new_seeds")   # Extended Data Table 3; death_first is the main order


def rate(k, n):
    """'p% [low, high]': k of n with its 95% Wilson interval, one decimal."""
    return "{:.1f}% [{:.1f}, {:.1f}]".format(*pct(k, n))


def hit_rate_table():
    print("Percentage of simulations scored as cross-feeding (Fig. 3a, b)")
    for v, by_y in sorted(hit_rates().items()):
        for Y, (p, low, high) in by_y.items():
            print(f"  {v}  {VARIANTS[v][0]:26s} Y = {Y:<8.4g} {p:6.2f}% [{low:.2f}, {high:.2f}]")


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


if __name__ == "__main__":
    tee("tables.txt")
    hit_rate_table()
    order_table()
    test_count_table()
