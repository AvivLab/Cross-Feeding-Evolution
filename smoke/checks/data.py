"""The recorded data (data/): headers, value ranges, and agreement between files that count the same simulations."""
import math
import os
from collections import Counter, defaultdict

from harness import ROOT, check, read_csv, use

DATA = os.path.join(ROOT, "data")
GRID = [10 ** (k / 2) for k in range(-8, 3)]        # the paper's 11 values of Y, 10^-4 to 10
VARIANTS = tuple("abcdefghi")                        # Fig. 2's panel letters
N_MIN, S_MIN, P_MIN = 50, 0.3, 95                    # the paper's three tests (Methods, Scoring)


def rows(name):
    return read_csv(os.path.join(DATA, name))


def on_grid(y):
    """Y is one of the grid's values at full precision."""
    return any(abs(float(y) - g) < 1e-12 * g for g in GRID)


def near_grid(y):
    """Y is within 1% of a grid value (a rounded label such as 3.16)."""
    return any(abs(float(y) - g) < 0.01 * g for g in GRID)


def true(x):
    return str(x) in ("True", "1", "1.0", "true")


def gaps(blocks):
    """The keys whose set of block (or run) numbers is not 0..n-1."""
    return [k for k, b in blocks.items() if b != set(range(len(b)))]


def block0_counts():
    """{(variant, Y): hits} of block 0 at N0 = 100, from hit_counts.csv."""
    return {(r["variant"], float(r["Y"])): int(r["hits"]) for r in rows("hit_counts.csv")
            if r["block"] == "0" and r["N0"] == "100"}


@check()
def headers_as_collect_writes_them(ctx):
    """Every data file has the columns simulation/collect.py writes (path_points.csv: the columns path_dependence
    reads), and data/ holds no other files but README.md."""
    use("simulation")
    import collect
    bad = []
    for name, want in collect.HEADERS.items():
        got = list(rows(name)[0])
        if got != want:
            bad.append(f"{name}: {got}")
    points = list(rows("path_points.csv")[0])
    for col in ("condition", "index", "variant", "Y", "N0", "phi_percent", "cost", "A0", "E0", "mu", "sigma"):
        if col not in points:
            bad.append(f"path_points.csv lacks {col}")
    extra = sorted(set(os.listdir(DATA)) - set(collect.HEADERS) - {"path_points.csv", "README.md"})
    ctx.expect(not bad and not extra, f"headers: {bad}; files collect.py does not know: {extra}")


@check()
def hit_counts_ranges(ctx):
    """hit_counts.csv: hits 0-1000, Y at full precision on the paper's grid, N0 100 or 1000, variant a-i, and for
    each condition blocks 0..n-1, none missing or twice."""
    blocks, bad = defaultdict(set), []
    for r in rows("hit_counts.csv"):
        if not 0 <= int(r["hits"]) <= 1000:
            bad.append(f"hits {r['hits']}")
        if not on_grid(r["Y"]):
            bad.append(f"Y {r['Y']} not on the grid")
        if r["N0"] not in ("100", "1000") or r["variant"] not in VARIANTS:
            bad.append(f"N0 {r['N0']} variant {r['variant']}")
        key = (r["variant"], r["Y"], r["N0"])
        if int(r["block"]) in blocks[key]:
            bad.append(f"block {r['block']} twice for {key}")
        blocks[key].add(int(r["block"]))
    ctx.expect(not bad and not gaps(blocks), f"{bad[:5]}; conditions with missing blocks: {gaps(blocks)[:5]}")
    return f"{len(blocks)} conditions"


@check()
def test_counts_add_up(ctx):
    """test_counts.csv: each test leaves no more runs than the one before; 'all' is 1000 per block of hit_counts.csv
    and the runs left after the last test equal hit_counts.csv's hits summed over blocks."""
    sums, n_blocks = Counter(), Counter()
    for r in rows("hit_counts.csv"):
        key = (r["variant"], float(r["Y"]), r["N0"])
        sums[key] += int(r["hits"])
        n_blocks[key] += 1
    bad = []
    for r in rows("test_counts.csv"):
        key = (r["variant"], float(r["Y"]), r["N0"])
        chain = [int(r[c]) for c in ("all", "survived", "persistence", "specialization", "exchange")]
        if chain != sorted(chain, reverse=True):
            bad.append(f"{key}: counts rise along the tests {chain}")
        if key in n_blocks and chain[0] != 1000 * n_blocks[key]:
            bad.append(f"{key}: all = {chain[0]}, but {n_blocks[key]} blocks in hit_counts.csv")
        if key in sums and chain[-1] != sums[key]:
            bad.append(f"{key}: {chain[-1]} hits here, {sums[key]} in hit_counts.csv")
    ctx.expect(not bad, "; ".join(bad))


@check()
def block0_hits_match_hit_counts(ctx):
    """For each variant and Y it lists, block0_hits.csv has exactly as many hits as hit_counts.csv gives for block 0
    at N0 = 100; run indices lie in 0-999 and no hit is listed twice."""
    hits = rows("block0_hits.csv")
    listed = Counter((r["variant"], float(r["Y"])) for r in hits)
    counted = block0_counts()
    bad = [f"{k}: {n} listed, {counted.get(k)} counted" for k, n in listed.items() if counted.get(k) != n]
    ctx.expect(not bad, "; ".join(bad))
    ctx.expect(all(0 <= int(r["run"]) < 1000 for r in hits), "a block-0 run index outside 0-999")
    ctx.expect(len({(r["variant"], r["Y"], r["run"]) for r in hits}) == len(hits), "a hit listed twice")


@check()
def rerun_success_ranges(ctx):
    """rerun_success.csv: 0-20 successes per hit, each hit once per set, and set 'revision''s run indices inside the
    blocks hit_counts.csv has for N0 = 100."""
    last_block = defaultdict(int)
    for r in rows("hit_counts.csv"):
        key = (r["variant"], float(r["Y"]), r["N0"])
        last_block[key] = max(last_block[key], int(r["block"]))
    seen, bad = set(), []
    for r in rows("rerun_success.csv"):
        key = (r["set"], r["variant"], r["Y"], r["run"])
        if key in seen:
            bad.append(f"{key} twice")
        seen.add(key)
        if not 0 <= int(r["successes"]) <= 20:
            bad.append(f"{key}: {r['successes']} successes")
        if r["set"] == "revision" and int(r["run"]) >= 1000 * (last_block[(r["variant"], float(r["Y"]), "100")] + 1):
            bad.append(f"{key}: run beyond the blocks in hit_counts.csv")
    ctx.expect(not bad, "; ".join(bad[:8]))
    sets = Counter(r["set"] for r in rows("rerun_success.csv"))
    return ", ".join(f"{k} {v}" for k, v in sets.items())


@check()
def revision_reruns_are_the_block0_hits(ctx):
    """Set 'revision' of rerun_success.csv re-runs, in block 0, exactly the runs block0_hits.csv lists, and for each
    condition as many as hit_counts.csv counts."""
    listed, rerun = defaultdict(set), defaultdict(set)
    for r in rows("block0_hits.csv"):
        listed[(r["variant"], float(r["Y"]))].add(int(r["run"]))
    for r in rows("rerun_success.csv"):
        if r["set"] == "revision" and int(r["run"]) < 1000:
            rerun[(r["variant"], float(r["Y"]))].add(int(r["run"]))
    counted = block0_counts()
    bad = [f"{k}: re-run runs differ from block0_hits.csv" for k in listed if rerun.get(k) != listed[k]]
    bad += [f"{k}: {len(v)} block-0 points re-run, {counted.get(k)} block-0 hits" for k, v in rerun.items()
            if counted.get(k) != len(v)]
    ctx.expect(not bad, "; ".join(bad[:8]))
    return f"{len(rerun)} conditions"


def run_problems(name, table):
    """Problems in a file with one row per run: extinct runs with a size or a hit, hits that fail a test, S outside
    0-1, P_nr outside 0-100, and runs that passed the first two tests without a P_nr."""
    bad = []
    for r in table:
        where = f"{name} run {r['run']}"
        hit, extinct = true(r["hit"]), true(r["extinct"])
        if extinct and (r["N"] not in ("", "0") or hit):
            bad.append(f"{where}: extinct but N {r['N']!r} hit {hit}")
        if hit and not (float(r["N"]) > N_MIN and float(r["S"]) > S_MIN and float(r["P_nr"]) > P_MIN):
            bad.append(f"{where}: a hit that fails a test (N {r['N']}, S {r['S']}, P_nr {r['P_nr']})")
        if r["S"] and not 0 <= float(r["S"]) <= 1:
            bad.append(f"{where}: S {r['S']} outside 0-1")
        if r["P_nr"] and r["P_nr"] != "nan" and not 0 <= float(r["P_nr"]) <= 100:
            bad.append(f"{where}: P_nr {r['P_nr']} outside 0-100")
        passed_two = not extinct and r["N"] and r["S"] and float(r["N"]) > N_MIN and float(r["S"]) > S_MIN
        if passed_two and not r["P_nr"]:
            bad.append(f"{where}: passed two tests but has no P_nr")
    return bad


@check()
def order_test_rules(ctx):
    """order_test.csv: three arms for every run 1000-1499 at each of Y = 1 and 10; extinct runs have no size; hits
    pass all three tests; S and P_nr in range."""
    table = rows("order_test.csv")
    arms = Counter((float(r["Y"]), int(r["run"])) for r in table)
    ctx.expect(set(arms.values()) == {3}, "a run without exactly three arms")
    want = {(Y, run) for Y in (1.0, 10.0) for run in range(1000, 1500)}
    ctx.expect(set(arms) == want, "the (Y, run) pairs are not Y = 1 and 10 with runs 1000-1499")
    bad = run_problems("order_test", table)
    ctx.expect(not bad, "; ".join(bad[:6]))
    undefined = sum(r["P_nr"] == "nan" for r in table)
    return f"{undefined} runs with P_nr undefined (no drift run consumed M2)" if undefined else ""


@check()
def size_test_rules(ctx):
    """size_test.csv: extinct runs have no size; hits pass all three tests; S and P_nr in range; each N0 has runs
    0..n-1."""
    table = rows("size_test.csv")
    bad = run_problems("size_test", table)
    runs = defaultdict(set)
    for r in table:
        runs[r["N0"]].add(int(r["run"]))
    ctx.expect(not bad and not gaps(runs), f"{bad[:6]}; N0 with missing runs: {gaps(runs)}")
    return ", ".join(f"N0 {n0}: {len(runs[n0])}" for n0 in sorted(runs, key=int))


@check()
def popsize_labels_and_ranges(ctx):
    """popsize_test.csv: hits 0-1000, k 10 or 100, Y labels within 1% of a grid value, and for each condition
    blocks 0..n-1."""
    blocks, bad = defaultdict(set), []
    for r in rows("popsize_test.csv"):
        if not 0 <= int(r["hits"]) <= 1000 or r["k"] not in ("10", "100") or not near_grid(r["Y"]):
            bad.append(str(r))
        blocks[(r["variant"], r["Y"], r["k"])].add(int(r["block"]))
    ctx.expect(not bad and not gaps(blocks), f"{bad[:3]}; gaps: {gaps(blocks)}")


@check()
def path_files_agree(ctx):
    """Fig. 4 files: 200 fresh runs per condition of path_points.csv, and no other condition; restarted runs
    are fresh runs with the same outcome at step 1000, and so are the continued runs among those 200;
    0 <= k <= n, and every restarted run has the same restart steps."""
    fresh = {(r["condition"], r["seed"]): r["hit"] for r in rows("path_fresh.csv")}
    conditions = Counter(r["condition"] for r in rows("path_fresh.csv"))
    points = {r["condition"] for r in rows("path_points.csv")}
    bad = [f"{c}: {n} fresh runs" for c, n in conditions.items() if n != 200]
    if set(conditions) != points:
        bad.append(f"conditions differ: fresh {sorted(conditions)}, points {sorted(points)}")
    for r in rows("path_restarts.csv"):
        if fresh.get((r["condition"], r["seed"])) != r["hit_at_1000"]:
            bad.append(f"path_restarts.csv: {r['condition']} seed {r['seed']} not a fresh run with that outcome")
    for r in rows("path_continued.csv"):              # some continued runs come from seeds past the 200 fresh runs
        if fresh.get((r["condition"], r["seed"]), r["hit_at_1000"]) != r["hit_at_1000"]:
            bad.append(f"path_continued.csv: {r['condition']} seed {r['seed']} has another outcome in path_fresh.csv")
    use("simulation")
    from path_dependence import RESTART_STEPS
    steps = defaultdict(list)
    for r in rows("path_restarts.csv"):
        if not 0 <= int(r["k"]) <= int(r["n"]):
            bad.append(f"path_restarts.csv: {r}")
        steps[r["condition"], r["seed"]].append(int(r["step"]))
    for run, s in steps.items():
        if s != list(RESTART_STEPS):
            bad.append(f"path_restarts.csv: {run} restarted from {s}")
    for r in rows("path_continued.csv"):
        if int(r["length"]) == 1000 and r["hit"] != r["hit_at_1000"]:
            bad.append(f"path_continued.csv: {r['condition']} seed {r['seed']} differs from itself at 1000")
    ctx.expect(not bad, "; ".join(bad[:6]))


@check()
def persistence_files_agree(ctx):
    """Extended Data Fig. 7 files: per condition 300 hits and 100 others, each run at the same five lengths, with its outcome at
    step 1000 as listed; the hits are in rerun_success.csv; persistence_exchange.csv holds only those hits."""
    runs, bad = defaultdict(dict), []
    for r in rows("persistence.csv"):
        runs[r["condition"], r["run"], r["hit_at_1000"]][int(r["length"])] = r["hit"]
    counts = Counter((c, hit) for c, _, hit in runs)
    bad += [f"{key}: {n} runs" for key, n in counts.items() if n != (300 if key[1] == "1" else 100)]
    bad += [f"{key}: {at}" for key, at in runs.items()
            if sorted(at) != [1000, 2000, 3000, 5000, 10000] or at[1000] != key[2]]
    sets = {"e": "revision", "a": "revision_null_N0_1000"}
    known = {(r["set"], r["variant"], float(r["Y"]), r["run"]) for r in rows("rerun_success.csv")}
    for r in rows("persistence.csv"):
        if r["hit_at_1000"] == "1" and (sets[r["variant"]], r["variant"], float(r["Y"]), r["run"]) not in known:
            bad.append(f"{r['condition']} run {r['run']} is not a recorded hit")
    bad += [f"exchange: {r['condition']} run {r['run']}" for r in rows("persistence_exchange.csv")
            if (r["condition"], r["run"], "1") not in runs]
    ctx.expect(not bad, "; ".join(bad[:6]))


@check()
def path_points_match_the_sampled_ranges(ctx):
    """Each Fig. 4 parameter vector lies inside the paper's sampled ranges (Extended Data Table 1) for its variant,
    with Y on the grid."""
    use("simulation")
    from experiments import sampled_bounds
    bad = []
    for r in rows("path_points.csv"):
        for name, low, high in sampled_bounds(r["variant"]):
            x = float(r["phi_percent" if name == "phi" else name])
            if not low <= x <= high:
                bad.append(f"{r['condition']}: {name} = {x} outside [{low}, {high}]")
        if not on_grid(r["Y"]):
            bad.append(f"{r['condition']}: Y = {r['Y']} not on the grid")
    ctx.expect(not bad, "; ".join(bad))


def is_count(text):
    """A whole number of at least 0 (not empty, not NaN)."""
    if text == "":
        return False
    x = float(text)
    return math.isfinite(x) and x >= 0 and x == int(x)


@check()
def no_missing_or_nan_counts(ctx):
    """No count column of any data file is empty, NaN, negative or fractional."""
    counts = {"hit_counts.csv": ["hits"],
              "test_counts.csv": ["all", "survived", "persistence", "specialization", "exchange"],
              "rerun_success.csv": ["successes"], "popsize_test.csv": ["hits"], "path_restarts.csv": ["n", "k"]}
    bad = []
    for name, cols in counts.items():
        for r in rows(name):
            bad += [f"{name}: {c} = {r[c]!r}" for c in cols if not is_count(r[c])]
    ctx.expect(not bad, "; ".join(bad[:6]))
