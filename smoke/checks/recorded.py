"""Results against the recorded data: the tools' comparisons with data/, collect.py turning each kind of result into
the data files, and the scripts that only the figures and the cluster used (dead_cells.py, scale_sizes.py, the
re-run, order and scale experiments, path_dependence.py's continued runs)."""
import csv
import os
from collections import Counter
from dataclasses import replace

from harness import ROOT, check, read_csv, tool_settings, use, write_settings, write_text

use("simulation", "figures")
import dead_cells  # noqa: E402
import experiments as ex  # noqa: E402
import path_dependence as pd  # noqa: E402

DATA = os.path.join(ROOT, "data")
SIM = os.path.join(ROOT, "simulation")
PAPER = {"steps": 1000}         # the paper's run length: the tools compare with data/ only at it


def summary_of(ctx, tool, changes, folder, preset=None, workers=4):
    """Run a tool on its defaults (or a preset) with changes, into ctx.tmp/<folder>; returns its summary.txt."""
    path = write_settings(ctx, tool, tool_settings(tool, changes, preset), name=f"{folder}.json")
    out = os.path.join(ctx.tmp, folder)
    ctx.tool(tool, "run", path, "--out", out, "--workers", str(workers), timeout=900)
    with open(os.path.join(out, "summary.txt")) as f:
        return f.read()


def write_rows(path, rows):
    """Write dict rows as a CSV file (columns of the first row); returns path."""
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


def as_set(rows):
    """Rows as a multiset, so files that hold the same rows in another order compare equal."""
    return Counter(tuple(sorted(r.items())) for r in rows)


# ---- the tools' comparisons with data/ ----------------------------------------------------------------------------

@check(timeout=900)
def tools_match_recorded_runs(ctx):
    """At the paper's settings each tool's summary compares with data/ and finds the same results: event_order on runs
    1000-1002 at Y = 10 (9 of 9 runs, three arms, as order_test.csv); population_size on null-model runs 0-2 at
    N0 = 30 and 300 (6 of 6, as size_test.csv). With part of a block, hit_rates and the scale mode
    of population_size say that only whole blocks compare; with run lengths changed, that nothing does."""
    text = summary_of(ctx, "event_order", {"simulations": dict(PAPER, Y="10", first=1000, count=3)}, "order")
    ctx.expect("identical in 9 of 9 runs" in text, f"event_order against order_test.csv:\n{text}")
    text = summary_of(ctx, "population_size", {"simulations": dict(PAPER, variant="a", Y="1", count=3),
                                               "size": {"mode": "start", "values": "30, 300"}}, "size")
    ctx.expect("identical in 6 of 6 runs" in text, f"population_size against size_test.csv:\n{text}")
    text = summary_of(ctx, "hit_rates", {"simulations": dict(PAPER, variant="e", Y="10", count=2)}, "part")
    ctx.expect("run whole blocks" in text, f"hit_rates on part of a block:\n{text}")
    text = summary_of(ctx, "population_size", {"simulations": dict(PAPER, variant="e", Y="10", count=2),
                                               "size": {"mode": "scale", "values": "1"}}, "scale")
    ctx.expect("whole blocks" in text, f"population_size scale on part of a block:\n{text}")
    text = summary_of(ctx, "event_order", {"simulations": dict(steps=300, Y="10", first=1000, count=1)}, "short")
    ctx.expect("Recorded data" not in text, f"event_order compared runs of 300 steps with data/:\n{text}")


@check(level="standard", timeout=900)
def reruns_match_rerun_success(ctx):
    """The reruns tool at the paper's settings, on block 0's first hit at Y = 10 (run 3) with its original, finds
    rerun_success.csv's re-hit count, and the original is a hit again."""
    text = summary_of(ctx, "reruns", {"simulations": dict(PAPER, source="runs", runs="e 10 3"),
                                      "reruns": {"check_original": True}}, "reruns", workers=ctx.workers)
    ctx.expect("identical for 1 of 1 points" in text, f"reruns against rerun_success.csv:\n{text}")
    ctx.expect("Originals checked: 1 of 1 are hits" in text, f"run 3 at Y = 10 is not a hit again:\n{text}")


@check(level="standard", timeout=1800)
def hit_rates_whole_block_matches_hit_counts(ctx):
    """hit_rates on all of block 0 of the null model at Y = 1 (1000 runs, the quickest whole block) finds
    data/hit_counts.csv's 5 hits for that block."""
    text = summary_of(ctx, "hit_rates", {"simulations": dict(PAPER, variant="a", Y="1", first=0, count=1000,
                                                             blocks="0")}, "block", workers=ctx.workers)
    ctx.expect("hits identical in 1 of 1 blocks" in text, f"hit_rates against hit_counts.csv:\n{text}")


# ---- collect.py: every kind of result into the data files --------------------------------------------------------

def as_experiments_writes(r):
    """N, S and P_nr of a recorded run as experiments.py writes them: N whole, 0 and NaN for a run that died out."""
    if r["extinct"] == "True":
        return {"N": "0", "S": "nan", "P_nr": "nan"}
    return {"N": str(int(float(r["N"])))}


def fabricated_results(folder):
    """Results of every kind, written as experiments.py and path_dependence.py write them, made from the recorded rows
    of one condition each, so that collecting them must give the recorded rows back. Returns {kind: path} and
    {data file: the condition's recorded rows}."""
    data = {name: read_csv(os.path.join(DATA, name)) for name in os.listdir(DATA) if name.endswith(".csv")}
    paths, expected = {}, {}
    # order: the Y = 10 rows, Y written as experiments.py writes it (10.0)
    rows = [r for r in data["order_test.csv"] if r["Y"] == "10"]
    paths["order"] = write_rows(os.path.join(folder, "order.csv"),
                                [dict(r, Y="10.0", seed="0") for r in rows])
    expected["order_test.csv"] = rows
    # size: N0 = 300
    rows = [r for r in data["size_test.csv"] if r["N0"] == "300"]
    paths["size"] = write_rows(os.path.join(folder, "size.csv"), [dict(r, seed="0", **as_experiments_writes(r))
                                                                  for r in rows])
    expected["size_test.csv"] = rows
    # rerun: the revision set of e at Y = 10, 20 trials a run with `successes` hits
    rows = [r for r in data["rerun_success.csv"] if r["set"] == "revision" and r["variant"] == "e"
            and float(r["Y"]) == 10.0]
    paths["rerun"] = write_rows(os.path.join(folder, "rerun.csv"), [
        {"variant": "e", "Y": "10.0", "run": r["run"], "trial": t, "seed": 0, "hit": t < int(r["successes"])}
        for r in rows for t in range(ex.N_RERUNS)])
    expected["rerun_success.csv"] = rows
    # scale: the first block in popsize_test.csv, 1000 runs with `hits` hits; Y written at full precision
    first = data["popsize_test.csv"][0]
    paths["scale"] = write_rows(os.path.join(folder, "scale.csv"), [
        {"variant": first["variant"], "Y": repr(10 ** -0.5) if first["Y"] == "0.316" else first["Y"], "k": first["k"],
         "run": int(first["block"]) * ex.BLOCK + i, "seed": 0, "hit": i < int(first["hits"])}
        for i in range(ex.BLOCK)])
    expected["popsize_test.csv"] = [first]
    # main: block 0 of e at Y = 10 (hits where block0_hits.csv has them) and 3 runs of block 1, left out
    hits = {r["run"] for r in data["block0_hits.csv"] if r["variant"] == "e" and float(r["Y"]) == 10.0}
    main = [{"variant": "e", "Y": "10.0", "N0": "100", "run": i, "seed": 0, "extinct": i % 2 == 1,
             "N": "" if i % 2 else "100", "S": "0.9", "P_nr": "99", "hit": str(i) in hits} for i in range(ex.BLOCK)]
    main += [dict(main[0], run=ex.BLOCK + i) for i in range(3)]
    paths["main"] = write_rows(os.path.join(folder, "main.csv"), main)
    expected["block0_hits.csv"] = [r for r in data["block0_hits.csv"] if r["variant"] == "e" and float(r["Y"]) == 10]
    expected["hit_counts.csv"] = [r for r in data["hit_counts.csv"] if r["variant"] == "e" and float(r["Y"]) == 10
                                  and r["N0"] == "100" and r["block"] == "0"]
    # Fig. 4: a path_dependence.py folder of the first condition
    name = data["path_fresh.csv"][0]["condition"]
    path = os.path.join(folder, "path")
    os.makedirs(path)
    for kind in ("fresh", "restarts", "continued"):
        rows = [r for r in data[f"path_{kind}.csv"] if r["condition"] == name]
        write_rows(os.path.join(path, f"{kind}.csv"), rows)
        expected[f"path_{kind}.csv"] = rows
    paths["path"] = path
    return paths, expected


@check(timeout=300)
def collect_turns_every_kind_into_the_recorded_rows(ctx):
    """collect.py, given results of every kind (main, rerun, order, size, scale, a Fig. 4 folder) made from one recorded
    condition each, gives back data/'s files with the same rows (in any order), written as data/ writes them: Y as the
    rows replaced write it (rerun_success.csv: 10 in one set, 10.0 in another), N as a decimal, empty cells for runs
    that died out (the size result is written as experiments.py writes it: N 0, S and P_nr NaN), "nan" kept; the main
    result's block 0 gives its hit_counts.csv and block0_hits.csv rows, its 3 runs of block 1 are left out, and its
    test_counts.csv row counts its runs after each test. A result at a rounded Y that replaces recorded rows at the
    exact Y is warned about; an empty CSV is refused with a message."""
    paths, expected = fabricated_results(ctx.tmp)
    into = os.path.join(ctx.tmp, "data")
    p = ctx.run(["python", os.path.join(SIM, "collect.py"), *paths.values(), "--into", into])
    ctx.expect("block 1: 3 of 1000 runs, left out" in p.stdout, f"incomplete block not reported:\n{p.stdout}")
    for name in sorted(os.listdir(DATA)):
        if not name.endswith(".csv"):
            continue
        got, want = read_csv(os.path.join(into, name)), read_csv(os.path.join(DATA, name))
        if name == "test_counts.csv":
            row = [r for r in got if r["variant"] == "e" and float(r["Y"]) == 10 and r["N0"] == "100"]
            runs = read_csv(paths["main"])
            alive = str(sum(r["extinct"] == "False" for r in runs))      # all that survive have N 100 and S 0.9
            ctx.equal(row, [{"variant": "e", "Y": row[0]["Y"] if row else "", "N0": "100", "all": str(len(runs)),
                             "survived": alive, "persistence": alive, "specialization": alive,
                             "exchange": str(sum(r["hit"] == "True" for r in runs))}], "test_counts.csv row")
            got = [r for r in got if r not in row]
            want = [r for r in want if not (r["variant"] == "e" and float(r["Y"]) == 10 and r["N0"] == "100")]
        ctx.expect(as_set(got) == as_set(want), f"{name}: rows differ from data/ after collecting "
                                                f"({sum((as_set(got) - as_set(want)).values())} new, "
                                                f"{sum((as_set(want) - as_set(got)).values())} lost)")
        if name in expected:
            ctx.expect(len(expected[name]) > 0, f"{name}: no recorded rows to collect (the check is empty)")
    # a rounded Y replacing rows recorded at the exact Y
    rounded = write_rows(os.path.join(ctx.tmp, "rounded.csv"), [
        {"variant": "e", "Y": "0.316", "N0": "100", "run": i, "seed": 0, "extinct": False, "N": "100", "S": "0.9",
         "P_nr": "99", "hit": False} for i in range(ex.BLOCK)])
    p = ctx.run(["python", os.path.join(SIM, "collect.py"), rounded, "--into", into])
    ctx.expect("warning: hit_counts.csv: results at Y = 0.316" in p.stdout, f"no rounded-Y warning:\n{p.stdout}")
    empty = write_text(os.path.join(ctx.tmp, "empty.csv"), "")
    ctx.run(["python", os.path.join(SIM, "collect.py"), empty, "--into", into], expect="error")


@check(level="standard", timeout=900)
def experiments_rerun_repeats_rerun_success(ctx):
    """experiments.py rerun on block 0's first hit at Y = 10 (run 3; run 5, not a hit, is passed over) runs it 20
    times with new seeds, and collect.py --set revision turns that into rerun_success.csv's recorded row."""
    hits = write_text(os.path.join(ctx.tmp, "hits.csv"), "run,hit\n3,True\n5,False\n")
    out = os.path.join(ctx.tmp, "rerun.csv")
    ctx.run(["python", os.path.join(SIM, "experiments.py"), "rerun", "--variant", "e", "--Y", "10", "--hits", hits,
             "--workers", str(ctx.workers), "--out", out], timeout=600)
    rows = read_csv(out)
    ctx.equal(sorted({(r["run"], r["trial"]) for r in rows}), sorted(("3", str(t)) for t in range(ex.N_RERUNS)),
              "runs and trials")
    ctx.equal(sorted(int(r["seed"]) for r in rows), sorted(ex.rerun_seed(0, t) for t in range(ex.N_RERUNS)), "seeds")
    into = os.path.join(ctx.tmp, "data")
    ctx.run(["python", os.path.join(SIM, "collect.py"), out, "--into", into, "--set", "revision"])
    key = lambda r: (r["set"], r["variant"], float(r["Y"]), r["run"])     # noqa: E731
    got = {key(r): r["successes"] for r in read_csv(os.path.join(into, "rerun_success.csv"))}
    want = {key(r): r["successes"] for r in read_csv(os.path.join(DATA, "rerun_success.csv"))}
    k = ("revision", "e", 10.0, "3")
    ctx.expect(k in want, "rerun_success.csv has no revision row for e, Y = 10, run 3")
    ctx.equal(got, want, "rerun_success.csv after collecting the re-runs of run 3")
    ctx.run(["python", os.path.join(SIM, "experiments.py"), "rerun", "--out", out], expect="error")   # no --hits


# ---- experiments' other job lists, dead_cells.py, scale_sizes.py, path_dependence.py -----------------------------

@check(timeout=300)
def scale_one_is_the_main_set(ctx):
    """At scale k = 1, experiments.jobs_scale gives block 0's first 3 runs the main set's parameters, seeds and
    persistence threshold, and scale_sizes.run_sizes follows them to the main set's final population."""
    import scale_sizes
    main = [j for _, j in zip(range(3), ex.jobs_main("e", 10.0, [0]))]
    scale = [j for _, j in zip(range(3), ex.jobs_scale("e", 10.0, 1, [0]))]
    for (lm, pm, sm, _), (ls, ps, ss, opt) in zip(main, scale):
        ctx.equal((ps, ss, ls["run"], opt), (pm, sm, lm["run"], {"n_min": 50}), f"run {lm['run']} at k = 1")
        extinct, _, final = scale_sizes.run_sizes(("e", 10.0, 1, lm["run"]))
        row = ex.run_one((lm, pm, sm, {}))
        ctx.equal((extinct, int(final)), (row["extinct"], int(row["N"])), f"run {lm['run']}: extinction and final N")
    k10 = next(iter(ex.jobs_scale("e", 10.0, 10, [0])))
    ctx.equal((k10[1].N0, k10[1].inflow, k10[3]), (1000, 1000.0, {"n_min": 500}), "k = 10: N0, inflow, threshold")


@check(timeout=300)
def dead_cells_agrees_with_population_time(ctx):
    """simulation/dead_cells.py and the population_time tool count living and dead organisms the same way: for block
    0's first 4 runs at Y = 1 and 10, the same survival, means over the last 500 steps and ratio."""
    use("tools")
    import population_time
    for Y in (1.0, 10.0):
        for r, p in enumerate(ex.draw_params("e", Y, 4)):
            mine = dead_cells.count((Y, r, p))
            tool, _ = population_time.sizes_over_time(({}, p, ex.run_seed(0, r), dead_cells.LAST))
            ctx.equal((mine["survived"], mine["living"], mine["dead"], mine["ratio"]),
                      (tool["survived"], tool["living"], tool["dead"], tool["ratio"]), f"Y = {Y:g}, run {r}")
            if mine["survived"]:
                ctx.expect(mine["dead"] >= 0 and mine["ratio"] == mine["dead"] / mine["living"],
                           f"Y = {Y:g}, run {r}: dead {mine['dead']}, ratio {mine['ratio']}")


@check(timeout=300)
def continued_runs_repeat_path_continued(ctx):
    """path_dependence.continued() on the first recorded hit of the first Fig. 4 condition, run to 1000 and 2000
    steps, gives path_continued.csv's rows for that seed, and write() writes them in the recorded file's format."""
    recorded = read_csv(os.path.join(DATA, "path_continued.csv"))
    first = recorded[0]
    _, p = pd.load_points()[first["condition"]]
    mine = [r for r in recorded if r["seed"] == first["seed"] and r["length"] in ("1000", "2000")]
    fresh = [(int(first["seed"]), pd.T, int(first["hit_at_1000"]), False, 1)]
    rows = pd.continued(p, fresh, 2, lengths=(1000, 2000), n=1)
    path = os.path.join(ctx.tmp, "continued.csv")
    pd.write(path, list(first), [(first["condition"], s, c, L, int(h)) for s, c, L, h in rows])
    ctx.equal(read_csv(path), mine, "continued runs")


@check(timeout=120)
def scoring_edge_cases(ctx):
    """Edge cases of scoring: a run that ends with no organisms is extinct with N = 0 and no hit; the drift percentile
    of no drift runs, or of an observed value that is not a number, is NaN."""
    import math

    import model as m
    import scoring as sc
    p = replace(ex.draw_params("e", 10.0, 1)[0], steps=50, inflow=0.0, N0=1)
    s = sc.score(p, m.simulate(p, 1))
    ctx.expect(not s["hit"], f"a population of one with no inflow is a hit: {s}")
    ctx.expect(math.isnan(sc.percentile(float("nan"), [1.0, 2.0])), "percentile of NaN")
    ctx.expect(math.isnan(sc.percentile(1.0, [float("nan")])), "percentile with no finite drift runs")
    ctx.equal(sc.percentile(2.0, [1.0, 3.0, float("nan")]), 50.0, "percentile leaves NaN drift runs out")
