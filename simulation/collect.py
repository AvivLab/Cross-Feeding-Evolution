"""Turn simulation output into the data files the figures read.

    python simulation/collect.py RESULT [RESULT ...] [--into results/data] [--set revision]

Each RESULT is a CSV written by experiments.py or continued_runs.py, or a folder written by path_dependence.py; its kind is recognised
from its columns. The --into folder starts as a copy of data/ the first time. Rows for the conditions in the
results then replace the recorded rows for the same condition, and new conditions are added, so the folder
always holds a complete set. Draw the figures from it with

    CF_DATA=results/data CF_OUT=results/figures figures/make_figures.sh

What each kind of result becomes:
    experiments.py main      hit_counts.csv (complete blocks of 1000 only), test_counts.csv, and for block 0
                             at N0 = 100, block0_hits.csv
    experiments.py rerun     rerun_success.csv, under the name given by --set (revision, revision_null_N0_1000)
    experiments.py order     order_test.csv
    experiments.py size      size_test.csv
    experiments.py scale     popsize_test.csv (complete blocks of 1000 only)
    path_dependence.py       path_fresh.csv, path_restarts.csv, path_continued.csv
    continued_runs.py        persistence.csv; with --exchange, persistence_exchange.csv
A test_counts.csv row counts the runs given for that variant, Y and N0, so give all 100 blocks to repeat the
recorded counts. A file given twice is read once.
"""
# Changed 2026-12-14: comment cites Extended Data Table 4, not 2.
import argparse
import csv
import os
import shutil
from collections import defaultdict

from experiments import BLOCK, N_RERUNS
from scoring import N_MIN, S_MIN

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
HEADERS = {                       # the columns of each data file (data/README.md describes them)
    "hit_counts.csv": ["variant", "Y", "N0", "block", "hits"],
    "test_counts.csv": ["variant", "Y", "N0", "all", "survived", "persistence", "specialization", "exchange"],
    "block0_hits.csv": ["variant", "Y", "run"],
    "rerun_success.csv": ["set", "variant", "Y", "run", "successes"],
    "order_test.csv": ["Y", "arm", "run", "extinct", "N", "S", "P_nr", "hit"],
    "size_test.csv": ["N0", "run", "extinct", "N", "S", "P_nr", "hit"],
    "popsize_test.csv": ["variant", "Y", "k", "block", "hits"],
    "path_fresh.csv": ["condition", "seed", "hit"],
    "path_restarts.csv": ["condition", "seed", "hit_at_1000", "step", "n", "k"],
    "path_continued.csv": ["condition", "seed", "hit_at_1000", "length", "hit"],
    "persistence.csv": ["condition", "variant", "Y", "N0", "run", "seed", "hit_at_1000", "length", "hit", "N", "S",
                        "P_nr", "mean_A"],
    "persistence_exchange.csv": ["condition", "run", "length", "X", "X_drift"],
}
# Columns that say which condition a row belongs to. Recorded rows of a condition that appears in the
# results are all dropped and replaced.
CONDITION = {
    "hit_counts.csv": ("variant", "Y", "N0", "block"),
    "test_counts.csv": ("variant", "Y", "N0"),
    "block0_hits.csv": ("variant", "Y"),
    "rerun_success.csv": ("set", "variant", "Y", "run"),
    "order_test.csv": ("Y", "arm"),
    "size_test.csv": ("N0",),
    "popsize_test.csv": ("variant", "Y", "k", "block"),
    "path_fresh.csv": ("condition",),
    "path_restarts.csv": ("condition",),
    "path_continued.csv": ("condition",),
    "persistence.csv": ("condition",),
    "persistence_exchange.csv": ("condition",),
}


def same_y(y):
    """Y as written in different files (3.16, 3.1622776601683795) compares equal."""
    return f"{float(y):.3g}"


def condition(name, row):
    """The condition a row of data file `name` belongs to, with Y compared as same_y does."""
    return tuple(same_y(row[c]) if c == "Y" else str(row[c]) for c in CONDITION[name])


def read(path):
    """Rows of a CSV file as dicts."""
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def cells(r):
    """N, S, P_nr and hit of a run as the recorded files write them (data/README.md): N as a decimal (30.0); N, S and
    P_nr empty for a run that died out (experiments.py gives N = 0 and S, P_nr NaN); P_nr empty where it was not
    computed (experiments.py computes it only past the persistence and specialization tests, and gives NaN
    otherwise), and "nan" where it was computed but no M2 was consumed."""
    if true(r["extinct"]):
        return {"extinct": r["extinct"], "N": "", "S": "", "P_nr": "", "hit": r["hit"]}
    N, S, P = r["N"], r["S"], r["P_nr"]
    tested = number(N) > N_MIN and number(S) > S_MIN          # the runs whose P_nr experiments.py computes
    return {"extinct": r["extinct"], "N": repr(float(N)) if N not in ("", None) else "", "S": S or "",
            "P_nr": "" if P in ("", None) or (P == "nan" and not tested) else P, "hit": r["hit"]}


def number(x):
    """A cell as a number; NaN if empty."""
    return float(x) if x not in ("", None) else float("nan")


def true(x):
    """A hit or extinct value as written by Python, pandas or by hand."""
    return x in (True, "True", "true", "1", 1)


# ---- one function per kind of result: each appends rows to out[data file name] --------------------------------

def from_main(rows, out):
    """Main set: hits per complete block, the number of runs left after each test, and block 0's hits."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["variant"], r["Y"], r.get("N0", "100")].append(r)
    for (variant, Y, N0), runs in groups.items():
        blocks = defaultdict(list)
        for r in runs:
            blocks[int(r["run"]) // BLOCK].append(r)
        for b, block in sorted(blocks.items()):
            if len(block) == BLOCK:
                out["hit_counts.csv"].append({"variant": variant, "Y": Y, "N0": N0, "block": b,
                                              "hits": sum(true(r["hit"]) for r in block)})
            else:
                print(f"  {variant} Y={Y} N0={N0} block {b}: {len(block)} of {BLOCK} runs, left out of hit_counts.csv")
        # runs left after each test, in the order the tests are applied (Extended Data Table 4)
        alive = [r for r in runs if not true(r["extinct"])]
        persist = [r for r in alive if r["N"] and float(r["N"]) > N_MIN]
        special = [r for r in persist if r["S"] not in ("", "nan") and float(r["S"]) > S_MIN]
        out["test_counts.csv"].append({"variant": variant, "Y": Y, "N0": N0, "all": len(runs), "survived": len(alive),
                                       "persistence": len(persist), "specialization": len(special),
                                       "exchange": sum(true(r["hit"]) for r in runs)})
        if N0 == "100" and len(blocks.get(0, [])) == BLOCK:
            out["block0_hits.csv"] += [{"variant": variant, "Y": Y, "run": r["run"]}
                                       for r in sorted(blocks[0], key=lambda r: int(r["run"])) if true(r["hit"])]


def from_rerun(rows, out, name):
    """Re-runs: the number of the 20 re-runs of each hit that were hits again, in set `name`."""
    runs = defaultdict(list)
    for r in rows:
        runs[r["variant"], r["Y"], int(r["run"])].append(true(r["hit"]))
    for (variant, Y, run), hits in sorted(runs.items()):
        if len(hits) != N_RERUNS:
            print(f"  re-runs of {variant} Y={Y} run {run}: {len(hits)} of {N_RERUNS}, left out")
            continue
        out["rerun_success.csv"].append({"set": name, "variant": variant, "Y": Y, "run": run, "successes": sum(hits)})


def from_scale(rows, out):
    """Population scale k: hits per complete block of 1000."""
    blocks = defaultdict(list)
    for r in rows:
        blocks[r["variant"], r["Y"], r["k"], int(r["run"]) // BLOCK].append(true(r["hit"]))
    for (variant, Y, k, b), hits in sorted(blocks.items()):
        if len(hits) == BLOCK:
            out["popsize_test.csv"].append({"variant": variant, "Y": Y, "k": k, "block": b, "hits": sum(hits)})
        else:
            print(f"  {variant} Y={Y} k={k} block {b}: {len(hits)} of {BLOCK} runs, left out of popsize_test.csv")


def per_run(rows, out, name, first):
    """Order and size tests: one row per run, in run order; first ("order" or "size") picks the leading columns."""
    for r in sorted(rows, key=lambda r: int(r["run"])):
        lead = {"Y": f"{float(r['Y']):g}", "arm": r["arm"]} if first == "order" else {"N0": r["N0"]}
        out[name].append({**lead, "run": r["run"], **cells(r)})


def gather(paths, set_name):
    """{data file name: new rows} from all results given; each result's kind is told by its columns."""
    out = defaultdict(list)
    seen = set()
    for path in paths:
        if os.path.realpath(path) in seen:
            print(f"{path}: given more than once, read once")
            continue
        seen.add(os.path.realpath(path))
        if os.path.isdir(path):
            for name, target in (("fresh.csv", "path_fresh.csv"), ("restarts.csv", "path_restarts.csv"),
                                 ("continued.csv", "path_continued.csv")):
                if os.path.isfile(os.path.join(path, name)):
                    out[target] += read(os.path.join(path, name))
            print(f"{path}: Fig. 4 results")
            continue
        rows = read(path)
        cols = set(rows[0]) if rows else set()
        kept_as_is = next((n for n in ("persistence.csv", "persistence_exchange.csv") if set(HEADERS[n]) == cols), None)
        if kept_as_is:
            out[kept_as_is] += rows
            print(f"{path}: Extended Data Fig. 7 results")
            continue
        if not {"run", "hit"} <= cols:
            raise SystemExit(f"{path}: not an output of experiments.py (no run and hit columns)")
        if "trial" in cols:
            kind = "rerun"
            from_rerun(rows, out, set_name)
        elif "arm" in cols:
            kind = "order"
            per_run(rows, out, "order_test.csv", "order")
        elif "k" in cols:
            kind = "scale"
            from_scale(rows, out)
        elif "variant" in cols:
            kind = "main"
            from_main(rows, out)
        elif "N0" in cols:
            kind = "size"
            per_run(rows, out, "size_test.csv", "size")
        else:
            raise SystemExit(f"{path}: not an output of experiments.py")
        print(f"{path}: {kind}, {len(rows)} simulations")
    return out


def merge(name, new, folder):
    """Write folder/name: its rows for conditions not in `new`, then the new rows."""
    path = os.path.join(folder, name)
    old = read(path) if os.path.isfile(path) else []
    keys = {condition(name, r) for r in new}
    # New rows take the recorded way of writing their Y: that of the rows they replace (rerun_success.csv writes 10 in
    # one set and 10.0 in another), else the file's, so the figures group them with the recorded rows.
    y_as_recorded = {same_y(r["Y"]): r["Y"] for r in old if "Y" in r}
    y_of_condition = {condition(name, r): r["Y"] for r in old if "Y" in r}
    warned, old_keys = set(), {condition(name, r) for r in old}
    for r in new:
        if "Y" in r and same_y(r["Y"]) in y_as_recorded:
            old_y = y_of_condition.get(condition(name, r), y_as_recorded[same_y(r["Y"])])
            # A recorded label may be rounded (popsize_test.csv: 3.16 for 10^0.5); that is fine. A result run at a
            # rounded Y (0.316 where the recorded rows ran 10^-0.5) is a different simulation: warn.
            rounded_result = float(old_y) != float(r["Y"]) and old_y != same_y(r["Y"])
            if rounded_result and condition(name, r) in old_keys and (name, r["Y"]) not in warned:
                warned.add((name, r["Y"]))
                print(f"  warning: {name}: results at Y = {r['Y']} replace recorded rows at Y = {old_y}, a different "
                      f"value; run with --Y {old_y} to repeat the recorded simulations")
            r["Y"] = old_y
    kept = [r for r in old if condition(name, r) not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HEADERS[name], lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(kept + new)
    print(f"{name}: {len(new)} new rows, {len(old) - len(kept)} recorded rows replaced, {len(kept)} kept")


# ---- command line -----------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="+", help="CSV files from experiments.py, folders from path_dependence.py")
    ap.add_argument("--into", default=os.path.join("results", "data"))
    ap.add_argument("--set", default="revision", help="rerun: name of the set in rerun_success.csv")
    a = ap.parse_args()
    if not os.path.isdir(a.into):
        shutil.copytree(DATA, a.into)
        print(f"{a.into}: started as a copy of data/")
    for name, rows in gather(a.results, a.set).items():
        merge(name, rows, a.into)


if __name__ == "__main__":
    main()
