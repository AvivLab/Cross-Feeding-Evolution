"""Repeat a sample of the recorded simulations and compare with data/.

    python tests/reproduce_recorded.py [runs per check, default 40]

Every repeated simulation must give the recorded outcome: hit or not for the main set and re-runs;
and extinction, N, S and (where stored) P_nr as well for the order and size tests. Ends 'ALL REPRODUCED'.
"""
# AI-WRITTEN (Claude Code, 2026-12), new.
import itertools
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "simulation"), os.path.join(ROOT, "figures")]
from common import read  # noqa: E402
from experiments import N_RERUNS, execute, jobs_main, jobs_order, jobs_rerun, jobs_size  # noqa: E402


def same_outcome(mine, recorded):
    """True if a repeated run (mine) gives the recorded row's outcome: extinct and hit equal, and N, S and P_nr
    equal where the recorded row has a value and mine was scored that far (not NaN)."""
    if str(mine["extinct"]) != recorded["extinct"] or str(mine["hit"]) != recorded["hit"]:
        return False
    if mine["extinct"]:
        return True
    pairs = [(mine[k], float(recorded[k])) for k in ("N", "S", "P_nr") if recorded[k] and not math.isnan(mine[k])]
    return all(a == b for a, b in pairs)


def report(name, checks):
    """Print one line for a check made of several comparisons (True or False each); True if all passed."""
    ok = sum(checks)
    print(f"{'ok  ' if ok == len(checks) else 'FAIL'} {name}: {ok} of {len(checks)} identical", flush=True)
    return ok == len(checks)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    workers, passed = os.cpu_count(), []

    # Main set: the first n runs of block 0; hits are those listed in block0_hits.csv.
    hits = {(r["variant"], float(r["Y"]), int(r["run"])) for r in read("block0_hits.csv")}
    for variant, Y in (("a", 1.0), ("e", 1.0), ("e", 10.0)):
        rows = execute(itertools.islice(jobs_main(variant, Y, [0]), n), workers)
        passed.append(report(f"main set, variant {variant}, Y = {Y:g}",
                             [r["hit"] == ((variant, Y, r["run"]) in hits) for r in rows]))

    # Re-runs: all 20 re-runs of the first n // 20 hits in run order (at least one), against their recorded successes.
    recorded = {}
    for r in read("rerun_success.csv"):
        if r["set"] == "revision":
            recorded.setdefault((r["variant"], float(r["Y"])), {})[int(r["run"])] = int(r["successes"])
    for variant, Y in (("a", 1.0), ("e", 1.0), ("i", 0.1)):
        successes = recorded[variant, Y]
        few = max(1, n // 20)
        again = {}
        for row in execute(itertools.islice(jobs_rerun(variant, Y, successes), N_RERUNS * few), workers):
            again[row["run"]] = again.get(row["run"], 0) + row["hit"]
        passed.append(report(f"re-run success per hit, variant {variant}, Y = {Y:g}",
                             [successes[run] == k for run, k in again.items()]))

    # Order test (Extended Data Table 3): the first n jobs (three arms per run). Size test: the first n runs per N0.
    order = {(float(r["Y"]), r["arm"], int(r["run"])): r for r in read("order_test.csv")}
    for Y in (10.0, 1.0):
        rows = execute(itertools.islice(jobs_order(Y), n), workers)
        passed.append(report(f"order test, Y = {Y:g}", [same_outcome(r, order[Y, r["arm"], r["run"]]) for r in rows]))

    size = {(int(r["N0"]), int(r["run"])): r for r in read("size_test.csv")}
    for N0 in (30, 100, 1000):
        rows = execute(jobs_size(N0, n), workers)
        passed.append(report(f"size test, N0 = {N0}", [same_outcome(r, size[N0, r["run"]]) for r in rows]))
    print("ALL REPRODUCED" if all(passed) else "SOME DIFFER")
    return 0 if all(passed) else 1


if __name__ == "__main__":
    sys.exit(main())
