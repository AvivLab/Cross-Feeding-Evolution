"""Check that simulation/path_dependence.py and the N0 option of simulation/experiments.py repeat the recorded
Fig. 4 and null-model baseline results.

    python tests/reproduce_path.py [--workers 10]

    python tests/reproduce_path.py --only scale   # or null, fig4

For each Fig. 4 condition (about 15 minutes on 10 cores in all):
  1. the 200 fresh runs: each one's outcome (path_fresh.csv), and the 10 restarted runs (seeds and classes)
     of path_restarts.csv;
  2. the saved steps of the first restarted hit and non-hit, as listed in path_restarts.csv;
  3. k of 100 restarts from 2 saved steps (one in a hit, one in a non-hit);
  4. the first continued hit and non-hit at 1000, 2000 and 3000 steps (path_continued.csv).
Null-model baseline (N0 = 1000): which of block 0's first 100 runs are hits, and the re-runs of its first 2 hits.
Population scale: hits in block 0 of the null model at Y = 3.16, k = 10 (popsize_test.csv; the energy-graded
runs at k = 10 take about a minute each, too long for a test). Ends 'all matched'.
"""
# AI-WRITTEN (Claude Code, 2026-12), new.
import argparse
import itertools
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "simulation"))
sys.path.insert(0, os.path.join(ROOT, "figures"))
from common import NULL_N0, read  # noqa: E402
from experiments import N_RERUNS, execute, jobs_main, jobs_rerun, jobs_scale  # noqa: E402
from path_dependence import (N_FOCAL, N_FRESH, T, continued, fresh_seeds, load_points, pick, pmap,  # noqa: E402
                             restarts, run_fresh)

failures = []   # what differed, for the summary line


def check(what, ours, recorded):
    """Print one line: ours equals recorded ('ok') or not ('DIFF', with the recorded value)."""
    ok = ours == recorded
    print(f"  {'ok  ' if ok else 'DIFF'} {what}: {ours}" + ("" if ok else f" (recorded {recorded})"), flush=True)
    if not ok:
        failures.append(what)


def fig4(workers):
    recorded = defaultdict(list)    # (condition, seed, hit at 1000) -> [(restart step, hits of 100)]
    for r in read("path_restarts.csv"):
        recorded[r["condition"], int(r["seed"]), int(r["hit_at_1000"])].append((int(r["step"]), int(r["k"])))
    recorded_continued = defaultdict(dict)   # (condition, seed) -> {length: hit}
    for r in read("path_continued.csv"):
        recorded_continued[r["condition"], int(r["seed"])][int(r["length"])] = int(r["hit"])
    for cond, (index, p) in load_points().items():
        print(cond, flush=True)
        # 1. fresh runs, and which of them are restarted
        fresh = pmap(run_fresh, [(p, s, T) for s in fresh_seeds(index)], workers)
        recorded_fresh = [(int(r["seed"]), int(r["hit"])) for r in read("path_fresh.csv") if r["condition"] == cond]
        ours_fresh = [(s, int(h)) for s, _, h, _, _ in fresh]
        check(f"fresh runs: hits of {N_FRESH}, all outcomes equal",
              (sum(h for _, h in ours_fresh), ours_fresh == recorded_fresh),
              (sum(h for _, h in recorded_fresh), True))
        focal = pick(fresh, N_FOCAL)
        check("restarted runs", focal, [(s, h) for c, s, h in recorded if c == cond])
        # 2 and 3. saved steps and restarts of the first hit and the first non-hit
        hit, non = focal[0], focal[N_FOCAL]
        only = set()
        for seed, h in (hit, non):
            recorded_steps = sorted(recorded[cond, seed, h])
            only.add((seed, recorded_steps[h][0]))  # step 0 of the non-hit, the first saved step after 0 of the hit
        rows, saved = restarts(index, p, focal, workers, only=only)
        for (seed, h), steps in zip(focal, saved):
            if (seed, h) in (hit, non):
                check(f"saved steps of run {seed}", sorted(s for _, s, st in steps if st is not None and s < T),
                      sorted(s for s, _ in recorded[cond, seed, h]))
        ours = defaultdict(list)
        for seed, h, step, _, k in rows:
            ours[seed, h, step].append(k)
        for (seed, h, step), ks in sorted(ours.items()):
            check(f"restarts of run {seed} from step {step}: hits of 100", sorted(ks),
                  sorted(k for s, k in recorded[cond, seed, h] if s == step))
        # 4. the same two runs continued
        for seed, _ in (hit, non):
            continued_rows = continued(p, [r for r in fresh if r[0] == seed], workers, (1000, 2000, 3000))
            ours = {L: int(h) for _, _, L, h in continued_rows}
            check(f"run {seed} continued to 1000, 2000, 3000", ours,
                  {L: recorded_continued[cond, seed][L] for L in ours})


def null_baseline(workers):
    print("null model, N0 = 1000", flush=True)
    recorded = read("rerun_success.csv")
    hits = sorted(int(r["run"]) for r in recorded if r["set"] == "revision_null_N0_1000")
    rows = list(execute(itertools.islice(jobs_main("a", 1.0, [0], NULL_N0), 100), workers))
    check("hits among block 0's first 100 runs", [r["run"] for r in rows if r["hit"]], [h for h in hits if h < 100])
    successes = {int(r["run"]): int(r["successes"]) for r in recorded if r["set"] == "revision_null_N0_1000"}
    ours = defaultdict(int)
    for r in execute(itertools.islice(jobs_rerun("a", 1.0, hits, NULL_N0), 2 * N_RERUNS), workers):   # 2 hits
        ours[r["run"]] += r["hit"]
    check("re-run successes of the first 2 hits", dict(ours), {h: successes[h] for h in hits[:2]})


def scale(workers):
    print("null model, Y = 3.16, scale k = 10", flush=True)
    recorded = [int(r["hits"]) for r in read("popsize_test.csv")
                if (r["variant"], r["Y"], r["k"], r["block"]) == ("a", "3.16", "10", "0")]
    Y = 10 ** 0.5   # the grid value the cluster ran, labelled 3.16 in popsize_test.csv
    ours = sum(r["hit"] for r in execute(jobs_scale("a", Y, 10, [0]), workers))
    check("hits in block 0", [ours], recorded)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--only", choices=["scale", "null", "fig4"])
    args = ap.parse_args()
    for name, test in (("scale", scale), ("null", null_baseline), ("fig4", fig4)):
        if args.only in (None, name):
            test(args.workers)
    print("all matched" if not failures else f"{len(failures)} differences: {failures}")
    sys.exit(1 if failures else 0)
