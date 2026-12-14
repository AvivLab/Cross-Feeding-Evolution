"""Run the smoke tests: every file of smoke/checks/, each in its own process (harness.py), then a report.

    python smoke/run.py                          # quick checks (about 5 minutes)
    python smoke/run.py --level standard         # also workers, sources, regenerated caches (about 25 min)
    python smoke/run.py --level long             # also the full tests/ and a complete figure rebuild (hours)
    python smoke/run.py --only gui --only tools/tiny  # an area, or area/start of check names
    python smoke/run.py --list --level long      # list the checks without running them

The report goes to smoke/reports/<date_time>/report.md (and results.json); work folders are deleted unless --keep.
Exit code 1 if any check failed.
"""
# AI-WRITTEN (Claude Code, 2026-12), new for the release.
import argparse
import glob
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

from harness import LEVELS

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ["layout", "data", "model", "cli", "tools", "figures", "external", "gui", "long"]   # cheap ones first
MODULE_LIMIT = {"quick": 900, "standard": 5400, "long": 6 * 3600}     # seconds per file of checks, a backstop


def modules():
    """The files of checks/, in ORDER (files not in it last, by name)."""
    found = sorted(glob.glob(os.path.join(HERE, "checks", "*.py")))
    rank = {name: i for i, name in enumerate(ORDER)}
    return sorted(found, key=lambda p: (rank.get(os.path.splitext(os.path.basename(p))[0], 99), p))


def report(results, folder, level, started, argv):
    """Write report.md and results.json to folder; returns the counts of passed, failed and skipped checks."""
    counts = {s: sum(r["status"] == s for r in results) for s in ("pass", "fail", "skip")}
    lines = [f"# Smoke tests, {time.strftime('%Y-%m-%d %H:%M', time.localtime(started))}", "",
             f"Level `{level}`; command `python smoke/run.py {' '.join(argv)}`; Python {sys.version.split()[0]}; "
             f"{time.time() - started:.0f} s.", "",
             f"**{counts['pass']} passed, {counts['fail']} failed, {counts['skip']} skipped.**", ""]
    failed = [r for r in results if r["status"] == "fail"]
    if failed:
        lines += ["## Failed", ""]
        for r in failed:
            lines += [f"### {r['name']}", "", r["doc"], "", "```", r["detail"], "```", ""]
    lines += ["## All checks", "", "| Check | Level | Result | Seconds | What it checks | Notes |",
              "|---|---|---|---|---|---|"]
    for r in results:
        note = r["detail"] if r["status"] != "fail" else "see above"
        note = note.replace("\n", " ").replace("|", "/")[:200]
        lines.append(f"| `{r['name']}` | {r['level']} | {r['status']} | {r['seconds']} | {r['doc']} | {note} |")
    with open(os.path.join(folder, "report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(folder, "results.json"), "w") as f:
        json.dump(results, f, indent=1)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--level", default="quick", choices=LEVELS)
    parser.add_argument("--only", action="append", default=[],
                        help="an area (gui), or area/start of check names (gui/tiny); repeatable")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1), help="worker processes for runs")
    parser.add_argument("--keep", action="store_true", help="keep the work folders (in the system's temporary folder)")
    parser.add_argument("--list", action="store_true", help="list the checks and stop")
    args = parser.parse_args()
    started = time.time()
    stamp = time.strftime("%Y-%m-%d_%H%M%S")
    work = tempfile.mkdtemp(prefix=f"cf_smoke_{stamp}_")
    folder = os.path.join(HERE, "reports", stamp)
    results_file = os.path.join(work, "results.jsonl")
    only = f", only {', '.join(args.only)}" if args.only else ""
    print(f"Smoke tests, level {args.level}{only}; work folder {work}", flush=True)

    crashed = []                    # (file, exit code or "timed out") of files of checks that stopped early
    for path in modules():
        argv = [sys.executable, os.path.join(HERE, "harness.py"), path, "--level", args.level,
                "--results", results_file, "--work", work, "--workers", str(args.workers)]
        for o in args.only:
            argv += ["--only", o]
        if args.list:
            argv.append("--list")
        proc = subprocess.Popen(argv, cwd=os.path.dirname(HERE), start_new_session=True)
        try:
            code = proc.wait(timeout=MODULE_LIMIT[args.level])
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            code = "timed out"
        if code != 0:
            name = os.path.basename(path)
            crashed.append((name, code))
            print(f"FAIL {name} stopped ({code}); the checks after the last one shown did not run", flush=True)
    if args.list:
        shutil.rmtree(work, ignore_errors=True)
        return 0

    results = []
    if os.path.exists(results_file):
        with open(results_file) as f:
            results = [json.loads(line) for line in f if line.strip()]
    for name, code in crashed:
        results.append(dict(name=f"harness/{name}", level=args.level, status="fail", seconds=0,
                            doc="the file of checks ran to the end", detail=f"stopped: {name}: {code}"))
    os.makedirs(folder, exist_ok=True)
    counts = report(results, folder, args.level, started, sys.argv[1:])
    if args.keep:
        print(f"work folders kept in {work}")
    else:
        shutil.rmtree(work, ignore_errors=True)
    print(f"\nSMOKE {args.level}: {counts['pass']} passed, {counts['fail']} failed, {counts['skip']} skipped in "
          f"{time.time() - started:.0f} s. Report: {os.path.relpath(os.path.join(folder, 'report.md'))}")
    return 1 if counts["fail"] else 0


if __name__ == "__main__":
    sys.exit(main())
