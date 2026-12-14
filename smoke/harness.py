"""The smoke-test harness: how checks register, what each check gets (ctx), and the guards around every check.

A check is a function decorated with @check in a file of smoke/checks/. It gets a Context (ctx) with an empty folder
of its own (ctx.tmp), fails by raising Fail (or any exception), skips by raising Skip, and may return a short text
for the report. Around every check the harness also fails it if it
    - changed, added or removed a file of the release (outside output/, results/, smoke/reports/ and caches), or of
      the paper's figures/Used/ folder next to it unless the check declares writes=("paper_used",);
    - left a process running (one it started, or an orphan running the release's code);
    - ran past its time limit;
and notes any Python warning raised outside smoke/'s own code.

This file is also the program that runs one file of checks in its own process (run.py starts it):
    python smoke/harness.py smoke/checks/model.py --level quick --results out.jsonl --work WORKDIR
"""
# AI-WRITTEN (Claude Code, 2026-12), new for the release.
import argparse
import csv
import filecmp
import importlib
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # code_release/
PAPER_USED = os.path.join(os.path.dirname(ROOT), "figures", "Used")      # the paper's figure copies, if present
IN_PAPER = os.path.isdir(PAPER_USED)                                     # the release sits in the paper repository
HAS_TK = importlib.util.find_spec("_tkinter") is not None                # this Python has Tkinter (the app needs it)
PY = sys.executable                                                      # "python" in ctx.run means this Python
LEVELS = ("quick", "standard", "long")
IGNORED = ("output", "results", os.path.join("smoke", "reports"), os.path.join("smoke", "work"))   # never guarded
# The seven analysis tools of tools/, in the launcher's order.
TOOLS = ["hit_rates", "reruns", "restarts", "event_order", "population_size", "population_time", "trait_dynamics"]
CHECKS = []                     # filled by @check while a file of checks loads


class Fail(AssertionError):
    """A check's finding: the check fails with this message."""


class Skip(Exception):
    """The check cannot run here: reported as skipped, with this reason."""


def check(level="quick", timeout=300, writes=(), needs=()):
    """Register a check. level: quick, standard or long. timeout: seconds. writes: "paper_used" lets the check change
    the paper's figures/Used/ (output/ and results/ are never guarded). needs: "display" (Tk and a screen),
    "output" (output/, made by figures/make_figures.sh), "latex", "pdftoppm" or "full_code" (CF_FULL_CODE and
    CF_JOBS set); the check is skipped where one is missing. The report
    shows the whole docstring as one line."""
    def register(fn):
        CHECKS.append(dict(fn=fn, name=fn.__name__, level=level, timeout=timeout, writes=tuple(writes),
                           needs=tuple(needs), doc=" ".join((fn.__doc__ or "").split())))
        return fn
    return register


class Context:
    """What a check gets: tmp, its own empty folder; workers, the worker processes it may use; and helpers."""

    def __init__(self, tmp, workers):
        self.tmp = tmp
        self.workers = workers
        self.notes = []

    def note(self, text):
        """Add a line to the check's report without failing it."""
        self.notes.append(str(text))

    def expect(self, ok, message):
        if not ok:
            raise Fail(message)

    def equal(self, got, want, what):
        if got != want:
            raise Fail(f"{what}: got {short(got)}, expected {short(want)}")

    def run(self, argv, cwd=None, env=None, timeout=600, expect="ok"):
        """Run a command and return its CompletedProcess (text). argv: a list, "python" meaning this Python. cwd:
        code_release/ unless given. env: changes to the environment (None unsets a variable). expect: "ok" (exit 0),
        "error" (a non-zero exit with a message and no Python traceback) or "any"."""
        argv = [PY if a == "python" else a for a in argv]
        full_env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONDONTWRITEBYTECODE": "1", **(env or {})}
        full_env = {k: v for k, v in full_env.items() if v is not None}
        try:
            p = subprocess.run(argv, cwd=cwd or ROOT, env=full_env, capture_output=True, text=True, timeout=timeout,
                               start_new_session=True)
        except subprocess.TimeoutExpired:
            raise Fail(f"timed out after {timeout} s: {shown(argv)}")
        if expect == "ok" and p.returncode != 0:
            raise Fail(f"exit {p.returncode}: {shown(argv)}\n{tail(p.stderr or p.stdout)}")
        if expect == "error":
            if p.returncode == 0:
                raise Fail(f"expected an error, but it succeeded: {shown(argv)}")
            if "Traceback (most recent call last)" in p.stderr:
                raise Fail(f"error shown as a Python traceback, not a message: {shown(argv)}\n{tail(p.stderr)}")
            if not (p.stderr.strip() or p.stdout.strip()):
                raise Fail(f"failed without any message: {shown(argv)}")
        return p

    def tool(self, name, *args, **run_options):
        """Run tools/<name>.py with args, as run() does."""
        return self.run(["python", os.path.join(ROOT, "tools", f"{name}.py"), *args], **run_options)


def short(x, n=300):
    """repr(x), cut to n characters."""
    s = repr(x)
    return s if len(s) <= n else s[:n] + "..."


def tail(text, n=15):
    """The last n lines of text."""
    return "\n".join((text or "").strip().splitlines()[-n:])


def shown(argv):
    """A command as text, with this Python written "python" and paths in the release relative to it."""
    words = []
    for a in argv:
        if a == PY:
            a = "python"
        elif os.path.isabs(a) and a.startswith(ROOT):
            a = os.path.relpath(a, ROOT)
        words.append(a)
    return " ".join(words)


# ---- helpers the checks share ------------------------------------------------------------------------------------

def use(*folders):
    """Put release folders on sys.path (e.g. use("simulation", "tools")) so a check can import them."""
    for f in reversed(folders):
        path = os.path.join(ROOT, f)
        if path not in sys.path:
            sys.path.insert(0, path)


def tool_module(name):
    """A module of tools/ (a tool, or toolkit), imported as the tools import each other."""
    use("simulation", "tools")
    return importlib.import_module(name)


def tool_settings(tool_name, changes=None, preset=None):
    """A tool's settings: its defaults (or one of its presets) with changes merged in."""
    tool, kit = tool_module(tool_name), tool_module("toolkit")
    base = kit.preset_settings(tool, preset) if preset else kit.merged(tool.DEFAULTS, {})
    return kit.merged(base, changes or {})


def write_settings(ctx, tool_name, settings, name="settings.json"):
    """Save settings as the tool's settings file ctx.tmp/<name>; returns its path."""
    path = os.path.join(ctx.tmp, name)
    tool_module("toolkit").save_settings(tool_module(tool_name), settings, path)
    return path


def write_text(path, text):
    """Write text to path; returns path."""
    with open(path, "w") as f:
        f.write(text)
    return path


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def size_run(ctx, out, draws, workers, root=ROOT, **run_options):
    """experiments.py's size test of the null model at N0 = 30, `draws` runs written to the CSV file out. root: the
    copy of the release to run; run_options (cwd, env, timeout) as for ctx.run. Returns out."""
    ctx.run(["python", os.path.join(root, "simulation", "experiments.py"), "size", "--N0", "30", "--draws",
             str(draws), "--workers", str(workers), "--out", out], **run_options)
    return out


def same_file(a, b):
    """Equal outputs: text, CSV and PNG byte for byte; .npz arrays equal; PDFs equal as rendered (pdftoppm)."""
    if a.endswith(".npz"):
        import numpy as np
        x, y = np.load(a), np.load(b)
        return set(x.files) == set(y.files) and all(np.array_equal(x[k], y[k], equal_nan=True) for k in x.files)
    if a.endswith(".pdf"):
        if not shutil.which("pdftoppm"):
            raise Skip("pdftoppm not installed (poppler); cannot compare PDFs")
        with tempfile.TemporaryDirectory() as folder:
            for tag, f in (("a", a), ("b", b)):
                subprocess.run(["pdftoppm", "-r", "50", "-png", f, os.path.join(folder, tag)], check=True,
                               capture_output=True)
            pages_a = sorted(x for x in os.listdir(folder) if x.startswith("a"))
            pages_b = sorted(x for x in os.listdir(folder) if x.startswith("b"))
            return len(pages_a) == len(pages_b) and all(
                filecmp.cmp(os.path.join(folder, i), os.path.join(folder, j), shallow=False)
                for i, j in zip(pages_a, pages_b))
    return filecmp.cmp(a, b, shallow=False)


# ---- guards ------------------------------------------------------------------------------------------------------

def snapshot(writes):
    """{path: (size, mtime)} of the release's files outside IGNORED, and of the paper's figures/Used/ unless the check
    may write there. Caches (__pycache__, .pyc), .DS_Store and .git/ are left out."""
    tops = [ROOT]
    if "paper_used" not in writes and os.path.isdir(PAPER_USED):
        tops.append(PAPER_USED)
    ignored = {os.path.join(ROOT, d) for d in IGNORED}
    out = {}
    for top in tops:
        for folder, subfolders, names in os.walk(top):
            subfolders[:] = [s for s in subfolders
                             if s not in ("__pycache__", ".git") and os.path.join(folder, s) not in ignored]
            for name in names:
                if name == ".DS_Store" or name.endswith(".pyc"):
                    continue
                path = os.path.join(folder, name)
                try:
                    st = os.stat(path)
                except OSError:             # removed while we looked
                    continue
                out[path] = (st.st_size, st.st_mtime_ns)
    return out


def changed_files(before, after):
    """'added', 'removed' or 'changed' and the path, for each file that differs between two snapshots."""
    out = []
    for path in sorted(set(before) | set(after)):
        if path not in before:
            how = "added"
        elif path not in after:
            how = "removed"
        elif before[path] != after[path]:
            how = "changed"
        else:
            continue
        out.append(f"{how} {os.path.relpath(path, os.path.dirname(ROOT))}")
    return out


def processes():
    """{pid: (parent pid, state, command)} of every process of this user, except the ps that lists them."""
    ps = subprocess.Popen(["ps", "-xo", "pid=,ppid=,stat=,command="], stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, text=True)
    text = ps.communicate()[0]
    table = {}
    for line in text.splitlines():
        parts = line.split(None, 3)
        if len(parts) == 4 and parts[0] != str(ps.pid):
            table[parts[0]] = (parts[1], parts[2], parts[3])
    return table


def descendants(pid, table):
    """The pids of every process below pid in table."""
    found, todo = set(), [str(pid)]
    while todo:
        parent = todo.pop()
        children = [p for p, (pp, _, _) in table.items() if pp == parent and p not in found]
        found.update(children)
        todo += children
    return found


def leaked(before, table):
    """Processes started during a check that still run: below the harness, or orphans (parent 1) running the release's
    code. Zombies and multiprocessing's resource tracker, which ends with its parent, are not counted."""
    mine = descendants(os.getpid(), table)
    out = []
    for pid, (parent, state, command) in table.items():
        if pid in before or state.startswith("Z") or "resource_tracker" in command:
            continue
        if pid in mine or (parent == "1" and ROOT in command):
            out.append(f"{pid} {command[:120]}")
    return out


def missing(needs):
    """Why a check with these needs cannot run here, or "" if it can."""
    for n in needs:
        if n == "display" and not HAS_TK:
            return "this Python has no Tkinter"
        if n == "display" and sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
            return "no display"
        if n == "output" and not os.path.isdir(os.path.join(ROOT, "output")):
            return "no output/ yet (figures/make_figures.sh makes it)"
        if n == "latex" and not shutil.which("latexmk"):
            return "latexmk not installed"
        if n == "pdftoppm" and not shutil.which("pdftoppm"):
            return "pdftoppm not installed"
        if n == "full_code" and not (os.environ.get("CF_FULL_CODE") and os.environ.get("CF_JOBS")):
            return "CF_FULL_CODE and CF_JOBS not set (the lab's full code and the cluster's job files)"
    return ""


class Timeout(BaseException):
    """Raised by SIGALRM when a check runs past its time limit (a BaseException, so checks do not catch it)."""


def _alarm(signum, frame):
    raise Timeout()


def call(c, ctx):
    """Run check c under its time limit: ("pass", "fail" or "skip", detail)."""
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(int(c["timeout"]))
    try:
        out = c["fn"](ctx)
        return "pass", str(out) if out else ""
    except Skip as e:
        return "skip", str(e)
    except Fail as e:
        return "fail", str(e)
    except Timeout:
        return "fail", f"timed out after {c['timeout']} s"
    except BaseException as e:      # a crash in the check (or in the code it drives) is a failure
        return "fail", f"{type(e).__name__}: {e}\n{tail(traceback.format_exc(), 12)}"
    finally:
        signal.alarm(0)


def run_check(c, work, workers):
    """Run check c in a fresh folder under work, with the guards; returns its status, detail and seconds."""
    tmp = os.path.join(work, c["name"])
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    ctx = Context(tmp, workers)
    why = missing(c["needs"])
    if why:
        return dict(status="skip", detail=why, seconds=0.0)
    files_before, processes_before = snapshot(c["writes"]), set(processes())
    start = time.time()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        status, detail = call(c, ctx)
    seconds = time.time() - start
    lines = [detail] if detail else []

    time.sleep(0.2)                 # let the processes the check ended exit
    left = leaked(processes_before, processes())
    for line in left:
        try:
            os.kill(int(line.split()[0]), signal.SIGKILL)
        except OSError:
            pass
    if left:
        status = "fail"
        lines.append(f"left {len(left)} processes running: " + "; ".join(left[:3]))
    changes = changed_files(files_before, snapshot(c["writes"]))
    if changes:
        status = "fail"
        lines.append("changed files outside its folder: " + "; ".join(changes[:6]))
    smoke = os.path.join(ROOT, "smoke") + os.sep
    own = [w for w in caught if not (w.filename or "").startswith(smoke)]     # not raised by smoke/'s own code
    if own:
        ctx.note(f"{len(own)} Python warnings, e.g. {own[0].category.__name__}: {str(own[0].message)[:120]}")
    lines += ctx.notes
    return dict(status=status, detail="\n".join(lines).strip(), seconds=round(seconds, 1))


# ---- one file of checks ------------------------------------------------------------------------------------------

def load(path):
    """Import a file of checks; returns its area (the file's name) and its checks."""
    area = os.path.splitext(os.path.basename(path))[0]
    spec = importlib.util.spec_from_file_location(f"smoke_checks_{area}", path)
    module = importlib.util.module_from_spec(spec)
    del CHECKS[:]
    spec.loader.exec_module(module)
    return area, list(CHECKS)


def chosen(area, name, only):
    """Whether --only picks the check area/name: no --only, its area ("gui"), or the start of area/name ("gui/tiny")."""
    if not only:
        return True
    for o in only:
        if "/" in o and name.startswith(o):
            return True
        if "/" not in o and area == o:
            return True
    return False


def selected(area, checks, level, only):
    """The checks of a file that run at this level and that --only picks."""
    return [c for c in checks
            if LEVELS.index(c["level"]) <= LEVELS.index(level) and chosen(area, f"{area}/{c['name']}", only)]


def main():
    parser = argparse.ArgumentParser(description="Run one file of smoke checks (normally started by smoke/run.py).")
    parser.add_argument("module")
    parser.add_argument("--level", default="quick", choices=LEVELS)
    parser.add_argument("--only", action="append", default=[])
    parser.add_argument("--results", required=True, help="JSON lines file to append results to")
    parser.add_argument("--work", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.modules["harness"] = sys.modules[__name__]      # the check files import this module as "harness"
    os.environ.setdefault("MPLBACKEND", "Agg")
    area, checks = load(args.module)
    for c in selected(area, checks, args.level, args.only):
        name = f"{area}/{c['name']}"
        if args.list:
            print(f"{c['level']:<9} {name:<48} {c['doc']}")
            continue
        r = run_check(c, os.path.join(args.work, area), args.workers)
        r.update(name=name, level=c["level"], doc=c["doc"])
        mark = {"pass": "ok  ", "fail": "FAIL", "skip": "skip"}[r["status"]]
        line = f"{mark} {name:<52} {r['seconds']:>7.1f} s"
        if r["status"] != "pass" and r["detail"]:
            line += "\n       " + r["detail"].replace("\n", "\n       ")
        print(line, flush=True)
        with open(args.results, "a") as f:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
