"""The code outside its usual setting: run from another folder, from a copy in a path with spaces, in another locale,
with a shadowing PYTHONPATH and without a display; it gives the same results and writes only what it is asked to."""
# AI-WRITTEN (Claude Code, 2026-12), new for the release.
import os
import shutil

from harness import HAS_TK, ROOT, check, same_file, size_run, write_settings, write_text
from small import settings_for

CODE = ["simulation", "tools", "figures", "data", "app", "requirements.txt"]     # what a copy of the code needs
RESULTS = ["size.csv", os.path.join("hit_rates", "runs.csv"), "tables.txt"]     # compared with the reference


def tool_run(ctx, root, cwd, settings, out, env=None):
    """hit_rates from the release at root, run in cwd with 2 workers (paths may be relative to cwd)."""
    ctx.run(["python", os.path.join(root, "tools", "hit_rates.py"), "run", settings, "--out", out, "--workers", "2"],
            cwd=cwd, env=env, timeout=600)


def reference(ctx):
    """The size run, a hit_rates run and the tables, run in place from code_release/: (their folder, the settings)."""
    ref = os.path.join(ctx.tmp, "reference")
    os.makedirs(ref)
    size_run(ctx, os.path.join(ref, "size.csv"), 4, 2)
    settings = write_settings(ctx, "hit_rates", settings_for("hit_rates"), "hit_rates.json")
    tool_run(ctx, ROOT, ROOT, settings, os.path.join(ref, "hit_rates"))
    ctx.run(["python", os.path.join(ROOT, "figures", "tables.py")], env={"CF_OUT": ref})
    return ref, settings


def same_results(ctx, ref, other, what):
    for f in RESULTS:
        ctx.expect(same_file(os.path.join(ref, f), os.path.join(other, f)), f"{what}: {f} differs")


@check(timeout=900)
def runs_from_another_folder(ctx):
    """Run from an unrelated folder with relative paths, the size run, hit_rates and tables.py give the same results
    and leave that folder holding only the outputs asked for."""
    ref, settings = reference(ctx)
    cwd = os.path.join(ctx.tmp, "elsewhere")
    os.makedirs(cwd)
    shutil.copy(settings, os.path.join(cwd, "s.json"))
    size_run(ctx, "size.csv", 4, 2, cwd=cwd)
    tool_run(ctx, ROOT, cwd, "s.json", "hit_rates")
    ctx.run(["python", os.path.join(ROOT, "figures", "tables.py")], cwd=cwd, env={"CF_OUT": "."})
    same_results(ctx, ref, cwd, "from another folder")
    ctx.equal(sorted(os.listdir(cwd)), ["hit_rates", "s.json", "size.csv", "tables.txt"], "files in that folder")


@check(timeout=900)
def copy_in_a_path_with_spaces(ctx):
    """A copy of the code in a folder whose name has spaces, brackets and a non-ASCII letter gives the same results
    (size run, hit_rates, tables.py), and the app's modules import from it (where this Python has Tkinter)."""
    ref, settings = reference(ctx)
    copy = os.path.join(ctx.tmp, "my copy (Zürich) of code_release")
    for part in CODE:
        src, dst = os.path.join(ROOT, part), os.path.join(copy, part)
        if os.path.isdir(src):
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy(src, dst)
    out = os.path.join(copy, "out")
    os.makedirs(out)
    size_run(ctx, os.path.join(out, "size.csv"), 4, 2, root=copy, cwd=copy)
    tool_run(ctx, copy, copy, settings, os.path.join(out, "hit_rates"))
    ctx.run(["python", os.path.join(copy, "figures", "tables.py")], env={"CF_OUT": out})
    same_results(ctx, ref, out, "from the copy")
    if HAS_TK:
        ctx.run(["python", "-c", "import main, window"], cwd=os.path.join(copy, "app"))


@check(timeout=900)
def locale_and_shadowing_modules(ctx):
    """A German locale (LC_ALL, LANG), a PYTHONPATH whose model.py, scoring.py, experiments.py and toolkit.py stop
    Python if imported, and no DISPLAY or MPLBACKEND change nothing: the size run, hit_rates run and show, and
    tables.py give the reference's results."""
    ref, settings = reference(ctx)
    fake = os.path.join(ctx.tmp, "fake")
    os.makedirs(fake)
    for name in ("model.py", "scoring.py", "experiments.py", "toolkit.py"):
        write_text(os.path.join(fake, name), "raise SystemExit('the fake module was imported')\n")
    env = {"LC_ALL": "de_DE.UTF-8", "LANG": "de_DE.UTF-8", "PYTHONPATH": fake, "MPLBACKEND": None, "DISPLAY": None}
    out = os.path.join(ctx.tmp, "other")
    os.makedirs(out)
    size_run(ctx, os.path.join(out, "size.csv"), 4, 2, env=env)
    tool_run(ctx, ROOT, ROOT, settings, os.path.join(out, "hit_rates"), env=env)
    ctx.tool("hit_rates", "show", os.path.join(out, "hit_rates"), env=env)
    ctx.run(["python", os.path.join(ROOT, "figures", "tables.py")], env=dict(env, CF_OUT=out))
    same_results(ctx, ref, out, "German locale, fake modules")
