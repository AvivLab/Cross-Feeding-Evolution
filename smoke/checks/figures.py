"""The figure scripts (figures/): each redraws its figure exactly, into another folder, from data/ or a copy of it."""
# AI-WRITTEN (Claude Code, 2026-12), new for the release.
import csv
import os
import shutil

import numpy as np

from harness import PY, ROOT, check, read_csv, same_file

OUTPUT = os.path.join(ROOT, "output")
SCRIPTS = ["fig3", "fig4", "ed_fig2", "ed_fig3", "ed_fig5", "ed_fig7", "tables", "size_test"]
# The simulations the scripts keep in output/ (ed_fig7.npz is an older cache ed_fig7.py no longer reads or writes).
CACHES = ["ed_fig3.npz", "ed_fig5.npz", "ed_fig7.npz", "ed_fig7_null1000.npz"]


def with_caches(ctx, name):
    """A new output folder holding output/'s simulation caches, so the scripts draw without simulating again."""
    out = os.path.join(ctx.tmp, name)
    os.makedirs(out)
    for f in CACHES:
        shutil.copy(os.path.join(OUTPUT, f), out)
    return out


def output_state():
    """{file: modification time} of output/."""
    return {f: os.stat(os.path.join(OUTPUT, f)).st_mtime_ns for f in os.listdir(OUTPUT)}


def draw(ctx, out, scripts=SCRIPTS, env=None):
    """Run figure scripts with CF_OUT=out (and env), failing on any line of error output that says 'Warning'."""
    for s in scripts:
        p = ctx.run(["python", os.path.join(ROOT, "figures", f"{s}.py")], env=dict(CF_OUT=out, **(env or {})))
        noise = [line for line in p.stderr.splitlines() if "Warning" in line]
        ctx.expect(not noise, f"{s}: warnings:\n" + "\n".join(noise[:4]))


def same_arrays_as_output(path):
    """Every array of the .npz file path is in output/'s file of that name, and equal."""
    x, y = np.load(path), np.load(os.path.join(OUTPUT, os.path.basename(path)))
    return all(k in y.files and np.array_equal(x[k], y[k], equal_nan=True) for k in x.files)


@check(needs=("output", "pdftoppm"), timeout=600)
def figures_redraw_exactly(ctx):
    """Every figure script, drawing into another folder from the kept simulations without warnings, gives output/'s
    files: PDFs equal as rendered, PNG and text byte for byte; the caches are not rewritten differently; output/
    itself is not touched."""
    before = output_state()
    out = with_caches(ctx, "out")
    draw(ctx, out)
    made = sorted(f for f in os.listdir(out) if f not in CACHES)
    differ = [f for f in made if not os.path.exists(os.path.join(OUTPUT, f)) or
              not same_file(os.path.join(out, f), os.path.join(OUTPUT, f))]
    ctx.expect(not differ, f"differ from output/: {differ}")
    for f in CACHES:
        ctx.expect(same_file(os.path.join(out, f), os.path.join(OUTPUT, f)), f"{f} was rewritten differently")
    ctx.equal(output_state(), before, "output/ (modification times)")
    return f"{len(made)} files"


@check()
def missing_data_folder_is_refused(ctx):
    """CF_DATA naming a folder that does not exist stops every figure script and make_figures.sh with a message."""
    gone = os.path.join(ctx.tmp, "no_such_data")
    for s in SCRIPTS:
        ctx.run(["python", os.path.join(ROOT, "figures", f"{s}.py")], env=dict(CF_DATA=gone, CF_OUT=ctx.tmp),
                expect="error")
    ctx.run(["bash", os.path.join(ROOT, "figures", "make_figures.sh")], env=dict(CF_DATA=gone, CF_OUT=ctx.tmp),
            expect="error")


@check(needs=("output",), timeout=300)
def figures_read_the_data_folder_given(ctx):
    """tables.py with CF_DATA naming a copy of data/ gives output/'s tables.txt; with the copy's first exchange count
    in test_counts.csv raised by 7, a different tables.txt (the scripts read CF_DATA, not data/)."""
    copy = os.path.join(ctx.tmp, "data")
    shutil.copytree(os.path.join(ROOT, "data"), copy)
    a, b = with_caches(ctx, "a"), with_caches(ctx, "b")
    draw(ctx, a, ["tables"], env={"CF_DATA": copy})
    ctx.expect(same_file(os.path.join(a, "tables.txt"), os.path.join(OUTPUT, "tables.txt")), "tables from a copy")
    path = os.path.join(copy, "test_counts.csv")
    rows = read_csv(path)
    rows[0]["exchange"] = str(int(rows[0]["exchange"]) + 7)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    draw(ctx, b, ["tables"], env={"CF_DATA": copy})
    ctx.expect(not same_file(os.path.join(b, "tables.txt"), os.path.join(OUTPUT, "tables.txt")),
               "a changed data file did not change the tables")


@check(level="standard", needs=("output",), timeout=1800)
def kept_simulations_repeat(ctx):
    """With no kept simulations, Extended Data Figs. 3 and 7 simulate again and keep exactly output/'s arrays
    (ed_fig3.npz, ed_fig7_null1000.npz)."""
    out = os.path.join(ctx.tmp, "fresh")
    os.makedirs(out)
    draw(ctx, out, ["ed_fig3", "ed_fig7"])
    for f in ("ed_fig3.npz", "ed_fig7_null1000.npz"):
        ctx.expect(same_file(os.path.join(out, f), os.path.join(OUTPUT, f)), f"{f} differs from output/")


@check(level="long", needs=("output", "latex", "pdftoppm"), timeout=3600)
def make_figures_from_scratch(ctx):
    """figures/make_figures.sh, run from another folder into an empty one (everything simulated again, TikZ
    figures built), gives output/'s files (.npz: the arrays a fresh run writes); files output/ lacks are noted."""
    out = os.path.join(ctx.tmp, "all")
    ctx.run(["bash", os.path.join(ROOT, "figures", "make_figures.sh")], cwd=ctx.tmp,
            env={"CF_OUT": out, "PYTHON": PY}, timeout=3500)
    differ, extra = [], []
    for f in sorted(os.listdir(out)):
        path = os.path.join(out, f)
        if not os.path.exists(os.path.join(OUTPUT, f)):
            extra.append(f)
        elif f.endswith(".npz"):
            if not same_arrays_as_output(path):     # output/ may keep arrays of older versions too
                differ.append(f)
        elif not same_file(path, os.path.join(OUTPUT, f)):
            differ.append(f)
    ctx.expect(not differ, f"differ from output/: {differ}")
    if extra:
        ctx.note(f"not in output/: {extra}")
