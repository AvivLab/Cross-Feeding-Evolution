"""Every command line: help, refusals of bad input (a message, not a traceback), small real runs, determinism."""
import json
import math
import os
import signal
import subprocess
import time

from harness import (PY, ROOT, TOOLS, Fail, check, read_csv, same_file, size_run, tool_module, tool_settings,
                     write_settings, write_text)

SIM = os.path.join(ROOT, "simulation")
DATA = os.path.join(ROOT, "data")
# Settings hit_rates must refuse: (what is wrong, changes to a 2-run energy-graded setting).
BAD_SETTINGS = [
    ("no steps", {"simulations": {"steps": 0}}),
    ("negative count", {"simulations": {"count": -5}}),
    ("no runs", {"simulations": {"count": 0}}),
    ("no cells", {"simulations": {"N0": 0}}),
    ("negative inflow", {"simulations": {"inflow": -1}}),
    ("unknown variant", {"simulations": {"variant": "z"}}),
    ("no Y", {"simulations": {"Y": ""}}),
    ("Y not a number", {"simulations": {"Y": "abc"}}),
    ("negative Y", {"simulations": {"Y": "-1"}}),
    ("blocks backwards", {"simulations": {"blocks": "5-3"}}),
    ("unknown source", {"simulations": {"source": "banana"}}),
    ("bad run list", {"simulations": {"source": "runs", "runs": "e 10"}}),
    ("missing file", {"simulations": {"source": "file", "file": "no/such/file.csv"}}),
    ("vector without values", {"simulations": {"source": "vector", "vector": {}, "count": 2}}),
    ("range low above high", {"simulations": {"bounds": {"mu": [0.01, 0.001]}}}),
    ("range outside 0-1 for A0", {"simulations": {"bounds": {"A0": [0.5, 2.0]}}}),
    ("threshold not a number", {"scoring": {"n_min": "fifty"}}),
    ("no drift runs", {"scoring": {"drift_runs": 0}}),
]


def sim(name):
    return os.path.join(SIM, name)


def same_value(mine, recorded):
    """As tests/reproduce_recorded.py compares: extinct and hit exactly; N, S and P_nr where both files have a value
    (the recorded files leave N empty for extinct runs and kept P_nr for some runs the release does not score that
    far)."""
    if mine in ("True", "False") or recorded in ("True", "False"):
        return mine == recorded
    if mine in ("", "nan") or recorded in ("", "nan"):
        return True
    return math.isclose(float(mine), float(recorded), rel_tol=1e-12)


@check()
def every_script_has_help(ctx):
    """--help exits 0 for simulation/'s four scripts (printing a usage line) and for each of the eight tools, alone
    and after run, preset and show."""
    for script in ("experiments.py", "path_dependence.py", "collect.py", "dead_cells.py"):
        out = ctx.run(["python", sim(script), "--help"]).stdout
        ctx.expect("usage" in out.lower(), f"{script} --help printed no usage")
    for t in TOOLS:
        for sub in ([], ["run"], ["preset"], ["show"]):
            ctx.tool(t, *sub, "--help")
    return f"4 simulation scripts, {len(TOOLS)} tools x 4 commands"


@check()
def experiments_refuses_bad_arguments(ctx):
    """experiments.py refuses, with a message and without writing its output, blocks backwards or not numbers, a
    re-run without --hits, 0 workers, an unknown variant or experiment, a Y that is not a number, and no --out."""
    out = os.path.join(ctx.tmp, "x.csv")
    for args in (["main", "--blocks", "5-3"], ["main", "--blocks", "x"], ["rerun", "--variant", "e"],
                 ["main", "--workers", "0"], ["main", "--variant", "z"], ["banana"], ["main", "--Y", "abc"]):
        ctx.run(["python", sim("experiments.py"), *args, "--out", out], expect="error")
    ctx.run(["python", sim("experiments.py"), "main"], expect="error")          # no --out
    ctx.expect(not os.path.exists(out), "a refused command wrote its output file")


@check(timeout=600)
def experiments_size_run_repeats_recorded(ctx):
    """A 6-run size test (null model, N0 = 30) gives data/size_test.csv's rows, with 1 or 3 worker processes alike."""
    one = size_run(ctx, os.path.join(ctx.tmp, "one.csv"), 6, 1, timeout=300)
    three = size_run(ctx, os.path.join(ctx.tmp, "three.csv"), 6, 3, timeout=300)
    ctx.expect(same_file(one, three), "1 and 3 worker processes wrote different files")
    got = read_csv(one)
    want = {r["run"]: r for r in read_csv(os.path.join(DATA, "size_test.csv")) if r["N0"] == "30"}
    ctx.equal(len(got), 6, "rows")
    for g in got:
        recorded = want[g["run"]]
        for col in ("extinct", "N", "S", "P_nr", "hit"):
            ctx.expect(same_value(g[col], recorded[col]),
                       f"run {g['run']}, {col}: {g[col]} here, {recorded[col]} recorded")
        if g["extinct"] == "True":
            ctx.expect(g["N"] == "0" and recorded["N"] == "", f"run {g['run']}: extinct, N {g['N']}")


@check(timeout=300)
def experiments_warns_about_rounded_Y(ctx):
    """experiments.py --Y 0.316 warns that 0.316 is not the paper's 10^-0.5 (stopped as soon as it warns)."""
    argv = [PY, sim("experiments.py"), "main", "--variant", "e", "--Y", "0.316", "--blocks", "0", "--workers", "1",
            "--out", os.path.join(ctx.tmp, "x.csv")]
    p = subprocess.Popen(argv, cwd=ROOT, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True,
                         start_new_session=True)
    try:
        line = p.stderr.readline()
    finally:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()
        time.sleep(0.5)
    ctx.expect("0.31622776601683794" in line, f"no warning naming the grid value; first error line: {line!r}")


@check(timeout=600)
def collect_replaces_only_the_conditions_run(ctx):
    """collect.py: a size run replaces data's N0 = 30 rows only, with the recorded rows (written as data/ writes them;
    P_nr empty where the release does not compute it), and leaves every other data file as it was; a file given
    twice counts once; a CSV that is not a run is refused."""
    run = size_run(ctx, os.path.join(ctx.tmp, "size30.csv"), 6, 2, timeout=300)
    into = os.path.join(ctx.tmp, "data")
    ctx.run(["python", sim("collect.py"), run, run, "--into", into])
    got = read_csv(os.path.join(into, "size_test.csv"))
    recorded = read_csv(os.path.join(DATA, "size_test.csv"))
    ctx.equal(sum(r["N0"] == "30" for r in got), 6, "N0 = 30 rows after collecting 6 runs (given twice)")
    ctx.equal([r for r in got if r["N0"] != "30"], [r for r in recorded if r["N0"] != "30"], "rows of the other N0")
    want = {r["run"]: r for r in recorded if r["N0"] == "30"}
    for r in (r for r in got if r["N0"] == "30"):          # as recorded, but P_nr left empty where not computed here
        ctx.equal(dict(r, P_nr=r["P_nr"] or want[r["run"]]["P_nr"]), want[r["run"]], f"collected run {r['run']}")
    for name in os.listdir(DATA):
        if name != "size_test.csv" and name.endswith(".csv"):
            ctx.expect(same_file(os.path.join(DATA, name), os.path.join(into, name)),
                       f"{name} changed although no run of it was collected")
    not_a_run = write_text(os.path.join(ctx.tmp, "not_a_run.csv"), "a,b\n1,2\n")
    ctx.run(["python", sim("collect.py"), not_a_run, "--into", into], expect="error")


@check()
def path_dependence_refuses_unknown_condition(ctx):
    """path_dependence.py refuses a condition that path_points.csv does not have."""
    ctx.run(["python", sim("path_dependence.py"), "--condition", "graded_Y99", "--out", ctx.tmp], expect="error")


@check()
def tools_list_and_write_presets(ctx):
    """Each tool lists all its presets and writes each one as a settings file of its own tool; an unknown preset is
    refused."""
    n = 0
    for t in TOOLS:
        out = ctx.tool(t, "presets").stdout
        for name in tool_module(t).PRESETS:
            ctx.expect(name in out, f"{t}: preset {name} not listed")
            path = os.path.join(ctx.tmp, f"{t}_{name}.json")
            ctx.tool(t, "preset", name, "--to", path)
            with open(path) as f:
                ctx.equal(json.load(f).get("tool"), t, f"{t} {name}: the file's tool")
            n += 1
        ctx.tool(t, "preset", "no_such_preset", "--to", os.path.join(ctx.tmp, "x.json"), expect="error")
    return f"{n} presets"


@check()
def tools_refuse_wrong_files(ctx):
    """Each tool refuses another tool's settings, a missing settings file, and a folder that is not its results;
    hit_rates refuses --workers 0."""
    other = write_settings(ctx, "hit_rates", tool_module("hit_rates").DEFAULTS)
    out = os.path.join(ctx.tmp, "out")
    for t in TOOLS:
        if t != "hit_rates":
            ctx.tool(t, "run", other, "--out", out, expect="error")
        ctx.tool(t, "run", os.path.join(ctx.tmp, "missing.json"), "--out", out, expect="error")
        empty = os.path.join(ctx.tmp, f"empty_{t}")
        os.makedirs(empty)
        ctx.tool(t, "show", empty, expect="error")
    ctx.tool("hit_rates", "run", other, "--out", out, "--workers", "0", expect="error")


@check(timeout=900)
def tools_refuse_impossible_settings(ctx):
    """hit_rates refuses each of 18 kinds of impossible settings (no steps, no runs, no cells, negative inflow, an
    unknown variant or source, a bad Y, blocks backwards, a bad run list, a missing file, a vector without values,
    impossible ranges, a bad threshold, no drift runs) with a non-zero exit and a message, not a traceback."""
    kit = tool_module("toolkit")
    base = tool_settings("hit_rates", {"simulations": {"count": 2, "variant": "e"}})
    bad = []
    for name, change in BAD_SETTINGS:
        path = write_settings(ctx, "hit_rates", kit.merged(base, change), name="s.json")
        out = os.path.join(ctx.tmp, "out_" + name.replace(" ", "_"))
        p = ctx.tool("hit_rates", "run", path, "--out", out, "--workers", "1", expect="any", timeout=300)
        if p.returncode == 0:
            bad.append(f"{name}: accepted and ran")
        elif "Traceback (most recent call last)" in p.stderr:
            bad.append(f"{name}: traceback ({p.stderr.strip().splitlines()[-1][:100]})")
        elif not (p.stderr.strip() or p.stdout.strip()):
            bad.append(f"{name}: refused without a message")
    if bad:
        raise Fail("not refused cleanly:\n" + "\n".join(bad))
    return f"{len(BAD_SETTINGS)} kinds of bad settings"
