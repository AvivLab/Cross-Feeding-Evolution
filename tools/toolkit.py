"""Shared parts of the analysis tools: settings files, which simulations to run, running them, reading results,
plots and the command line.

Every tool in this folder answers one question of the paper, both for the paper's own settings and for settings you
choose. Each is a script with the same commands:

    python tools/<tool>.py presets                               list the paper's analyses this tool repeats
    python tools/<tool>.py preset NAME --to SETTINGS.json        write the settings of one of them
    python tools/<tool>.py run SETTINGS.json --out FOLDER        simulate; results, settings.json and summary.txt
    python tools/<tool>.py show FOLDER                           summary.txt and plots/*.png from FOLDER

The desktop app (app/main.py) has one window per tool. It edits the same settings files and runs the same commands.

Which simulations ("simulations" in a settings file). A run takes one model variant ("variant": one letter a-i), so
that its results belong to one model; "Y" may list several values ("1, 10"; "grid" for the paper's 11 values of Y).
    source  "sampled": parameter vectors drawn as in the paper (Extended Data Table 1): runs first .. first + count - 1
                       of each block, each with the paper's seed; "bounds" changes ranges ({parameter: [low, high]},
                       phi in percent), the other parameters keep their values
            "runs":    chosen runs of the paper's design, "variant Y run; ..." (e.g. "e 10 51234; e 1 2345")
            "vector":  one parameter vector you give, run with the seeds you give (or the first "count" paper seeds)
            "file":    a CSV of runs: a tool's points.csv or results folder (its runs.csv), experiments.py output (its
                       hits, or all its runs), or a list of runs with variant, Y and run columns (data/block0_hits.csv,
                       data/rerun_success.csv; "where" keeps rows, e.g. "set=revision"); only the rows of the
                       run's variant are taken
"""
# AI-WRITTEN (Claude Code, 2026-12), new, for the desktop app's analysis tools.
import argparse
import copy
import csv
import json
import math
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))           # code_release/
sys.path.insert(0, os.path.join(ROOT, "simulation"))   # model.py, scoring.py, experiments.py, path_dependence.py

from experiments import BLOCK, draw_params, run_seed, sampled_bounds  # noqa: E402
from model import VARIANTS, Params, simulate  # noqa: E402
from scoring import N_MIN, P_MIN, R, S_MIN, score  # noqa: E402
from stats import mcnemar, wilson  # noqa: E402,F401  (simulation/stats.py; the tools use them as kit.wilson, ...)

DATA = os.path.join(ROOT, "data")                          # the paper's recorded results
# The sources of simulations (module docstring), as the app shows them.
SOURCES = {"sampled": "Sampled parameter vectors", "runs": "Chosen sampled runs", "vector": "One parameter vector",
           "file": "Runs from a file"}
Y_GRID = [10 ** (k / 2) for k in range(-8, 3)]            # the paper's 11 values of Y: 10^-4 to 10 in half decades
VECTOR = ("cost", "lam", "eps", "omega", "p_const", "phi_percent", "A0", "E0", "mu", "sigma")   # a parameter vector
# Default "simulations" settings: the paper's design, block 0, Y = 10.
SIMULATIONS = dict(source="sampled", variant="e", Y="10.0", blocks="0", first=0, count=1000, bounds={}, runs="",
                   vector={}, seeds="", file="", where="", hits_only=True, N0=100, inflow=100.0, steps=1000)
SCORING = dict(n_min=N_MIN, s_min=S_MIN, p_min=P_MIN, drift_runs=R)        # the paper's thresholds (Methods, Scoring)
OUTCOME = ("extinct", "N", "S", "P_nr", "hit")             # the columns of scoring.score kept in results files


# ---- settings ---------------------------------------------------------------------------------------------------

def merged(base, changes):
    """base with changes applied; nested dicts are merged, except bounds and vector, which a change replaces whole."""
    out = copy.deepcopy(base)
    for key, value in (changes or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict) and key not in ("bounds", "vector"):
            out[key] = merged(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_settings(tool, path):
    """The settings in a file, over the tool's defaults; stops with a message if it is not this tool's settings."""
    try:
        with open(path) as f:
            given = json.load(f)
    except OSError as e:
        raise SystemExit(f"{path}: cannot read the settings file ({e.strerror})")
    except json.JSONDecodeError as e:
        raise SystemExit(f"{path}: not a settings file (JSON error: {e})")
    if not isinstance(given, dict):
        raise SystemExit(f"{path}: not a settings file")
    if given.get("tool", tool.NAME) != tool.NAME:
        raise SystemExit(f"{path}: settings for the {given['tool']} tool, not {tool.NAME}")
    return merged(tool.DEFAULTS, {k: v for k, v in given.items() if k != "tool"})


def saved_settings(tool, folder):
    """The settings a results folder was run with (its settings.json)."""
    return load_settings(tool, os.path.join(folder, "settings.json"))


def save_settings(tool, settings, path):
    """Write settings as JSON, with the tool's name."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump({"tool": tool.NAME, **settings}, f, indent=1)


def preset_settings(tool, name):
    """The full settings of one of the tool's presets (the paper's analyses)."""
    return merged(tool.DEFAULTS, tool.PRESETS[name]["settings"])


def scoring_args(settings):
    """(n_min, s_min, p_min, drift runs) for scoring.score."""
    s = merged(SCORING, settings.get("scoring"))
    return int(s["n_min"]), float(s["s_min"]), float(s["p_min"]), int(s["drift_runs"])


def is_paper_scoring(settings):
    return scoring_args(settings) == (N_MIN, S_MIN, P_MIN, R)


# ---- checking settings ------------------------------------------------------------------------------------------

# Whole numbers of a tool's own settings that must be at least 1; the others may be 0 (detail.runs 0: none followed
# in detail; reruns.max_points 0: all points).
AT_LEAST_ONE = {"reruns.n", "restart.n_fresh", "restart.n_restarts", "dead_cells.window", "detail.bins"}
NUMBER_LISTS = {"fractions": float, "lengths": int, "values": int}      # settings keys holding lists, and their kind


def check_settings(tool, settings):
    """Stop with a message (SystemExit) if the settings cannot be run. Run by the command line and by the app before
    any simulation, so a mistake is reported at once instead of as a traceback, or as a result that means nothing."""
    problems = []
    if settings.get("simulations") is not None:
        check_simulations(problems, tool, settings["simulations"])
    if "scoring" in settings:
        scoring = merged(SCORING, settings["scoring"])
        check_number(problems, "persistence threshold", scoring["n_min"], int, 0)
        check_number(problems, "specialization threshold", scoring["s_min"], float, 0, 1)
        check_number(problems, "exchange threshold", scoring["p_min"], float, 0, 100)
        check_number(problems, "drift runs", scoring["drift_runs"], int, 1)
    check_own_settings(problems, tool, settings)
    if problems:
        raise SystemExit("These settings cannot run:\n  " + "\n  ".join(problems))


def check_number(problems, where, value, kind=float, low=None, high=None):
    """Add a problem if value is not a number of this kind (an int may be written 5.0) between low and high."""
    try:
        if kind is int and float(value) == int(float(value)):
            x = int(float(value))
        else:
            x = kind(value)
    except (TypeError, ValueError, OverflowError):
        problems.append(f"{where}: {value!r} is not {'an integer' if kind is int else 'a number'}")
        return
    if low is not None and x < low:
        problems.append(f"{where}: {x:g} must be at least {low:g}")
    elif high is not None and x > high:
        problems.append(f"{where}: {x:g} must be at most {high:g}")


def check_simulations(problems, tool, sim):
    """The problems of a "simulations" part: its source, run length, sizes, variants, Y and the source's own fields."""
    source = sim.get("source")
    if source not in tool.SOURCES:
        problems.append(f"simulations: {source!r} is not one of this tool's sources ({', '.join(tool.SOURCES)})")
    check_number(problems, "run length (steps)", sim.get("steps"), int, 1)
    check_number(problems, "starting population N0", sim.get("N0"), int, 1)
    check_number(problems, "inflow", sim.get("inflow"), float, 0)
    variant_text = str(sim.get("variant", "")).strip()
    if source != "runs":                                    # (chosen runs name their own variant)
        try:
            if len(letters(variant_text)) > 1:
                problems.append(f"model variant: {variant_text!r} names several; a run takes one variant (run each "
                                f"on its own)")
        except SystemExit as e:
            problems.append(str(e))
    y_text = str(sim.get("Y", "")).strip()
    if source in ("sampled", "vector") or y_text:
        try:
            Ys = numbers(y_text, float)
            if not Ys:
                problems.append("Y: no value given")
            problems += [f"Y = {Y:g}: must be above 0" for Y in Ys if not Y > 0]
        except ValueError:
            problems.append(f"Y: {y_text!r} is not a number or a list of numbers")
    if source == "sampled":
        check_number(problems, "first run", sim.get("first"), int, 0)
        check_number(problems, "number of runs", sim.get("count"), int, 1)
        try:
            blocks = numbers(sim.get("blocks", ""))
            if not blocks:
                problems.append(f"blocks: {sim.get('blocks')!r} names no block (e.g. 0, or 0-9)")
            elif min(blocks) < 0:
                problems.append("blocks: block numbers start at 0")
        except ValueError:
            problems.append(f"blocks: {sim.get('blocks')!r} is not a block or a range (e.g. 0, or 0-9)")
    if source == "runs":
        check_run_list(problems, sim.get("runs", ""))
    if source == "vector":
        check_vector(problems, sim, variant_text)
    if source == "file":
        path = str(sim.get("file", "")).strip()
        if not path:
            problems.append("file: none given")
        elif not (os.path.exists(path) or (not os.path.isabs(path) and os.path.exists(os.path.join(ROOT, path)))):
            problems.append(f"file: {path} does not exist")
    check_bounds(problems, sim.get("bounds") or {})


def check_run_list(problems, text):
    """Each item of 'variant Y run; ...' must be a variant letter, a Y above 0 and a run number."""
    items = [x.strip() for x in str(text).split(";") if x.strip()]
    if not items:
        problems.append("runs: none given (e.g. 'e 10 51234; e 1 2345')")
    for item in items:
        parts = item.replace(",", " ").split()
        ok = len(parts) == 3 and parts[0] in VARIANTS
        try:
            ok = ok and float(parts[1]) > 0 and int(parts[2]) >= 0
        except ValueError:
            ok = False
        if not ok:
            problems.append(f"runs: {item!r} is not 'variant Y run', e.g. 'e 10 51234'")
    variants = sorted({x.replace(",", " ").split()[0] for x in items} & set(VARIANTS))
    if len(variants) > 1:
        problems.append(f"runs: variants {', '.join(variants)}; a run takes one variant (run each on its own)")


def check_vector(problems, sim, variant_text):
    """The seeds (or count) of a vector source, and every parameter the first variant uses, within its range."""
    if str(sim.get("seeds", "")).strip():
        try:
            numbers(sim["seeds"])
        except ValueError:
            problems.append(f"seeds: {sim['seeds']!r} is not a list of whole numbers")
    else:
        check_number(problems, "number of runs", sim.get("count"), int, 1)
    vector = sim.get("vector") or {}
    try:
        used = needed(letters(variant_text)[0])
    except SystemExit:
        used = []
    for name in used:
        if not given(vector.get(name, "")):
            problems.append(f"vector: {name} is missing (variant {variant_text} uses it)")
        else:
            check_number(problems, f"vector: {name}", vector[name], float, 0, highest(name))


def check_bounds(problems, bounds):
    """Changed parameter ranges: sampled parameters only, 0 <= low <= high, and high within the parameter's range."""
    names = {name for v in VARIANTS for name, _, _ in sampled_bounds(v)}
    for name, pair in bounds.items():
        if name not in names:
            problems.append(f"parameter ranges: {name!r} is not a sampled parameter")
            continue
        try:
            low, high = (float(x) for x in pair)
        except (TypeError, ValueError):
            problems.append(f"parameter ranges: {name} needs a low and a high number")
            continue
        top = highest(name)
        if not 0 <= low <= high <= top:
            problems.append(f"parameter ranges: {name} from {low:g} to {high:g}; need 0 <= low <= high"
                            + (f" <= {top:g}" if top < math.inf else ""))


def highest(name):
    """The largest value a parameter can take: 1 for A0 and p_const, 100 for phi (in percent), else infinity."""
    if name in ("A0", "p_const"):
        return 1.0
    if name in ("phi", "phi_percent"):
        return 100.0
    return math.inf


def check_own_settings(problems, tool, settings):
    """The tool's own parts (all but simulations and scoring): numbers and lists of numbers, as their defaults are."""
    for part, values in settings.items():
        if part in ("simulations", "scoring") or not isinstance(values, dict):
            continue
        for key, value in values.items():
            default = tool.DEFAULTS.get(part, {}).get(key)
            where = f"{part}.{key}"
            if isinstance(default, bool) or default is None:
                continue
            if isinstance(default, (int, float)):
                check_number(problems, where, value, type(default), 1 if where in AT_LEAST_ONE else 0)
            elif key in NUMBER_LISTS:
                kind = NUMBER_LISTS[key]
                try:
                    values_given = numbers(value, kind)
                    if not values_given:
                        problems.append(f"{where}: no values given")
                    elif key == "fractions" and not all(0 <= x <= 1 for x in values_given):
                        problems.append(f"{where}: fractions of the run lie between 0 and 1")
                    elif key != "fractions" and min(values_given) <= 0:
                        problems.append(f"{where}: values must be above 0")
                except ValueError:
                    problems.append(f"{where}: {value!r} is not a list of {'whole ' if kind is int else ''}numbers")


# ---- which simulations ------------------------------------------------------------------------------------------

def numbers(text, kind=int):
    """'0-9' -> 0..9; '1, 3, 5' -> [1, 3, 5]; '' -> []; for Y, 'grid' -> the paper's 11 values."""
    if kind is float and str(text).strip().lower().startswith("grid"):
        return list(Y_GRID)
    out = []
    for part in str(text).replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        low, dash, high = part.partition("-")
        if kind is int and dash and not part.startswith("-"):      # a range of whole numbers, e.g. 0-9
            out += range(int(low), int(high) + 1)
        else:
            out.append(kind(part))
    return out


def letters(text):
    """Model variants (Fig. 2 panel letters) from 'a, e'; stops with a message if there are none or one is unknown.
    (check_settings then allows one: a run takes one variant.)"""
    out = [v.strip() for v in str(text).replace(";", ",").split(",") if v.strip()]
    bad = [v for v in out if v not in VARIANTS]
    if bad or not out:
        raise SystemExit(f"model variant {text!r}: give one of the letters a-i (the model variants), e.g. 'e'")
    return out


def rounded_y_warning(Ys):
    """A warning for the first Y within 1% of one of the paper's values but not equal to it ('' if none)."""
    for Y in numbers(Ys, float):
        near = [g for g in Y_GRID if g != Y and abs(Y - g) < 0.01 * g]
        if near:
            return (f"Y = {Y:g} is close to, but not equal to, the Y value {near[0]!r} the recorded data used; these "
                    f"simulations differ from the recorded ones")
    return ""


def grid_y(Y):
    """The paper's value of Y that a recorded label stands for (labels such as 0.316 were rounded)."""
    near = [g for g in Y_GRID if abs(float(Y) - g) < 0.01 * g]
    return near[0] if near else float(Y)


def given(value):
    """False for an empty parameter value: blank, 'nan' or 'None'."""
    return str(value).strip() not in ("", "nan", "None")


def params_from_vector(variant, vector, N0, inflow, steps, Y):
    """The model's Params from a parameter vector (phi in percent; parameters the variant does not use may be blank)."""
    _, death, reproduction = VARIANTS[variant]
    v = {k: float(vector[k]) for k in VECTOR if k in vector and given(vector[k])}
    phi = v.pop("phi_percent") / 100.0
    return Params(death=death, reproduction=reproduction, Y=float(Y), phi=phi, N0=int(N0), inflow=float(inflow),
                  steps=int(steps), **v)


def vector_of(p):
    """A parameter vector as written to points.csv (phi in percent, as sampled; unused parameters blank)."""
    out = {k: getattr(p, k) for k in VECTOR if k != "phi_percent"}
    out["phi_percent"] = p.phi * 100.0
    return {k: ("" if out[k] is None else out[k]) for k in VECTOR}


def needed(variant):
    """The parameters a variant uses, in the paper's draw order (phi in percent)."""
    return [name if name != "phi" else "phi_percent" for name, _, _ in sampled_bounds(variant)]


def points(sim):
    """[(labels, Params, seed)]: the simulations a settings file describes."""
    if sim["source"] == "file":
        return points_from_file(sim)
    if sim["source"] == "runs":
        chosen = []
        for item in filter(None, (x.strip() for x in str(sim["runs"]).split(";"))):
            try:
                v, Y, run = item.replace(",", " ").split()
                chosen.append((letters(v)[0], float(Y), *divmod(int(run), BLOCK)))
            except ValueError:
                raise SystemExit(f"runs: {item!r} is not 'variant Y run', e.g. 'e 10 51234'")
        if not chosen:
            raise SystemExit("no runs given")
        return runs_of_design(chosen, sim)
    variants, Ys = letters(sim["variant"]), numbers(sim["Y"], float)
    if not Ys:
        raise SystemExit("no value of Y given")
    if sim["source"] == "sampled":
        first, count, blocks = int(sim["first"]), int(sim["count"]), numbers(sim["blocks"])
        if first + count > BLOCK and blocks != [0]:
            raise SystemExit(f"runs {first} to {first + count - 1}: a block has {BLOCK} runs; give more blocks "
                             f"instead (only block 0 continues past {BLOCK - 1}, as in the recorded size test)")
        return runs_of_design([(v, Y, b, r) for v in variants for Y in Ys for b in blocks
                               for r in range(first, first + count)], sim)
    if sim["source"] == "vector":
        seeds = numbers(sim["seeds"]) or [run_seed(0, r) for r in range(int(sim["count"]))]
        out = []
        for v in variants:
            for Y in Ys:
                p = params_from_vector(v, sim["vector"], sim["N0"], sim["inflow"], sim["steps"], Y)
                out += [({"variant": v, "Y": Y, "N0": p.N0, "run": i}, p, s) for i, s in enumerate(seeds)]
        return out
    raise SystemExit(f"unknown source {sim['source']!r}")


def runs_of_design(runs, sim):
    """(labels, Params, seed) for runs (variant, Y, block b, run r in the block) of the paper's sampled design.
    The label "run" is b * 1000 + r, as in the recorded data."""
    bounds = {k: tuple(map(float, v)) for k, v in (sim["bounds"] or {}).items()} or None
    size = {}                       # vectors to draw for each (variant, Y, block): at least a block, more past run 999
    for v, Y, b, r in runs:
        size[v, Y, b] = max(size.get((v, Y, b), BLOCK), r + 1)
    drawn = {}
    for (v, Y, b), n in size.items():
        drawn[v, Y, b] = draw_params(v, Y, n, b, bounds=bounds, N0=int(sim["N0"]), inflow=float(sim["inflow"]),
                                     steps=int(sim["steps"]))
    return [({"variant": v, "Y": Y, "N0": int(sim["N0"]), "run": b * BLOCK + r}, drawn[v, Y, b][r], run_seed(b, r))
            for v, Y, b, r in runs]


def points_from_file(sim):
    """(labels, Params, seed) from a file or a tool's results folder; see the module docstring."""
    path = sim["file"]
    if not path:
        raise SystemExit("no file given for the simulations")
    if not os.path.isabs(path) and not os.path.exists(path):      # relative to code_release, as in the presets
        path = os.path.join(ROOT, path)
    if os.path.isdir(path):                                       # a tool's results folder
        path = os.path.join(path, "runs.csv")
        if not os.path.exists(path):
            raise SystemExit(f"{os.path.dirname(path)}: no runs.csv; give one of its CSV files instead "
                             f"(e.g. points.csv)")
    rows = read_csv(path)
    if not rows:
        raise SystemExit(f"{path}: empty")
    for condition in filter(None, (c.strip() for c in str(sim.get("where", "")).split(","))):
        column, _, value = condition.partition("=")
        if column.strip() not in rows[0]:
            raise SystemExit(f"{path}: no column {column.strip()!r} for the condition {condition!r} "
                             f"(columns: {', '.join(rows[0])})")
        rows = [r for r in rows if r.get(column.strip()) == value.strip()]
        if not rows:
            raise SystemExit(f"{path}: no rows where {condition}")
    if "hit" in rows[0] and sim["hits_only"]:              # output of a tool or of experiments.py
        rows = [r for r in rows if true(r["hit"])]
        if not rows:
            raise SystemExit(f"{path}: no hits to take (untick 'hits only' to take every run)")
    variant = letters(sim["variant"])[0]                   # the run's one variant: only its rows are taken
    if "cost" in rows[0]:                                   # a tool's points.csv: vectors written out
        rows = [r for r in rows if r["variant"] == variant]
        if not rows:
            raise SystemExit(f"{path}: no rows of model variant {variant}")
        return [point_of_row(r, sim) for r in rows]
    if not {"variant", "Y", "run"} <= set(rows[0]):
        raise SystemExit(f"{path}: needs variant, Y and run columns (or parameter columns)")
    Ys = numbers(sim["Y"], float) if str(sim["Y"]).strip() else None
    runs = []
    for v, Y, run in sorted({(r["variant"], grid_y(r["Y"]), int(r["run"])) for r in rows}):
        if v == variant and (Ys is None or Y in Ys):
            runs.append((v, Y, *divmod(run, BLOCK)))
    if not runs:
        raise SystemExit(f"{path}: no runs of model variant {variant}" + (" at these Y" if Ys else ""))
    return runs_of_design(runs, sim)


def point_of_row(r, sim):
    """(labels, Params, seed) of a row with its parameter vector written out (seed None if the row has none)."""
    labels = {"variant": r["variant"], "Y": float(r["Y"]), "N0": int(float(r["N0"])), "run": r["run"]}
    p = params_from_vector(r["variant"], r, r["N0"], r.get("inflow") or sim["inflow"], r.get("steps") or sim["steps"],
                           r["Y"])
    return labels, p, int(r["seed"]) if r.get("seed") else None


# ---- running ----------------------------------------------------------------------------------------------------

def run_parallel(fn, jobs, workers, what="simulations"):
    """fn over jobs in worker processes, in order. Prints 'progress k/n' lines that the app reads."""
    n, out = len(jobs), []
    step = max(1, n // 100)
    print(f"progress 0/{n} {what}", flush=True)
    with ProcessPoolExecutor(workers or os.cpu_count()) as pool:
        for i, result in enumerate(pool.map(fn, jobs, chunksize=1 if n < 200 else 4), 1):
            out.append(result)
            if i % step == 0 or i == n:
                print(f"progress {i}/{n} {what}", flush=True)
    return out


def scored_run(job):
    """One simulation and its score. job: (labels, Params, seed, scoring args, simulate options)."""
    labels, p, seed, scoring, options = job
    result = simulate(p, seed, **options)
    return {**labels, "seed": seed, **score(p, result, *scoring)}


def scored(jobs, workers, what="simulations"):
    """scored_run over jobs in worker processes; one row per job: described(...) and the outcome columns."""
    rows = run_parallel(scored_run, jobs, workers, what)
    return [{**described(labels, p, seed), **outcome(row)} for (labels, p, seed, *_), row in zip(jobs, rows)]


def described(labels, p, seed):
    """A row's first columns: labels, seed, the parameter vector, inflow and steps (so a results file can be read
    back as the simulations of another run: source "file")."""
    return {**labels, "seed": seed, **vector_of(p), "inflow": p.inflow, "steps": p.steps}


def outcome(row):
    """The outcome columns of a scored run."""
    return {k: row[k] for k in OUTCOME}


# ---- results ----------------------------------------------------------------------------------------------------

def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    """Rows as CSV; the columns are those of the first row unless fields are given."""
    fields = fields or (list(rows[0]) if rows else [])
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def true(x):
    """A True read back from a CSV file (True, 1, 1.0 or true)."""
    return str(x) in ("True", "1", "1.0", "true")


def is_paper_design(settings):
    """True if the simulations use the paper's ranges, inflow, run length and scoring, so recorded data apply."""
    sim = settings["simulations"]
    return (not sim["bounds"] and float(sim["inflow"]) == 100.0 and int(sim["steps"]) == 1000
            and is_paper_scoring(settings))


def whole_blocks(sim):
    """True if the simulations are whole blocks of the design (runs 0-999 of each), as the recorded hit counts are."""
    return int(sim["first"]) == 0 and int(sim["count"]) == BLOCK


def condition(row):
    """A row's condition as text: variant, Y and N0."""
    return f"{row['variant']}  Y = {float(row['Y']):<8.4g} N0 = {row['N0']}"


def short(row):
    """The same, for legends."""
    return f"{row['variant']}, Y = {float(row['Y']):.3g}, N0 = {row['N0']}"


def groups(rows, key=condition):
    """{key(row): [rows]}, in order of first appearance."""
    out = {}
    for r in rows:
        out.setdefault(key(r), []).append(r)
    return out


def count_hits(rows):
    return sum(true(r["hit"]) for r in rows)


def survived(row, above=0):
    """True if a run did not die out and ended with more than `above` organisms."""
    return not true(row["extinct"]) and int(row["N"]) > above


def hit_counts(rows, column, x=float):
    """[(x, hits, runs)] for each value of a column: the points that rate_plot draws."""
    return [(x(value), count_hits(g), len(g)) for value, g in groups(rows, lambda r: r[column]).items()]


def pct(k, n):
    """'p% [low, high]': k of n as a percentage, with its 95% Wilson interval."""
    if not n:
        return "no runs"
    p, lo, hi = wilson(k, n)
    return f"{100 * p:.2f}% [{100 * lo:.2f}, {100 * hi:.2f}]"


# ---- recorded data ----------------------------------------------------------------------------------------------

def recorded_rows(name, keys):
    """The rows of data/<name> as {key tuple: row}, keys being column names; Y is mapped to the paper's grid."""
    out = {}
    for r in read_csv(os.path.join(DATA, name)):
        out[tuple(grid_y(r[k]) if k == "Y" else r[k] for k in keys)] = r
    return out


def with_recorded(rows, recorded, key):
    """[(row, its recorded row)] for the rows whose key(row) is in recorded."""
    pairs = [(r, recorded.get(key(r))) for r in rows]
    return [(r, rec) for r, rec in pairs if rec is not None]


def block_hits(rows, column, recorded):
    """[(key, hits here, hits recorded)] for each block of rows that recorded (a hit table, data/hit_counts.csv or
    popsize_test.csv) has; key: (variant, Y, the rows' column, e.g. N0 or k, block)."""
    here = {}
    for r in rows:
        key = (r["variant"], grid_y(r["Y"]), r[column], str(int(r["run"]) // BLOCK))
        here[key] = here.get(key, 0) + true(r["hit"])
    return [(key, k, int(recorded[key]["hits"])) for key, k in here.items() if key in recorded]


def recorded_rehits():
    """{(variant, Y, N0, run): re-runs of 20 that were hits} for the paper's hits (data/rerun_success.csv: the
    revision set, started with N0 = 100, and the null model started with N0 = 1000)."""
    out = {}
    for r in read_csv(os.path.join(DATA, "rerun_success.csv")):
        if r["set"] in ("revision", "revision_null_N0_1000"):
            N0 = "1000" if r["set"] == "revision_null_N0_1000" else "100"
            out[(r["variant"], grid_y(r["Y"]), N0, r["run"])] = int(r["successes"])
    return out


# ---- plots (matplotlib Figures, not pyplot, so the app can embed them) -------------------------------------------

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]  # fixed order
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


def figure(n_panels=1, width=6.4, height=3.6, **kw):
    """A figure with one row of n_panels styled axes (inches); kw go to Figure.subplots."""
    from matplotlib.figure import Figure
    fig = Figure(figsize=(width, height), layout="constrained")
    axes = fig.subplots(1, n_panels, squeeze=False, **kw)[0]
    for ax in axes:
        style(ax)
    return fig, axes


def style(ax):
    """Light grid behind the data, no top and right frame."""
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=9)


def rate_plot(ax, series, xlabel, log_x=False):
    """series: {label: [(x, k, n)]}; draws k / n with 95% Wilson intervals, one colour per label in fixed order."""
    for i, (label, points) in enumerate(series.items()):
        points = sorted(points)
        x = [pt[0] for pt in points]
        p, lo, hi = (100 * np.array(v) for v in zip(*(wilson(k, n) for _, k, n in points)))
        ax.errorbar(x, p, yerr=[p - lo, hi - p], color=COLORS[i % len(COLORS)], linewidth=2, marker="o", markersize=6,
                    capsize=3, elinewidth=1, label=label)
    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Percentage of runs")
    ax.set_ylim(bottom=0)
    if len(series) > 1:
        ax.legend(frameon=False, fontsize=8)


# ---- command line -----------------------------------------------------------------------------------------------

def main(tool):
    """The command line of a tool: presets, preset, run and show (see the module docstring)."""
    ap = argparse.ArgumentParser(prog=f"tools/{tool.NAME}.py", description=tool.__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("presets", help="list the paper's analyses this tool repeats")
    pr = sub.add_parser("preset", help="write the settings of one of them")
    pr.add_argument("name", choices=list(tool.PRESETS))
    pr.add_argument("--to", required=True, help="settings file to write")
    ru = sub.add_parser("run", help="simulate")
    ru.add_argument("settings")
    ru.add_argument("--out", required=True, help="results folder")
    ru.add_argument("--workers", type=int, default=os.cpu_count())
    sh = sub.add_parser("show", help="summary and plots of a results folder")
    sh.add_argument("folder")
    a = ap.parse_args()
    if a.command == "presets":
        for name, pre in tool.PRESETS.items():
            print(f"{name:<24} {pre['label']}")
    elif a.command == "preset":
        save_settings(tool, preset_settings(tool, a.name), a.to)
        print(f"wrote {a.to}")
    elif a.command == "run":
        if a.workers < 1:
            ap.error("--workers must be at least 1")
        run_command(tool, a.settings, a.out, a.workers)
    else:
        if not os.path.isfile(os.path.join(a.folder, "settings.json")):
            ap.error(f"{a.folder}: not a results folder (no settings.json)")
        saved_settings(tool, a.folder)                    # stops if another tool's
        write_summary(tool, a.folder)
        os.makedirs(os.path.join(a.folder, "plots"), exist_ok=True)
        for i, (title, fig) in enumerate(tool.plots(a.folder), 1):
            name = re.sub("[^a-z0-9]+", "_", title.lower()).strip("_")         # the title as a file name
            path = os.path.join(a.folder, "plots", f"{i}_{name}.png")
            fig.savefig(path, dpi=150, bbox_inches="tight")
            print(f"wrote {path}")


def run_command(tool, settings_path, out, workers):
    """'run': check the settings, save them in out, run the tool, and write and print its summary."""
    settings = load_settings(tool, settings_path)
    check_settings(tool, settings)
    warning = rounded_y_warning(settings.get("simulations", SIMULATIONS)["Y"])
    if warning:
        print("warning: " + warning, file=sys.stderr)
    os.makedirs(out, exist_ok=True)
    save_settings(tool, settings, os.path.join(out, "settings.json"))
    start = time.time()
    tool.run(settings, out, workers)
    write_summary(tool, out)
    print(f"done in {time.time() - start:.0f} s; wrote {out}")


def write_summary(tool, folder):
    """Write the tool's summary of a results folder to summary.txt, and print it."""
    text = tool.summary(folder)
    with open(os.path.join(folder, "summary.txt"), "w") as f:
        f.write(text)
    print(text)
