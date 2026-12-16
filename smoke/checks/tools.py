"""The eight analysis tools (tools/): settings, every source of simulations, small real runs, results and plots."""
import json
import os
import re

from harness import ROOT, TOOLS, Fail, check, read_csv, same_file, tool_module, tool_settings, use, write_settings
from small import FILES, SHORT, settings_for

HITS_Y10 = [3, 4, 6]            # block-0 hits of the energy-graded model at Y = 10 (data/block0_hits.csv)
ALL_ROWS = dict(SHORT, hits_only=False)         # a file source read in full, each run 200 steps


def run_tool(ctx, name, settings, folder, workers=2):
    """Save settings as ctx.tmp/<folder>.json and run tools/<name>.py on them into ctx.tmp/<folder>, failing if a line
    of its error output says 'Warning', 'Error' or 'warn'. Returns the results folder and the finished process."""
    path = write_settings(ctx, name, settings, name=f"{folder}.json")
    out = os.path.join(ctx.tmp, folder)
    p = ctx.tool(name, "run", path, "--out", out, "--workers", str(workers), timeout=900)
    noise = [line for line in p.stderr.splitlines() if re.search(r"Warning|Error|warn", line)]
    ctx.expect(not noise, f"{name}: warnings while running:\n" + "\n".join(noise[:5]))
    return out, p


def hits(folder):
    """The rows of a results folder's runs.csv that are hits."""
    return [r for r in read_csv(os.path.join(folder, "runs.csv")) if r["hit"] == "True"]


def refusal(what, call, *args):
    """The message of the SystemExit that call(*args) raises; fails the check if it returns instead."""
    try:
        call(*args)
    except SystemExit as e:
        return str(e)
    raise Fail(f"{what} accepted")


# ---- without simulating ------------------------------------------------------------------------------------------

@check()
def tools_declare_what_the_app_needs(ctx):
    """Each tool has the names, form, sources, presets and functions the app and command line use: NAME is its file's
    name, its sources are the toolkit's, its default source is offered, every form field has a default and a known
    kind, and its file calls kit.main."""
    kit = tool_module("toolkit")
    for name in TOOLS:
        t = tool_module(name)
        for attr in ("NAME", "TITLE", "QUESTION", "DEFAULTS", "SOURCES", "FORM", "PRESETS", "run", "summary", "plots"):
            ctx.expect(hasattr(t, attr), f"{name}: no {attr}")
        ctx.equal(t.NAME, name, f"{name}.NAME")
        ctx.expect(set(t.SOURCES) <= set(kit.SOURCES), f"{name}: unknown sources {t.SOURCES}")
        ctx.expect(t.DEFAULTS["simulations"]["source"] in t.SOURCES, f"{name}: default source not offered")
        for _, rows in t.FORM:
            if not isinstance(rows, list):
                continue
            for path, _, kind, *_ in rows:
                part, _, key = path.partition(".")
                ctx.expect(key in t.DEFAULTS.get(part, {}), f"{name}: form field {path} has no default")
                ctx.expect(kind in ("int", "float", "text", "bool", "choice") or isinstance(kind, (list, tuple)),
                           f"{name}: form field {path} of kind {kind!r}")
        with open(os.path.join(ROOT, "tools", f"{name}.py")) as f:
            ctx.expect("kit.main(" in f.read(), f"{name}: no command line")


@check()
def presets_round_trip_and_pass_the_settings_check(ctx):
    """Every preset is accepted by check_settings, survives save and load unchanged, and names only existing files."""
    kit = tool_module("toolkit")
    n = 0
    for name in TOOLS:
        t = tool_module(name)
        for preset in t.PRESETS:
            s = kit.preset_settings(t, preset)
            kit.check_settings(t, s)
            path = os.path.join(ctx.tmp, f"{name}_{preset}.json")
            kit.save_settings(t, s, path)
            ctx.equal(kit.load_settings(t, path), s, f"{name} {preset} after save and load")
            if s["simulations"]["source"] == "file":
                f = s["simulations"].get("file")
                ctx.expect(os.path.exists(os.path.join(ROOT, f)), f"{name} {preset}: {f} missing")
            n += 1
    return f"{n} presets"


def preset_points(tool, preset, **simulations):
    """The (labels, Params, seed) of the simulations a tool's preset runs, with changes to its simulations."""
    kit = tool_module("toolkit")
    return kit.points(dict(kit.preset_settings(tool_module(tool), preset)["simulations"], **simulations))


def vector_differences(vector, row):
    """The entries of a parameter vector that differ from a path_points.csv row: phi_percent by more than 1e-12,
    the others at all (entries the vector leaves empty, or the row lacks, are not compared)."""
    differ = []
    for k, x in vector.items():
        if x != "" and k in row and abs(x - float(row[k])) > (1e-12 if k == "phi_percent" else 0):
            differ.append(k)
    return differ


@check()
def presets_describe_the_paper_runs(ctx):
    """Preset simulations: hit_rates fig3a_block0 is the energy-graded model, 11 Y x 1000 runs of block 0; event_order
    table3_Y10 runs 1000-1499; trait_dynamics ed_fig3 the 15 runs figures/ed_fig3.py draws; restarts' presets have
    each Fig. 4 condition's parameter vector, Y and N0 as path_points.csv gives them."""
    kit = tool_module("toolkit")
    a = preset_points("hit_rates", "fig3a_block0")
    ctx.equal(len(a), 11 * 1000, "fig3a_block0 simulations")
    ctx.equal({x[0]["variant"] for x in a}, {"e"}, "fig3a_block0 variants")
    ctx.equal(sorted({x[0]["run"] for x in a}), list(range(1000)), "fig3a_block0 runs")
    ctx.equal(sorted({x[0]["Y"] for x in a}), sorted(10 ** (k / 2) for k in range(-8, 3)), "fig3a_block0 Y")
    t3 = preset_points("event_order", "table3_Y10")
    ctx.equal(sorted({x[0]["run"] for x in t3}), list(range(1000, 1500)), "table3_Y10 runs")
    use("figures", "simulation")
    from ed_fig3 import chosen_runs
    ctx.equal([(x[0]["Y"], x[0]["run"]) for x in preset_points("trait_dynamics", "ed_fig3")], chosen_runs(),
              "ed_fig3 runs")
    for row in read_csv(os.path.join(ROOT, "data", "path_points.csv")):
        (_, p, _), = preset_points("restarts", row["condition"], count=1, seeds="0")
        differ = vector_differences(kit.vector_of(p), row)
        ctx.expect(not differ and p.Y == float(row["Y"]) and p.N0 == int(row["N0"]),
                   f"restarts {row['condition']}: differs from path_points.csv ({differ}, Y {p.Y}, N0 {p.N0})")


@check()
def toolkit_parsers(ctx):
    """numbers(), letters(), grid_y() and the rounded-Y warning read what the form and presets write; letters()
    refuses an empty list and unknown letters; vector_of and params_from_vector are inverse for every variant;
    wilson() and mcnemar() give known values."""
    kit = tool_module("toolkit")
    ctx.equal(kit.numbers("0-3, 7"), [0, 1, 2, 3, 7], "numbers('0-3, 7')")
    ctx.equal(kit.numbers("1e-4, 10", float), [1e-4, 10.0], "numbers of Y")
    ctx.equal(len(kit.numbers("grid", float)), 11, "numbers('grid')")
    ctx.equal(kit.numbers("-1.5", float), [-1.5], "a negative float")
    ctx.equal(kit.numbers(""), [], "numbers('')")
    ctx.equal(kit.letters("a, e;i"), ["a", "e", "i"], "letters")
    for bad in ("", "z", "a, q"):
        refusal(f"letters({bad!r})", kit.letters, bad)
    ctx.equal(kit.grid_y("0.316"), 10 ** -0.5, "grid_y('0.316')")
    ctx.equal(kit.grid_y("0.5"), 0.5, "grid_y of a value off the grid")
    ctx.expect(kit.rounded_y_warning("3.16") and not kit.rounded_y_warning(repr(10 ** 0.5)) and
               not kit.rounded_y_warning("grid"), "rounded-Y warning")
    for v in "abcdefghi":
        p = kit.draw_params(v, 1.0, 1)[0]
        q = kit.params_from_vector(v, kit.vector_of(p), p.N0, p.inflow, p.steps, p.Y)
        ctx.equal(q, p, f"variant {v}: vector_of then params_from_vector")
    ctx.equal(kit.wilson(0, 10)[0], 0.0, "Wilson interval at 0")
    ctx.expect(0 < kit.mcnemar(10, 2) < 0.05 and kit.mcnemar(5, 5) == 1.0, "McNemar test")


@check()
def settings_check_messages(ctx):
    """check_settings names each problem in words the form uses, accepts hit_rates' defaults (the paper's settings),
    and refuses two model variants in one run (in the variant field, or among chosen runs)."""
    kit, t = tool_module("toolkit"), tool_module("hit_rates")
    kit.check_settings(t, kit.merged(t.DEFAULTS, {}))
    bad = kit.merged(t.DEFAULTS, {"simulations": {"steps": 0, "Y": "-1", "variant": "q"}, "scoring": {"s_min": 2}})
    text = refusal("impossible settings", kit.check_settings, t, bad)
    for words in ("run length", "Y = -1", "model variant", "specialization threshold"):
        ctx.expect(words in text, f"no mention of {words!r} in: {text}")
    # one model variant per run: several in the variant field, or chosen runs of two variants, are refused
    for sim in ({"variant": "a, e"}, {"source": "runs", "runs": "e 10 3; a 10 4"}):
        text = refusal(f"several variants {sim}", kit.check_settings, t, kit.merged(t.DEFAULTS, {"simulations": sim}))
        ctx.expect("one variant" in text, f"{sim}: refused, but not for its variants: {text}")


# Settings check_settings must refuse, and the words its message must use: (tool, changes, words).
REFUSED = [
    ("hit_rates", {"simulations": {"source": "vector"}}, "vector: cost is missing"),
    ("hit_rates", {"simulations": {"blocks": ""}}, "names no block"),
    ("hit_rates", {"simulations": {"blocks": "-2"}}, "block numbers start at 0"),
    ("hit_rates", {"simulations": {"blocks": "a-b"}}, "is not a block or a range"),
    ("hit_rates", {"simulations": {"first": -1}}, "first run"),
    ("hit_rates", {"simulations": {"source": "runs", "runs": ""}}, "runs: none given"),
    ("hit_rates", {"simulations": {"source": "runs", "runs": "e ten 3"}}, "is not 'variant Y run'"),
    ("hit_rates", {"simulations": {"source": "file", "file": ""}}, "file: none given"),
    ("hit_rates", {"simulations": {"bounds": {"N0": [1, 2]}}}, "is not a sampled parameter"),
    ("hit_rates", {"simulations": {"bounds": {"mu": ["low", 1]}}}, "needs a low and a high number"),
    ("hit_rates", {"scoring": {"s_min": 1.5}}, "specialization threshold"),
    ("hit_rates", {"scoring": {"p_min": 101}}, "exchange threshold"),
    ("restarts", {"simulations": {"seeds": "1, x"}}, "seeds"),
    ("restarts", {"simulations": {"seeds": "", "count": 0}}, "number of runs"),
    ("restarts", {"simulations": {"vector": {"A0": 2.0}}}, "vector: A0"),
    ("restarts", {"simulations": {"vector": {"phi_percent": 150}}}, "vector: phi_percent"),
    ("restarts", {"simulations": {"source": "sampled"}}, "not one of this tool's sources"),
    ("restarts", {"restart": {"restart_steps": "100, -1"}}, "steps must be 0 or more"),
    ("restarts", {"restart": {"lengths": "200, 0"}}, "values must be above 0"),
    ("restarts", {"restart": {"lengths": "a lot"}}, "is not a list of whole numbers"),
    ("restarts", {"restart": {"restart_steps": ""}}, "no values given"),
    ("restarts", {"restart": {"n_restarts": 0}}, "restart.n_restarts"),
    ("population_size", {"size": {"values": "30, -1"}}, "values must be above 0"),
    ("reruns", {"reruns": {"n": 0}}, "reruns.n"),
]
# Simulations points() must refuse with a message: (what, tool, changes to its simulations, words).
NO_POINTS = [
    ("past a block", "hit_rates", {"first": 990, "count": 20, "blocks": "1"}, "a block has 1000 runs"),
    ("a bad run", "hit_rates", {"source": "runs", "runs": "e 10"}, "is not 'variant Y run'"),
    ("an empty file", "hit_rates", {"source": "file", "file": "EMPTY"}, "empty"),
    ("a folder without runs.csv", "hit_rates", {"source": "file", "file": "FOLDER"}, "no runs.csv"),
    ("an unknown column", "hit_rates", {"source": "file", "file": "data/block0_hits.csv", "where": "colour=red",
                                        "hits_only": False}, "no column 'colour'"),
    ("no hits", "hit_rates", {"source": "file", "file": "NOHITS", "hits_only": True}, "no hits to take"),
    ("no rows of the variant", "hit_rates", {"source": "file", "file": "data/block0_hits.csv", "variant": "i",
                                             "where": "", "hits_only": False}, "no runs of model variant i"),
    ("no run columns", "hit_rates", {"source": "file", "file": "data/hit_counts.csv", "where": "",
                                     "hits_only": False}, "needs variant, Y and run columns"),
]


@check()
def every_settings_problem_is_named(ctx):
    """check_settings refuses each kind of impossible setting the form can make (24: blocks, runs, files, ranges,
    thresholds, seeds and vectors, the tools' own lists and counts), naming it in the form's words; and points()
    refuses simulations that name no runs (8: past the end of a block, a bad run, an empty file, a folder without
    runs.csv, an unknown column, no hits, no rows of the variant, a file without run columns), with a message."""
    kit = tool_module("toolkit")
    for name, changes, words in REFUSED:
        t = tool_module(name)
        settings = tool_settings(name, changes, "graded_Y10" if name == "restarts" else None)
        text = refusal(f"{name} {changes}", kit.check_settings, t, settings)
        ctx.expect(words in text, f"{name} {changes}: refused, but without {words!r}: {text}")
    files = {"EMPTY": os.path.join(ctx.tmp, "empty.csv"), "FOLDER": ctx.tmp,
             "NOHITS": os.path.join(ctx.tmp, "nohits.csv")}
    with open(files["EMPTY"], "w") as f:
        f.write("variant,Y,run,hit\n")
    with open(files["NOHITS"], "w") as f:
        f.write("variant,Y,run,hit\ne,10,3,False\n")
    for what, name, changes, words in NO_POINTS:
        if changes.get("file") in files:
            changes = dict(changes, file=files[changes["file"]])
        sim = tool_settings(name, {"simulations": changes})["simulations"]
        text = refusal(what, kit.points, sim)
        ctx.expect(words in text, f"{what}: refused, but without {words!r}: {text}")
    return f"{len(REFUSED)} settings, {len(NO_POINTS)} sources"


# ---- small runs --------------------------------------------------------------------------------------------------

def tiny_run_check(name):
    """The check that tool name runs on its cut-down settings (small.py) and draws its plots."""
    def fn(ctx):
        out, p = run_tool(ctx, name, settings_for(name), "out")
        for f in FILES[name] + ["settings.json", "summary.txt"]:
            ctx.expect(os.path.isfile(os.path.join(out, f)), f"{name}: no {f} in the results")
        for f in FILES[name]:
            if f.endswith(".csv"):
                ctx.expect(read_csv(os.path.join(out, f)) or f == "continued.csv", f"{name}: {f} is empty")
        ctx.expect(p.stdout.strip().splitlines()[-1].startswith("done in"), f"{name}: no 'done' line")
        progress = [line for line in p.stdout.splitlines() if line.startswith("progress ")]
        ctx.expect(progress, f"{name}: no progress lines (the app's progress bar reads them)")
        with open(os.path.join(out, "summary.txt")) as f:
            summary = f.read()
        ctx.expect(summary.strip() and summary in p.stdout, f"{name}: summary.txt differs from what run printed")
        shown = ctx.tool(name, "show", out, timeout=300)
        plots = sorted(os.listdir(os.path.join(out, "plots")))
        ctx.expect(plots and all(x.endswith(".png") and os.path.getsize(os.path.join(out, "plots", x)) > 2000
                                 for x in plots), f"{name}: plots {plots}")
        ctx.expect(not [x for x in shown.stderr.splitlines() if "Warning" in x], f"{name}: warnings while plotting")
        with open(os.path.join(out, "settings.json")) as f:
            ctx.equal(json.load(f)["tool"], name, "the results' settings")
        return f"{len(plots)} plots"
    with_rows = "CSV files with rows"
    if "continued.csv" in FILES[name]:
        with_rows += ", but continued.csv may have none"
    fn.__name__ = f"tiny_run_{name}"
    fn.__doc__ = (f"tools/{name}.py run on a few short simulations prints progress lines, its summary and a 'done' "
                  f"line, without warnings, and writes {', '.join(FILES[name])} ({with_rows}), summary.txt and its "
                  f"settings.json; show then draws its plots as PNG files, without warnings.")
    return fn


for _name in TOOLS:
    check(timeout=600)(tiny_run_check(_name))


@check(timeout=600)
def recorded_hits_through_the_tools(ctx):
    """hit_rates on chosen runs: block-0 runs 3, 4, 6 at Y = 10 (energy-graded) are hits, 0, 1, 2, 5 are not."""
    runs = "; ".join(f"e 10 {r}" for r in range(7))
    out, _ = run_tool(ctx, "hit_rates", tool_settings("hit_rates", {"simulations": {"source": "runs", "runs": runs}}),
                      "out", 3)
    ctx.equal(sorted(int(r["run"]) for r in hits(out)), HITS_Y10, "hits")


@check(timeout=900)
def chained_results_and_files(ctx):
    """A results folder is a source: hit_rates run on its own results repeats its rows; reruns of hit_rates' results
    re-run exactly its runs (same vectors); 'where' narrows the rows, and a 'where' that matches nothing is refused.
    reruns on the sampled design writes design.csv."""
    first, _ = run_tool(ctx, "hit_rates", settings_for("hit_rates"), "first")
    rows = read_csv(os.path.join(first, "runs.csv"))

    from_first = dict(ALL_ROWS, source="file", file=first)
    again, _ = run_tool(ctx, "hit_rates", tool_settings("hit_rates", {"simulations": from_first}), "again")
    ctx.equal(read_csv(os.path.join(again, "runs.csv")), rows, "hit_rates run again from its own results")

    rr, _ = run_tool(ctx, "reruns", tool_settings("reruns", {"simulations": dict(from_first, where=""),
                                                             "reruns": {"n": 2}}), "reruns")
    points = read_csv(os.path.join(rr, "points.csv"))
    ctx.equal(len(points), len(rows), "points re-run")
    for a, b in zip(points, rows):
        ctx.expect(all(a[k] == b[k] for k in ("variant", "cost", "phi_percent", "A0", "E0", "mu", "sigma")),
                   f"run {b['run']}: the re-run vector differs from the run's")

    sampled, _ = run_tool(ctx, "reruns", tool_settings("reruns", {"simulations": dict(ALL_ROWS, source="sampled",
                                                                                      count=3),
                                                                  "reruns": {"n": 2}}), "sampled")
    ctx.equal(len(read_csv(os.path.join(sampled, "design.csv"))), 3, "design.csv rows of a sampled source")

    # reruns keeps its default 'where' set=revision, which no row of hit_rates' results matches
    stale = write_settings(ctx, "reruns", tool_settings("reruns", {"simulations": {"source": "file", "file": first}}),
                           "stale.json")
    ctx.tool("reruns", "run", stale, "--out", os.path.join(ctx.tmp, "stale"), expect="error")

    narrowed, _ = run_tool(ctx, "hit_rates", tool_settings("hit_rates", {"simulations": dict(from_first,
                                                                                             where="run=3")}),
                           "narrowed")
    ctx.equal({r["run"] for r in read_csv(os.path.join(narrowed, "runs.csv"))}, {"3"}, "rows kept by 'where'")


@check(timeout=600)
def data_file_as_source(ctx):
    """A recorded data file is a source: block0_hits.csv narrowed to the null model gives exactly its runs of that
    model (five)."""
    s = tool_settings("hit_rates", {"simulations": dict(SHORT, source="file", file="data/block0_hits.csv",
                                                        variant="a", Y="")})
    out, _ = run_tool(ctx, "hit_rates", s, "out")
    want = sorted(int(r["run"]) for r in read_csv(os.path.join(ROOT, "data", "block0_hits.csv")) if r["variant"] == "a")
    ctx.equal(sorted(int(r["run"]) for r in read_csv(os.path.join(out, "runs.csv"))), want, "runs")


@check(level="standard", timeout=1200)
def workers_do_not_change_results(ctx):
    """1 or 4 worker processes write the same results for every tool (byte for byte, arrays equal)."""
    for name in TOOLS:
        one, _ = run_tool(ctx, name, settings_for(name), f"{name}_1", workers=1)
        four, _ = run_tool(ctx, name, settings_for(name), f"{name}_4", workers=4)
        for f in FILES[name]:
            ctx.expect(same_file(os.path.join(one, f), os.path.join(four, f)), f"{name}: {f} differs")


@check(level="standard", timeout=900)
def settings_reach_the_simulations(ctx):
    """Changed settings change the simulations as asked: block-0 runs 3, 4, 6 at Y = 10 are hits with the paper's
    thresholds and none with n_min 10^9; N0, inflow, steps and a range fixing mu appear in the results; Y = 0.5,
    off the grid, runs without a rounded-Y warning."""
    chosen = {"simulations": {"source": "runs", "runs": "e 10 3; e 10 4; e 10 6"}}
    paper, _ = run_tool(ctx, "hit_rates", tool_settings("hit_rates", chosen), "paper", 3)
    ctx.equal(len(hits(paper)), 3, "paper hits")
    strict, _ = run_tool(ctx, "hit_rates", tool_settings("hit_rates", dict(chosen, scoring={"n_min": 10 ** 9})),
                         "strict", 3)
    ctx.equal(len(hits(strict)), 0, "hits, N > 10^9")
    changed = tool_settings("hit_rates", {"simulations": dict(SHORT, count=3, N0=40, inflow=55.0,
                                                              bounds={"mu": [0.0, 0.0]})})
    out, _ = run_tool(ctx, "hit_rates", changed, "changed")
    for r in read_csv(os.path.join(out, "runs.csv")):
        ctx.expect(r["N0"] == "40" and float(r["inflow"]) == 55.0 and r["steps"] == "200" and float(r["mu"]) == 0.0,
                   f"settings not in the results: {r}")
    _, p = run_tool(ctx, "hit_rates", tool_settings("hit_rates", {"simulations": dict(SHORT, count=2, Y="0.5")}),
                    "off")
    ctx.expect("warning" not in p.stderr, "a warning for Y = 0.5, which is not near a grid value")


@check(level="standard", timeout=1800)
def every_source_in_every_tool(ctx):
    """Every tool runs from each source it offers (sampled, runs, vector, file)."""
    kit = tool_module("toolkit")
    vector = {k: v for k, v in kit.vector_of(kit.draw_params("e", 10.0, 4)[3]).items() if v != ""}
    first, _ = run_tool(ctx, "hit_rates", tool_settings("hit_rates", {"simulations": dict(SHORT, count=2)}), "first")
    # The file source reads every row: reruns' default 'where' (set=revision) matches none of hit_rates' rows.
    sources = {"sampled": dict(source="sampled", variant="e", Y="10.0", count=2),
               "runs": dict(source="runs", runs="e 10 3; e 10 4"),
               "vector": dict(source="vector", variant="e", Y="10.0", vector=vector, count=2),
               "file": dict(source="file", file=first, hits_only=False, where="", variant="e")}
    done = []
    for name in TOOLS:
        for source in tool_module(name).SOURCES:
            s = settings_for(name, simulations=dict(sources[source], **SHORT))
            if name == "event_order" and source != "sampled":
                s["simulations"]["first"] = 0
            if name == "restarts":
                s["simulations"].update(variant="e", Y="10.0")
            run_tool(ctx, name, s, f"{name}_{source}")
            done.append(f"{name}/{source}")
    return f"{len(done)} tool-source pairs"
