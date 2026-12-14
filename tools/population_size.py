"""Population size: does cross-feeding depend on how many organisms there are? (Extended Data Fig. 5, and
the population sizes at scale k in its legend)

Two ways to change size, each over a list of values:
    starting population   N0 takes each value; inflow and the persistence threshold stay (Extended Data Fig. 5a, b)
    population scale k    inflow, N0 and the persistence threshold are all multiplied by k (Extended Data Fig. 5c)
Every value runs the same parameter vectors with the same seeds (the designs of experiments.jobs_size and
jobs_scale). Each run's size is followed from its event counts, as in figures/scale_sizes.py. The summary gives hit
rates and, over runs that did not die out, the median and largest final size and the mean size over time. Scoring
can be turned off, since the drift runs are slow at large sizes; sizes need no scoring.

    python tools/population_size.py preset ed_fig5c_Y0.316 --to my.json
    python tools/population_size.py run my.json --out results/population_size
"""
# AI-WRITTEN (Claude Code, 2026-12), new, for the desktop app.
import os
import sys
from dataclasses import replace

import numpy as np

import toolkit as kit
from model import simulate
from scoring import score

NAME = "population_size"
TITLE = "Population size and scale"
QUESTION = "Do hit rates and population sizes change with the starting population or the scale of the chemostat?"
MODES = {"start": "Starting population N0", "scale": "Population scale k"}
DEFAULTS = {"simulations": dict(kit.SIMULATIONS, variant="a", Y="1.0", count=2000),
            "size": {"mode": "start", "values": "30, 100, 300, 1000", "score": True},
            "scoring": dict(kit.SCORING)}
SOURCES = list(kit.SOURCES)
FORM = [("Simulations", "simulations"),
        ("Size", [("size.mode", "Change", ("choice", MODES), "N0 alone, or inflow, N0 and threshold together"),
                  ("size.values", "Values", "text", "N0 values, or values of k, e.g. 1, 10, 100"),
                  ("size.score", "Score runs (slow at large sizes)", "bool", "off: sizes only")]),
        ("Scoring", "scoring")]
Y_LOW, Y_MID = repr(10 ** -0.5), repr(10 ** 0.5)          # the paper's Y = 0.316 and 3.16, as typed in the presets
PRESETS = {
    "ed_fig5ab_small": {"name": "Null model, starting population 30 to 1000 (2000 runs each)",
                       "label": "Extended Data Fig. 5a, b: null model, N0 = 30 to 1000, 2000 runs each",
                        "settings": {"simulations": {"variant": "a", "Y": "1.0", "first": 0, "count": 2000},
                                     "size": {"mode": "start", "values": "30, 100, 300, 1000"}}},
    "ed_fig5ab_large": {"name": "Null model, starting population 3000 to 100,000 (1000 runs each, hours)",
                       "label": "Extended Data Fig. 5a, b: null model, N0 = 3000 to 100,000, 1000 runs each (hours)",
                        "settings": {"simulations": {"variant": "a", "Y": "1.0", "first": 0, "count": 1000},
                                     "size": {"mode": "start", "values": "3000, 10000, 30000, 100000"}}},
    "ed_fig5c_Y0.316": {"name": "Energy-graded model at Y = 0.316, scale k = 10 and 100 (hours at k = 100)",
                       "label": "Extended Data Fig. 5c: energy-graded model, Y = 0.316, k = 10 and 100, block 0 "
                                 "(hours at k = 100)",
                        "settings": {"simulations": {"variant": "e", "Y": Y_LOW, "count": 1000},
                                     "size": {"mode": "scale", "values": "10, 100"}}},
    "ed_fig5c_Y3.16_Y10": {"name": "Energy-graded model at Y = 3.16 and 10, scale k = 10",
                          "label": "Extended Data Fig. 5c: energy-graded model, Y = 3.16 and 10, k = 10, block 0",
                           "settings": {"simulations": {"variant": "e", "Y": f"{Y_MID}, 10.0", "count": 1000},
                                        "size": {"mode": "scale", "values": "10"}}},
    "scale_sizes": {"name": "Population sizes at scale k = 1, 10 and 100, three values of Y, no scoring (about 30 min)",
                   "label": "Extended Data Fig. 5c legend, sizes at scale k: energy-graded model, Y = 0.316, 3.16, "
                             "10, k = 1, 10, 100, first 200 runs, no scoring (about half an hour)",
                    "settings": {"simulations": {"variant": "e", "Y": f"{Y_LOW}, {Y_MID}, 10.0", "count": 200},
                                 "size": {"mode": "scale", "values": "1, 10, 100", "score": False}}},
}


def sized_run(job):
    """One simulation: its score (or extinction and final N only) and the mean and largest size after each step."""
    labels, p, seed, scoring, scored = job
    result = simulate(p, seed)
    events = np.array(result.events, dtype=int).reshape(-1, 4)        # per step: deaths, births, _, washed out
    N = p.N0 + np.cumsum(events[:, 1] - events[:, 0] - events[:, 3])
    row = score(p, result, *scoring) if scored else {"extinct": result.extinct, "N": len(result.A)}
    return {**row, "mean_N": float(N.mean()) if len(N) else 0.0, "max_N": int(N.max()) if len(N) else 0}


def run(settings, out, workers):
    """Every point at every size value: runs.csv."""
    size, sim = settings["size"], settings["simulations"]
    n_min, s_min, p_min, drift = kit.scoring_args(settings)
    scale = size["mode"] == "scale"
    work, base = [], kit.points(sim)
    for value in kit.numbers(size["values"]):
        k = value if scale else 1
        for labels, p, seed in base:      # N0 and inflow do not enter the draws: changing them after is the same
            q = replace(p, N0=p.N0 * k, inflow=p.inflow * k) if scale else replace(p, N0=value)
            work.append(({**labels, "N0": q.N0, size["mode"]: value}, q, seed,
                         (n_min * k, s_min, p_min, drift), bool(size["score"])))
    rows = kit.run_parallel(sized_run, work, workers)
    kit.write_csv(os.path.join(out, "runs.csv"),
                  [{**kit.described(labels, p, seed), **row} for (labels, p, seed, *_), row in zip(work, rows)])


def summary(folder):
    """summary.txt: by size value, final and mean sizes of the runs that survived, and hit rates if scored; the
    recorded data, if they apply."""
    settings = kit.saved_settings(sys.modules[__name__], folder)
    rows = kit.read_csv(os.path.join(folder, "runs.csv"))
    mode = settings["size"]["mode"]
    scored = "hit" in rows[0]
    lines = [f"By {MODES[mode]}: hit rate (95% interval); over runs that did not die out, median and largest final "
             f"size and mean size over time",
             f"{'condition':<24}{mode:>8}{'runs':>7}{'alive':>7}{'median N':>11}{'largest N':>11}{'mean N':>11}"
             + ("  hit rate" if scored else "")]
    per = kit.groups(rows, lambda r: (r["variant"], float(r["Y"]), int(r[mode])))
    for (v, Y, value), group in sorted(per.items()):
        alive = [r for r in group if kit.survived(r)]
        line = f"{v}  Y = {Y:<14.4g}{value:>8}{len(group):>7}{len(alive):>7}"
        if alive:
            final = [int(r["N"]) for r in alive]
            mean_N = np.mean([float(r["mean_N"]) for r in alive])
            line += f"{np.median(final):>11.0f}{max(final):>11}{mean_N:>11.0f}"
        else:
            line += f"{'':>33}"
        if scored:
            line += "  " + kit.pct(kit.count_hits(group), len(group))
        lines.append(line)
    if scored and kit.is_paper_design(settings) and settings["simulations"]["source"] == "sampled":
        lines += [""] + compare_recorded(settings, rows, mode)
    return "\n".join(lines) + "\n"


def compare_recorded(settings, rows, mode):
    """Recorded runs (start, null model at Y = 1: data/size_test.csv) or hits per block (scale: popsize_test.csv)."""
    if mode == "start":
        recorded = kit.recorded_rows("size_test.csv", ("N0", "run"))
        candidates = [r for r in rows if r["variant"] == "a" and float(r["Y"]) == 1.0]
        pairs = kit.with_recorded(candidates, recorded, lambda r: (r["N0"], r["run"]))
        if not pairs:
            return ["Recorded data: none for these runs (data/size_test.csv: null model, Y = 1)"]
        ok = sum(r["extinct"] == rec["extinct"] and r["hit"] == rec["hit"] and
                 (kit.true(r["extinct"]) or float(r["N"]) == float(rec["N"])) for r, rec in pairs)
        return [f"Recorded data (data/size_test.csv): extinction, N and hit identical in {ok} of {len(pairs)} runs"]
    if not kit.whole_blocks(settings["simulations"]):
        return ["Recorded data: the recorded scaled runs are whole blocks (first 0, count 1000)"]
    recorded = kit.recorded_rows("popsize_test.csv", ("variant", "Y", "k", "block"))
    unscaled = kit.recorded_rows("hit_counts.csv", ("variant", "Y", "N0", "block"))
    recorded.update({(v, Y, "1", b): r for (v, Y, N0, b), r in unscaled.items() if N0 == "100"})    # k = 1
    found = kit.block_hits(rows, "scale", recorded)
    if not found:
        return ["Recorded data: none for these conditions (data/popsize_test.csv, data/hit_counts.csv)"]
    same = sum(k == rec for _, k, rec in found)
    return [f"Recorded data (data/popsize_test.csv; k = 1: hit_counts.csv): hits identical in {same} of "
            f"{len(found)} blocks"]


def plots(folder):
    """[(title, Figure)]: hit rate by size (Extended Data Fig. 5), if scored; median and largest final size."""
    settings = kit.saved_settings(sys.modules[__name__], folder)
    rows = kit.read_csv(os.path.join(folder, "runs.csv"))
    mode = settings["size"]["mode"]
    by = kit.groups(rows, lambda r: f"{r['variant']}, Y = {float(r['Y']):.3g}")
    out = []
    if "hit" in rows[0]:
        fig, (ax,) = kit.figure()
        kit.rate_plot(ax, {name: kit.hit_counts(group, mode, int) for name, group in by.items()}, MODES[mode],
                      log_x=True)
        ax.set_title("Hit rate", fontsize=10, loc="left")
        out.append(("Hit rate by size", fig))
    fig, (ax,) = kit.figure()
    for i, (name, group) in enumerate(by.items()):
        x, median, largest = [], [], []
        for v, g in sorted(kit.groups(group, lambda r: int(r[mode])).items()):
            final = [int(r["N"]) for r in g if kit.survived(r)]
            if final:
                x.append(v)
                median.append(np.median(final))
                largest.append(max(final))
        color = kit.COLORS[i % len(kit.COLORS)]
        ax.plot(x, median, marker="o", linewidth=2, color=color, label=f"{name}, median")
        ax.plot(x, largest, marker="^", linewidth=1, linestyle="--", color=color, label=f"{name}, largest")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(MODES[mode])
    ax.set_ylabel("Final population size (runs that survived)")
    ax.legend(frameon=False, fontsize=7)
    ax.set_title("Final population size", fontsize=10, loc="left")
    out.append(("Final size", fig))
    return out


if __name__ == "__main__":
    kit.main(sys.modules[__name__])
