"""Persistence: does cross-feeding last when a run goes on? (Extended Data Fig. 7)

Each chosen simulation, with its own parameters and seed, is continued and scored at each length. Those that are hits
at the first length are followed to see how many still are at the later ones; the others, to see how many become hits.
The presets are the runs of Extended Data Fig. 7 (300 random hits and 100 random surviving non-hits per condition, drawn by
simulation/continued_runs.py and listed in data/persistence.csv).

    python tools/persistence.py preset graded_Y10 --to my.json
    python tools/persistence.py run my.json --out results/persistence
"""
import os
import sys

import toolkit as kit
from continued_runs import CONDITIONS, LENGTHS, score_lengths

NAME = "persistence"
TITLE = "Persistence of cross-feeding"
QUESTION = "Do hits stay hits when their runs go on, and do other runs become hits later?"
SOURCES = list(kit.SOURCES)
DEFAULTS = {"simulations": dict(kit.SIMULATIONS, count=20, hits_only=False),
            "continue": {"lengths": ", ".join(map(str, LENGTHS))},
            "scoring": dict(kit.SCORING)}
FORM = [("Simulations", "simulations"),
        ("Continuation", [("continue.lengths", "Lengths", "text", "steps at which each run is scored; runs are "
                                                                  "sorted into hits and others at the first")]),
        ("Scoring", "scoring")]
PRESETS = {name: {"name": f"{kit.VARIANTS[variant][0]} at Y = {Y:.3g}: 300 random hits, 100 others (1 to 2 hours)",
                  "label": f"Extended Data Fig. 7, {name}: 300 random hits and 100 others to 10,000 steps (1-2 hours on 10 cores)",
                  "settings": {"simulations": dict(source="file", file="data/persistence.csv", hits_only=False,
                                                   where=f"condition={name}, length=1000", variant=variant,
                                                   Y=repr(Y), N0=N0)}}
           for name, (variant, Y, N0, _) in CONDITIONS.items()}


def lengths_of(settings):
    return sorted(set(kit.numbers(settings["continue"]["lengths"])))


def continue_one(job):
    """One run's scores at every length."""
    p, seed, lengths, scoring = job
    return score_lengths(p, seed, lengths, *scoring)


def run(settings, out, workers):
    """Every chosen simulation at every length: runs.csv."""
    lengths, scoring = lengths_of(settings), kit.scoring_args(settings)
    pts = kit.points(settings["simulations"])
    scored = kit.run_parallel(continue_one, [(p, seed, lengths, scoring) for _, p, seed in pts], workers)
    kit.write_csv(os.path.join(out, "runs.csv"),
                  [{**kit.described(labels, p, seed), "hit_at_first": int(rows[0]["hit"]), **r, "hit": int(r["hit"])}
                   for (labels, p, seed), rows in zip(pts, scored) for r in rows])


def tallies(rows):
    """{(condition, hit at the first length): [(length, hits, runs)]}."""
    return {key: kit.hit_counts(group, "length", int)
            for key, group in kit.groups(rows, lambda r: (kit.condition(r), r["hit_at_first"])).items()}


def summary(folder):
    """summary.txt: hits at each length, of the runs that were hits at the first length and of the others."""
    settings = kit.saved_settings(sys.modules[__name__], folder)
    rows = kit.read_csv(os.path.join(folder, "runs.csv"))
    first = lengths_of(settings)[0]
    lines = [f"Hits at each run length (95% interval), by outcome at step {first}"]
    for (condition, hit), counts in sorted(tallies(rows).items(), key=lambda x: (x[0][0], -int(x[0][1]))):
        lines.append(f"{condition}, {'hits' if hit == '1' else 'not hits'} at step {first}")
        lines += [f"  {length:>7}: {k} of {n}  {kit.pct(k, n)}" for length, k, n in counts]
    if kit.is_paper_scoring(settings) and float(settings["simulations"]["inflow"]) == 100.0:
        recorded = kit.recorded_rows("persistence.csv", ("variant", "Y", "N0", "run", "seed", "length"))
        pairs = kit.with_recorded(rows, recorded, lambda r: (r["variant"], kit.grid_y(r["Y"]), r["N0"], r["run"],
                                                             r["seed"], r["length"]))
        same = sum(r["hit"] == rec["hit"] and r["N"] == rec["N"] for r, rec in pairs)
        lines += ["", f"Recorded data (data/persistence.csv): N and hit identical in {same} of {len(pairs)} scores"
                  if pairs else "Recorded data: none for these runs (data/persistence.csv)"]
    return "\n".join(lines) + "\n"


def plots(folder):
    """[(title, Figure)]: share of runs that are hits at each length (Extended Data Fig. 7)."""
    rows = kit.read_csv(os.path.join(folder, "runs.csv"))
    fig, (ax,) = kit.figure()
    kit.rate_plot(ax, {f"{condition}, {'hit' if hit == '1' else 'not'} at first": counts
                       for (condition, hit), counts in tallies(rows).items()}, "Run length (time steps)")
    ax.set_title("Cross-feeding at each run length", fontsize=10, loc="left")
    return [("Persistence", fig)]


if __name__ == "__main__":
    kit.main(sys.modules[__name__])
