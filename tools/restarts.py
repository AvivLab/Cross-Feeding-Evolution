"""Restarts and continued runs: when is a run's outcome decided, and does cross-feeding last? (Fig. 4)

One parameter vector, many seeds (simulation/path_dependence.py, with every setting open to change):
1. Fresh runs: how many of n seeds give a hit at the last step.
2. Restarts: the first few hits and non-hits that did not die out are saved at steps through the run (fractions of
   the step at which a hit first scores, and the first steps at which A diverges from the start by more than delta,
   in any cell and in more than a share of cells); from each saved state, new seeds run to the end. The share of
   those that are hits shows when the outcome was decided.
3. Continued runs: the first hits and non-hits still alive are run on with their own seed, and scored at each
   length.
The paper's four conditions (data/path_points.csv) are presets; their seeds come from the seed index.

    python tools/restarts.py preset graded_Y10 --to my.json
    python tools/restarts.py run my.json --out results/restarts
"""
# Changed 2026-12-14: "decided" counts only the direction of the run's own outcome, as in figures/fig4.py.
import os
import sys

import numpy as np

import toolkit as kit
import path_dependence as pd

NAME = "restarts"
TITLE = "Restarts and continued runs"
QUESTION = "When during a run is its outcome decided, and does cross-feeding last when runs go on?"
SOURCES = ["vector"]
DEFAULTS = {"simulations": dict(kit.SIMULATIONS, source="vector"),
            "restart": {"name": "custom", "seed_index": 0, "n_fresh": pd.N_FRESH, "n_focal": pd.N_FOCAL,
                        "n_restarts": pd.N_RESTARTS, "fractions": ", ".join(f"{f:g}" for f in pd.FRACTIONS),
                        "delta": pd.DELTA, "share": pd.SHARE, "n_continued": pd.N_CONTINUED,
                        "lengths": ", ".join(map(str, pd.LENGTHS))},
            "scoring": dict(kit.SCORING)}
FORM = [("Parameter set", "simulations"),
        ("Fresh runs and restarts", [
            ("restart.name", "Name", "text", "written in the results"),
            ("restart.seed_index", "Seed index", "int", "seeds 50,000,000 + 1,000,000 x (1 fresh, 3 restarts) + "
                                                         "100,003 x index + ..."),
            ("restart.n_fresh", "Fresh runs", "int", "seeds run to the last step"),
            ("restart.n_focal", "Hits and non-hits restarted", "int", "the first of each among the fresh runs"),
            ("restart.n_restarts", "Restarts per saved state", "int", "new seeds from each saved state"),
            ("restart.fractions", "Saved at fractions of the hit step", "text",
             "of the first step at which a hit scores"),
            ("restart.delta", "Divergence delta", "float", "|A - A0| above which an organism has diverged"),
            ("restart.share", "Divergence share", "float", "share of diverged organisms for the second saved step")]),
        ("Continued runs", [("restart.n_continued", "Hits and non-hits continued", "int", "the first of each"),
                            ("restart.lengths", "Lengths", "text", "steps at which each is scored")]),
        ("Scoring", "scoring")]


def paper_conditions():
    """The presets: the four conditions of Fig. 4 (data/path_points.csv), with their vectors and seed indices."""
    out = {}
    for r in kit.read_csv(os.path.join(kit.DATA, "path_points.csv")):
        vector = {k: r[k] for k in kit.VECTOR if r.get(k)}
        out[r["condition"]] = {"name": f"{kit.VARIANTS[r['variant']][0]} at Y = {float(r['Y']):.3g}: a recorded hit's "
                                       f"parameters (about 15 min on 10 cores)",
                               "label": f"Fig. 4, {r['condition']}: {r['source']} (about 15 min on 10 cores)",
                               "settings": {"simulations": {"source": "vector", "variant": r["variant"], "Y": r["Y"],
                                                            "N0": int(r["N0"]), "vector": vector},
                                            "restart": {"name": r["condition"], "seed_index": int(r["index"])}}}
    return out


PRESETS = paper_conditions()


def options(settings):
    """path_dependence.Options from the settings."""
    r = settings["restart"]
    return pd.Options(n_fresh=int(r["n_fresh"]), n_focal=int(r["n_focal"]), n_restarts=int(r["n_restarts"]),
                      n_continued=int(r["n_continued"]), fractions=tuple(kit.numbers(r["fractions"], float)),
                      delta=float(r["delta"]), share=float(r["share"]),
                      lengths=tuple(kit.numbers(r["lengths"])), scoring=kit.scoring_args(settings))


def vector_points(settings):
    """The simulations of the settings with one seed: one point when one variant and one Y are given."""
    return kit.points(dict(settings["simulations"], count=1, seeds="0"))


def run(settings, out, workers):
    """Fresh runs, restarts from saved states and continued runs, as path_dependence.py: fresh.csv, restarts.csv,
    continued.csv."""
    pts = vector_points(settings)
    if len(pts) != 1:
        raise SystemExit("restarts take one parameter vector: give one variant and one Y")
    p, opt = pts[0][1], options(settings)
    name, index = settings["restart"]["name"], int(settings["restart"]["seed_index"])
    fresh = kit.run_parallel(pd.run_fresh, [(p, s, p.steps, opt.scoring) for s in pd.fresh_seeds(index, opt.n_fresh)],
                             workers, "fresh runs")
    kit.write_csv(os.path.join(out, "fresh.csv"), [{"condition": name, "seed": s, "hit": int(h), "extinct": e, "N": n}
                                                  for s, _, h, e, n in fresh])

    print("progress 0/1 restarts (saved states, then restarts)", flush=True)
    rows, _ = pd.restarts(index, p, pd.pick(fresh, opt.n_focal), workers, opt=opt)
    print("progress 1/1 restarts", flush=True)
    columns = ("condition", "seed", "hit_at_end", "step", "n", "k")
    kit.write_csv(os.path.join(out, "restarts.csv"), [dict(zip(columns, (name, *r))) for r in rows])

    # as path_dependence.continued: the first hits, and the first non-hits that ended with cells, from further
    # fresh seeds if the fresh runs hold too few (pd.more_fresh).
    fresh = pd.more_fresh(index, p, fresh, opt.n_continued, workers, p.steps, opt.scoring)
    hits = [(s, 1) for s, _, h, _, _ in fresh if h][:opt.n_continued]
    rest = [(s, 0) for s, _, h, _, size in fresh if not h and size > 0][:opt.n_continued]
    jobs = [(p, s, L, opt.scoring) for s, _ in hits + rest for L in opt.lengths]
    continued = kit.run_parallel(pd.run_fresh, jobs, workers, "continued runs")
    hit_at_end = dict(hits + rest)
    kit.write_csv(os.path.join(out, "continued.csv"), [{"condition": name, "seed": s, "hit_at_end": hit_at_end[s],
                                                       "length": L, "hit": int(h)} for s, L, h, _, _ in continued])


def read_results(folder):
    """The rows of fresh.csv, restarts.csv and continued.csv."""
    return [kit.read_csv(os.path.join(folder, f"{name}.csv")) for name in ("fresh", "restarts", "continued")]


def by_run(rows):
    """{(seed, hit at the end of the fresh run): rows} of restarts.csv or continued.csv."""
    return kit.groups(rows, lambda r: (r["seed"], r["hit_at_end"]))


def outcome_text(hit_at_end):
    return "hit" if hit_at_end == "1" else "no hit"


def committed(points, cross_feeds, high=0.9, low=0.1):
    """First saved step from which the 95% interval of the restart share stays at or above `high` for a run that
    ended as a hit (decided: cross-feeds), or at or below `low` for one that did not (decided: does not), so the
    decision is in the direction of the run's own outcome; None if never (as in figures/fig4.py)."""
    for i, (step, _, _) in enumerate(points):
        rest = [kit.wilson(k, n) for _, k, n in points[i:]]
        if (all(lo >= high for _, lo, _ in rest) if cross_feeds else all(hi <= low for _, _, hi in rest)):
            return step
    return None


def summary(folder):
    """summary.txt: fresh hit rate; restart hits by saved step and when each run was decided; continued runs; the
    recorded data, for the paper's conditions."""
    settings = kit.saved_settings(sys.modules[__name__], folder)
    fresh, rest, continued = read_results(folder)
    hits = sum(int(r["hit"]) for r in fresh)
    lines = [f"{settings['restart']['name']}: {hits} of {len(fresh)} fresh runs are hits "
             f"({kit.pct(hits, len(fresh))})",
             "", "Restarts: hits among the restarts from each saved step (k of n); decided = first step from which "
             "the interval stays above 0.9 (hits) or below 0.1 (non-hits)"]
    for (seed, hit_at_end), group in by_run(rest).items():
        pts = sorted((int(r["step"]), int(r["k"]), int(r["n"])) for r in group)
        decided = committed(pts, hit_at_end == "1")
        lines.append(f"  seed {seed} ({outcome_text(hit_at_end)}): " + ", ".join(f"{s}: {k}/{n}" for s, k, n in pts)
                     + f"; decided at {decided if decided is not None else 'no step'}")
    lines += ["", "Continued runs: hit at each length"]
    for (seed, hit_at_end), group in by_run(continued).items():
        lines.append(f"  seed {seed} ({outcome_text(hit_at_end)}): " +
                     ", ".join(f"{r['length']}: {r['hit']}" for r in sorted(group, key=lambda r: int(r["length"]))))
    if is_paper_condition(settings):
        lines += ["", compare_recorded(settings["restart"]["name"], fresh, rest, continued)]
    return "\n".join(lines) + "\n"


def is_paper_condition(settings):
    """True if the settings are one of the paper's conditions, unchanged (the recorded data then apply)."""
    name = settings["restart"]["name"]
    if name not in PRESETS:
        return False
    paper = kit.merged(DEFAULTS, PRESETS[name]["settings"])
    return (vector_points(settings)[0][1] == vector_points(paper)[0][1] and options(settings) == options(paper)
            and int(settings["restart"]["seed_index"]) == int(paper["restart"]["seed_index"]))


def compare_recorded(name, fresh, rest, continued):
    """Fresh runs, restart counts and continued runs of a condition against data/path_*.csv."""
    def recorded(file, keys, value):
        return {tuple(r[k] for k in keys): r[value] for r in kit.read_csv(os.path.join(kit.DATA, file))
                if r["condition"] == name}
    f = recorded("path_fresh.csv", ("seed",), "hit")
    r = recorded("path_restarts.csv", ("seed", "step"), "k")
    c = recorded("path_continued.csv", ("seed", "length"), "hit")
    return ("Recorded data (data/path_*.csv): identical "
            f"{sum(f.get((x['seed'],)) == x['hit'] for x in fresh)} of {len(fresh)} fresh runs, "
            f"{sum(r.get((x['seed'], x['step'])) == x['k'] for x in rest)} of {len(rest)} restart counts, "
            f"{sum(c.get((x['seed'], x['length'])) == x['hit'] for x in continued)} of {len(continued)} continued runs")


def plots(folder):
    """[(title, Figure)]: restart share by saved step (Fig. 4); hit of each continued run at each length."""
    fresh, rest, continued = read_results(folder)
    fig, (ax,) = kit.figure()
    for (seed, hit_at_end), group in by_run(rest).items():
        pts = sorted((int(r["step"]), int(r["k"]) / int(r["n"])) for r in group)
        ax.plot(*zip(*pts), marker="o", markersize=4, linewidth=1.5, alpha=0.8,
                color=kit.COLORS[0] if hit_at_end == "1" else kit.COLORS[1])
    ax.axhline(np.mean([int(r["hit"]) for r in fresh]), color=kit.MUTED, linestyle="--", linewidth=1)
    ax.plot([], [], color=kit.COLORS[0], label="restarted from a hit")
    ax.plot([], [], color=kit.COLORS[1], label="restarted from a non-hit")
    ax.plot([], [], color=kit.MUTED, linestyle="--", label="fresh runs")
    ax.set_xlabel("Step the restart began from")
    ax.set_ylabel("Share of restarts that are hits")
    ax.set_ylim(-0.03, 1.03)
    ax.legend(frameon=False, fontsize=7)
    ax.set_title("Restarts from saved states", fontsize=10, loc="left")
    out = [("Restarts", fig)]
    if continued:
        runs = list(kit.groups(continued, lambda r: (r["hit_at_end"], r["seed"])).items())
        lengths = sorted({int(r["length"]) for r in continued})

        def hit_at(group, length):
            return next((int(r["hit"]) for r in group if int(r["length"]) == length), np.nan)
        grid = np.array([[hit_at(group, L) for L in lengths] for _, group in runs])
        fig, (ax,) = kit.figure(height=max(2.5, 0.22 * len(runs) + 1))
        from matplotlib.colors import ListedColormap
        ax.imshow(grid, aspect="auto", cmap=ListedColormap(["#eeeeee", kit.COLORS[0]]), vmin=0, vmax=1)
        ax.set_xticks(range(len(lengths)), lengths)
        ax.set_yticks(range(len(runs)), [f"{seed} ({outcome_text(o)})" for (o, seed), _ in runs], fontsize=7)
        ax.grid(False)
        ax.set_xlabel("Length of run (blue: hit)")
        ax.set_title("Continued runs", fontsize=10, loc="left")
        out.append(("Continued runs", fig))
    return out


if __name__ == "__main__":
    kit.main(sys.modules[__name__])
