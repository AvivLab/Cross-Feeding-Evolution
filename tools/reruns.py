"""Re-runs: is a hit a property of its parameters, or of its seed? (Fig. 3c; Extended Data Fig. 2)

Each point (a parameter vector) is run again with new seeds; the re-hit count is how many of those runs are hits.
Points can be
    the hits of the paper's sampled design (the design is run first, then its hits are re-run; "hits only" off
        re-runs every run),
    chosen runs, one typed parameter vector, or
    runs from a file: the paper's hit lists (data/rerun_success.csv, data/block0_hits.csv) or a tool's results.
Seed of re-run t of point h: base + 10,007 h + 7919 t, where points are numbered in order of run within each
variant and Y; with the paper's base (900,000,001) and every hit listed, these are the paper's re-runs
(experiments.jobs_rerun). "Check the original" runs each point once more with its own seed, which must repeat its
first outcome.

    python tools/reruns.py preset fig3c_Y1_first100 --to my.json
    python tools/reruns.py run my.json --out results/reruns
"""
# AI-WRITTEN (Claude Code, 2026-12), new, for the desktop app.
import os
import sys

import numpy as np

import toolkit as kit
from experiments import N_RERUNS, RERUN_BASE, STRIDE_X, STRIDE_Y
from stats import Z95

NAME = "reruns"
TITLE = "Re-runs"
QUESTION = "Does a hit cross-feed again when its parameters are run with new seeds?"
DEFAULTS = {"simulations": dict(kit.SIMULATIONS, source="file", file="data/rerun_success.csv", where="set=revision",
                                variant="e", Y="1.0", count=1000),
            "reruns": {"n": N_RERUNS, "seed_base": RERUN_BASE, "max_points": 100, "check_original": False},
            "scoring": dict(kit.SCORING)}
SOURCES = list(kit.SOURCES)
FORM = [("Points", "simulations"),
        ("Re-runs", [("reruns.n", "Re-runs per point", "int", "each point run again with this many new seeds"),
                     ("reruns.seed_base", "Seed base", "int",
                      f"re-run t of point h has seed base + {STRIDE_X} h + {STRIDE_Y} t (h and t count from 0; "
                      "points in order of run for each variant and Y)"),
                     ("reruns.max_points", "At most this many points", "int",
                      "per variant and Y, the first in order of run; 0 = all"),
                     ("reruns.check_original", "Check the original", "bool",
                      "run each point with its own seed as well")]),
        ("Scoring", "scoring")]
PAPER_HITS = dict(source="file", file="data/rerun_success.csv", where="set=revision")
PRESETS = {
    "fig3c_Y1_first100": {"name": "Re-run 100 recorded hits, energy-graded model at Y = 1 (2000 runs, a few minutes)",
                         "label": "Fig. 3c, energy-graded model at Y = 1: the first 100 of the paper's 10,227 hits, "
                                   "20 re-runs each (2000 runs, a few minutes)",
                          "settings": {"simulations": dict(PAPER_HITS, variant="e", Y="1.0"),
                                       "reruns": {"max_points": 100}}},
    "fig3c_block0_Y10": {"name": "Re-run the 297 hits of block 0, energy-graded model at Y = 10 (5940 runs)",
                        "label": "Fig. 3c, energy-graded model at Y = 10: the 297 hits of block 0 (5940 runs)",
                         "settings": {"simulations": dict(source="file", file="data/block0_hits.csv", where="",
                                                          variant="e", Y="10.0"), "reruns": {"max_points": 0}}},
    "fig3c_null": {"name": "Re-run all 3000 recorded hits of the null model started with 1000 organisms (60,000 runs, "
                           "hours)",
                  "label": "Fig. 3c null baseline: all 3000 hits of the N0 = 1000 null model (60,000 runs, hours)",
                   "settings": {"simulations": dict(source="file", file="data/rerun_success.csv",
                                                    where="set=revision_null_N0_1000", variant="a", Y="1.0", N0=1000),
                                "reruns": {"max_points": 0}}},
    "fig3c_graded": {"name": "Re-run all 36,303 recorded energy-graded hits at 11 values of Y (726,060 runs; "
                             "cluster-sized)",
                    "label": "Fig. 3c and Extended Data Fig. 2 in full: all 36,303 energy-graded hits at 11 Y "
                              "(726,060 runs; a cluster job)",
                     "settings": {"simulations": dict(PAPER_HITS, variant="e", Y="grid"), "reruns": {"max_points": 0}}},
    "sampled_block0": {"name": "Simulate a block, then re-run its hits (hard-threshold model at Y = 0.1)",
                      "label": "Any variant and Y: run a block of the design, then re-run its hits (example: "
                                "hard-threshold model at Y = 0.1)",
                       "settings": {"simulations": {"source": "sampled", "variant": "i", "Y": "0.1", "blocks": "0"},
                                    "reruns": {"max_points": 0}}},
}


def run(settings, out, workers):
    """Re-run every point with new seeds: points.csv, reruns.csv (and design.csv when the design is run first)."""
    sim, rr, scoring = settings["simulations"], settings["reruns"], kit.scoring_args(settings)
    pts = kit.points(sim)
    first = {}                               # (variant, Y, run): hit in the design run
    if sim["source"] == "sampled":           # run the design, keep its hits
        design = kit.scored([(labels, p, seed, scoring, {}) for labels, p, seed in pts], workers, "runs of the design")
        kit.write_csv(os.path.join(out, "design.csv"), design)
        first = {(row["variant"], row["Y"], row["run"]): row["hit"] for row in design}
        pts = [x for x, row in zip(pts, design) if row["hit"] or not sim["hits_only"]]
    points = numbered(pts, int(rr["max_points"]))
    jobs = []
    for h, labels, p, _ in points:
        for t in range(int(rr["n"])):          # seed as experiments.rerun_seed(h, t), with the base given
            jobs.append(({**labels, "h": h, "trial": t}, p, int(rr["seed_base"]) + h * STRIDE_X + t * STRIDE_Y,
                         scoring, {}))
    if rr["check_original"]:
        jobs += [({**labels, "h": h, "trial": "original"}, p, seed, scoring, {}) for h, labels, p, seed in points
                 if seed is not None]
    rows = kit.run_parallel(kit.scored_run, jobs, workers, "re-runs")
    point_rows = []
    for h, labels, p, seed in points:
        hit_first = first.get((labels["variant"], labels["Y"], labels["run"]), "")
        point_rows.append({"h": h, **kit.described(labels, p, seed), "first_hit": hit_first})
    kit.write_csv(os.path.join(out, "points.csv"), point_rows)
    kit.write_csv(os.path.join(out, "reruns.csv"), [{**labels, "seed": row["seed"], **kit.outcome(row)}
                                                    for (labels, *_), row in zip(jobs, rows)])


def numbered(pts, limit):
    """[(h, labels, Params, seed)]: points numbered h in order of run within each variant and Y (rows of a file
    with parameter columns keep the file's order); the first `limit` of each (0: all)."""
    out = []
    for group in kit.groups(pts, lambda x: (x[0]["variant"], x[0]["Y"])).values():
        if all(isinstance(labels["run"], int) for labels, _, _ in group):
            group = sorted(group, key=lambda x: x[0]["run"])
        out += [(h, labels, p, seed) for h, (labels, p, seed) in enumerate(group[:limit or None])]
    return out


def rehits(folder):
    """{(variant, Y, N0): {run: (re-hits, re-runs)}} and {(variant, Y, N0, run): original hit} from reruns.csv."""
    counts, original = {}, {}
    for r in kit.read_csv(os.path.join(folder, "reruns.csv")):
        key = (r["variant"], float(r["Y"]), r["N0"])
        if r["trial"] == "original":
            original[(*key, r["run"])] = kit.true(r["hit"])
            continue
        k, n = counts.setdefault(key, {}).get(r["run"], (0, 0))
        counts[key][r["run"]] = (k + kit.true(r["hit"]), n + 1)
    return counts, original


def summary(folder):
    """summary.txt: re-hit rate by condition; the originals checked; the recorded re-hit counts, if they apply."""
    settings = kit.saved_settings(sys.modules[__name__], folder)
    counts, original = rehits(folder)
    lines = ["Re-hit rate: mean over points of the share of re-runs that are hits, with 95% interval",
             f"{'condition':<34}{'points':>7}{'re-hit rate':>24}{'none':>7}{'all':>6}"]
    for (v, Y, N0), runs in sorted(counts.items()):
        share = np.array([k / n for k, n in runs.values()])
        lines.append(f"{v}  Y = {Y:<8.4g} N0 = {N0:<10}{len(share):>7}{mean_with_interval(share):>24}"
                     f"{int(np.sum(share == 0)):>7}{int(np.sum(share == 1)):>6}")
    if original:
        lines += ["", f"Originals checked: {sum(original.values())} of {len(original)} are hits with their own seed"]
    paper = (int(settings["reruns"]["n"]) == N_RERUNS and int(settings["reruns"]["seed_base"]) == RERUN_BASE
             and kit.is_paper_design(settings))
    if paper:
        lines += ["", compare_recorded(counts)]
    return "\n".join(lines) + "\n"


def mean_with_interval(share):
    """'m% [low, high]': the mean share, with its normal 95% interval over points, kept within 0-100%."""
    mean = share.mean()
    half = Z95 * share.std(ddof=1) / np.sqrt(len(share)) if len(share) > 1 else float("nan")
    return f"{100 * mean:.1f}% [{max(0, 100 * (mean - half)):.1f}, {min(100, 100 * (mean + half)):.1f}]"


def compare_recorded(counts):
    """Re-hit counts of the points against data/rerun_success.csv."""
    recorded = kit.recorded_rehits()
    pairs = []                                          # (re-hits here, re-hits recorded)
    for (v, Y, N0), runs in counts.items():
        for run, (k, _) in runs.items():
            key = (v, kit.grid_y(Y), N0, run)
            if key in recorded:
                pairs.append((k, recorded[key]))
    if not pairs:
        return "Recorded data: none for these points"
    same = sum(a == b for a, b in pairs)
    return f"Recorded data (data/rerun_success.csv): re-hit counts identical for {same} of {len(pairs)} points"


def plots(folder):
    """[(title, Figure)]: distribution of re-hits (Extended Data Fig. 2); re-hit rate by Y (Fig. 3c) when there are
    several Y; re-hit share against each parameter."""
    counts, _ = rehits(folder)
    out = []
    fig, (ax,) = kit.figure()
    for i, ((v, Y, N0), runs) in enumerate(sorted(counts.items())[:len(kit.COLORS)]):
        n = max(n for _, n in runs.values())
        k = np.array([k for k, _ in runs.values()])
        ax.plot(range(n + 1), [100 * np.mean(k == j) for j in range(n + 1)], marker="o", linewidth=2,
                color=kit.COLORS[i], label=f"{v}, Y = {Y:.3g}, N0 = {N0}")
    ax.set_xlabel("Re-runs that are hits")
    ax.set_ylabel("Percentage of points")
    ax.legend(frameon=False, fontsize=7)
    ax.set_title("Distribution of re-hits", fontsize=10, loc="left")
    out.append(("Distribution of re-hits", fig))

    if len({Y for _, Y, _ in counts}) > 1:
        fig, (ax,) = kit.figure()
        series = {}
        for (v, Y, N0), runs in counts.items():
            series.setdefault(f"{v}, N0 = {N0}", []).append((Y, sum(k for k, _ in runs.values()),
                                                              sum(n for _, n in runs.values())))
        kit.rate_plot(ax, series, "Y", log_x=True)
        ax.set_ylabel("Percentage of re-runs that are hits")
        ax.set_title("Re-hit rate by Y (interval over all re-runs)", fontsize=10, loc="left")
        out.append(("Re-hit rate by Y", fig))

    points = kit.read_csv(os.path.join(folder, "points.csv"))
    share = {(*key, run): k / n for key, runs in counts.items() for run, (k, n) in runs.items()}

    def point_key(row):
        return row["variant"], float(row["Y"]), row["N0"], row["run"]
    names = [c for c in kit.VECTOR if any(p[c] not in ("", "nan") for p in points)]
    from matplotlib.figure import Figure
    fig = Figure(figsize=(11, 5), layout="constrained")
    axes = fig.subplots(2, 5, sharey=True).ravel()
    for ax in axes[len(names):]:
        ax.set_visible(False)
    for ax, c in zip(axes, names):
        kit.style(ax)
        xy = [(float(p[c]), share[point_key(p)]) for p in points if p[c] not in ("", "nan") and point_key(p) in share]
        if xy:
            ax.scatter(*zip(*xy), s=16, color=kit.COLORS[0], alpha=0.6, linewidths=0)
        ax.set_xlabel(c, fontsize=9)
    for ax in (axes[0], axes[5]):
        ax.set_ylabel("Share of re-runs\nthat are hits")
    out.append(("Re-hit share against each parameter", fig))
    return out


if __name__ == "__main__":
    kit.main(sys.modules[__name__])
