"""Trait dynamics: how does the trait A spread within a population, and how does it change over a run?
(Extended Data Figs. 3 and 6)

For every run: the final traits (traits.npz) and the score. For the first few runs ("followed in detail"), also at
every time step: the distribution of A (histogram), the population size, the energy each task returns per unit of
capacity (Task A: M1 converted / sum of A; Task B: Y times M2 converted / sum of (1 - A)), and optionally the drift
percentile P_nr (slow: 100 drift runs at every step). These are in dynamics.npz. The per-step measures are those of
figures/ed_fig3.py, the final distributions those of figures/ed_fig7.py.

    python tools/trait_dynamics.py preset ed_fig3 --to my.json
    python tools/trait_dynamics.py run my.json --out results/trait_dynamics
"""
import os
import sys

import numpy as np

import toolkit as kit
from model import simulate
from scoring import drift_percentile_series, score

NAME = "trait_dynamics"
TITLE = "Trait dynamics"
QUESTION = "How is the trait A distributed within populations, and how does that distribution change over a run?"
ED_FIG3_RUNS = (       # Extended Data Fig. 3: three hits at each Y, as figures/ed_fig3.py draws them
    "e 0.1 50632; e 0.1 62943; e 0.1 84606; "
    "e 0.31622776601683794 1743; e 0.31622776601683794 4167; e 0.31622776601683794 7675; "
    "e 1.0 50893; e 1.0 65386; e 1.0 91261; "
    "e 3.1622776601683795 17333; e 3.1622776601683795 20107; e 3.1622776601683795 23319; "
    "e 10.0 4803; e 10.0 11448; e 10.0 13971")
DEFAULTS = {"simulations": dict(kit.SIMULATIONS, source="runs", runs=ED_FIG3_RUNS, Y="", count=1000),
            "detail": {"runs": 15, "bins": 25, "p_nr": True, "score": True}, "scoring": dict(kit.SCORING)}
SOURCES = list(kit.SOURCES)
FORM = [("Simulations", "simulations"),
        ("Detail", [("detail.runs", "Runs followed in detail", "int", "the first runs: A, N and returns at every step"),
                    ("detail.bins", "Bins of A", "int", "histogram of A between 0 and 1"),
                    ("detail.p_nr", "P_nr at every step (slow)", "bool", "for the runs followed in detail"),
                    ("detail.score", "Score every run", "bool", "off: traits only, faster")]),
        ("Scoring", "scoring")]
PRESETS = {
    "ed_fig3": {"name": "Fifteen energy-graded hits, followed at every step (a few minutes)",
               "label": "Extended Data Fig. 3: three energy-graded hits drawn at random at each Y from 0.1 to "
                         "10, every step (a few minutes)",
                "settings": {"simulations": {"source": "runs", "runs": ED_FIG3_RUNS},
                             "detail": {"runs": 15, "p_nr": True, "score": True}}},
    "ed_fig6_graded": {"name": "Energy-graded model at Y = 1, one block, final traits (1000 runs)",
                      "label": "Extended Data Fig. 6: energy-graded model, Y = 1, block 0, final traits (1000 runs)",
                       "settings": {"simulations": {"source": "sampled", "variant": "e", "Y": "1.0", "N0": 100},
                                    "detail": {"runs": 0, "p_nr": False, "score": False}}},
    "ed_fig6_null": {"name": "Null model started with 1000 organisms at Y = 1, one block, final traits",
                    "label": "Extended Data Fig. 6: null model started with 1000, Y = 1, block 0, final traits",
                     "settings": {"simulations": {"source": "sampled", "variant": "a", "Y": "1.0", "N0": 1000},
                                  "detail": {"runs": 0, "p_nr": False, "score": False}}},
}


def traits_of_run(job):
    """One simulation: (row, final A, series), the row with its score (scoring None: extinction and N only) and the
    mean and SD of A; series, for a run followed in detail, the per-step measures (else None)."""
    labels, p, seed, detailed, bins, p_nr, scoring = job
    result = simulate(p, seed, record=detailed)
    row = score(p, result, *scoring) if scoring is not None else {"extinct": result.extinct, "N": len(result.A)}
    A = result.A
    row.update(mean_A=float(A.mean()) if len(A) else "", sd_A=float(A.std()) if len(A) else "")
    if not detailed:
        return row, A, None
    edges = np.linspace(0, 1, bins + 1)
    history = [h["A"] for h in result.history]
    hist = np.array([np.histogram(a, edges)[0] / max(len(a), 1) for a in history])
    before = [np.full(p.N0, p.A0)] + history[:-1]     # the organisms that metabolize in each step
    with np.errstate(divide="ignore", invalid="ignore"):
        r_a = np.array([h["task_a"].sum() / a.sum() for h, a in zip(result.history, before)])
        r_b = np.array([p.Y * h["task_b"].sum() / (1 - a).sum() for h, a in zip(result.history, before)])
    series = {"hist": hist, "N": np.array([len(a) for a in history]), "r_a": r_a, "r_b": r_b}
    if p_nr:
        series["P_nr"] = np.array(drift_percentile_series(p, result), dtype=float)
    return row, A, series


def run(settings, out, workers):
    """Every run, the first detail.runs followed in detail: runs.csv, traits.npz, dynamics.npz."""
    d = settings["detail"]
    scoring = kit.scoring_args(settings) if d["score"] else None
    pts = kit.points(settings["simulations"])
    jobs = [(labels, p, seed, i < int(d["runs"]), int(d["bins"]), bool(d["p_nr"]), scoring)
            for i, (labels, p, seed) in enumerate(pts)]
    results = kit.run_parallel(traits_of_run, jobs, workers)
    kit.write_csv(os.path.join(out, "runs.csv"), [{**kit.described(labels, p, seed), **row,
                                                   "detailed": series is not None}
                                                  for (labels, p, seed), (row, _, series) in zip(pts, results)])
    np.savez_compressed(os.path.join(out, "traits.npz"), **{f"A_{i}": A for i, (_, A, _) in enumerate(results)})
    dynamics = {}                                      # {measure}_{run index}, for the runs followed in detail
    for i, (_, _, series) in enumerate(results):
        if series:
            for key, value in series.items():
                dynamics[f"{key}_{i}"] = value
    np.savez_compressed(os.path.join(out, "dynamics.npz"), **dynamics)


def summary(folder):
    """summary.txt: spread of A by condition, the runs followed in detail, and the recorded hits among the runs."""
    settings = kit.saved_settings(sys.modules[__name__], folder)
    rows = kit.read_csv(os.path.join(folder, "runs.csv"))
    n_min = kit.scoring_args(settings)[0]
    scored = "hit" in rows[0]
    lines = [f"Spread of A within populations that ended with more than {n_min} organisms",
             f"{'condition':<34}{'runs':>6}{'> ' + str(n_min):>7}{'median SD of A':>16}{'median mean A':>15}"
             + ("  hit rate" if scored else "")]
    for name, group in kit.groups(rows).items():
        big = [r for r in group if kit.survived(r, above=n_min)]
        line = f"{name:<34}{len(group):>6}{len(big):>7}"
        if big:
            line += (f"{np.median([float(r['sd_A']) for r in big]):>16.3f}"
                     f"{np.median([float(r['mean_A']) for r in big]):>15.3f}")
        else:
            line += f"{'':>31}"
        if scored:
            line += "  " + kit.pct(kit.count_hits(group), len(group))
        lines.append(line)
    detailed = [r for r in rows if kit.true(r["detailed"])]
    if detailed:
        lines += ["", "Runs followed in detail"] + [detail_line(r) for r in detailed]
    if scored and kit.is_paper_design(settings):
        recorded = kit.recorded_rehits()           # the paper's hits; those started with N0 = 100: set "revision"
        mine = [r for r in rows
                if r["N0"] == "100" and (r["variant"], kit.grid_y(r["Y"]), r["N0"], r["run"]) in recorded]
        if mine:
            lines += ["", f"Recorded hits (data/rerun_success.csv) among these runs: {len(mine)}; hits again here: "
                          f"{kit.count_hits(mine)}"]
    return "\n".join(lines) + "\n"


def detail_line(r):
    """One run followed in detail: its condition, run and final N; S, P_nr and hit if it was scored that far."""
    line = f"  {r['variant']}  Y = {float(r['Y']):<8.4g} run {r['run']:<7} final N {r['N']:>6}"
    if "hit" in r and r["S"] not in ("", "nan"):
        line += f"  S {float(r['S']):.3f}  P_nr {float(r['P_nr']):.0f}  hit {r['hit']}"
    return line


def plots(folder):
    """[(title, Figure)]: the runs followed in detail (Extended Data Fig. 3); final distributions of A (Extended Data
    Fig. 6)."""
    settings = kit.saved_settings(sys.modules[__name__], folder)
    rows = kit.read_csv(os.path.join(folder, "runs.csv"))
    out = []
    dynamics = np.load(os.path.join(folder, "dynamics.npz"))
    detailed = [i for i, r in enumerate(rows) if kit.true(r["detailed"])][:15]
    for k in range(0, len(detailed), 5):                # five runs to a figure
        title = "Runs followed in detail" + (f" ({k // 5 + 1})" if len(detailed) > 5 else "")
        out.append((title, detail_figure(rows, dynamics, detailed[k:k + 5])))
    traits = np.load(os.path.join(folder, "traits.npz"))
    n_min = kit.scoring_args(settings)[0]
    by = kit.groups([(i, r) for i, r in enumerate(rows) if kit.survived(r, above=n_min)], lambda ir: kit.short(ir[1]))
    if by:
        from matplotlib.colors import PowerNorm
        edges = np.linspace(-0.9, 0.9, 91)
        fig, axes = kit.figure(len(by), width=min(3.2 * len(by), 13), height=4.0)
        for ax, (name, group) in zip(axes, by.items()):
            finals = sorted((traits[f"A_{i}"] for i, _ in group), key=np.std)       # one row per run, by spread
            image = np.array([np.histogram(A - A.mean(), edges)[0] / len(A) for A in finals])
            ax.imshow(image, aspect="auto", origin="lower", extent=(edges[0], edges[-1], 0, len(finals)),
                      cmap="Blues", norm=PowerNorm(0.5, vmin=0, vmax=max(image.max(), 1e-9)))
            ax.set_title(name, fontsize=9, loc="left")
            ax.set_xlabel("A minus the run's mean A")
            ax.grid(False)
        axes[0].set_ylabel(f"Runs ending with N > {n_min}, by spread of A")
        out.append(("Final distribution of A within runs", fig))
    return out


def detail_figure(rows, dynamics, detailed):
    """One column per run followed in detail: histogram of A over time, N, return per capacity of each task, P_nr."""
    from matplotlib.colors import LinearSegmentedColormap, PowerNorm
    from matplotlib.figure import Figure
    ramp = LinearSegmentedColormap.from_list("A", ["#f3f8fe", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"])
    ramp.set_under("white")
    n_rows = 4 if f"P_nr_{detailed[0]}" in dynamics else 3
    fig = Figure(figsize=(min(2.3 * len(detailed), 14), 2.0 * n_rows), layout="constrained")
    grid = fig.subplots(n_rows, len(detailed), squeeze=False, sharex=True, height_ratios=[2] + [1] * (n_rows - 1))
    for j, i in enumerate(detailed):
        col, r = grid[:, j], rows[i]
        for ax in col:
            kit.style(ax)
        col[0].imshow(dynamics[f"hist_{i}"].T, origin="lower", aspect="auto",
                      extent=(0, len(dynamics[f"N_{i}"]), 0, 1), cmap=ramp, norm=PowerNorm(0.5, vmin=1e-9, vmax=1))
        col[0].set_title(f"{r['variant']}, Y = {float(r['Y']):.3g}, run {r['run']}", fontsize=8, loc="left")
        col[0].grid(False)
        col[1].plot(dynamics[f"N_{i}"], color=kit.INK, linewidth=1)
        col[1].set_yscale("log")
        col[2].plot(dynamics[f"r_a_{i}"], color=kit.COLORS[0], linewidth=1, label="Task A")
        col[2].plot(dynamics[f"r_b_{i}"], color=kit.COLORS[1], linewidth=1, label="Task B")
        col[2].set_yscale("log")
        if n_rows == 4:
            col[3].plot(dynamics[f"P_nr_{i}"], color=kit.INK, linewidth=1)
            col[3].axhline(95, color=kit.MUTED, linewidth=1, linestyle=":")
            col[3].set_ylim(0, 100)
        col[-1].set_xlabel("Time step")
    for ax, label in zip(grid[:, 0], ["Trait A", "N", "Return per\ncapacity", "P_nr"]):
        ax.set_ylabel(label)
    grid[2, 0].legend(frameon=False, fontsize=7)
    return fig


if __name__ == "__main__":
    kit.main(sys.modules[__name__])
