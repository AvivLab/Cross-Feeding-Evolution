"""Hit rates: how often does cross-feeding arise? (Fig. 3a, b; Extended Data Table 4)

Runs simulations of one model variant and scores each one. The summary gives, for each Y, the percentage that are
hits with its 95% interval, and how many pass each test in turn (survived, persistence, specialization, exchange).
With the paper's settings it also compares the hits of every block with the recorded ones (data/hit_counts.csv).

    python tools/hit_rates.py preset fig3a_block0 --to my.json
    python tools/hit_rates.py run my.json --out results/hit_rates
"""
import os
import sys

import toolkit as kit

NAME = "hit_rates"
TITLE = "Hit rates"
QUESTION = "How often does cross-feeding arise in a model variant, and how does that depend on Y?"
DEFAULTS = {"simulations": dict(kit.SIMULATIONS, variant="e", Y="1.0", count=1000), "scoring": dict(kit.SCORING)}
SOURCES = list(kit.SOURCES)
FORM = [("Simulations", "simulations"), ("Scoring", "scoring")]
FIG3B_Y = f"{10 ** -0.5!r}, 1.0, {10 ** 0.5!r}, 10.0"     # Fig. 3b's four values of Y
PRESETS = {
    "fig3a_block0": {"name": "Energy-graded model at 11 values of Y, one block (11,000 runs, about 10 min)",
                    "label": "Fig. 3a, first block: energy-graded model at all 11 Y (11,000 runs, about 10 min)",
                     "settings": {"simulations": {"variant": "e", "Y": "grid", "blocks": "0"}}},
    "fig3a_null": {"name": "Null model started with 1000 organisms, one block (1000 runs)",
                  "label": "Fig. 3a null baseline, N0 = 1000, first block (1000 runs)",
                   "settings": {"simulations": {"variant": "a", "Y": "1.0", "blocks": "0", "N0": 1000}}},
    # Fig. 3a in full and Fig. 3b: one preset per model variant (a run takes one variant)
    **{f"fig3a_full_{v}": {"name": f"{name[:1].upper()}{name[1:]} at 11 values of Y, 100 blocks (1.1 million runs, "
                                    f"days)",
                          "label": f"Fig. 3a in full, {name}: 11 Y, 100 blocks (1.1 million runs, days on a "
                                    f"workstation; the paper used a cluster)",
                           "settings": {"simulations": {"variant": v, "Y": "grid", "blocks": "0-99"}}}
       for v, name in (("e", "energy-graded model"), ("i", "hard-threshold model"))},
    # Fig. 3b's null line: started with 1000 organisms; outcomes do not depend on Y, so one Y
    "fig3b_a": {"name": "Null model started with 1000 organisms, 20 blocks (20,000 runs, over an hour)",
               "label": "Fig. 3b, a: Null model, N0 = 1000, one Y (outcomes do not depend on Y), blocks 0-19 (20,000 "
                         "runs, over an hour)",
                "settings": {"simulations": {"variant": "a", "Y": "1.0", "blocks": "0-19", "N0": 1000}}},
    **{f"fig3b_{v}": {"name": f"{kit.VARIANTS[v][0]} at four values of Y, 20 blocks (80,000 runs; cluster-sized)",
                     "label": f"Fig. 3b, {v}: {kit.VARIANTS[v][0]} at four Y, blocks 0-19 (80,000 runs; a cluster "
                               f"job)",
                      "settings": {"simulations": {"variant": v, "Y": FIG3B_Y, "blocks": "0-19"}}}
       for v in kit.VARIANTS if v != "a"},
    "table4_Y10": {"name": "Energy-graded model at Y = 10, one block (1000 runs)",
                  "label": "Extended Data Table 4, energy-graded model at Y = 10, first block (1000 runs)",
                   "settings": {"simulations": {"variant": "e", "Y": "10.0", "blocks": "0"}}},
}
TESTS = ("survived", "persistence", "specialization", "exchange")      # the tests in turn (Methods, Scoring)


def run(settings, out, workers):
    """Simulate and score every run: runs.csv."""
    scoring = kit.scoring_args(settings)
    jobs = [(labels, p, seed, scoring, {}) for labels, p, seed in kit.points(settings["simulations"])]
    kit.write_csv(os.path.join(out, "runs.csv"), kit.scored(jobs, workers))


def passed(rows, n_min, s_min):
    """Runs passing each test in turn (Extended Data Table 4): survived, persistence, specialization, hits."""
    alive = [r for r in rows if kit.survived(r)]
    persist = [r for r in alive if int(r["N"]) > n_min]
    special = [r for r in persist if float(r["S"]) > s_min]
    return len(alive), len(persist), len(special), kit.count_hits(rows)


def summary(folder):
    """summary.txt: hit rates and the tests passed in turn, by condition; the recorded hits, if they apply."""
    settings = kit.saved_settings(sys.modules[__name__], folder)
    rows = kit.read_csv(os.path.join(folder, "runs.csv"))
    n_min, s_min, _, _ = kit.scoring_args(settings)
    lines = ["Percentage of runs that are hits, with 95% interval; runs passing each test in turn",
             f"{'condition':<34}{'runs':>8}{'survived':>10}{'persist.':>10}{'special.':>10}{'hits':>8}  hit rate"]
    for name, group in kit.groups(rows).items():
        alive, persist, special, hits = passed(group, n_min, s_min)
        lines.append(f"{name:<34}{len(group):>8}{alive:>10}{persist:>10}{special:>10}{hits:>8}  "
                     f"{kit.pct(hits, len(group))}")
    paper = kit.is_paper_design(settings)
    if paper and settings["simulations"]["source"] == "sampled":
        lines += [""] + compare_recorded(settings, rows)
    elif not paper:
        lines += ["", "Changed ranges, inflow, run length or scoring: no recorded data to compare with."]
    return "\n".join(lines) + "\n"


def compare_recorded(settings, rows):
    """Hits of each block against data/hit_counts.csv (whole blocks only); the first 20 that differ."""
    found = kit.block_hits(rows, "N0", kit.recorded_rows("hit_counts.csv", ("variant", "Y", "N0", "block")))
    if not kit.whole_blocks(settings["simulations"]):
        return ["Recorded data: recorded blocks are 1000 runs; run whole blocks (first 0, count 1000) to compare "
                "with data/hit_counts.csv"]
    if not found:
        return ["Recorded data: none for these conditions in data/hit_counts.csv"]
    same = sum(k == recorded for _, k, recorded in found)
    differ = [f"  differs: {key}: {k} here, {recorded} recorded" for key, k, recorded in found if k != recorded]
    return [f"Recorded data (data/hit_counts.csv): hits identical in {same} of {len(found)} blocks"] + differ[:20]


def plots(folder):
    """[(title, Figure)]: hit rate by Y (Fig. 3a, b); runs passing each test in turn."""
    settings = kit.saved_settings(sys.modules[__name__], folder)
    rows = kit.read_csv(os.path.join(folder, "runs.csv"))
    n_min, s_min, _, _ = kit.scoring_args(settings)
    by = kit.groups(rows, lambda r: f"{r['variant']}, N0 = {r['N0']}")
    fig, (ax,) = kit.figure()
    kit.rate_plot(ax, {name: kit.hit_counts(group, "Y") for name, group in by.items()},
                  "Y (Task B/Task A energy yield ratio)", log_x=True)
    ax.set_title("Hit rate", fontsize=10, loc="left")

    fig2, (ax2,) = kit.figure()
    conditions = list(kit.groups(rows, kit.short).items())
    for i, (name, group) in enumerate(conditions[:len(kit.COLORS)]):
        counts = passed(group, n_min, s_min)
        ax2.plot(range(5), [100.0] + [100 * c / len(group) for c in counts], marker="o", linewidth=2,
                 color=kit.COLORS[i], label=name)
    ax2.set_xticks(range(5), ["all", *TESTS])
    ax2.set_yscale("log")
    ax2.set_ylabel("Percentage of runs")
    more = f"; first {len(kit.COLORS)} conditions" if len(conditions) > len(kit.COLORS) else ""
    ax2.set_title("Runs passing each test in turn" + more, fontsize=10, loc="left")
    ax2.legend(frameon=False, fontsize=7)
    return [("Hit rate by Y", fig), ("Tests passed in turn", fig2)]


if __name__ == "__main__":
    kit.main(sys.modules[__name__])
