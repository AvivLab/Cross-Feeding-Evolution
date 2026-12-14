"""Event order: does the order of death and reproduction within a time step change the outcome? (Extended Data
Table 3)

Every parameter vector is run in up to three arms: as in the paper (death before reproduction), with reproduction
before death (same seed), and with new seeds (seed + shift; the baseline for how often outcomes change by chance).
The summary compares each arm's hits with the first arm's: hit rates and the exact McNemar test on the runs whose
outcome changed. With the paper's settings it also compares every run with data/order_test.csv.

    python tools/event_order.py preset table3_Y10 --to my.json
    python tools/event_order.py run my.json --out results/event_order
"""
# AI-WRITTEN (Claude Code, 2026-12), new, for the desktop app.
import os
import sys

import toolkit as kit

NAME = "event_order"
TITLE = "Event order"
QUESTION = "Does reproducing before dying, instead of dying before reproducing, change which runs cross-feed?"
ARMS = {"death_first": "Death, then reproduction", "reproduction_first": "Reproduction, then death",
        "new_seeds": "Death first, new seeds"}               # the arms of experiments.jobs_order
SEED_SHIFT = 7_777_777                                       # the paper's seed shift for new seeds (jobs_order)
DEFAULTS = {"simulations": dict(kit.SIMULATIONS, variant="e", Y="10.0", first=1000, count=500),
            "arms": {"death_first": True, "reproduction_first": True, "new_seeds": True, "seed_shift": SEED_SHIFT},
            "scoring": dict(kit.SCORING)}
SOURCES = list(kit.SOURCES)
FORM = [("Simulations", "simulations"),
        ("Arms", [("arms.death_first", ARMS["death_first"], "bool",
                   "each step: deaths, then births (the model's order)"),
                  ("arms.reproduction_first", ARMS["reproduction_first"], "bool",
                   "each step: births, then deaths; the same seeds"),
                  ("arms.new_seeds", ARMS["new_seeds"], "bool",
                   "deaths, then births, each seed + the shift below: how much runs differ by chance alone"),
                  ("arms.seed_shift", "Seed shift for new seeds", "int", "added to every seed")]),
        ("Scoring", "scoring")]
PRESETS = {
    "table3_Y10": {"name": "Energy-graded model at Y = 10: 500 runs in three event orders (1500 runs)",
                  "label": "Extended Data Table 3, Y = 10: runs 1000-1499 of block 0, three arms (1500 runs)",
                   "settings": {"simulations": {"variant": "e", "Y": "10.0", "blocks": "0", "first": 1000,
                                                "count": 500}}},
    "table3_Y1": {"name": "Energy-graded model at Y = 1: 500 runs in three event orders (1500 runs)",
                 "label": "Extended Data Table 3, Y = 1 (1500 runs)",
                  "settings": {"simulations": {"variant": "e", "Y": "1.0", "blocks": "0", "first": 1000,
                                               "count": 500}}},
}


def jobs(settings):
    """scored_run jobs: every point in each ticked arm, in the order of ARMS."""
    arms, scoring = settings["arms"], kit.scoring_args(settings)
    out = []
    for labels, p, seed in kit.points(settings["simulations"]):
        if seed is None:
            raise SystemExit("event order needs each run's seed: the file gives none")
        for arm in ARMS:
            if arms[arm]:
                shift = int(arms["seed_shift"]) if arm == "new_seeds" else 0
                out.append(({**labels, "arm": arm}, p, seed + shift, scoring,
                            {"reproduction_first": arm == "reproduction_first"}))
    if not out:
        raise SystemExit("no arm is ticked")
    return out


def run(settings, out, workers):
    """Simulate and score every point in each arm: runs.csv."""
    kit.write_csv(os.path.join(out, "runs.csv"), kit.scored(jobs(settings), workers))


def summary(folder):
    """summary.txt: hit rate of each arm and McNemar tests against the first; the recorded runs, if they apply."""
    settings = kit.saved_settings(sys.modules[__name__], folder)
    rows = kit.read_csv(os.path.join(folder, "runs.csv"))
    lines = ["Hit rate per arm, with 95% interval; McNemar test against the first arm on the runs whose outcome "
             "changed"]
    for name, group in kit.groups(rows).items():
        lines += [name] + arm_lines(group)
    if kit.is_paper_design(settings) and settings["simulations"]["source"] == "sampled":
        lines += ["", compare_recorded(settings, rows)]
    return "\n".join(lines) + "\n"


def arm_lines(group):
    """For one condition: each arm's hit rate, and for the later arms the runs that lost or gained a hit against the
    first arm, with the McNemar test."""
    hit = {arm: {r["run"]: kit.true(r["hit"]) for r in g} for arm, g in kit.groups(group, lambda r: r["arm"]).items()}
    first = next(iter(hit))
    lines = []
    for arm, h in hit.items():
        line = f"  {ARMS[arm]:<34}{kit.pct(sum(h.values()), len(h))}"
        if arm != first:
            lost = sum(hit[first][run] and not h[run] for run in h)
            gained = sum(h[run] and not hit[first][run] for run in h)
            line += f"  lost {lost}, gained {gained}, p = {kit.mcnemar(lost, gained):.2f}"
        lines.append(line)
    return lines


def compare_recorded(settings, rows):
    """Every run of the energy-graded model with N0 = 100 and the paper's seed shift against data/order_test.csv."""
    recorded = kit.recorded_rows("order_test.csv", ("Y", "arm", "run"))
    shift = settings["arms"]["seed_shift"]
    candidates = [r for r in rows if r["variant"] == "e" and r["N0"] == "100" and int(shift) == SEED_SHIFT]
    pairs = kit.with_recorded(candidates, recorded, lambda r: (kit.grid_y(r["Y"]), r["arm"], r["run"]))
    if not pairs:
        return "Recorded data: none for these runs (recorded: runs 1000-1499 of block 0, Y = 1 and 10)"
    same = sum(same_as_recorded(r, rec) for r, rec in pairs)
    return (f"Recorded data (data/order_test.csv): extinction, N, S, P_nr and hit identical in {same} of "
            f"{len(pairs)} runs")


def same_as_recorded(row, recorded):
    """True if a run repeats its recorded one: extinction and hit, and unless extinct N, S and P_nr where the recorded
    file has a value and the run has one."""
    if row["extinct"] != recorded["extinct"] or row["hit"] != recorded["hit"]:
        return False
    return kit.true(row["extinct"]) or all(float(row[k]) == float(recorded[k]) for k in ("N", "S", "P_nr")
                                            if recorded[k] and row[k] not in ("", "nan"))


def plots(folder):
    """[(title, Figure)]: hit rate of each arm by Y."""
    rows = kit.read_csv(os.path.join(folder, "runs.csv"))
    fig, (ax,) = kit.figure()
    series = {ARMS[arm]: kit.hit_counts(group, "Y") for arm, group in kit.groups(rows, lambda r: r["arm"]).items()}
    kit.rate_plot(ax, series, "Y", log_x=True)
    ax.set_title("Hit rate in each arm", fontsize=10, loc="left")
    return [("Hit rate per arm", fig)]


if __name__ == "__main__":
    kit.main(sys.modules[__name__])
