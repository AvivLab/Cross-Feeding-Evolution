"""Extended Data Fig. 7: does cross-feeding last? Randomly drawn simulations of the main set, continued to 10,000 steps.

    python simulation/continued_runs.py --condition graded_Y10 --out results/persistence_Y10.csv

Per condition, 300 hits and 100 simulations that were neither hits nor extinct at step 1000, each with its own
parameter vector and its own seed. One CSV row per simulation and length: hit, N, S, P_nr and mean A.

    python simulation/continued_runs.py --condition graded_Y10 --exchange --out results/exchange_Y10.csv

The first 100 of those hits again, at steps 1000 and 10,000: the exchange X of the run and the median X of 10 of its
drift runs, whether or not it is still a hit (data/persistence_exchange.csv, Extended Data Fig. 7b). It shows whether
a run stops being a hit because its exchange falls or because drift alone comes to give as much.

Drawing (random seed 0): hits from data/rerun_success.csv, set `revision` (null model: `revision_null_N0_1000`).
That is every hit of the main set, except at Y = 3.16 and 10, where it is the first 5000; parameter vectors are
independent between simulations, so these are a random sample too. Non-hits: the 100,000 simulations in random
order, each repeated to step 1000, until 100 qualify.

A simulation continued past step 1000 is the same seed run for longer. It is run once and scored at each length
from the states saved on the way, which gives the same scores as separate runs of each length. The app's
persistence tool (tools/persistence.py) continues any runs the same way.
"""
import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from experiments import BLOCK, draw_params, run_seed
from model import metabolize, simulate
from scoring import N_MIN, P_MIN, R, S_MIN, drift_exchange, drift_path, exchange_percent, percentile, score
from scoring import specialization

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
LENGTHS = (1000, 2000, 3000, 5000, 10000)
N_HITS, N_OTHERS = 300, 100
EXCHANGE_HITS, EXCHANGE_DRIFT = 100, 10   # --exchange: hits looked at, and drift runs of each
N_SIMULATIONS = 100_000               # simulations per condition in the main set
CONDITIONS = {                        # name: (variant, Y, N0, set in rerun_success.csv)
    "graded_Y0.316": ("e", 10 ** -0.5, 100, "revision"),
    "graded_Y3.16": ("e", 10 ** 0.5, 100, "revision"),
    "graded_Y10": ("e", 10.0, 100, "revision"),
    "null_Y1": ("a", 1.0, 1000, "revision_null_N0_1000"),
}
COLUMNS = ["condition", "variant", "Y", "N0", "run", "seed", "hit_at_1000", "length", "hit", "N", "S", "P_nr", "mean_A"]


def main_run(condition, run):
    """(Params, seed) of simulation `run` (1000 x block + position) of the condition's main set."""
    variant, Y, N0, _ = CONDITIONS[condition]
    b, r = divmod(run, BLOCK)
    return draw_params(variant, Y, r + 1, b, N0=N0)[r], run_seed(b, r)


def score_lengths(p, seed, lengths=LENGTHS, n_min=N_MIN, s_min=S_MIN, p_min=P_MIN, r=R):
    """[{"length", "hit", "N", "S", "P_nr", "mean_A"}]: the run scored at each length, as scoring.score does.

    The states saved at the start and end of step L give that step's throughputs and the final population. The
    drift runs replay the run's events from step 0, so one drift run passes through every length."""
    states = simulate(replace(p, steps=max(lengths)), seed,
                      save_at=[s for L in lengths for s in (L - 1, L)]).states
    rows, last = [], {}
    for L in lengths:
        row = {"length": L, "hit": False, "N": 0, "S": float("nan"), "P_nr": float("nan"), "mean_A": float("nan")}
        rows.append(row)
        if L not in states:                                         # died out
            continue
        before, A = states[L - 1], states[L].A
        pools = (before.m1 + p.inflow, before.m2)
        task_a, task_b, _, _ = metabolize(before.A, *pools)
        row.update(N=len(A), S=specialization(task_a, task_b), mean_A=float(A.mean()))
        if row["N"] > n_min and row["S"] > s_min:
            last[L - 1] = (row, pools, exchange_percent(task_a, task_b), [])
    if last:
        events = states[max(last) + 1].events
        for drift_seed in range(r):
            for step, A in enumerate(drift_path(p, events, drift_seed)):
                if step in last:
                    last[step][3].append(drift_exchange(A, last[step][1]))
        for row, _, observed, null in last.values():
            row["P_nr"] = percentile(observed, null)
            row["hit"] = row["P_nr"] > p_min
    return rows


def at_1000(job):
    """job (condition, run): (hit, has cells) at step 1000."""
    p, seed = main_run(*job)
    s = score(p, simulate(p, seed))
    return s["hit"], s["N"] > 0


def continue_run(job):
    """job (condition, run, hit at step 1000): the run's CSV rows."""
    condition, run, hit = job
    p, seed = main_run(condition, run)
    rows = score_lengths(p, seed)
    assert rows[0]["hit"] == bool(hit), f"{condition} run {run}: not scored as recorded at step 1000"
    variant, Y, N0, _ = CONDITIONS[condition]
    return [{"condition": condition, "variant": variant, "Y": Y, "N0": N0, "run": run, "seed": seed, "hit_at_1000": hit,
             **r, "hit": int(r["hit"])} for r in rows]


def exchange_run(job):
    """job (condition, run, hit at step 1000): one row per step 1000 and 10,000 with X and the drift runs' median X."""
    condition, run, _ = job
    p, seed = main_run(condition, run)
    ends = (LENGTHS[0], LENGTHS[-1])
    states = simulate(replace(p, steps=ends[-1]), seed, save_at=[s for L in ends for s in (L - 1, L)]).states
    if ends[-1] not in states:                                      # died out
        return []
    X, pools = {}, {}
    for L in ends:
        before = states[L - 1]
        pools[L - 1] = (before.m1 + p.inflow, before.m2)
        task_a, task_b, _, _ = metabolize(before.A, *pools[L - 1])
        X[L] = exchange_percent(task_a, task_b)
    drift = {L: [] for L in ends}
    for drift_seed in range(EXCHANGE_DRIFT):
        for step, A in enumerate(drift_path(p, states[ends[-1]].events, drift_seed)):
            if step in pools:
                drift[step + 1].append(drift_exchange(A, pools[step]))
    return [{"condition": condition, "run": run, "length": L, "X": X[L], "X_drift": float(np.nanmedian(drift[L]))}
            for L in ends]


def cells(row):
    """A row as data/ writes it: floats to six digits, NaN as an empty cell."""
    return {k: ("" if np.isnan(v) else f"{v:.6g}") if isinstance(v, float) and k != "Y" else v for k, v in row.items()}


def draw(condition, pool, n_hits=N_HITS, n_others=N_OTHERS):
    """[(condition, run, hit at step 1000)]: the sampled hits, then the sampled non-hits."""
    variant, Y, _, source = CONDITIONS[condition]
    with open(os.path.join(DATA, "rerun_success.csv"), newline="") as f:
        hits = sorted(int(r["run"]) for r in csv.DictReader(f)
                      if r["set"] == source and r["variant"] == variant and abs(float(r["Y"]) / Y - 1) < 1e-9)
    rng = np.random.default_rng(0)
    chosen = [(condition, int(run), 1) for run in rng.choice(hits, size=n_hits, replace=False)]
    others, order, batch = [], rng.permutation(N_SIMULATIONS), 100
    for i in range(0, N_SIMULATIONS, batch):
        if len(others) >= n_others:
            break
        runs = [int(run) for run in order[i:i + batch]]
        for run, (hit, cells) in zip(runs, pool.map(at_1000, [(condition, run) for run in runs])):
            if cells and not hit:
                others.append((condition, run, 0))
    return chosen + others[:n_others]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--condition", required=True, choices=list(CONDITIONS))
    ap.add_argument("--hits", type=int, default=N_HITS)
    ap.add_argument("--others", type=int, default=N_OTHERS)
    ap.add_argument("--exchange", action="store_true", help="X against drift at steps 1000 and 10,000 instead")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool, open(a.out, "w", newline="") as f:
        one, columns, others = continue_run, COLUMNS, a.others
        if a.exchange:
            one, columns, others = exchange_run, ["condition", "run", "length", "X", "X_drift"], 0
        chosen = draw(a.condition, pool, a.hits, others)
        if a.exchange:
            chosen = chosen[:EXCHANGE_HITS]
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for rows in pool.map(one, chosen):
            writer.writerows(map(cells, rows))
            f.flush()
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
