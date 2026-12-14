"""Compare simulation/model.py and simulation/scoring.py with the lab's full simulation package (MCCP_Enzymes),
which ran the paper's simulations. The full package is not part of this release; give its folder and the cluster's
job files.

    python tests/compare_with_full_code.py [N] --full PATH_TO_MCCP_Enzymes --jobs PATH_TO_JOB_FILES

N: parameter draws per condition (default 30). --full (or CF_FULL_CODE): the folder holding the package's
simulation/ and gui/. --jobs (or CF_JOBS): the cluster's job files, in folders main/, singles/ and decomp/ (all nine
variants); in the paper repository, HPC/campaign/jobs. Without both, the test says what is missing and stops.

Final traits, throughputs, medium, event counts, S and N must be exactly equal, not just close. P_nr is slow, so it
is compared for the first 3 qualifying runs of each condition. Any difference stops the test with an AssertionError
naming the run; otherwise it ends 'ALL IDENTICAL'.
"""
# AI-WRITTEN (Claude Code, 2026-12), new.
import argparse
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "simulation"))
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("N", type=int, nargs="?", default=30, help="parameter draws per condition")
ap.add_argument("--full", default=os.environ.get("CF_FULL_CODE"), help="folder of the full package (MCCP_Enzymes)")
ap.add_argument("--jobs", default=os.environ.get("CF_JOBS"), help="folder of the job files (main/, singles/, decomp/)")
args = ap.parse_args()
if not (args.full and os.path.isfile(os.path.join(args.full, "simulation", "core.py"))):
    ap.error("give --full, the folder of the lab's full simulation package (it holds simulation/core.py)")
if not (args.jobs and os.path.isdir(os.path.join(args.jobs, "main"))):
    ap.error("give --jobs, the folder of the cluster's job files (it holds main/, singles/ and decomp/)")
N, JOBS = args.N, args.jobs
sys.path.insert(1, args.full)   # the full package's own imports start from its folder (worker processes inherit it)
# The job files are named by the full code's letters; this maps each to its Fig. 2 panel letter (the variant here).
LETTER = {"a": "a", "d": "b", "g": "c", "c": "d", "e": "e", "i": "f", "f": "g", "h": "h", "b": "i"}
# Names of S, N and P_nr among the full code's metrics.
S, NG, P = "Task Specialization Index (|share-0.5|)", "Final Population Size", "Exchanged M2 Percent (neutral perc.)"
P_NR_RUNS = 3      # P_nr is compared for this many qualifying runs per condition
SEED_BASE = 20     # the full code's batch seed, = experiments.block_seed(0): block 0's parameter draws and seeds


def compare_job(path):
    """Simulate the first N parameter draws of one job file with both codes and assert they are equal.
    Returns (variant, Y, counts of runs, extinct runs and P_nr values compared)."""
    # imported here: this runs in the worker processes
    from gui.apps.neutral_comparison import batch
    from gui.models.registry import get_model_by_key
    from experiments import draw_params, run_seed
    from model import simulate
    from scoring import N_MIN, S_MIN, score, specialization
    with open(path) as f:
        job = json.load(f)
    spec = get_model_by_key("simulation")
    bounds = {k: tuple(map(float, v)) for k, v in job["primary_bounds"].items()}
    Y = job["primary_numeric_parameters"]["Acetate Ratio"]
    variant = LETTER[os.path.basename(path)[0]]
    rng = np.random.default_rng(SEED_BASE)
    count = dict(runs=0, extinct=0, P_nr=0)
    for r, p in enumerate(draw_params(variant, Y, N)):
        draw = batch._draw_within_bounds(bounds, rng)
        params = batch._merge_params(job["primary_numeric_parameters"], job["primary_toggles"], draw,
                                     simulation_light_batch=True, tracking_metric_names_union=(S, NG, P))
        params[batch.RANDOM_SEED_OPTIONAL] = batch.simulation_seed_for_run(SEED_BASE, r)
        full, mine = spec.run_simulation(params), simulate(p, run_seed(0, r))
        where = f"{variant} Y={Y} run {r}"
        assert full["collapsed"] == mine.extinct, where
        assert [tuple(x[:4]) for x in full["change_history"]] == mine.events, where
        count["runs"] += 1
        if mine.extinct:
            count["extinct"] += 1
            continue
        if len(mine.A) == 0:
            continue
        assert np.array_equal(full["A_history"][-1], mine.A), where
        assert np.array_equal(full["task1_performance"][-1], mine.task_a), where
        assert np.array_equal(full["task2_performance"][-1], mine.task_b), where
        assert tuple(full["metabolite_environment_after_inflow_final_generation"]) == mine.pools, where
        s = specialization(mine.task_a, mine.task_b)
        assert spec.compute_metric(full, S) == s and spec.compute_metric(full, NG) == len(mine.A), where
        if s > S_MIN and len(mine.A) > N_MIN and count["P_nr"] < P_NR_RUNS:
            assert spec.compute_metric(full, P) == score(p, mine)["P_nr"], where
            count["P_nr"] += 1
    return variant, Y, count


if __name__ == "__main__":
    files = []
    for phase in ("main", "singles", "decomp"):
        files += glob.glob(os.path.join(JOBS, phase, "**", "*.json"), recursive=True)
    total = {}
    with ProcessPoolExecutor(5) as pool:   # five job files at a time
        for variant, Y, c in pool.map(compare_job, sorted(files)):
            print(f"{variant}  Y={Y:<8.4g} identical  {c}", flush=True)
            for k, v in c.items():
                total[k] = total.get(k, 0) + v
    print("ALL IDENTICAL", total)
