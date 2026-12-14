"""How many dead cells would be present if they left only by outflow?

    python simulation/dead_cells.py --out dead_cells.csv

Repeats the first 1000 energy-graded simulations at Y = 1 and Y = 10, then keeps a running count of dead
cells: each step adds that step's deaths and removes a fraction phi. The ratio compares mean dead with mean
living cells over the last 500 time steps. Deaths do not affect the simulation in any other way.
"""
# AI-WRITTEN (Claude Code, 2026-12), new.
import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from experiments import BLOCK, draw_params, run_seed
from model import simulate

LAST = 500  # time steps averaged


def count(job):
    """job (Y, run r of block 0, Params): one CSV row with the mean living and dead cells over the last 500 steps."""
    Y, r, p = job
    result = simulate(p, run_seed(0, r))
    survived = not result.extinct and len(result.A) > 0
    row = {"Y": Y, "run": r, "survived": survived, "living": "", "dead": "", "ratio": ""}
    if row["survived"]:
        living, dead, n, d = [], [], p.N0, 0.0          # n living cells, d dead cells
        for deaths, births, _, washed_out in result.events:
            n += births - deaths - washed_out
            d = (d + deaths) * (1.0 - p.phi)              # this step's dead join, then outflow takes a fraction phi
            living.append(n)
            dead.append(d)
        assert n == len(result.A)                        # the event counts give the final population
        row["living"], row["dead"] = np.mean(living[-LAST:]), np.mean(dead[-LAST:])
        row["ratio"] = row["dead"] / row["living"]
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    out = ap.parse_args().out
    jobs = [(Y, r, p) for Y in (1.0, 10.0) for r, p in enumerate(draw_params("e", Y, BLOCK))]
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(count, jobs, chunksize=4))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for Y in (1.0, 10.0):
        x = np.array([row["ratio"] for row in rows if row["Y"] == Y and row["survived"]])
        print(f"Y = {Y:g}: {len(x)} survived; dead/living median {np.median(x):.5f}, "
              f"below 0.1 in {100 * np.mean(x < 0.1):.1f}%, above 1 in {100 * np.mean(x > 1):.1f}%")


if __name__ == "__main__":
    main()
