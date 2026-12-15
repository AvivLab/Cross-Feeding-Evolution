# simulation/

The model, its scoring, and the commands that ran each set of the paper's simulations. Everything else in this
release (`tools/`, `figures/`, `tests/`) imports its model code from here.

| File | Contents |
|---|---|
| `model.py` | The chemostat simulation (`simulate`), with all nine death and reproduction variants of Fig. 2 (`VARIANTS`); the step order of Extended Data Fig. 1 |
| `scoring.py` | The three tests that define a cross-feeding hit (persistence N > 50, specialization S > 0.3, exchange P_nr > 95), including the 100 matched drift runs |
| `experiments.py` | Parameter sampling (Extended Data Table 1), seeds (Methods), and the command line for every set of simulations except Fig. 4's |
| `stats.py` | Wilson intervals and the exact McNemar test, for the figures and the tools |
| `path_dependence.py` | Fig. 4's simulations: fresh runs and restarts from saved states (and continued runs of the same parameter vector, not shown in the paper) |
| `continued_runs.py` | Extended Data Fig. 7's simulations: 300 random hits and 100 random surviving non-hits per condition, continued to 10,000 steps |
| `collect.py` | Turns the output of the two scripts above into files like those in `data/`, so the figures can be drawn from new runs |
| `dead_cells.py` | How many dead organisms would accumulate if they left only by outflow |

Read them in this order. `model.py` and `scoring.py` are the model; the rest only choose which simulations to run
and count the results.

## Repeating the paper's simulations

```bash
python simulation/experiments.py main  --variant e --Y 1 --blocks 0 --out e_Y1.csv
python simulation/experiments.py rerun --variant e --Y 1 --hits e_Y1.csv --out e_Y1_reruns.csv
python simulation/experiments.py order --Y 10 --out order_Y10.csv
python simulation/experiments.py size  --N0 1000 --draws 2000 --out size_1000.csv
python simulation/experiments.py main  --variant a --Y 1 --N0 1000 --out a_Y1_N1000.csv     # null-model baseline
python simulation/experiments.py scale --variant e --Y 10 --k 10 --blocks 0-9 --out e_Y10_k10.csv
python simulation/path_dependence.py --condition graded_Y10 --out fig4_Y10/
python simulation/dead_cells.py --out dead_cells.csv
```

Variants are the panel letters of Fig. 2: `a` null, `e` energy-graded, `i` hard-threshold. Seeds are fixed, so
these commands repeat the reported simulations. Give Y at full precision: the paper's 11 values are 10^(k/2) for
k = -8 to 2. A rounded value such as 0.316 gives different simulations from the recorded ones (`experiments.py`
warns).

`--N0` changes only the starting population (also for `rerun`); `scale` multiplies inflow, N0 and the persistence
threshold by `k`. Both keep the parameters and seeds of the N0 = 100 runs. The main set is 100 blocks of 1000
simulations per variant and Y (20 blocks for `f` and `h`), which needs a cluster. A re-run's seed depends on the
hit's position among all hits of its condition, so re-runs match the recorded ones only if `--hits` starts from
block 0.

## Drawing figures from your own runs

```bash
python simulation/collect.py e_Y1.csv e_Y1_reruns.csv order_Y10.csv fig4_Y10/ --into results/data
CF_DATA=results/data CF_OUT=results/figures figures/make_figures.sh
```

`results/data` starts as a copy of `data/`; rows for the conditions you ran replace the recorded ones. A
`test_counts.csv` row counts only the runs given, so give all 100 blocks of a condition to repeat it.
