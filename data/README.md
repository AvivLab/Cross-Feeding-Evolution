# data/

Recorded results of the full simulations, which the figures are drawn from. They were made by the lab's full code
(the copy in `../app/`), mostly on a cluster; `../simulation/` repeats them (see `../tests/README.md`).
`../simulation/collect.py` writes files of the same form from new runs.

| File | Paper | One row per |
|---|---|---|
| `hit_counts.csv` | Fig. 3a, b; Extended Data Fig. 5 | block of 1000 simulations |
| `test_counts.csv` | Extended Data Table 4 | variant, Y and N0 |
| `block0_hits.csv` | Extended Data Fig. 6; the tests | hit of block 0 |
| `rerun_success.csv` | Fig. 3c; Extended Data Fig. 2 | hit |
| `order_test.csv` | Extended Data Table 3 | simulation |
| `size_test.csv` | Extended Data Fig. 5a, b | simulation |
| `popsize_test.csv` | Extended Data Fig. 5c | block of 1000 simulations |
| `path_points.csv` | Fig. 4 | condition (its parameter vector) |
| `path_fresh.csv` | Fig. 4 | fresh run |
| `path_restarts.csv` | Fig. 4a-c | saved step of a restarted run |
| `path_continued.csv` | Fig. 4d | continued run and length |

## Columns

- `hit_counts.csv`: hits in each block of 1000 simulations; `N0` is the starting population size (100, except
  the null-model baseline, which starts at 1000, and the energy-graded start-size runs at Y = 0.1, 1 and 10,
  variant `e`, N0 = 1000, blocks 0-9: the same parameters and seeds as the N0 = 100 blocks 0-9). `Y` is written
  at full precision (0.31622776601683794 for 10^-0.5).
- `popsize_test.csv`: hits in each block of 1000 simulations with inflow, N0 and persistence threshold all
  multiplied by `k` (10 or 100), from the same parameters and seeds as the N0 = 100 blocks 0-9 of `hit_counts.csv`;
  all conditions complete (energy-graded Y = 3.16 and 10 at k = 100 were run as split jobs with the same seeds,
  finished 2026-12-13). `Y` is a
  label: 0.316 and 3.16 stand for the grid values 10^-0.5 and 10^0.5, which the cluster ran.
- `rerun_success.csv`: for each hit, how many of its 20 re-runs were hits again. `run` = 1000 × block + position.
  `set`: `revision` (N0 = 100 runs), `revision_null_N0_1000` (null-model baseline), `original` (submitted version).
- `test_counts.csv`: simulations remaining after each test, with starting size `N0` (the null model at 100 and 1000).
- `order_test.csv`, `size_test.csv`: one row per simulation, with final size `N`, specialization `S`, drift
  percentile `P_nr` (empty where it was not computed) and `hit`.
- `path_restarts.csv`: Fig. 4a-c. For each restarted run (`condition`, `seed`, `hit_at_1000`), the saved
  `step` it was restarted from and how many (`k`) of its `n` = 100 restarts were hits at step 1000. A step
  listed twice was saved under two labels (a fraction of the reference step and a trait-divergence event) and
  restarted twice, with different seeds. Recorded with the full code (cluster scripts in `HPC/path_dependence/` of
  the paper repository); `simulation/path_dependence.py` repeats them. The `null_Y1` rows (in both files) are
  the 1000-organism null-model point, run 2026-12-12 on a workstation with the same scripts (they reproduced the
  cluster's earlier runs exactly); the 100-organism rows they replaced are no longer used.
- `path_fresh.csv`: Fig. 4, the 200 fresh runs of each condition and whether each was a hit at step 1000 (the
  fresh-run rate, and the runs the restarts and continued runs were taken from).
- `path_continued.csv`: Fig. 4d. Each continued run's state (`hit`) at run `length` 1000-10,000 steps.
- `path_points.csv`: Fig. 4's four parameter vectors (`phi_percent` is the outflow in percent; `index` sets the
  seeds; `source` names the re-screened hit it was taken from).
- `block0_hits.csv`: which simulations of block 0 were hits, for the tests and Extended Data Fig. 6.
