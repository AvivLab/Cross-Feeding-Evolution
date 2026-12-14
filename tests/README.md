# tests/

Checks that this code repeats the paper's recorded results, and that the app does what the terminal does. Each
prints one line per check and ends with a summary line; run them from the top folder (the one with `tests/`).

| Test | Checks | Time |
|---|---|---|
| `python tests/reproduce_recorded.py [N]` | Repeats N (default 40) runs of each recorded set, with `simulation/experiments.py`: the main set, re-runs, order test and size test. Each must give the recorded outcome (and N, S and P_nr where recorded). Ends `ALL REPRODUCED` | minutes |
| `python tests/reproduce_path.py [--only fig4\|null\|scale]` | Fig. 4 (`simulation/path_dependence.py`: fresh runs, saved steps, restarts, continued runs), the N0 = 1000 null-model baseline, and population scale k. Ends `all matched` | about 15 minutes for Fig. 4 on 10 cores |
| `python tests/compare_with_full_code.py [N] --full DIR --jobs DIR` | `simulation/model.py` and `scoring.py` against the lab's full simulation package (MCCP_Enzymes, not in this release; `--full` its folder, `--jobs` the cluster's job files), for all nine variants: final traits, throughputs, medium, event counts, S and N exactly equal. Ends `ALL IDENTICAL` | minutes |
| `python tests/gui_smoke.py` | The app's analysis windows (hidden): the launcher, every example loads and saves unchanged, bad numbers are refused, a second Run is refused, Pause and Resume, and Stop, Back and closing a window leave no process running. Needs a display. Ends `ALL PASSED` | a few minutes |
| `python tests/gui_matches_terminal.py [--keep]` | Each analysis window and the command it shows write identical files (CSV, text and PNG byte for byte, `.npz` arrays equal). Needs a display; writes to `results/gui_test/`. Ends `ALL IDENTICAL` | about 5 minutes on 10 cores |
