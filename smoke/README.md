# smoke/

Smoke tests of the whole release: the folder layout, the recorded data, the model, every command line, the eight
tools, results against the recorded data, the figure scripts, the app's windows, and how all of these behave outside their usual setting. `tests/` checks that the code repeats the paper's results; `smoke/` checks that every part runs, refuses bad
input with a message, and leaves nothing behind. Run from the top folder (the one with `smoke/`):

```
python smoke/run.py                       # quick: 92 checks, about 6 minutes on 10 cores
python smoke/run.py --level standard      # 100 checks: also workers, sources, caches, re-runs (about 35 min)
python smoke/run.py --level long          # 106 checks: also the full tests/ and make_figures.sh from scratch (hours)
python smoke/run.py --only gui --only tools/tiny   # an area, or area/start of check names
python smoke/run.py --list --level long   # what each check does, without running it
```

Each line printed is `ok`, `FAIL` or `skip`, the check's name and its time; a failure prints why. The last line is
`SMOKE <level>: n passed, m failed, k skipped`, and the exit code is 1 if any check failed. A report with every
check's result goes to `smoke/reports/<date_time>/report.md`, and the results to
`smoke/reports/<date_time>/results.json` (not kept in git). Work files go to a temporary folder, deleted at the end
unless `--keep`.

## What each file checks

| File | Checks | Level |
|---|---|---|
| `checks/layout.py` | Every Python file compiles; in the authors' copy, every file has the header marks and a place in the review checklist; every folder has a README whose paths and commands exist; no stale paths from before the folders were sorted; `requirements.txt` covers every import; no network calls, shell tricks or personal paths; scripts are executable; generated folders are in `.gitignore`; no large or stray files; every module imports | quick |
| `checks/data.py` | Each `data/` file has the columns `collect.py` writes; counts lie in range and blocks have no gaps; Y is one of the paper's 11 Y values; test counts fall test by test and add up to `hit_counts.csv`; `block0_hits.csv` and the re-run set agree with `hit_counts.csv`; hits in the order and size tests pass all three tests; the Fig. 4 files agree with each other and with the sampled ranges | quick |
| `checks/model.py` | All nine variants: event counts, population size, traits, medium and throughputs stay consistent; same seed same run; a longer run extends a shorter one; saved states restart; edge parameters (Y tiny or large, no outflow, no inflow, one cell, A0 at 0 or 1, one step) run; probabilities lie in [0, 1]; metabolism conserves matter; mutation stays in bounds; drift runs follow the event counts; the seed formulas; parameter draws stay in range and a changed range changes only its parameter; block 0's first 20 runs at Y = 10 are hits exactly where recorded. Standard: stricter thresholds never add hits | quick, standard |
| `checks/cli.py` | Every script's `--help`; bad arguments and impossible settings (18 kinds) are refused with a message, not a traceback; a size run repeats `size_test.csv` with 1 or 3 workers alike; the rounded-Y warning; `collect.py` replaces only the conditions run; presets list and write | quick |
| `checks/tools.py` | Each tool has what the app needs; every preset passes the settings check and saves and loads unchanged; presets describe the paper's runs; the parsers; every kind of impossible setting (24) and of simulations that name no runs (8) is refused in the form's words; a few short simulations through each tool write its files, summary and plots; block-0 hits through the tools; a results folder and a data file as sources; a `where` that matches nothing is refused. Standard: 1 or 4 workers give identical results; settings reach the simulations; every tool from every source | quick, standard |
| `checks/recorded.py` | At the paper's settings the tools find data/'s results (event_order: 9 of 9 runs of `order_test.csv`; population_size: 6 of 6 of `size_test.csv`) and say when only whole blocks compare; `collect.py` turns results of every kind (main, rerun, order, size, scale, a Fig. 4 folder) made from recorded rows back into those rows, leaves out incomplete blocks, counts the tests, warns about a rounded Y and refuses an empty file; scale k = 1 is the main set (`experiments.jobs_scale`, `figures/scale_sizes.py`); `dead_cells.py` and the population_time tool count dead organisms alike; `path_dependence.continued()` repeats `path_continued.csv`; scoring's edge cases. Standard: the reruns tool and `experiments.py rerun` + `collect.py --set revision` repeat `rerun_success.csv` for run 3 at Y = 10; hit_rates on a whole block repeats `hit_counts.csv` | quick, standard |
| `checks/figures.py` | Every figure script, drawing into another folder from the kept simulations, gives `output/`'s files exactly; a missing `CF_DATA` folder is refused; the scripts read the data folder given. Standard: Extended Data Figs. 3 and 7 simulate again to the same arrays. Long: `make_figures.sh` from scratch | quick, standard, long |
| `checks/external.py` | The same results from another folder, from a copy in a path with spaces and non-ASCII letters, in a German locale, with a fake `model.py` on `PYTHONPATH`, and with no display | quick |
| `checks/gui.py` | The launcher opens every window; every example loads, and Save then Open gives it back; another tool's or a broken settings file is refused; every number field refuses text; impossible settings, 0 workers and an unwritable folder are refused before running; each source shows its rows and each variant its vector entries; the parameter-range dialog; the curves of chosen runs and of two variants, tooltips, Save to an unwritable folder, Choose… and Show Folder (dialogs and the file browser stood in), `app/main.py --help`; a short run in each window, its Results tab and every plot, Save Plots, and files equal to the command line's; the Results tab refuses another tool's folder; Pause, Stop and Back leave no process; the save folder (default, read-only copy, chosen and remembered, `--save-folder`) and file paths kept relative to the code. Windows stay hidden; dialogs are stood in for | quick |
| `checks/long.py` | The five tests in `tests/` (`compare_with_full_code.py` only when `CF_FULL_CODE` and `CF_JOBS` name the lab's code and the cluster's job files) | long |

## How it works

`run.py` runs each file of `checks/` in its own process (`harness.py FILE`). Every check gets a fresh work folder and
is guarded: it fails if it changes any file of the release (except `output/`, `results/` and the reports), if a
process it started is still running when it ends, or if it runs past its time limit; Python warnings are noted in the
report. A check that needs Tkinter and a display, `output/` (made by `figures/make_figures.sh`), LaTeX, `pdftoppm`
or the lab's code is skipped, with the reason, where one is missing.
`small.py` holds the tools' settings cut to a few short simulations and the files each tool must write; `workers.py`
the functions checks run in worker processes.

To add a check, write a function `name(ctx)` in a file of `checks/` with `@check(level=..., timeout=...)` above it
and a docstring saying exactly what it checks (the report shows it). `ctx.run`, `ctx.tool`, `ctx.expect`,
`ctx.equal` and `ctx.note`, and the helpers the checks share (`tool_settings`, `write_settings`, `size_run`,
`same_file`, ...), are in `harness.py`.

## What it found (2026-12-13), all fixed

- The tools crashed with a traceback, or ran and gave meaningless results, for settings that cannot run (0 steps,
  0 or negative runs, no cells, negative inflow, Y below 0 or not a number, blocks backwards, a missing file, a
  vector without values, a range with low above high, a threshold that is not a number, no drift runs). They now
  check the settings first (`tools/toolkit.py`, `check_settings`), on the command line and in the app.
- A missing settings file, and `show` on a folder that is not a results folder, gave a traceback; now a message.
- A file source whose `where` matched no row (for example the re-run tool's default `set=revision` kept after
  switching to another file) crashed; now it says so.
- The app accepted 0 worker processes (the run then failed), and an unwritable save folder raised an error inside
  the window; both are now refused with a message. Its Results tab opened another tool's folder; now refused.
- app/headless/primary_hit_rescreen.py (lab code, since removed) lacked the header noting it was changed for
  the release.
