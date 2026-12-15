# tools/

One tool per question the paper asks. Each repeats the paper's analysis (its **presets**) and runs the same
analysis with any other settings. The app's analysis windows (`python app/main.py`) are a form around these
scripts: they edit the same settings files and run the same commands.

| Tool | Question | Paper |
|---|---|---|
| `hit_rates.py` | How often does cross-feeding arise in a model variant, and how does that depend on Y? | Fig. 3a, b; Extended Data Table 4 |
| `reruns.py` | Does a hit cross-feed again with new seeds? | Fig. 3c; Extended Data Fig. 2 |
| `restarts.py` | When is a run's outcome decided? Also continues runs of the one parameter vector | Fig. 4 |
| `persistence.py` | Do hits stay hits when their runs go on, and do others become hits later? | Extended Data Fig. 7 |
| `event_order.py` | Does reproducing before dying change the outcome? | Extended Data Table 3 |
| `population_size.py` | Do hit rates and sizes change with N0, or with inflow, N0 and threshold scaled by k? | Extended Data Fig. 5; the sizes at scale k in its legend |
| `population_time.py` | How large do populations get over a run, and how many dead organisms would there be? | Extended Data Fig. 4; dead organisms; population sizes by Y |
| `trait_dynamics.py` | How is A distributed within populations, and how does that change over a run? | Extended Data Figs. 3 and 6 |
| `toolkit.py` | Shared parts: settings files, which simulations to run, running them, results and recorded data, plots, the command line | |

## Commands

Every tool has the same four commands:

```bash
python tools/reruns.py presets                                    # the paper's analyses this tool repeats
python tools/reruns.py preset fig3c_Y1_first100 --to my.json      # write one to a settings file; edit it
python tools/reruns.py run my.json --out results/reruns           # simulate (--workers N: processes)
python tools/reruns.py show results/reruns                        # summary.txt and plots/*.png
```

`presets` lists each preset with its number of runs and, for the longer ones, how long it takes; the full
Fig. 3a, 3b and 3c are cluster jobs, and the list says so.

## Settings files

A settings file is JSON with three parts:

- `simulations`: which simulations to run. A run takes one model variant (`variant`, one letter a-i), so that its
  results belong to one model; the settings check refuses several. `source` is one of
  - `sampled`: parameter vectors drawn as in the paper (Extended Data Table 1), each with the paper's seed:
    `variant`, `Y` (several values allowed, or `grid` for all 11 Y values, 10^-4 to 10), `blocks`, `first` and `count` within
    each block; `bounds` changes a parameter's range, keeping the other draws;
  - `runs`: chosen runs of the paper's design, `"variant Y run; ..."`, all of one variant;
  - `vector`: one parameter vector you give, with the seeds you give;
  - `file`: runs listed in a file: a tool's results, `simulation/experiments.py` output, or a list with variant,
    Y and run columns such as `data/block0_hits.csv` (`where` keeps rows, e.g. `set=revision`); only the rows of
    the run's variant are taken.

  Also `N0`, `inflow` and `steps` (run length).
- the tool's own settings (for example `reruns`: seeds per point; `restarts`: saved steps and continuation
  lengths);
- `scoring`: the thresholds of the three tests and the number of drift runs.

Unchanged parts can be left out; they take the defaults. A Y close to, but not equal to, one of the paper's values
(0.316 for 10^-0.5) gets a warning, since it draws different parameters.

## Results

`run` writes into its `--out` folder: one CSV row per simulation (parameters, seed and outcome), the
`settings.json` it ran, and `summary.txt`; `show` adds `plots/*.png`. With a preset's settings, the summary also
compares the results with the recorded data in `../data/`. A results folder can be the `file` source of another
run, for example the hits of a `hit_rates` run as the points of `reruns`.
