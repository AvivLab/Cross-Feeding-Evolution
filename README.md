<div align="center">
  <img src="docs/BergmanLogo.png" alt="Bergman Lab logo" width="420" />
  <h1>Cross-Feeding Evolution</h1>
</div>

Code and data for *No Built-In Winners: Cross-Feeding from a Neutral Trade-Off* (Samuel Rosean and Aviv Bergman).

An agent-based chemostat model in which every organism splits its metabolic capacity between two tasks: Task A
turns the inflowing metabolite M1 into M2, and Task B converts M2 into waste. This repository holds the model, its
scoring, every set of simulations the paper reports, the recorded results, the script for each figure and table, and
a desktop app for exploring the model: change the model variant, Y, the parameters and the scoring, run the
simulations and see the results. Every analysis can also be run from a terminal, with the same settings files and
the same results.

- **Version:** 2.0.0 (2026-12)
- **Earlier versions:** 1.x was the lab's full simulation package, with four desktop apps and settings the paper
  does not use; see [Earlier versions](#earlier-versions).

## Contents

- [The model in brief](#the-model-in-brief)
- [Install](#install)
- [Quick start](#quick-start)
- [The desktop app](#the-desktop-app)
- [From a terminal](#from-a-terminal)
- [Where each result of the paper comes from](#where-each-result-of-the-paper-comes-from)
- [Folders](#folders)
- [Checking the code](#checking-the-code)
- [Earlier versions](#earlier-versions)
- [Citation and correspondence](#citation-and-correspondence)

## The model in brief

Each organism has a trait A, the fraction of its metabolic capacity allocated to Task A (Task B gets 1 - A), and
an energy E. Every time step:

1. M1 flows into the shared pools of the well-mixed chemostat.
2. Task A turns M1 into M2 and gives 1 unit of energy per unit; Task B converts M2 into waste and gives Y units
   per unit (Y, the Task B/Task A energy yield ratio).
3. Each organism's energy rises by what its tasks gave and falls by a maintenance cost.
4. Organisms die and reproduce with probabilities that, depending on the model variant, depend on their energy; an
   offspring's trait may mutate.
5. Each organism flows out with probability φ (the flow fraction), and a fraction φ of each metabolite is washed
   out.

Nine model variants combine a death rule (none, energy-graded or threshold) with a reproduction rule (constant,
energy-graded or threshold); the desktop app draws each variant's curves. A run is scored at its final time step
and counts as cross-feeding (a *hit*) when it passes three tests: persistence (final population N_G above 50),
specialization (specialization index S above 0.3) and exchange versus drift (its exchange fraction X exceeds that
of 95% of matched drift runs, P_nr above 95).

The full description is in the paper's Methods, and in the docstrings of `simulation/model.py` and
`simulation/scoring.py`, which are short and meant to be read.

## Install

You need Python 3.11 or newer with Tkinter (for the desktop app), and git.

```bash
git clone https://github.com/AvivLab/Cross-Feeding-Evolution.git
cd Cross-Feeding-Evolution
python3 -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -r requirements.txt    # numpy, scipy, matplotlib (and PyMuPDF, for the diagrams only)
```

All commands below are run from the `Cross-Feeding-Evolution` folder.

Tkinter comes with the Python installers from [python.org](https://www.python.org/downloads/). If the app does not
start, check it with `python -m tkinter` (a small window should open). With Homebrew on macOS:
`brew install python-tk@3.12` (matching your Python version). The diagrams of Figs. 1 and 2 also need LaTeX;
nothing else does.

## Quick start

```bash
python app/main.py                                       # the desktop app
python tools/hit_rates.py presets                        # the paper's analyses this tool repeats
figures/make_figures.sh                                  # every figure and table, from the recorded data, into output/
python tests/reproduce_recorded.py 5                     # re-simulate recorded runs; each must match
```

## The desktop app

```bash
python app/main.py
```

<p align="center">
  <img src="docs/launcher.png" alt="The launcher" width="720" />
</p>

The launcher lists seven analyses, each with the question it answers:

| Analysis | Question |
|---|---|
| Hit rates | How often does cross-feeding arise in a model variant, and how does that depend on Y? |
| Re-runs | Does a hit cross-feed again when its parameters are run with new seeds? |
| Restarts and continued runs | When during a run is its outcome decided, and does cross-feeding last when runs go on? |
| Event order | Does reproducing before dying, instead of dying before reproducing, change which runs cross-feed? |
| Population size and scale | Do hit rates and population sizes change with the starting population or the scale of the chemostat? |
| Population over time | How large do populations get over a run, and how many dead organisms would accumulate? |
| Trait dynamics | How is the trait A distributed within populations, and how does that distribution change over a run? |

Each opens in its own window:

<p align="center">
  <img src="docs/hit_rates_setup.png" alt="The Hit rates window, Setup tab" width="900" />
</p>

1. **Choose the settings.** Set the model variant, Y, the parameters and the scoring as you like, or fill the form
   from **Start from an example…** and change it from there. Beside each setting is what it does; the model
   variant's curves (its death and reproduction probabilities per time step, against an organism's energy) are
   drawn under it,
   for the parameter sets the runs will use, and redrawn as you change them. A run takes one model variant.
   **Save…** and **Open…** keep settings in a file; **Reset** brings back the defaults.
2. **Run.** The **Run** panel says how many simulations the settings select. **Run** (⌘Return or Ctrl+Return)
   saves the settings in a new folder inside the save folder (`results/` here unless you **Choose…** another,
   which is remembered; see [app/README.md](app/README.md#where-runs-are-saved)) and runs the analysis there, with a
   progress bar;
   **Pause** and **Stop** work while it runs. **Show the terminal command** gives the same run as a command line,
   which writes the same files.
3. **Read the results.** The **Results** tab shows the summary (with a comparison against the recorded data when
   the settings are the paper's) and the plots, which **Save Plots as PNG** writes as files. **Open Results
   Folder…** opens any earlier run, and **Show Folder** opens the run's folder.

<p align="center">
  <img src="docs/hit_rates_results.png" alt="The Hit rates window, Results tab" width="900" />
</p>

Most of the paper's settings run in minutes on a 10-core computer; each says how long it takes, and the full
Fig. 3 runs are cluster jobs.

## From a terminal

Each analysis is a script in `tools/`, with the same four commands:

```bash
python tools/hit_rates.py presets                                  # list the paper's analyses it repeats
python tools/hit_rates.py preset fig3a_block0 --to my.json         # write one as a settings file, to edit
python tools/hit_rates.py run my.json --out results/my_run         # simulate: results, settings.json, summary.txt
python tools/hit_rates.py show results/my_run                      # print the summary and save plots/*.png
```

The settings files are JSON; `tools/README.md` describes every setting. The other tools are `reruns.py`,
`restarts.py`, `event_order.py`, `population_size.py`, `population_time.py` and `trait_dynamics.py`.

To repeat the paper's full sets of simulations exactly as they were run (most of them cluster jobs), use
`simulation/experiments.py`, `simulation/path_dependence.py` and `simulation/dead_cells.py`, then
`simulation/collect.py` to turn their output into the files in `data/`; see `simulation/README.md`.

## Where each result of the paper comes from

| Paper | Simulate it, with the paper's settings or your own | Draw it from `data/` |
|---|---|---|
| Figs. 1 and 2, Extended Data Fig. 1 (diagrams) | | `figures/tikz/build.sh` |
| Fig. 3a, b; Extended Data Table 4 | `tools/hit_rates.py`; `simulation/experiments.py main` | `figures/fig3.py`, `figures/tables.py` |
| Fig. 3c; Extended Data Fig. 2 | `tools/reruns.py`; `simulation/experiments.py rerun` | `figures/fig3.py`, `figures/ed_fig2.py` |
| Fig. 4 | `tools/restarts.py`; `simulation/path_dependence.py` | `figures/fig4.py` |
| Extended Data Fig. 3 | `tools/trait_dynamics.py` | `figures/ed_fig3.py` (simulates) |
| Extended Data Fig. 4 | `tools/population_time.py` | `figures/ed_fig5.py` (simulates) |
| Extended Data Fig. 5; population sizes at scale k | `tools/population_size.py`; `simulation/experiments.py size`, `scale`, `main --N0 1000` | `figures/size_test.py`; sizes: `figures/scale_sizes.py` (simulates) |
| Extended Data Fig. 6 | `tools/trait_dynamics.py` | `figures/ed_fig7.py` (simulates) |
| Extended Data Table 3 | `tools/event_order.py`; `simulation/experiments.py order` | `figures/tables.py` |
| Dead organisms that would accumulate over a run | `tools/population_time.py`; `simulation/dead_cells.py` | |

The `tools/` scripts are the general ones: every setting can be changed, and with the paper's settings their
summary compares the results with `data/`. The `simulation/` commands repeat exactly the sets of simulations the
paper reports.

## Folders

```
Cross-Feeding-Evolution/
├── simulation/   the model, its scoring, and the commands that ran each set of the paper's simulations
├── tools/        one analysis per question of the paper: repeats the paper's settings or runs your own
├── figures/      one script per figure or table, the TikZ diagrams, and make_figures.sh
├── data/         recorded results of the full simulations, which the figures are drawn from
├── app/          the desktop app: one window per tool in tools/
├── tests/        checks that this code repeats the recorded results and that the app matches the terminal
├── smoke/        smoke tests of every part: layout, data, model, commands, tools, figures, app
├── docs/         the pictures in this README
├── output/       written by figures/make_figures.sh (not kept in git)
└── results/      written by the tools and the app (not kept in git)
```

| Folder | Start with | README |
|---|---|---|
| `simulation/` | `model.py`, then `scoring.py` | [simulation/README.md](simulation/README.md) |
| `tools/` | `python tools/hit_rates.py presets` | [tools/README.md](tools/README.md) |
| `figures/` | `figures/make_figures.sh` | [figures/README.md](figures/README.md) |
| `data/` | `hit_counts.csv` | [data/README.md](data/README.md) |
| `app/` | `python app/main.py` | [app/README.md](app/README.md) |
| `tests/` | `python tests/reproduce_recorded.py` | [tests/README.md](tests/README.md) |
| `smoke/` | `python smoke/run.py` | [smoke/README.md](smoke/README.md) |

`simulation/` is the only model code; the tools, figures, tests and app all use it. The app's seven windows run the
scripts in `tools/`.

## Checking the code

```bash
python tests/reproduce_recorded.py       # 40 recorded runs of each set re-simulated (about half an hour)
python tests/reproduce_path.py --only fig4      # Fig. 4's fresh, restarted and continued runs
python tests/gui_matches_terminal.py     # the app writes the same files as the terminal
python smoke/run.py                      # quick smoke tests of every part (--level standard or long for more)
```

Most of this code was written with an AI assistant (Claude Code) from the lab's full simulation package, and each
such file says so in its header (AI-WRITTEN). `tests/compare_with_full_code.py` checks that its simulations are
identical to the full package's, and `tests/reproduce_recorded.py` that it repeats the recorded results in `data/`.

## Earlier versions

Versions 1.0.0 to 1.1.6 of this repository (up to July 2026) were the lab's full simulation package (MCCP_Enzymes):
four desktop apps (individual simulation, gradient-descent search, batch runner and re-runner), with settings the
paper does not use (cell and chemostat volumes, diffusion, facilitation, independent traits). Its last version is
the tag `v1.1.6`:

```bash
git checkout v1.1.6
```

The paper's simulations were run with a later version of that package (December 2026), which added the
hard-threshold rules. This version keeps only the paper's model, with the same order of random draws, and
`tests/compare_with_full_code.py` checks, given a copy of that package, that both give identical simulations.

## Citation and correspondence

Samuel Rosean and Aviv Bergman. *No Built-In Winners: Cross-Feeding from a Neutral Trade-Off.* Manuscript, 2026.
`CITATION.cff` has the details for citing this code.

Developed in the Bergman Lab, Department of Systems and Computational Biology, Albert Einstein College of Medicine,
Bronx, NY 10461, USA. Aviv Bergman is also at the Santa Fe Institute, Santa Fe, NM 87501, USA.

- **Correspondence:** Aviv Bergman, [aviv@einsteinmed.edu](mailto:aviv@einsteinmed.edu)
- **Technical correspondence:** Samuel Rosean,
  [samuel.rosean@einsteinmed.edu](mailto:samuel.rosean@einsteinmed.edu)
