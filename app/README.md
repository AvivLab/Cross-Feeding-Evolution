# Desktop app

```bash
python app/main.py
```

A window for each analysis tool, around the scripts in `../tools/`. It needs Python with Tkinter, plus
numpy, scipy and matplotlib (`requirements.txt` one folder up).

The launcher lists the tools (hit rates, re-runs, restarts and continued runs, persistence, event order, population size and
scale, population over time, trait dynamics; see the README one folder up), each with its question and a button that
opens its window. Each window has:

- a **Setup** tab: the settings form (which simulations, parameter ranges, the tool's own settings, scoring), with
  a short explanation of each setting beside it (more on hover for the model variants and each parameter) and,
  under the model variant (one per run), its death and reproduction probabilities per time step against an
  organism's energy,
  drawn with `simulation/model.py`'s own functions for the parameter sets the runs will use and redrawn as the
  settings change; **Start from an example…** (ready-made settings, the tool's presets, to change from), **Open…**,
  **Save…** and **Reset**; and the **Run** panel: **Run**, **Pause**, **Stop** and **← Back**, how many simulations
  the settings select, the save folder (**Show**, **Choose…**), the worker processes, the run's output, and **Show the
  terminal command**. Shortcuts: ⌘Return (Ctrl+Return) runs, ⌘. stops, ⌘O and ⌘S open and save settings.
  Run saves the settings in a new folder inside the save folder and runs the tool's command on it, from the top
  folder (the one with `app/` and `tools/`); typed in a terminal, that command writes the same files
  (`tests/gui_matches_terminal.py` checks this);
- a **Results** tab: the summary (any comparison with the recorded data in grey) and the plots of the last run or
  of any results folder you open (**Open Results Folder…**), the run's settings, **Save Plots as PNG** and **Show
  Folder**.

Labels follow the paper: parameters carry the names and symbols of its Extended Data Table 1 (maintenance cost c_m,
death decay λ, flow fraction φ, ...), the scoring its tests (persistence N_G, specialization index S, drift
percentile P_nr, matched drift runs R), and Y offers "all 11 Y values" (10^-4 to 10), saved in settings files as
`grid`.

The app runs no simulation itself: every run is the tool's command line, in its own process.

## Where runs are saved

Each run makes a new folder, `<tool>_<date>_<time>`, with its settings, results and plots, inside the save folder
shown under **Run** (**Show** opens it, **Choose…** picks another). The save folder is, in this order:

1. the folder given at launch, `python app/main.py --save-folder DIR` (for that session);
2. the folder last picked with **Choose…**, in any window and in any earlier session (remembered in the system's
   usual place for an app's settings: `~/Library/Application Support/No Built-In Winners/` on macOS,
   `%APPDATA%\No Built-In Winners\` on Windows, `~/.config/No Built-In Winners/` on Linux);
3. `results/<tool>/` in this folder, made on the first run;
4. if this folder cannot be written (a shared or read-only copy), `Documents/No Built-In Winners results/<tool>/`
   in your home folder.

Nothing depends on where this folder is: every path is found from the code's own location, and the commands run
with full paths, so a copy anywhere (paths with spaces or accents too) works the same. A file chosen for **Runs from
a file** inside this folder is kept relative to it (e.g. `data/rerun_success.csv`), so saved settings work in
another copy; a file outside it is kept with its full path.

## Files

| File | Contents |
|---|---|
| `main.py` | The launcher: each analysis's question and a button for its window; `--save-folder DIR` |
| `window.py` | The analysis window: the settings form, the runner (Run, Pause, Stop) and the Results tab |

## Where it comes from

The launcher began as the lab's desktop app (`MCCP_Enzymes/Minimal/gui/launcher.py`), which also had windows for
single simulations, batch runs and re-runs. Those windows, the lab's full simulation code and the cluster's job files
were removed from this release on 2026-12-13: the paper's analyses need only `../simulation/`, and the Re-runs window
does what the lab's re-runner did. `../tests/compare_with_full_code.py` checks `../simulation/model.py` against the
lab's code, given a copy of it.
