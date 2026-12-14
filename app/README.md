# Desktop app

```bash
python app/main.py
```

A window for each analysis of the paper, around the scripts in `../tools/`. It needs Python with Tkinter, plus
numpy, scipy and matplotlib (`requirements.txt` one folder up).

The launcher lists the tools (hit rates, re-runs, restarts and continued runs, event order, population size and
scale, population over time, trait dynamics; see the README one folder up), each with its question and a button that
opens its window. Each window has:

- a **Setup** tab: the settings form (which simulations, parameter ranges, the tool's own settings, scoring), with
  a short explanation of each setting beside it (more on hover for the model variants and each parameter of a
  vector) and, under the model variant (one per run), its chance of death and of reproducing per step against a
  cell's energy, drawn with `simulation/model.py`'s own functions for the parameter vectors the runs will use; a
  **Paper's settings** list (choosing one of the paper's analyses the tool repeats loads its settings), **Load
  JSON…**, **Save JSON…** and **Defaults**, the save folder (**Choose…**), and **Run**, **Pause**, **Stop** and
  **← Back**.
  Run saves the settings in a new folder inside the save folder and shows the command it runs, from the top
  folder (the one with `app/` and `tools/`); typed in a terminal, that command writes the same files
  (`tests/gui_matches_terminal.py` checks this);
- a **Results** tab: the summary (with a comparison against the recorded data when the settings are the paper's)
  and the plots of the last run or of any results folder you open, and **Save Plots as PNG**.

The app runs no simulation itself: every run is the tool's command line, in its own process.

## Files

| File | Contents |
|---|---|
| `main.py` | The launcher: each analysis's question and a button for its window |
| `window.py` | The analysis window: the settings form, the runner (Run, Pause, Stop) and the Results tab |

## Where it comes from

The launcher began as the lab's desktop app (`MCCP_Enzymes/Minimal/gui/launcher.py`), which also had windows for
single simulations, batch runs and re-runs. Those windows, the lab's full simulation code and the cluster's job files
were removed from this release on 2026-12-13: the paper's analyses need only `../simulation/`, and the Re-runs window
does what the lab's re-runner did. `../tests/compare_with_full_code.py` checks `../simulation/model.py` against the
lab's code, given a copy of it.
