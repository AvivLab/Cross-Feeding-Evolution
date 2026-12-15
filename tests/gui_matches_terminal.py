"""Check that every analysis window of the desktop app and the terminal give the same files.

    python tests/gui_matches_terminal.py [--keep]

For each tool: in the app (window hidden), load one of the paper's settings, shrink it to a few runs, press Run,
then Save Plots as PNG. Then run the command the window displays, in a shell, writing to a second folder, and
`python tools/<tool>.py show` on it. CSV, text and PNG files must be identical byte for byte, and the arrays in
.npz files equal (their zip headers carry the time they were written). About five minutes on 10 cores; needs a
display. Writes to results/gui_test/ (removed afterwards unless --keep). Ends 'ALL IDENTICAL'.
The window is driven through its test hooks, win.analysis (app/window.py).
"""
import filecmp
import os
import shlex
import shutil
import subprocess
import sys
import time
import tkinter as tk

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
from window import analysis_gui  # noqa: E402

TEST = os.path.join(ROOT, "results", "gui_test")
CASES = [  # tool, paper settings, form fields changed to make the run small
    ("hit_rates", "fig3a_null", {"simulations.count": "30", "simulations.variant": "e", "simulations.N0": "100"}),
    ("reruns", "fig3c_Y1_first100", {"reruns.max_points": "3", "reruns.check_original": True}),
    ("restarts", "graded_Y10", {"restart.n_fresh": "12", "restart.n_focal": "1", "restart.n_restarts": "3",
                                "restart.n_continued": "1", "restart.lengths": "1000, 1500"}),
    ("persistence", "graded_Y10", {"simulations.source": "runs", "simulations.runs": "e 10 3; e 10 4",
                                   "continue.lengths": "1000, 1500"}),
    ("event_order", "table3_Y1", {"simulations.count": "20"}),
    ("population_size", "ed_fig5c_Y3.16_Y10", {"simulations.count": "15", "size.values": "1, 3"}),
    ("population_time", "ed_fig4_graded", {"simulations.count": "30"}),
    ("trait_dynamics", "ed_fig3", {"simulations.runs": "e 10 8787; e 10 13936", "detail.runs": "1"}),
]
failures = []   # tools whose files differ, for the summary line


def wait_for_run(root, hooks):
    """Run the Tk event loop until the window's run has ended and its output has been read."""
    while hooks["runner"].proc is not None or not hooks["runner"].lines.empty():
        root.update()
        time.sleep(0.05)
    root.update()


def files_under(top):
    """Paths of all files under top, relative to it."""
    return {os.path.relpath(os.path.join(d, f), top) for d, _, names in os.walk(top) for f in names}


def compare(a, b):
    """(all file names, the ones that differ) between folders a and b; .npz files by their arrays."""
    names = sorted(files_under(a) | files_under(b))
    bad = []
    for name in names:
        x, y = os.path.join(a, name), os.path.join(b, name)
        if not (os.path.exists(x) and os.path.exists(y)):
            bad.append(f"{name} (only in one)")
        elif name.endswith(".npz"):
            p, q = np.load(x), np.load(y)
            if sorted(p.files) != sorted(q.files) or not all(np.array_equal(p[k], q[k]) for k in p.files):
                bad.append(name)
        elif not filecmp.cmp(x, y, shallow=False):
            bad.append(name)
    return names, bad


def run_in_app(root, name, preset, changes):
    """In a hidden window: load preset, change the form, Run, then Save Plots as PNG. Returns (the run's folder, the
    command the window shows), or None if the run failed (its log is printed)."""
    win = tk.Toplevel(root)
    win.withdraw()
    analysis_gui(win, root, tool_name=name)
    hooks = win.analysis
    tool = __import__(name)   # tools/<name>.py, on the path the window set
    hooks["preset"].current(list(tool.PRESETS).index(preset))
    hooks["load_preset"]()
    for path, value in changes.items():
        hooks["form"].vars[path].set(value)
    hooks["save_dir"].set(os.path.join(TEST, "app"))
    hooks["run"]()
    wait_for_run(root, hooks)
    folder = hooks["state"]["folder"]
    if not hooks["status"].get().startswith("Done"):
        print(f"FAIL {name}: the app's run failed\n{hooks['runner'].log.get('1.0', 'end')[-2000:]}")
        win.destroy()
        return None
    command = hooks["command"]()
    hooks["state"]["folder"] = folder                                         # the folder Save Plots acts on
    hooks["runner"].run([sys.executable, f"tools/{name}.py", "show", folder])     # what Save Plots as PNG runs
    wait_for_run(root, hooks)
    win.destroy()
    return folder, command


def run_in_terminal(name, command, app_folder):
    """Run the window's command in a shell, writing to TEST/terminal/<the app's folder name>, then show on it.
    Returns that folder."""
    argv = shlex.split(command)
    folder = os.path.join(TEST, "terminal", os.path.basename(app_folder))
    argv[argv.index("--out") + 1] = folder
    argv[0] = sys.executable                                            # "python" in the displayed command
    subprocess.run(argv, cwd=ROOT, check=True, capture_output=True)
    subprocess.run([sys.executable, f"tools/{name}.py", "show", folder], cwd=ROOT, check=True, capture_output=True)
    return folder


def main():
    root = tk.Tk()
    root.withdraw()
    for name, preset, changes in CASES:
        start = time.time()
        made = run_in_app(root, name, preset, changes)
        if made is None:
            failures.append(name)
            continue
        app, command = made
        terminal = run_in_terminal(name, command, app)
        files, bad = compare(app, terminal)
        print(f"{'ok  ' if not bad else 'FAIL'} {name} ({preset}, {time.time() - start:.0f} s): {len(files)} files"
              + (f"; differ: {', '.join(bad)}" if bad else " identical"), flush=True)
        if bad:
            failures.append(name)
    root.destroy()
    if "--keep" not in sys.argv:
        shutil.rmtree(TEST, ignore_errors=True)
    print("ALL IDENTICAL" if not failures else f"DIFFER: {', '.join(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
