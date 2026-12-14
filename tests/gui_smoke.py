"""Smoke tests for the app's analysis windows (windows stay hidden). A few minutes; needs a display.

    python tests/gui_smoke.py

0. The launcher lists the seven analyses; each button opens its window.
1. Every window opens, and every one of the paper's settings loads: the form gives back the same settings, and
   Save then Load JSON gives them back again.
2. A bad number in the form is refused with a message, not run.
3. Run, then a second Run while the first is going: refused.
4. Pause stops the run's processes; Resume continues them (not on Windows).
5. Stop, Back and closing the window each end the run and every worker process it started.
Ends 'ALL PASSED'. The windows are driven through their test hooks, win.analysis (app/window.py).
"""
# AI-WRITTEN (Claude Code, 2026-12), rewritten for the analysis windows.
import os
import shutil
import subprocess
import sys
import tempfile
import time
import tkinter as tk
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
from window import TOOLS, analysis_gui, kit  # noqa: E402

failures = []   # the checks that failed, for the summary line


def check(ok, message):
    """Print one line: 'ok' or 'FAIL' and message."""
    print(("  ok   " if ok else "  FAIL ") + message, flush=True)
    if not ok:
        failures.append(message)


def widgets(w):
    """w and every widget inside it, in the order they were made."""
    yield w
    for child in w.winfo_children():
        yield from widgets(child)


def pump(root, seconds):
    """Run the Tk event loop for this many seconds."""
    end = time.time() + seconds
    while time.time() < end:
        root.update()
        time.sleep(0.02)


def same_settings(a, b):
    """Equal settings, reading numbers written as text as numbers ("10.0" and 10.0)."""
    if isinstance(a, dict) or isinstance(b, dict):
        a, b = a or {}, b or {}
        return isinstance(a, dict) and isinstance(b, dict) and all(same_settings(a.get(k), b.get(k))
                                                                   for k in set(a) | set(b))
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(a) == bool(b)
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return str(a if a is not None else "").strip() == str(b if b is not None else "").strip()


def process_tree(pid):
    """pid and all its descendants, as strings."""
    found, todo = {str(pid)}, [str(pid)]
    while todo:
        children = subprocess.run(["pgrep", "-P", todo.pop()], capture_output=True, text=True).stdout.split()
        found.update(children)
        todo += children
    return found


def states(pids):
    """ps state letters of the processes in pids that still exist (not zombies)."""
    out = {}
    for p in pids:
        s = subprocess.run(["ps", "-o", "stat=", "-p", p], capture_output=True, text=True).stdout.strip()
        if s and not s.startswith("Z"):
            out[p] = s
    return out


def open_window(root, name):
    """A hidden analysis window of tool name, and its test hooks."""
    win = tk.Toplevel(root)
    win.withdraw()
    analysis_gui(win, root, tool_name=name)
    return win, win.analysis


def long_run(root, hooks, folder):
    """Start a run that lasts well over the test's few seconds (100,000 sampled runs); return its processes."""
    hooks["form"].set(kit.preset_settings(__import__("hit_rates"), "fig3a_null"))   # tools/hit_rates.py
    hooks["form"].vars["simulations.blocks"].set("0-99")
    hooks["save_dir"].set(folder)
    hooks["run"]()
    pump(root, 5)
    return process_tree(hooks["runner"].proc.pid) if hooks["runner"].proc is not None else set()


def check_launcher():
    """Build the launcher, press each analysis button, and see its window open (mainloop replaced by this)."""
    from main import launcher

    def instead_of_mainloop(root):
        root.update()
        buttons = [b for b in widgets(root) if b.winfo_class() in ("Button", "TButton")]
        names = [b.cget("text") for b in buttons]
        titles = [__import__(n).TITLE for n in TOOLS]                     # tools/*.py
        check(names == titles + ["Quit"], f"launcher buttons: {names}")
        for button in buttons[:-1]:
            button.invoke()
            root.update()
            opened = [w for w in root.winfo_children() if isinstance(w, tk.Toplevel)]
            check(len(opened) == 1 and "analysis" in opened[0].__dict__, f"{button.cget('text')} opens its window")
            for w in opened:
                if "analysis" in w.__dict__:
                    w.analysis["back"]()
                else:
                    w.destroy()
        root.destroy()
    with mock.patch.object(tk.Tk, "mainloop", instead_of_mainloop):
        launcher()


def check_presets(root, folder):
    """1. Each window loads each of the paper's settings, and saves and loads it again, unchanged."""
    for name in TOOLS:
        win, hooks = open_window(root, name)
        tool = __import__(name)
        for i, preset in enumerate(tool.PRESETS):
            hooks["preset"].current(i)
            hooks["load_preset"]()
            got = hooks["form"].get()
            ok = same_settings(got, kit.preset_settings(tool, preset))
            path = os.path.join(folder, f"{name}_{preset}.json")
            kit.save_settings(tool, got, path)
            hooks["form"].set(kit.merged(tool.DEFAULTS, {}))   # the defaults, so the load below must change the form
            hooks["form"].set(kit.load_settings(tool, path))
            check(ok and same_settings(hooks["form"].get(), got), f"{name}: {preset}")
        win.destroy()


def check_bad_number(root):
    """2. A bad number in the form is refused with a message, and nothing runs."""
    win, hooks = open_window(root, "reruns")
    hooks["form"].vars["reruns.n"].set("twenty")
    with mock.patch("tkinter.messagebox.showerror") as shown:
        hooks["run"]()
        pump(root, 0.5)
    check(shown.called and hooks["runner"].proc is None, "run refused with a message: "
          + (shown.call_args[0][1] if shown.called else "no message"))
    win.destroy()


def check_run_control(root, folder, how):
    """3-5. Start a long run, then end it by how ('stop', after a second Run and Pause and Resume; 'back'; 'close');
    no process of the run may be left."""
    win, hooks = open_window(root, "hit_rates")
    pids = long_run(root, hooks, folder)
    check(len(pids) > 1, f"{how}: run started with {len(pids) - 1} worker processes")
    if how == "stop":
        log_before = hooks["runner"].log.get("1.0", "end")
        hooks["run"]()
        pump(root, 0.5)
        added = hooks["runner"].log.get("1.0", "end")[len(log_before) - 2:]   # what the second Run wrote
        check("still going" in added, "second run refused")
        hooks["pause"]()
        pump(root, 1)
        paused = states(pids)
        check(paused and all(s.startswith("T") for s in paused.values()), "pause stops every process")
        hooks["pause"]()
        pump(root, 1)
        check(not any(s.startswith("T") for s in states(pids).values()), "resume continues them")
        hooks["stop"]()
    elif how == "back":
        hooks["back"]()
    else:
        win.destroy()
    pump(root, 3)
    left = states(pids)
    check(not left, f"{how}: {len(left)} processes left")
    for p in left:
        subprocess.run(["kill", "-9", p])
    try:
        win.destroy()
    except tk.TclError:
        pass


def main():
    if os.name == "nt":
        raise SystemExit("these tests use ps and pgrep; run them on macOS or Linux")
    print("0. Launcher")
    check_launcher()
    root = tk.Tk()
    root.withdraw()
    tmp = tempfile.mkdtemp(prefix="gui_smoke_")
    print("1. Windows open; the paper's settings load and come back unchanged")
    check_presets(root, tmp)
    print("2. A bad number is refused")
    check_bad_number(root)
    print("3-5. Second run, Pause, Stop, Back, closing the window")
    for how in ("stop", "back", "close"):
        check_run_control(root, tmp, how)
    root.destroy()
    shutil.rmtree(tmp, ignore_errors=True)
    print("ALL PASSED" if not failures else f"{len(failures)} FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
