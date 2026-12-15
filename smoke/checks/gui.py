"""The app (app/main.py, app/window.py): the launcher and every analysis window, driven without showing them.

Dialogs (file choosers, message boxes) are replaced by stand-ins that record what would have been shown. Any error
raised inside a Tk callback fails the check (Tk would only print it)."""
import os
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager
from unittest import mock

from harness import ROOT, TOOLS, Fail, check, same_file, tool_module, tool_settings, write_settings, write_text
from small import FILES, settings_for

NEEDS = ("display",)


def app_modules():
    """tkinter and the analysis windows' module (app/window.py), with app/ on the path as main.py sets it."""
    import tkinter as tk
    app = os.path.join(ROOT, "app")
    if app not in sys.path:
        sys.path.insert(0, app)
    tool_module("toolkit")
    import window as analysis
    return tk, analysis


@contextmanager
def app(ctx):
    """A hidden Tk root, the analysis module and the list of (kind, args) of message boxes that would have been
    shown. Errors inside Tk callbacks fail the check when the block ends."""
    tk, analysis = app_modules()
    root = tk.Tk()
    root.withdraw()
    errors, shown = [], []
    root.report_callback_exception = lambda *exc: errors.append(exc)

    def recorder(kind):
        return lambda *args, **kwargs: shown.append((kind, args))
    patches = [mock.patch(f"tkinter.messagebox.{kind}", side_effect=recorder(kind))
               for kind in ("showerror", "showinfo", "showwarning")]
    for p in patches:
        p.start()
    try:
        yield root, analysis, shown
    finally:
        for p in patches:
            p.stop()
        for w in root.winfo_children():          # stop any run a window still has
            try:
                if "analysis" in w.__dict__:
                    w.analysis["stop"]()
            except Exception:
                pass
        pump(root, 0.3)
        root.destroy()
    if errors:
        last_lines = ["".join(traceback.format_exception(*e)).strip().splitlines()[-1] for e in errors[:5]]
        raise Fail("errors inside the app's callbacks:\n" + "\n".join(last_lines))


def pump(root, seconds):
    """Let Tk handle its events for a while."""
    end = time.time() + seconds
    while time.time() < end:
        root.update()
        time.sleep(0.02)


def window(root, analysis, name):
    """A hidden analysis window of tool name, and its hooks (win.analysis)."""
    import tkinter as tk
    win = tk.Toplevel(root)
    win.withdraw()
    analysis.analysis_gui(win, root, tool_name=name)
    return win, win.analysis


def wait_done(root, h, timeout=600):
    """Wait until the window's run ends; stops it and fails after timeout seconds."""
    end = time.time() + timeout
    pump(root, 0.3)
    while h["runner"].proc is not None:
        if time.time() > end:
            h["stop"]()
            raise Fail(f"the run did not finish in {timeout} s")
        pump(root, 0.2)
    pump(root, 0.5)


def errors_shown(shown):
    """The messages of the error boxes that would have been shown."""
    return [args[1] for kind, args in shown if kind == "showerror"]


def run_refused(h, shown):
    """Press Run: whether it showed an error and started nothing."""
    del shown[:]
    h["run"]()
    return errors_shown(shown) and h["runner"].proc is None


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


def widgets(w):
    """w and every widget inside it."""
    yield w
    for child in w.winfo_children():
        yield from widgets(child)


def type_into(entry, text):
    """Replace an entry's text."""
    entry.delete(0, "end")
    entry.insert(0, text)


def process_group(pid):
    """The pids of the processes in process group pid."""
    return subprocess.run(["pgrep", "-g", str(pid)], capture_output=True, text=True).stdout.split()


def started_run(root, h, seconds=60):
    """After Run: the pid of the run's process group, once it holds the tool and a worker (giving up after 4 s plus
    up to `seconds` more, for a loaded machine), and the pids in that group."""
    pump(root, 4)
    pid = h["runner"].proc.pid
    end = time.time() + seconds
    while len(process_group(pid)) < 2 and time.time() < end:
        pump(root, 0.5)
    return pid, process_group(pid)


# ---- the launcher and windows ------------------------------------------------------------------------------------

@check(needs=NEEDS)
def launcher_opens_every_window(ctx):
    """The launcher shows a button for each of the eight analyses, in order, and Quit, and no other; each opens one
    window and hides the launcher, and the window's Back shows the launcher again."""
    tk, _ = app_modules()
    import main as launcher
    seen = []

    def instead_of_mainloop(root):
        root.update()
        root.report_callback_exception = lambda *exc: seen.append(("error", exc))
        buttons = [b for b in widgets(root) if b.winfo_class() in ("Button", "TButton")]
        seen.append(("buttons", [b.cget("text") for b in buttons]))
        for b in buttons[:-1]:                          # all but Quit
            b.invoke()
            pump(root, 0.5)
            opened = [w for w in root.winfo_children() if isinstance(w, tk.Toplevel)]
            seen.append(("opened", b.cget("text"), len(opened), root.state()))
            for w in opened:
                if "analysis" in w.__dict__:
                    w.analysis["back"]()
                    pump(root, 0.2)
                    seen.append(("back", b.cget("text"), root.state()))
                else:
                    w.destroy()
            root.deiconify()
            pump(root, 0.2)
        root.destroy()

    def message(*args, **kwargs):
        seen.append(("message", args))
    with mock.patch.object(tk.Tk, "mainloop", instead_of_mainloop), \
            mock.patch("tkinter.messagebox.showerror", side_effect=message):
        launcher.launcher()
    buttons = next(x[1] for x in seen if x[0] == "buttons")
    titles = [tool_module(n).TITLE for n in TOOLS]
    ctx.equal(buttons, titles + ["Quit"], "launcher buttons")
    bad = [x for x in seen if x[0] in ("error", "message") or (x[0] == "opened" and x[2] != 1)]
    ctx.expect(not bad, f"problems opening windows: {bad[:4]}")
    ctx.expect(all(x[3] == "withdrawn" for x in seen if x[0] == "opened"), "the launcher stays shown behind a window")
    backs = [x for x in seen if x[0] == "back"]
    ctx.equal(len(backs), 8, "analysis windows closed with Back")
    ctx.expect(all(x[2] == "normal" for x in backs), f"Back did not show the launcher again: {backs}")


@check(needs=NEEDS, timeout=600)
def presets_load_and_come_back(ctx):
    """Every preset loads into its window and the form gives back the preset; Defaults gives back the defaults; Save
    then Load JSON (dialogs stood in) gives back the preset's settings; no error message is shown."""
    with app(ctx) as (root, analysis, shown):
        kit = tool_module("toolkit")
        n = 0
        for name in TOOLS:
            win, h = window(root, analysis, name)
            tool = tool_module(name)
            for i, preset in enumerate(tool.PRESETS):
                h["preset"].current(i)
                h["load_preset"]()
                got = h["form"].get()
                ctx.expect(same_settings(got, kit.preset_settings(tool, preset)), f"{name} {preset}: form differs")
                path = os.path.join(ctx.tmp, f"{name}_{i}.json")
                with mock.patch("tkinter.filedialog.asksaveasfilename", return_value=path):
                    h["save_json"]()
                h["defaults"]()
                ctx.expect(same_settings(h["form"].get(), kit.merged(tool.DEFAULTS, {})), f"{name}: Defaults")
                with mock.patch("tkinter.filedialog.askopenfilename", return_value=path):
                    h["load_json"]()
                ctx.expect(same_settings(h["form"].get(), got), f"{name} {preset}: after Save and Load JSON")
                n += 1
            h["preset"].set("")
            h["load_preset"]()                              # nothing chosen: a message, not an error
            win.destroy()
        ctx.expect(not errors_shown(shown), f"error messages: {errors_shown(shown)[:3]}")
        return f"{n} presets"


@check(needs=NEEDS)
def wrong_and_broken_settings_files_are_refused(ctx):
    """Load JSON refuses another tool's settings, a broken JSON file and a file that is not settings, with a
    message; the form keeps what it had."""
    with app(ctx) as (root, analysis, shown):
        win, h = window(root, analysis, "reruns")
        before = h["form"].get()
        other = write_settings(ctx, "hit_rates", tool_settings("hit_rates"), "other.json")
        broken = write_text(os.path.join(ctx.tmp, "broken.json"), '{"tool": "reruns", "simulations": {')
        listing = write_text(os.path.join(ctx.tmp, "list.json"), "[1, 2, 3]")
        for path in (other, broken, listing):
            del shown[:]
            with mock.patch("tkinter.filedialog.askopenfilename", return_value=path):
                h["load_json"]()
            ctx.expect(errors_shown(shown), f"{os.path.basename(path)}: no message")
            ctx.expect(same_settings(h["form"].get(), before), f"{os.path.basename(path)}: the form changed")
        with mock.patch("tkinter.filedialog.askopenfilename", return_value=""):
            h["load_json"]()                                 # dialog cancelled: nothing happens
        win.destroy()


@check(needs=NEEDS)
def every_number_field_refuses_text(ctx):
    """In every window, each number field set to 'abc' is refused: get() raises an error naming the field, Run shows
    a message and starts nothing, and Save JSON shows a message and writes no file. Each parameter-vector entry that
    variant e uses, set to 'abc', makes Run show a message and start nothing. No refused run makes a results folder."""
    vector = "simulations.vector."
    with app(ctx) as (root, analysis, shown):
        needed = tool_module("toolkit").needed("e")
        n = 0
        for name in TOOLS:
            win, h = window(root, analysis, name)
            h["save_dir"].set(os.path.join(ctx.tmp, name))
            form = h["form"]
            for path, kind in form.kinds.items():
                in_vector = path.startswith(vector)
                if kind not in ("int", "float") and not in_vector:
                    continue
                h["defaults"]()
                if in_vector:
                    form.vars["simulations.source"].set("vector")
                    form.vars["simulations.variant"].set("e")
                    if path.rsplit(".", 1)[1] not in needed:
                        continue
                form.vars[path].set("abc")
                try:
                    form.get()
                    if not in_vector:
                        raise Fail(f"{name}: {path} = 'abc' accepted by the form")
                except ValueError as e:
                    ctx.expect(form.labels[path] in str(e), f"{name}: the message does not name {path}: {e}")
                ctx.expect(run_refused(h, shown), f"{name}: Run with {path} = 'abc'")
                saved = os.path.join(ctx.tmp, f"{name}_{path}.json")
                del shown[:]
                with mock.patch("tkinter.filedialog.asksaveasfilename", return_value=saved):
                    h["save_json"]()
                if not in_vector:       # the form saves text in a vector entry as it is (Run refuses it)
                    ctx.expect(errors_shown(shown) and not os.path.exists(saved),
                               f"{name}: Save JSON with {path} = 'abc' showed no message or wrote the file")
                n += 1
            ctx.expect(not os.path.exists(os.path.join(ctx.tmp, name)), f"{name}: a refused run made a folder")
            win.destroy()
        return f"{n} fields"


@check(needs=NEEDS)
def impossible_settings_are_refused_before_running(ctx):
    """Run refuses, with a message and starting nothing, 0 steps, an unknown variant, two variants (as an old
    settings file may give), Y below 0, blocks backwards, a specialization threshold above 1, 0 workers and a save
    folder it cannot write."""
    with app(ctx) as (root, analysis, shown):
        win, h = window(root, analysis, "hit_rates")
        h["save_dir"].set(os.path.join(ctx.tmp, "out"))
        for path, value in [("simulations.steps", "0"), ("simulations.variant", "q"), ("simulations.variant", "a, e"),
                            ("simulations.Y", "-1"), ("simulations.blocks", "5-3"), ("scoring.s_min", "3")]:
            h["defaults"]()
            h["form"].vars[path].set(value)
            ctx.expect(run_refused(h, shown), f"{path} = {value}: not refused")
        h["defaults"]()
        h["workers"].set("0")
        ctx.expect(run_refused(h, shown), "0 workers: not refused")
        h["workers"].set("2")
        h["save_dir"].set("/dev/null/cannot")
        ctx.expect(run_refused(h, shown), "an unwritable save folder: not refused")
        win.destroy()


def check_source_rows(ctx, root, analysis):
    """In every window, each source shows exactly its rows, and each variant enables exactly its vector entries."""
    needed = tool_module("toolkit").needed
    for name in TOOLS:
        win, h = window(root, analysis, name)
        form = h["form"]
        for source in tool_module(name).SOURCES:
            form.vars["simulations.source"].set(source)
            form._show_rows()
            root.update()
            for key, (row, where) in form.sim_rows.items():
                ctx.expect((row.winfo_manager() == "pack") == (source in where),
                           f"{name}, source {source}: row {key} {'hidden' if source in where else 'shown'}")
        if form.vector_entries:
            for v in "abcdefghi":
                form.vars["simulations.variant"].set(v)
                root.update()
                used = set(needed(v))
                for k, entry in form.vector_entries.items():
                    ctx.expect((str(entry.cget("state")) == "normal") == (k in used), f"{name}: variant {v}, {k}")
        win.destroy()


def check_range_dialog(ctx, root, analysis, shown):
    """hit_rates' parameter-range dialog: fixing mu sets the ranges, 'abc' is refused with the dialog left open,
    and Default ranges clears them."""
    import tkinter as tk
    win, h = window(root, analysis, "hit_rates")
    form = h["form"]
    form.vars["simulations.variant"].set("e")

    def dialog():
        form._edit_bounds()
        root.update()
        top = [w for w in form.rows_frame.winfo_children() if isinstance(w, tk.Toplevel)][-1]
        entries = [w for w in top.winfo_children() if w.winfo_class() == "TEntry"]
        buttons = {w.cget("text"): w for w in top.winfo_children() if w.winfo_class() == "TButton"}
        return top, entries, buttons
    top, entries, buttons = dialog()
    names = [n for n, _, _ in tool_module("toolkit").sampled_bounds("e")]
    ctx.equal(len(entries), 2 * len(names), "range entries")       # low and high of each parameter
    i = names.index("mu")
    type_into(entries[2 * i], "0.001")
    type_into(entries[2 * i + 1], "0.001")
    buttons["OK"].invoke()
    root.update()
    ctx.equal(form.get()["simulations"]["bounds"], {"mu": [0.001, 0.001]}, "ranges after fixing mu")
    top, entries, buttons = dialog()
    type_into(entries[0], "abc")
    del shown[:]
    buttons["OK"].invoke()
    root.update()
    ctx.expect(errors_shown(shown) and top.winfo_exists(), "'abc' as a range: no message, or the dialog closed")
    buttons["Default ranges"].invoke()
    root.update()
    ctx.equal(form.get()["simulations"]["bounds"], {}, "ranges after Default ranges")
    win.destroy()


@check(needs=NEEDS)
def sources_show_their_rows(ctx):
    """Choosing a source shows exactly that source's rows; the vector entries a variant does not use are disabled;
    the parameter-range dialog fixes a range, refuses text, and resets the ranges."""
    with app(ctx) as (root, analysis, shown):
        check_source_rows(ctx, root, analysis)
        check_range_dialog(ctx, root, analysis, shown)


def gui_run(ctx, root, analysis, name, settings, workers=2):
    """Open tool name's window, run settings into ctx.tmp/gui and wait for the end; returns the window and hooks."""
    win, h = window(root, analysis, name)
    h["form"].set(settings)
    h["workers"].set(str(workers))
    h["save_dir"].set(os.path.join(ctx.tmp, "gui"))
    h["run"]()
    ctx.expect(h["runner"].proc is not None, f"{name}: the run did not start")
    wait_done(root, h)
    return win, h


def check_results_tab(ctx, root, h, name, folder):
    """The Results tab after a run into folder: open, with summary.txt's text and every plot drawn; Save Plots writes
    one PNG per plot."""
    ctx.expect(h["notebook"].select() == str(h["results"]), f"{name}: the Results tab did not open")
    with open(os.path.join(folder, "summary.txt")) as f:
        ctx.expect(f.read().strip() in h["summary"].get("1.0", "end"),
                   f"{name}: the Results tab's summary differs from summary.txt")
    titles = list(h["chooser"].cget("values"))
    ctx.expect(titles, f"{name}: no plots")
    for i, title in enumerate(titles):
        h["chooser"].current(i)
        h["show_plot"]()
        root.update()
        ctx.expect(h["plot_area"].winfo_children(), f"{name}: plot {title!r} not drawn")
    h["save_plots"]()
    wait_done(root, h, 300)
    ctx.equal(len(os.listdir(os.path.join(folder, "plots"))), len(titles), f"{name}: PNGs saved")


@check(needs=NEEDS, timeout=1800)
def tiny_runs_through_the_app(ctx):
    """Each window runs a few short simulations and ends with status Done; the Results tab opens with the summary
    and every plot drawn; Save Plots writes a PNG per plot; the command shown starts 'python tools/'; and the
    command line, run on the settings the window saved, writes the same files."""
    with app(ctx) as (root, analysis, shown):
        for name in TOOLS:
            win, h = gui_run(ctx, root, analysis, name, settings_for(name))
            folder = h["state"]["folder"]
            ctx.expect(h["status"].get().startswith("Done"), f"{name}: status {h['status'].get()!r}")
            check_results_tab(ctx, root, h, name, folder)
            ctx.expect(h["command"]().startswith("python tools/"), f"{name}: the command shown: {h['command']()}")
            cli = os.path.join(ctx.tmp, f"cli_{name}")
            ctx.tool(name, "run", os.path.join(folder, "settings.json"), "--out", cli, "--workers", "2", timeout=600)
            for f in FILES[name]:
                ctx.expect(same_file(os.path.join(folder, f), os.path.join(cli, f)),
                           f"{name}: {f} differs from the command line's")
            win.destroy()
        ctx.expect(not errors_shown(shown), f"messages: {errors_shown(shown)[:3]}")
        return f"{len(TOOLS)} tools"


@check(needs=NEEDS, timeout=900)
def results_tab_opens_only_its_own_folders(ctx):
    """Open Results Folder shows a folder of its own tool and refuses another tool's folder and an empty folder,
    keeping its own open."""
    with app(ctx) as (root, analysis, shown):
        folders = {}
        for name in ("hit_rates", "population_time"):
            folders[name] = os.path.join(ctx.tmp, name)
            settings = write_settings(ctx, name, settings_for(name), f"{name}.json")
            ctx.tool(name, "run", settings, "--out", folders[name], "--workers", "2", timeout=600)
        os.makedirs(os.path.join(ctx.tmp, "empty"))
        win, h = window(root, analysis, "hit_rates")
        with mock.patch("tkinter.filedialog.askdirectory", return_value=folders["hit_rates"]):
            h["choose_results"]()
        root.update()
        ctx.expect(h["chooser"].cget("values") and not errors_shown(shown), "its own folder did not open")
        for other in (folders["population_time"], os.path.join(ctx.tmp, "empty")):
            del shown[:]
            with mock.patch("tkinter.filedialog.askdirectory", return_value=other):
                h["choose_results"]()
            root.update()
            ctx.expect(errors_shown(shown), f"{os.path.basename(other)}: opened without a message")
            ctx.equal(h["state"]["folder"], folders["hit_rates"], "the open folder after a refusal")
        win.destroy()


@check(needs=NEEDS, timeout=600)
def stop_and_back_leave_nothing_running(ctx):
    """A long run (100 blocks, 2 workers): a second Run is refused, Pause stops all its processes, Stop ends them
    all; Back during a run ends them all too."""
    with app(ctx) as (root, analysis, _):
        for how in ("stop", "back"):
            win, h = window(root, analysis, "hit_rates")
            h["form"].set(tool_settings("hit_rates", {"simulations": {"variant": "e", "Y": "10.0", "blocks": "0-99"}}))
            h["save_dir"].set(os.path.join(ctx.tmp, how))
            h["workers"].set("2")
            h["run"]()
            pid, group = started_run(root, h)
            ctx.expect(len(group) >= 2, f"{how}: {len(group)} processes in the run")
            if how == "stop":
                h["run"]()
                pump(root, 0.3)
                ctx.expect("still going" in h["runner"].log.get("1.0", "end"), "a second run was not refused")
                h["pause"]()
                pump(root, 1)
                states = subprocess.run(["ps", "-o", "stat=", "-g", str(pid)], capture_output=True,
                                        text=True).stdout.split()
                ctx.expect(states and all(s.startswith("T") for s in states), f"paused: {states}")
                h["pause"]()
                h["stop"]()
            else:
                h["back"]()
            pump(root, 3)
            left = process_group(pid)
            ctx.expect(not left, f"{how}: {len(left)} processes left")
            try:
                win.destroy()
            except Exception:
                pass


@check(needs=NEEDS)
def save_folder_works_anywhere(ctx):
    """The save folder: results/<tool> in the code folder while it can be written, else a folder in Documents; a
    chosen folder (or --save-folder) is used by every window, and a chosen one in the next session too (its settings
    file goes to a stand-in home here); a file inside the code folder is kept relative to it, one outside in full."""
    from pathlib import Path
    tk, analysis = app_modules()
    tool = tool_module("hit_rates")
    home = Path(ctx.tmp) / "home"
    (home / "Documents").mkdir(parents=True)
    config = home / "settings" / "app.json"
    locked = Path(ctx.tmp) / "read only code"
    locked.mkdir()
    with mock.patch.object(analysis.Path, "home", return_value=home), \
            mock.patch.object(analysis, "config_file", return_value=config), \
            mock.patch.dict(analysis.SAVE, {"folder": None}):
        ctx.equal(analysis.save_folder(tool), str(analysis.ROOT / "results" / "hit_rates"), "default save folder")
        os.chmod(locked, 0o555)
        try:
            with mock.patch.object(analysis, "ROOT", locked):
                ctx.equal(analysis.save_folder(tool), str(home / "Documents" / "No Built-In Winners results" /
                                                          "hit_rates"), "save folder of a read-only copy")
        finally:
            os.chmod(locked, 0o755)
        chosen = str(Path(ctx.tmp) / "my runs")
        analysis.remember(chosen)
        ctx.equal(analysis.save_folder(tool), chosen, "a chosen folder, in this session")
        analysis.SAVE["folder"] = None
        ctx.equal(analysis.save_folder(tool), chosen, "a chosen folder, in the next session")
        analysis.remember(str(Path(ctx.tmp) / "once"), keep=False)
        ctx.equal(analysis.save_folder(tool), str(Path(ctx.tmp) / "once"), "--save-folder")
        analysis.SAVE["folder"] = None
        ctx.equal(analysis.save_folder(tool), chosen, "--save-folder is not kept")
        ctx.expect(not analysis.writable("/dev/null/x"), "a folder under a file counts as writable")
    ctx.equal(analysis.portable(str(analysis.ROOT / "data" / "hit_counts.csv")), os.path.join("data", "hit_counts.csv"),
              "a data file's path")
    ctx.equal(analysis.portable("/elsewhere/x.csv"), "/elsewhere/x.csv", "a path outside the code folder")


def texts(w):
    """The text of every label inside w."""
    out = []
    for x in widgets(w):
        try:
            out.append(str(x.cget("text")))
        except Exception:
            pass
    return out


@check(needs=NEEDS)
def form_details_and_folder_buttons(ctx):
    """The parts of a window the other checks do not press: the curves say to choose one variant when two are given,
    and for sampled runs draw the first parameter sets of the block and run chosen; a tooltip shows after its delay
    and hides on leaving, and none shows if the pointer leaves first; Save to a folder that cannot be written shows
    a message; Choose… refuses a folder that cannot be written, and keeps one that can; Show Folder makes the folder
    and opens it, and Show Folder on the Results tab opens the run's folder (the file browser stood in); Pause with
    nothing running does nothing; app/main.py --help prints its usage."""
    from pathlib import Path
    with app(ctx) as (root, analysis, shown):
        win, h = window(root, analysis, "hit_rates")
        form = h["form"]
        form.set(tool_settings("hit_rates", {"simulations": {"variant": "a, e"}}))
        pump(root, 0.5)
        ctx.expect(any("Choose one model variant" in t for t in texts(form.curves)), "two variants: no message")
        form.set(tool_settings("hit_rates", {"simulations": {"variant": "e", "blocks": "2", "first": 10}}))
        pump(root, 0.5)
        ctx.expect(any("block 2, from run 10" in t for t in texts(form.curves)),
                   f"curves of block 2 from run 10 not described: {texts(form.curves)}")
        drawn, _ = form._curve_params("e")
        kit = tool_module("toolkit")
        ctx.equal(drawn, kit.draw_params("e", 1.0, 10 + analysis.CURVE_RUNS, b=2)[10:], "parameter sets drawn")

        label = analysis.ttk.Label(win, text="x")
        tip = analysis.Tooltip(label, "help text")
        tip.enter()
        pump(root, 0.7)
        ctx.expect(tip.tip is not None, "tooltip not shown after its delay")
        tip.leave()
        ctx.expect(tip.tip is None and tip.pending is None, "tooltip not hidden on leaving")
        tip.enter()
        tip.leave()
        pump(root, 0.7)
        ctx.expect(tip.tip is None, "tooltip shown although the pointer left first")

        del shown[:]
        with mock.patch.object(analysis.filedialog, "asksaveasfilename", return_value="/dev/null/x.json"):
            h["save_json"]()
        ctx.expect(errors_shown(shown), "Save to a folder that cannot be written: no message")

        home = Path(ctx.tmp) / "home"
        with mock.patch.object(analysis, "config_file", return_value=home / "app.json"), \
                mock.patch.dict(analysis.SAVE, {"folder": None}):
            before = h["save_dir"].get()
            del shown[:]
            with mock.patch.object(analysis.filedialog, "askdirectory", return_value="/dev/null/runs"):
                h["choose_folder"]()
            ctx.expect(errors_shown(shown) and h["save_dir"].get() == before, "an unwritable folder was chosen")
            chosen = str(Path(ctx.tmp) / "chosen runs")
            with mock.patch.object(analysis.filedialog, "askdirectory", return_value=chosen):
                h["choose_folder"]()
            ctx.equal(h["save_dir"].get(), chosen, "the chosen folder")
            ctx.expect((home / "app.json").exists() and chosen in (home / "app.json").read_text(),
                       "the chosen folder is not remembered")
            with mock.patch.object(analysis.filedialog, "askdirectory", return_value=""):
                h["choose_folder"]()
            ctx.equal(h["save_dir"].get(), chosen, "the folder after Cancel")
            with mock.patch.object(analysis.subprocess, "Popen") as opened:
                h["show_folder"]()
                ctx.expect(os.path.isdir(chosen), "Show Folder did not make the folder")
                ctx.expect(opened.called and opened.call_args[0][0][-1] == chosen, "Show Folder opened nothing")
                h["state"]["folder"] = chosen
                h["reveal"]()
                ctx.equal(opened.call_args[0][0][-1], chosen, "Results' Show Folder")
        h["pause"]()
        ctx.expect(h["runner"].proc is None and not h["runner"].paused, "Pause with nothing running")
        win.destroy()
    p = ctx.run(["python", os.path.join(ROOT, "app", "main.py"), "--help"])
    ctx.expect("--save-folder" in p.stdout, f"app/main.py --help: {p.stdout}")
