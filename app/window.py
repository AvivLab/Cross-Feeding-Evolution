"""The window of one analysis tool (one of the scripts in code_release/tools/); app/main.py opens them.

Setup tab: the settings form, example settings to start from, Open/Save settings, Reset, the save folder, and
Run, Pause, Stop and Back. Run saves the settings in a new folder inside the save folder and runs

    python tools/<tool>.py run <folder>/settings.json --out <folder>

from the code_release folder (shown in the window, to copy into a terminal; it writes the same files).
Results tab: the summary and plots of a results folder, the last run's or any other.
"""
import importlib
import json
import os
import queue
import shlex
import signal
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from tkinter import font as tkfont

import numpy as np

ROOT = Path(__file__).resolve().parents[1]            # code_release/
sys.path.insert(0, str(ROOT / "tools"))
import toolkit as kit  # noqa: E402
from model import death_probability, reproduction_probability  # noqa: E402  (simulation/, on the path kit sets)

# The analysis windows, in the launcher's order.
TOOLS = ["hit_rates", "reruns", "restarts", "persistence", "event_order", "population_size", "population_time", "trait_dynamics"]
ALL_Y = "all 11 Y values"           # shown for the tools' keyword "grid" (the paper says "Y values", not "grid")
CHOICES = {"Y": [ALL_Y] + [repr(y) for y in kit.Y_GRID]}      # offered in the combo boxes


def last_key(path):
    """The last part of a settings path ("simulations.Y" -> "Y")."""
    return path.rsplit(".", 1)[-1]


def to_settings(key, text):
    """A field's text as the settings hold it: "all 11 Y values" is the tools' keyword "grid"."""
    return "grid" if key == "Y" and str(text).strip() == ALL_Y else text


def on_form(key, value):
    """A setting as the form shows it: the keyword "grid" (for Y) as "all 11 Y values"."""
    return ALL_Y if key == "Y" and str(value).strip().lower() == "grid" else value
# The four ways to choose the simulations (toolkit.SOURCES), as the window names them.
SOURCE_NAMES = {"sampled": "Draw parameters at random", "runs": "Specific runs, by number",
                "vector": "One parameter set", "file": "Runs from a file"}
VARIANT_NAMES = {v: name for v, (name, _, _) in kit.VARIANTS.items()}   # the variant list, as shown
# The parameter vector's entries: a label, and what the parameter is (its tooltip, and the ranges dialog).
VECTOR_LABELS = {"cost": "maintenance cost c_m", "lam": "death decay λ", "eps": "repro. steepness ε",
                 "omega": "repro. midpoint ω", "p_const": "constant repro. p_c", "phi_percent": "flow fraction φ (%)",
                 "A0": "initial Task A A0", "E0": "initial energy E_init", "mu": "mutation rate μ_m",
                 "sigma": "mutation scale σ_m"}
PARAMETERS = {
    "cost": "maintenance cost c_m: energy deducted from each organism every time step",
    "lam": "death decay λ: death probability e^(-λE) above zero energy, when death is energy-graded",
    "eps": "reproduction steepness ε: steepness of the sigmoid, when reproduction is energy-graded",
    "omega": "reproduction midpoint ω: the sigmoid's midpoint energy when reproduction is energy-graded; the "
             "division threshold when it is a threshold",
    "p_const": "constant reproduction probability p_c per time step, when only death depends on energy",
    "phi_percent": "flow fraction φ (in percent): each organism's outflow probability per time step, and the share of "
                   "each metabolite washed out",
    "A0": "initial Task A allocation A0: every organism's starting fraction of metabolic capacity allocated to Task A "
          "(B = 1 - A)",
    "E0": "initial energy E_init of every organism",
    "mu": "mutation rate μ_m: probability that an offspring mutates",
    "sigma": "mutation scale σ_m: largest trait step of a mutation (A stays within 0 and 1)",
}
# The death and reproduction rules a model variant combines (simulation/model.py, VARIANTS).
DEATH = {"none": "no death (organisms leave only by outflow)",
         "graded": "energy-graded death: less likely with more energy",
         "threshold": "threshold death: only when energy runs out"}
REPRODUCTION = {"constant": "constant reproduction, the same at every energy",
                "graded": "energy-graded reproduction: more likely with more energy",
                "threshold": "threshold reproduction: divides once energy reaches omega"}
VARIANT_TIP = "\n".join(f"{name}: {DEATH[d]}; {REPRODUCTION[r]}" for name, d, r in kit.VARIANTS.values())
SIM_FIELDS = [  # key, label, kind, shown for these sources, hint beside the field
    ("variant", "Model variant", "variant", {"sampled", "vector", "file"},
     "a death rule and a reproduction rule; their curves are drawn below"),
    ("Y", "Y", "Y", {"sampled", "vector", "file"}, "Task B/Task A energy yield ratio: one or more values, or all 11 "
                                                   "Y values, 10^-4 to 10"),
    ("blocks", "Blocks", "text", {"sampled"}, "e.g. 0 or 0-9; each block draws its own parameters and seeds"),
    ("first", "First run in each block", "int", {"sampled"}, "0 to 999"),
    ("count", "Runs per block", "int", {"sampled", "vector"}, "up to 1000 (for one parameter set: seeds to try)"),
    ("runs", "Runs (variant Y run; ...)", "text", {"runs"}, "e.g. e 10 51234; e 1 2345, all of one variant "
                                                                 "(run = 1000 x block + r)"),
    ("seeds", "Seeds", "text", {"vector"}, "e.g. 1-20 or 5, 9; blank: as many standard seeds as 'Number of seeds'"),
    ("file", "File or folder", "file", {"file"}, "a CSV of runs, or a results folder of these tools"),
    ("where", "Keep rows where", "text", {"file"}, "e.g. variant=e (column=value, several with commas)"),
    ("hits_only", "Hits only", "bool", {"file", "sampled"}, "keep only the runs scored as hits (where scored)"),
    ("N0", "Initial population N0", "int", {"sampled", "runs", "vector", "file"},
     "organisms at the start of each run"),
    ("inflow", "M1 inflow", "float", {"sampled", "runs", "vector", "file"},
     "M1 added per time step; sets how many organisms the chemostat can feed"),
    ("steps", "Time steps G", "int", {"sampled", "runs", "vector", "file"},
     "length of each run; runs are scored at the end"),
]
# Rows whose label and hint differ for one source: key -> {source: (label, hint)}
BY_SOURCE = {"count": {"vector": ("Number of seeds", "runs of the parameter set, each with its own seed")}}
SCORING_FIELDS = [  # key, label, kind, hint beside the field
    ("n_min", "Persistence: N_G above", "int", "a hit has more organisms than this at the last time step (times k at "
                                             "population scale k)"),
    ("s_min", "Specialization: S above", "float", "specialization index S: 0 when every organism is task-balanced, "
                                                  "1 when each allocates all its capacity to one task"),
    ("p_min", "Exchange vs drift: P_nr above", "float", "drift percentile P_nr: the percentage of matched drift runs "
                                                      "with a lower exchange fraction X than the scored run"),
    ("drift_runs", "Matched drift runs R", "int", "replays of the run with its numbers of deaths, reproductions, "
                                                  "mutations and outflows, but organisms chosen at random: no "
                                                  "selection"),
]
CURVE_RUNS = 20                       # parameter vectors drawn as curves when the runs draw their own
E_LOW, E_HIGH = -1.0, 10.0            # the energies the curves span


# ---- look: colours, fonts and styles shared by the launcher and the windows ---------------------------------------

MAC = sys.platform == "darwin"
# On macOS, the system's own colours (they follow light and dark mode); elsewhere, fixed ones.
MUTED = "systemSecondaryLabelColor" if MAC else "#5f6368"           # secondary text: hints, the question, status
BORDER = "systemSeparatorColor" if MAC else "#c9c9c9"                # thin frames round text areas
TEXT_BG = "systemTextBackgroundColor" if MAC else "white"
TEXT_FG = "systemTextColor" if MAC else "black"
MONO = "Menlo" if MAC else "Courier"                                 # a monospaced family on every system
LABEL_WIDTH, FIELD_WIDTH, HINT_WRAP = 22, 24, 290     # a form row: label and field (characters), hint (pixels)


def look(win):
    """Set the ttk styles the app uses (Title, Subtitle, Section, Hint and Status labels; Box frames). Safe to call
    again."""
    style = ttk.Style(win)
    base = tkfont.nametofont("TkDefaultFont").actual()
    family, size = base["family"], abs(base["size"])               # negative sizes are pixels
    style.configure("Title.TLabel", font=(family, size + 8, "bold"))
    style.configure("Subtitle.TLabel", font=(family, size + 2), foreground=MUTED)
    style.configure("Section.TLabel", font=(family, size + 1, "bold"))
    style.configure("Hint.TLabel", font=(family, size - 1), foreground=MUTED)
    style.configure("Status.TLabel", foreground=MUTED)
    style.layout("Box.TFrame", [("Labelframe.border", {"sticky": "nswe"})])     # a group box with no caption space
    return style


def section(parent, title, expand=False):
    """A bold title over a box (packed, filling the rest of parent if expand); returns the box."""
    ttk.Label(parent, text=title, style="Section.TLabel").pack(anchor="w", padx=8, pady=(4, 3))
    box = ttk.Frame(parent, style="Box.TFrame", padding=(10, 8, 10, 8))
    box.pack(fill="both" if expand else "x", expand=expand, padx=4, pady=(0, 12))
    return box


def wrapped(label, width=400):
    """Wrap a label's text (long paths too) at width pixels at first, then at the label's own width."""
    label.configure(wraplength=width)
    label.bind("<Configure>", lambda e: label.configure(wraplength=max(100, e.width)))
    return label


def text_area(parent, size=10, **options):
    """A tk.Text in the system's text colours, with a thin border and some inner space."""
    return tk.Text(parent, font=(MONO, size), relief="flat", borderwidth=0, highlightthickness=1,
                   highlightbackground=BORDER, highlightcolor=BORDER, background=TEXT_BG, foreground=TEXT_FG,
                   insertbackground=TEXT_FG, padx=8, pady=6, **options)


def scrolled_text(parent, **options):
    """A text_area with a vertical scroll bar; returns (the frame to place, the text)."""
    frame = ttk.Frame(parent)
    text = text_area(frame, **options)
    bar = ttk.Scrollbar(frame, orient="vertical", command=text.yview)
    text.configure(yscrollcommand=bar.set)
    if options.get("wrap") == "none":                  # long lines: a scroll bar across too
        across = ttk.Scrollbar(frame, orient="horizontal", command=text.xview)
        text.configure(xscrollcommand=across.set)
        across.pack(side="bottom", fill="x")
    bar.pack(side="right", fill="y")
    text.pack(side="left", fill="both", expand=True)
    return frame, text


def show_text(text, *parts):
    """Replace a read-only text's contents with parts: strings, each optionally followed by a tuple of tag names."""
    text.configure(state="normal")
    text.delete("1.0", "end")
    if parts:
        text.insert("end", *parts)
    text.configure(state="disabled")


def blend(widget, a, b, share):
    """The colour share of the way from colour a to colour b, as #rrggbb (system colours too)."""
    mixed = [round((x + share * (y - x)) / 257) for x, y in zip(widget.winfo_rgb(a), widget.winfo_rgb(b))]
    return "#%02x%02x%02x" % tuple(mixed)


def curve_plot(parent, E, curves, title, color, width=230, height=110):
    """A small plot of chances (0 to 1) against energy E, one line per curve, with E <= 0 shaded; returns the
    canvas."""
    canvas = tk.Canvas(parent, width=width, height=height, background=TEXT_BG, borderwidth=0, highlightthickness=1,
                       highlightbackground=BORDER, highlightcolor=BORDER)
    shade = blend(canvas, TEXT_BG, TEXT_FG, 0.08)            # a little darker than the plot (lighter in dark mode)
    base = tkfont.nametofont("TkDefaultFont").actual()
    small = (base["family"], max(abs(base["size"]) - 3, 8))
    left, right, top, bottom = 18, width - 8, 18, height - 16

    def x(e):
        return left + (e - E[0]) / (E[-1] - E[0]) * (right - left)

    def y(p):
        return bottom - p * (bottom - top)
    canvas.create_rectangle(x(E[0]), top, x(0.0), bottom, fill=shade, outline="")
    for p in (0.0, 1.0):
        canvas.create_line(left, y(p), right, y(p), fill=BORDER)
        canvas.create_text(left - 4, y(p), text=f"{p:g}", anchor="e", fill=MUTED, font=small)
    for e in (0, 5, 10):
        canvas.create_text(x(e), bottom + 2, text=f"{e:g}", anchor="n", fill=MUTED, font=small)
    canvas.create_text(left, 3, text=title, anchor="nw", fill=MUTED, font=small)
    xs = x(E)
    for chances in curves:
        points = np.column_stack((xs, y(np.asarray(chances, dtype=float)))).ravel().tolist()
        canvas.create_line(*points, fill=color, width=2 if len(curves) == 1 else 1)
    return canvas


# ---- where runs are saved -------------------------------------------------------------------------------------------

APP_NAME = "No Built-In Winners"
SAVE = {"folder": None}          # the save folder given at launch or chosen in this session; every window uses it


def config_file():
    """Where the app remembers the chosen save folder: the system's usual place for an app's settings."""
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    elif os.name == "nt":
        base = Path(os.environ.get("APPDATA") or Path.home())
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / APP_NAME / "app.json"


def writable(path):
    """True if folders can be made at path: its nearest existing folder can be written."""
    p = Path(path).expanduser().absolute()
    while not p.exists():
        if p.parent == p:
            return False
        p = p.parent
    return p.is_dir() and os.access(p, os.W_OK | os.X_OK)


def remembered():
    """The save folder chosen in an earlier session, if it can still be written."""
    try:
        folder = json.loads(config_file().read_text()).get("save_folder")
    except (OSError, ValueError, AttributeError):
        return None
    return folder if isinstance(folder, str) and folder and writable(folder) else None


def remember(folder, keep=True):
    """Use folder in every window from now on; if keep, also in later sessions (if the settings can be written)."""
    SAVE["folder"] = str(Path(folder).expanduser().absolute())
    if keep:
        try:
            config_file().parent.mkdir(parents=True, exist_ok=True)
            config_file().write_text(json.dumps({"save_folder": SAVE["folder"]}))
        except OSError:
            pass                                       # used for this session only


def save_folder(tool):
    """Where a window saves its runs at first: the folder given at launch or chosen (now or in an earlier session);
    else results/<tool> in the code folder; else, if the code folder cannot be written (a shared or read-only
    copy), a folder in Documents (or home)."""
    chosen = SAVE["folder"] or remembered()
    if chosen:
        return chosen
    if writable(ROOT / "results" / tool.NAME):
        return str(ROOT / "results" / tool.NAME)
    home = Path.home() / "Documents" if (Path.home() / "Documents").is_dir() else Path.home()
    return str(home / f"{APP_NAME} results" / tool.NAME)


def portable(path):
    """A chosen file's path relative to the code folder when inside it (the tools read such paths from there), so
    settings files work in another copy of the code; otherwise the full path."""
    try:
        return str(Path(path).resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return path


def nice_path(path):
    """A path as short as it can be shown: from the code_release folder or from home if inside them."""
    p = Path(path)
    for base, name in ((ROOT, "code_release"), (Path.home(), "~")):
        try:
            return str(Path(name) / p.resolve().relative_to(base.resolve()))
        except ValueError:
            continue
    return str(p)


def flat(settings, prefix=""):
    """Settings as 'section.key: value' lines, leaving out blank values."""
    for key, value in settings.items():
        if isinstance(value, dict):
            yield from flat(value, f"{prefix}{key}.")
        elif value not in ("", None, [], {}):
            yield f"{prefix}{key}: {on_form(key, value)}"


def shown(argv):
    """The command as typed in a terminal, from the code_release folder."""
    return " ".join(shlex.quote("python" if w == sys.executable else w) for w in argv)


def convert(kind, text, label):
    """A form field's text as a settings value of its kind; ValueError names the field if it is not a number."""
    if kind == "bool":
        return bool(text)
    if kind in ("int", "float"):
        try:
            return int(text) if kind == "int" else float(text)
        except (TypeError, ValueError):
            raise ValueError(f"{label}: {text!r} is not {'an integer' if kind == 'int' else 'a number'}")
    return str(text).strip()


class Tooltip:
    """Help text shown beside a widget while the pointer rests on it."""

    def __init__(self, widget, text):
        self.widget, self.text, self.tip, self.pending = widget, str(text or "").strip(), None, None
        widget.bind("<Enter>", self.enter, add="+")
        widget.bind("<Leave>", self.leave, add="+")

    def enter(self, _event=None):
        """Show the text after a short delay."""
        if self.text and self.tip is None and self.pending is None:
            self.pending = self.widget.after(450, self.show)

    def show(self):
        self.pending = None
        x = self.widget.winfo_rootx() + self.widget.winfo_width() + 8      # beside the widget, not under the pointer
        y = self.widget.winfo_rooty()
        self.tip = tk.Toplevel(self.widget)
        self.tip.wm_overrideredirect(True)
        self.tip.wm_geometry(f"+{x}+{y}")
        tk.Label(self.tip, text=self.text, justify="left", wraplength=360, background="#fbfbfb", foreground="#222",
                 relief="solid", borderwidth=1, padx=6, pady=4).pack()

    def leave(self, _event=None):
        """Cancel or hide the text."""
        if self.pending is not None:
            self.widget.after_cancel(self.pending)
            self.pending = None
        if self.tip is not None:
            self.tip.destroy()
            self.tip = None


class Runner:
    """Runs one command at a time, streams its output, and reports 'progress k/n' lines to a callback."""

    def __init__(self, win, log, on_progress, on_done):
        self.win, self.log, self.on_progress, self.on_done = win, log, on_progress, on_done
        self.lines, self.proc, self.paused = queue.Queue(), None, False
        win.after(100, self._poll)

    def busy(self):
        """True, with a note in the log, if a command is still running."""
        if self.proc is not None:
            self.write("A run is still going; press Stop first.\n")
            return True
        return False

    def run(self, argv):
        """Start argv in its own process group, from the code_release folder; False if a command is still running."""
        if self.busy():
            return False
        self.write(f"\n$ {shown(argv)}\n")
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        if os.name == "nt":                   # its own process group, so that Pause and Stop reach its workers
            group = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        else:
            group = {"start_new_session": True}
        self.proc = subprocess.Popen(argv, cwd=ROOT, env=env, text=True, bufsize=1, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, **group)
        self.paused = False

        def pump(proc=self.proc):
            for line in proc.stdout:
                self.lines.put(line)
            self.lines.put(("done", proc.wait()))
        threading.Thread(target=pump, daemon=True).start()
        return True

    def signal(self, sig):
        """Send sig to the command and every process it started (they share its process group)."""
        if self.proc is None or self.proc.poll() is not None:
            return False
        if os.name == "nt":
            if sig == signal.SIGTERM:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.proc.pid)], capture_output=True)
                return True
            return False
        try:
            os.killpg(self.proc.pid, sig)
            return True
        except ProcessLookupError:
            return False

    def stop(self):
        """End the command and its workers (resumed first if paused)."""
        if self.paused:
            self.signal(signal.SIGCONT)
        if self.signal(signal.SIGTERM):
            self.write("Stopped.\n")

    def pause(self):
        """Pause or resume (not on Windows). Returns True if paused now."""
        if os.name == "nt" or self.proc is None:
            return False
        self.paused = not self.paused
        self.signal(signal.SIGSTOP if self.paused else signal.SIGCONT)
        return self.paused

    def write(self, s):
        """Append s to the log."""
        try:
            self.log.insert("end", s)
            self.log.see("end")
        except tk.TclError:   # window closed
            pass

    def _poll(self):
        """Every 100 ms: move the command's output to the log and its progress lines to the callback."""
        try:
            while True:
                item = self.lines.get_nowait()
                if isinstance(item, tuple):
                    self.write(f"[exit code {item[1]}]\n")
                    self.proc = None
                    self.on_done(item[1])
                elif item.startswith("progress "):
                    self.on_progress(item[len("progress "):].strip())
                else:
                    self.write(item)
        except queue.Empty:
            pass
        try:
            self.win.after(100, self._poll)
        except tk.TclError:   # window closed
            pass


class Form:
    """The settings form. Every field is a Tk variable at a settings path such as 'reruns.n'."""

    def __init__(self, parent, tool):
        self.tool, self.vars, self.kinds, self.labels = tool, {}, {}, {}
        self.sim_rows, self.vector_entries, self.bounds = {}, {}, {}
        self.selected = tk.StringVar(value="")                # how many simulations the settings select
        for title, fields in tool.FORM:
            box = section(parent, title)
            if fields == "simulations":
                self._simulations(box)
            elif fields == "scoring":
                for key, label, kind, tip in SCORING_FIELDS:
                    self._field(box, f"scoring.{key}", label, kind, tip)
            else:
                for key, label, kind, tip in fields:
                    self._field(box, key, label, kind, tip)
        self.set(kit.merged(tool.DEFAULTS, {}))

    @staticmethod
    def _row(parent, label):
        """A form row, packed: its label in column 0; the field goes in column 1 and a hint in column 2."""
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=2)
        row.columnconfigure(2, weight=1)
        name = ttk.Label(row, text=label, width=LABEL_WIDTH)
        name.grid(row=0, column=0, sticky="w")
        row.name = name
        return row, name

    def _field(self, parent, path, label, kind, hint, tip=None):
        """One labelled field with its hint beside it, in a row of its own; returns the row. tip: more help, shown
        when the pointer rests on the label or the field (the hint itself if it has no room on screen)."""
        row, name = self._row(parent, label)
        tip = tip or hint
        if kind == "bool":
            var = tk.BooleanVar()
            widget = ttk.Checkbutton(row, variable=var)
        elif kind == "variant":                              # one model variant, listed with its name
            var = tk.StringVar()
            widget = ttk.Combobox(row, values=list(VARIANT_NAMES.values()), state="readonly", width=FIELD_WIDTH)
            letter = {name: v for v, name in VARIANT_NAMES.items()}
            widget.bind("<<ComboboxSelected>>", lambda _: var.set(letter[widget.get()]))
            var.trace_add("write", lambda *_: widget.set(VARIANT_NAMES.get(var.get().strip(), var.get())))
        elif isinstance(kind, tuple):                        # ("choice", {value: meaning})
            var = tk.StringVar()
            widget = ttk.Combobox(row, textvariable=var, values=list(kind[1]), state="readonly", width=10)
            hint = "; ".join(f"{k}: {v}" for k, v in kind[1].items())
        else:
            var = tk.StringVar()
            values = CHOICES.get(kind)
            if values:
                widget = ttk.Combobox(row, textvariable=var, values=values, width=FIELD_WIDTH - 3)
            else:
                widget = ttk.Entry(row, textvariable=var, width=FIELD_WIDTH)
        widget.grid(row=0, column=1, sticky="w", padx=(0, 12))
        if kind == "file":                                  # buttons in place of the hint, which becomes a tooltip
            buttons = ttk.Frame(row)
            buttons.grid(row=0, column=2, sticky="w")
            ttk.Button(buttons, text="File…", command=lambda: self._browse(var)).pack(side="left")
            ttk.Button(buttons, text="Folder…", command=lambda: self._browse(var, folder=True)).pack(side="left")
            hint = None
        else:
            note = ttk.Label(row, text=hint, style="Hint.TLabel", wraplength=HINT_WRAP, justify="left")
            note.grid(row=0, column=2, sticky="ew")
            row.note = note
            note.bind("<Configure>", lambda e: e.widget.configure(wraplength=max(120, e.width)))   # wrap to fit
        if hint != tip:                                     # more than the hint on screen: show it on hover
            Tooltip(name, tip)
            Tooltip(widget, tip)
        self._register(path, var, kind, label)
        return row

    def _register(self, path, var, kind, label):
        """A field: its Tk variable, its kind (as convert takes it) and its label (named in messages)."""
        self.vars[path], self.kinds[path], self.labels[path] = var, kind, label

    @staticmethod
    def _browse(var, folder=False):
        """Put a chosen file or folder in var."""
        path = (filedialog.askdirectory(initialdir=ROOT) if folder else
                filedialog.askopenfilename(initialdir=ROOT / "data", filetypes=[("CSV", "*.csv"), ("All", "*")]))
        if path:
            var.set(portable(path))

    def _simulations(self, box):
        """The "simulations" part: a choice of source, and the rows each source uses (shown for that source only)."""
        sources = self.tool.SOURCES
        self.source = tk.StringVar(value=sources[0])
        top, _ = self._row(box, "Source")
        choices = ttk.Frame(top)
        choices.grid(row=0, column=1, columnspan=2, sticky="w")
        for i, s in enumerate(sources):
            ttk.Radiobutton(choices, text=SOURCE_NAMES.get(s, kit.SOURCES[s]), value=s, variable=self.source,
                            command=self._show_rows).grid(row=i // 2, column=i % 2, sticky="w", padx=(0, 16), pady=1)
        ttk.Separator(box).pack(fill="x", pady=(4, 4))
        self.rows_frame = ttk.Frame(box)
        self.rows_frame.pack(fill="x")
        for key, label, kind, where, hint in SIM_FIELDS:
            if where & set(sources):
                tip = VARIANT_TIP if key == "variant" else None
                self.sim_rows[key] = (self._field(self.rows_frame, f"simulations.{key}", label, kind, hint, tip),
                                      where)
                self.sim_rows[key][0].texts = (label, hint)
                if key == "variant":
                    self.sim_rows["curves"] = (self._curves_row(), where)
        if "vector" in sources:
            frame, _ = self._row(self.rows_frame, "Parameter values")
            grid = ttk.Frame(frame)                         # under the label, across the row: ten entries
            grid.grid(row=1, column=0, columnspan=3, sticky="w", padx=(12, 0), pady=(2, 0))
            for i, name in enumerate(kit.VECTOR):
                label = ttk.Label(grid, text=VECTOR_LABELS[name], style="Hint.TLabel")
                label.grid(row=2 * (i // 5), column=i % 5, sticky="w", padx=(0, 6))
                var = tk.StringVar()
                entry = ttk.Entry(grid, textvariable=var, width=13)
                entry.grid(row=2 * (i // 5) + 1, column=i % 5, padx=(0, 6), pady=(0, 4))
                Tooltip(label, PARAMETERS[name])
                Tooltip(entry, PARAMETERS[name])
                self._register(f"simulations.vector.{name}", var, "text", name)
                self.vector_entries[name] = entry
                var.trace_add("write", lambda *_: self._redraw_curves())
            self.sim_rows["vector"] = (frame, {"vector"})
            self.vars["simulations.variant"].trace_add("write", lambda *_: self._enable_vector())
        if set(sources) & {"sampled", "runs", "file"}:
            row, _ = self._row(self.rows_frame, "Parameter ranges")
            ttk.Button(row, text="Change…", command=self._edit_bounds).grid(row=0, column=1, sticky="w", padx=(0, 12))
            self.bounds_label = ttk.Label(row, text="", style="Hint.TLabel")
            self.bounds_label.grid(row=0, column=2, sticky="w")
            self.sim_rows["bounds"] = (row, {"sampled", "runs", "file"})
        self._register("simulations.source", self.source, "text", "Simulations")
        for path in ("simulations.variant", "simulations.blocks", "simulations.first", "simulations.source"):
            if path in self.vars:
                self.vars[path].trace_add("write", lambda *_: self._redraw_curves())
        for path in ("simulations.variant", "simulations.Y", "simulations.blocks", "simulations.count",
                     "simulations.runs", "simulations.seeds", "simulations.file", "simulations.source"):
            if path in self.vars:
                self.vars[path].trace_add("write", lambda *_: self._count())
        self._show_rows()

    # ---- the curves of the chosen variant: chance of death and of reproduction per step against energy

    def _curves_row(self):
        """The row under the model variant where its curves are drawn (by _draw_curves)."""
        row, _ = self._row(self.rows_frame, "Death and reproduction")
        self.curves = ttk.Frame(row)                    # under the label, across the row
        self.curves.grid(row=1, column=0, columnspan=3, sticky="w", padx=(12, 0), pady=(4, 6))
        self.curves_pending = None
        return row

    def _redraw_curves(self):
        """Draw the curves again once typing pauses."""
        if getattr(self, "curves", None) is None:
            return
        if self.curves_pending is not None:
            self.curves.after_cancel(self.curves_pending)
        self.curves_pending = self.curves.after(150, self._draw_curves)

    def _curve_params(self, variant):
        """(the Params whose curves are drawn, what they are): the parameter vector given, or the first runs the
        design draws (with the changed ranges). ValueError, KeyError or TypeError if the vector is incomplete."""
        source = self.source.get()
        if source == "vector":
            vector = {k: self.vars[f"simulations.vector.{k}"].get() for k in kit.VECTOR}
            return [kit.params_from_vector(variant, vector, 1, 0.0, 1, 1.0)], "the parameter set below"
        block, first = 0, 0
        if source == "sampled":
            try:
                block = (kit.numbers(self.vars["simulations.blocks"].get()) or [0])[0]
                first = max(int(self.vars["simulations.first"].get()), 0)
            except ValueError:
                pass
            if first + CURVE_RUNS <= 10 * kit.BLOCK:        # (block 0 continues past its 1000 runs)
                drawn = kit.draw_params(variant, 1.0, first + CURVE_RUNS, b=block, bounds=self.bounds)[first:]
                return drawn, f"the first {CURVE_RUNS} parameter sets to simulate (block {block}, from run {first})"
        drawn = kit.draw_params(variant, 1.0, CURVE_RUNS, bounds=self.bounds)
        return drawn, f"{CURVE_RUNS} parameter sets drawn from the ranges" + (
            " (a file's runs keep their own)" if source == "file" else "")

    def _draw_curves(self):
        """The chosen variant's rules, and its death and reproduction curves."""
        self.curves_pending = None
        for child in self.curves.winfo_children():
            child.destroy()
        try:
            variants = kit.letters(self.vars["simulations.variant"].get())
        except SystemExit:
            variants = []
        if len(variants) != 1:
            ttk.Label(self.curves, text="Choose one model variant to see its curves.",
                      style="Hint.TLabel").grid(row=0, column=0, sticky="w")
            return
        v = variants[0]
        _, death, reproduction = kit.VARIANTS[v]
        ttk.Label(self.curves, text=f"{DEATH[death][:1].upper()}{DEATH[death][1:]}.\n\n"
                                    f"{REPRODUCTION[reproduction][:1].upper()}{REPRODUCTION[reproduction][1:]}.",
                  style="Hint.TLabel", wraplength=170, justify="left").grid(row=0, column=0, sticky="nw", padx=(0, 10),
                                                                            pady=(0, 6))
        E = np.concatenate((np.linspace(E_LOW, 0.0, 41), np.linspace(1e-9, E_HIGH, 400)))   # a jump at E = 0
        try:
            params, what = self._curve_params(v)
            deaths = [death_probability(E, p) for p in params]
            births = [reproduction_probability(E, p) for p in params]
        except (ValueError, KeyError, TypeError, ArithmeticError):
            ttk.Label(self.curves, text="Fill in the parameter values below, or start from an example, to see the "
                                        "curves.",
                      style="Hint.TLabel").grid(row=0, column=1, columnspan=2, sticky="w")
            return
        curve_plot(self.curves, E, deaths, "death probability, by energy", "#c8553d").grid(row=0, column=1, padx=(0, 8),
                                                                              pady=(0, 6))
        curve_plot(self.curves, E, births, "reproduction probability, by energy", "#2a7f62").grid(row=0, column=2,
                                                                                               pady=(0, 6))
        ttk.Label(self.curves, text=f"Probability per time step against an organism's energy E (shaded: E ≤ 0, "
                                    f"energy exhausted). Lines: {what}.",
                  style="Hint.TLabel", wraplength=700, justify="left").grid(row=1, column=0, columnspan=3, sticky="w")

    def _count(self):
        """How many simulations the settings select, without drawing them (a tool may run each more than once)."""
        if not hasattr(self, "source"):
            return
        get = lambda key: self.vars[f"simulations.{key}"].get() if f"simulations.{key}" in self.vars else ""
        source = self.source.get()
        try:
            if source == "file":
                text = "the runs in the file (filtered by variant and Y)" if get("file") else "choose a file above"
            elif source == "runs":
                n = len([x for x in get("runs").split(";") if x.strip()])
                text = f"{n:,} run{'s' * (n != 1)}"
            else:
                Ys = len(kit.numbers(to_settings("Y", get("Y")), float))
                if source == "sampled":
                    blocks, per = len(kit.numbers(get("blocks"))), int(get("count"))
                    n = Ys * blocks * per
                    text = (f"{n:,} simulations: {Ys} value{'s' * (Ys != 1)} of Y × {blocks} block"
                            f"{'s' * (blocks != 1)} × {per:,} runs")
                else:
                    seeds = len(kit.numbers(get("seeds"))) or int(get("count"))
                    n = Ys * seeds
                    text = f"{n:,} simulations: {Ys} value{'s' * (Ys != 1)} of Y × {seeds:,} seeds"
        except (ValueError, SystemExit):
            text = "–  (a field below is not complete)"
        self.selected.set(text)

    def _show_rows(self):
        """Show the rows of the chosen source only."""
        for row, _ in self.sim_rows.values():
            row.pack_forget()
        for key, (row, where) in self.sim_rows.items():
            if self.source.get() in where:
                row.pack(fill="x", pady=2)
            if key in BY_SOURCE:                        # this source's label and hint, or the usual ones
                label, hint = BY_SOURCE[key].get(self.source.get(), row.texts)
                row.name.configure(text=label)
                if hasattr(row, "note"):
                    row.note.configure(text=hint)

    def _enable_vector(self):
        """Enable the vector entries the first variant uses (all if the variant is not valid)."""
        try:
            used = set(kit.needed(kit.letters(self.vars["simulations.variant"].get())[0]))
        except SystemExit:
            used = set(kit.VECTOR)
        for name, entry in self.vector_entries.items():
            entry.configure(state="normal" if name in used else "disabled")

    def _edit_bounds(self):
        """A dialog to change the sampled parameter ranges of the first variant ('e' if none is valid)."""
        try:
            variant = kit.letters(self.vars["simulations.variant"].get())[0]
        except SystemExit:
            variant = "e"
        top = tk.Toplevel(self.rows_frame)
        top.title(f"Parameter ranges: {VARIANT_NAMES[variant]}")
        ttk.Label(top, text="Low and high of each sampled parameter (equal values fix it). Every parameter is still "
                            "drawn in the same order, so those left alone keep the values they would have had.",
                  wraplength=560).grid(row=0, column=0, columnspan=4, padx=14, pady=(14, 8))
        for j, text in enumerate(("low", "high"), 1):
            ttk.Label(top, text=text, style="Hint.TLabel").grid(row=1, column=j, sticky="w", padx=4)
        entries = {}
        for i, (name, low, high) in enumerate(kit.sampled_bounds(variant), 2):
            low, high = self.bounds.get(name, (low, high))
            ttk.Label(top, text=VECTOR_LABELS["phi_percent" if name == "phi" else name]).grid(row=i, column=0,
                                                                                              sticky="w", padx=(14, 8))
            entries[name] = [tk.StringVar(value=repr(float(low))), tk.StringVar(value=repr(float(high)))]
            for j, var in enumerate(entries[name]):
                ttk.Entry(top, textvariable=var, width=14).grid(row=i, column=j + 1, padx=4, pady=2)
            ttk.Label(top, text=PARAMETERS["phi_percent" if name == "phi" else name], style="Hint.TLabel",
                      wraplength=300, justify="left").grid(row=i, column=3, sticky="w", padx=(8, 14))

        def done(reset=False):
            """Keep the ranges that differ from the defaults (none if reset), or refuse a value that is not a number."""
            new = {}
            if not reset:
                for name, low, high in kit.sampled_bounds(variant):
                    try:
                        pair = [float(v.get()) for v in entries[name]]
                    except ValueError:
                        messagebox.showerror("Parameter ranges", f"{name}: not a number", parent=top)
                        return
                    if pair != [low, high]:
                        new[name] = pair
            self.bounds = new
            self._bounds_text()
            top.destroy()
        row = len(entries) + 2
        ttk.Button(top, text="Default ranges", command=lambda: done(reset=True)).grid(row=row, column=1, pady=(12, 14))
        ttk.Button(top, text="OK", command=done, default="active").grid(row=row, column=2, pady=(12, 14))

    def _bounds_text(self):
        """Show which ranges are changed."""
        if hasattr(self, "bounds_label"):
            self.bounds_label.configure(text=f"changed: {', '.join(self.bounds)}" if self.bounds else
                                        "each parameter drawn from its default range")
        self._redraw_curves()

    def set(self, settings):
        """Show settings in the form ('' for a value they do not have)."""
        for path, var in self.vars.items():
            value = settings
            for part in path.split("."):
                value = value.get(part, "") if isinstance(value, dict) else ""
            if self.kinds[path] == "bool":
                var.set(bool(value))
            else:
                var.set("" if value is None else str(on_form(last_key(path), value)))
        self.bounds = dict(settings.get("simulations", {}).get("bounds") or {})
        self._bounds_text()
        if self.vector_entries:
            self._enable_vector()
        if self.sim_rows:
            self._show_rows()
        self._count()
        if getattr(self, "curves", None) is not None:      # now, not after a pause: the form keeps its layout
            if self.curves_pending is not None:
                self.curves.after_cancel(self.curves_pending)
            self._draw_curves()

    def get(self):
        """The settings in the form; ValueError names a field that is not a number."""
        out = kit.merged(self.tool.DEFAULTS, {})
        for path, var in self.vars.items():
            *parents, last = path.split(".")
            node = out
            for part in parents:
                node = node.setdefault(part, {})
            node[last] = convert(self.kinds[path], to_settings(last, var.get()), self.labels[path])
        if "simulations" in out:
            out["simulations"]["bounds"] = dict(self.bounds)
            out["simulations"]["vector"] = {k: v for k, v in out["simulations"].get("vector", {}).items() if v}
        return out


def scrolled(parent):
    """A vertically scrolling frame."""
    outer = ttk.Frame(parent)
    canvas = tk.Canvas(outer, highlightthickness=0, borderwidth=0)
    bar = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
    filler = ttk.Frame(canvas)                         # behind the frame: its colour, below a short form too
    back = canvas.create_window((0, 0), window=filler, anchor="nw")
    inner = ttk.Frame(canvas)
    window = canvas.create_window((0, 0), window=inner, anchor="nw")

    def fit(_=None):
        """The frame as wide as the canvas, the filler over all of it, and scrolling over the frame's height."""
        width, height = canvas.winfo_width(), inner.winfo_reqheight()
        canvas.itemconfigure(window, width=width)
        canvas.itemconfigure(back, width=width, height=max(height, canvas.winfo_height()))
        canvas.configure(scrollregion=(0, 0, width, height))
    canvas.bind("<Configure>", fit)
    inner.bind("<Configure>", fit)
    canvas.configure(yscrollcommand=bar.set)

    def wheel(event):
        canvas.yview_scroll(-event.delta if sys.platform == "darwin" else -event.delta // 120, "units")
    inner.bind("<Enter>", lambda e: canvas.bind_all("<MouseWheel>", wheel))
    inner.bind("<Leave>", lambda e: canvas.unbind_all("<MouseWheel>"))
    canvas.pack(side="left", fill="both", expand=True)
    bar.pack(side="right", fill="y")
    return outer, inner


def analysis_gui(win, root=None, tool_name="reruns"):
    """Build the window of one tool in win (a Toplevel); root is the launcher, shown again by Back. Test hooks are in
    win.analysis."""
    tool = importlib.import_module(tool_name)
    win.title(f"{tool.TITLE} — {tool.QUESTION}")
    win.geometry("1280x860")
    state = {"folder": None, "figures": []}          # the open results folder and its [(title, Figure)]
    save_dir = tk.StringVar(value=save_folder(tool))
    status = tk.StringVar(value="Ready")

    look(win)
    header = ttk.Frame(win, padding=(14, 10, 14, 0))
    header.pack(fill="x")
    ttk.Label(header, text=tool.TITLE, style="Title.TLabel").pack(anchor="w")
    ttk.Label(header, text=tool.QUESTION, style="Subtitle.TLabel").pack(anchor="w")
    nb = ttk.Notebook(win)
    nb.pack(fill="both", expand=True, padx=8, pady=8)
    setup, results = ttk.Frame(nb), ttk.Frame(nb)
    nb.add(setup, text="Setup")
    nb.add(results, text="Results")

    # ---- Setup: settings on the left, saving and running on the right
    left, right = ttk.Frame(setup), ttk.Frame(setup, width=440)
    right.pack(side="right", fill="y", padx=(8, 0))        # first, so the form cannot squeeze it
    left.pack(side="left", fill="both", expand=True)
    right.pack_propagate(False)
    files = ttk.Frame(left, padding=(4, 6, 4, 8))      # where settings come from: an example, a file, the defaults
    files.pack(fill="x")
    file_buttons = ttk.Frame(files)                    # packed first, so the list cannot squeeze them out
    file_buttons.pack(side="right")
    ttk.Label(files, text="Settings", style="Section.TLabel").pack(side="left", padx=(4, 12))
    names = list(tool.PRESETS)
    preset = ttk.Combobox(files, values=[tool.PRESETS[n].get("name", tool.PRESETS[n]["label"]) for n in names],
                          state="readonly", width=44)
    choose = "Start from an example…"
    preset.set(choose)
    preset.pack(side="left", padx=(0, 10))
    form_outer, form_inner = scrolled(left)
    form_outer.pack(fill="both", expand=True)
    form = Form(form_inner, tool)

    def start_folder():
        """Where file dialogs open: the save folder if it exists."""
        here = Path(save_dir.get())
        while not here.is_dir() and here.parent != here:             # the nearest folder that exists
            here = here.parent
        return str(here) if here.is_dir() else str(ROOT)

    def load_preset():
        """Show the chosen preset's settings."""
        if preset.current() < 0:
            messagebox.showinfo("Examples", "Choose an example first.", parent=win)
            return
        form.set(kit.preset_settings(tool, names[preset.current()]))
        status.set(f"Loaded the example: {preset.get()}. Change any setting, then Run.")
    preset.bind("<<ComboboxSelected>>", lambda _: load_preset())

    def load_json():
        """Show a settings file's settings; a file that is not this tool's settings is refused with a message."""
        path = filedialog.askopenfilename(parent=win, initialdir=start_folder(), filetypes=[("JSON", "*.json")])
        if path:
            try:
                form.set(kit.load_settings(tool, path))
                preset.set(choose)
                status.set(f"Loaded {path}")
            except (SystemExit, ValueError, KeyError) as e:
                messagebox.showerror("Open settings", str(e), parent=win)

    def save_json():
        """Save the form's settings to a file."""
        try:
            settings = form.get()
        except ValueError as e:
            messagebox.showerror("Save settings", str(e), parent=win)
            return
        path = filedialog.asksaveasfilename(parent=win, defaultextension=".json", filetypes=[("JSON", "*.json")],
                                            initialfile=f"{tool.NAME}_settings.json")
        if path:
            try:
                kit.save_settings(tool, settings, path)
            except OSError as e:
                messagebox.showerror("Save settings", f"{path}: {e.strerror}", parent=win)
                return
            status.set(f"Saved {path}")

    def defaults():
        form.set(kit.merged(tool.DEFAULTS, {}))
        preset.set(choose)
    ttk.Button(file_buttons, text="Open…", command=load_json).pack(side="left")
    ttk.Button(file_buttons, text="Save…", command=save_json).pack(side="left")
    ttk.Button(file_buttons, text="Reset", command=defaults).pack(side="left")
    preset_tip = Tooltip(preset, "Fill the form with a ready-made setup, then change anything you like")
    preset.bind("<<ComboboxSelected>>", lambda _: setattr(preset_tip, "text", preset.get()), add="+")

    box = section(right, "Run", expand=True)
    buttons = ttk.Frame(box)                           # Run first: the one thing to press after changing settings
    buttons.pack(fill="x", pady=(0, 8))
    progress = ttk.Progressbar(box, mode="determinate", maximum=1)
    progress.pack(fill="x")
    wrapped(ttk.Label(box, textvariable=status, style="Status.TLabel")).pack(fill="x", pady=(4, 6))
    if "simulations" in [fields for _, fields in tool.FORM]:
        chosen = ttk.Frame(box)
        chosen.pack(fill="x", pady=(0, 10))
        ttk.Label(chosen, text="Selected:").pack(side="left")
        wrapped(ttk.Label(chosen, textvariable=form.selected, justify="left"), 300).pack(side="left", fill="x",
                                                                                         padx=(6, 0))

    def choose_folder():
        """Choose the save folder in a dialog; it is kept for every window and the next session."""
        path = filedialog.askdirectory(parent=win, initialdir=start_folder(), mustexist=False,
                                       title="Save runs in this folder")
        if not path:
            return
        if not writable(path):
            messagebox.showerror("Save in", f"{path} cannot be written. Choose another folder.", parent=win)
            return
        save_dir.set(path)
        remember(path)
        status.set(f"Runs will be saved in {nice_path(path)}")

    def show_folder():
        """Open the save folder in the system's file browser (made first if new)."""
        try:
            os.makedirs(save_dir.get(), exist_ok=True)
        except OSError as e:
            messagebox.showerror("Save in", f"{save_dir.get()}: {e.strerror}", parent=win)
            return
        opener = {"darwin": ["open"], "win32": ["explorer"]}.get(sys.platform, ["xdg-open"])
        subprocess.Popen(opener + [save_dir.get()])
    folder_row = ttk.Frame(box)
    folder_row.pack(fill="x")
    ttk.Label(folder_row, text="Save in").pack(side="left")
    ttk.Button(folder_row, text="Choose…", command=choose_folder).pack(side="right")
    ttk.Button(folder_row, text="Show", command=show_folder).pack(side="right", padx=(0, 4))
    where = tk.StringVar()                              # the save folder, from the top folder or home if inside them
    save_dir.trace_add("write", lambda *_: where.set(nice_path(save_dir.get())))
    where.set(nice_path(save_dir.get()))
    folder_text = wrapped(ttk.Label(box, textvariable=where, justify="left", style="Hint.TLabel"))
    folder_text.pack(fill="x", pady=(2, 0))
    Tooltip(folder_text, "Each run makes a new folder here, with its settings, results and plots. A folder you "
                         "choose is used by every window, and next time too.")
    workers_row = ttk.Frame(box)
    workers_row.pack(fill="x", pady=(8, 10))
    ttk.Label(workers_row, text="Worker processes").pack(side="left")
    workers = tk.StringVar(value=str(os.cpu_count()))
    ttk.Spinbox(workers_row, from_=1, to=os.cpu_count() or 1, textvariable=workers, width=5).pack(side="left", padx=8)
    ttk.Label(workers_row, text="simulations at once", style="Hint.TLabel").pack(side="left")
    ttk.Label(box, text="Output").pack(anchor="w", pady=(2, 2))
    log_frame, log = scrolled_text(box, height=10, wrap="word", size=9)
    log_frame.pack(fill="both", expand=True)
    log.insert("end", "Messages from the run show here.\n")
    terminal = ttk.Frame(box)                           # the same run as a terminal command, folded away
    shown_var = tk.BooleanVar(value=False)
    toggle = ttk.Checkbutton(box, text="Show the terminal command", variable=shown_var, style="Toolbutton",
                             command=lambda: terminal.pack(fill="x", pady=(4, 0)) if shown_var.get()
                             else terminal.pack_forget())
    toggle.pack(anchor="w", pady=(8, 0))
    ttk.Label(terminal, text="The same run in a terminal, from the code_release folder:",
              style="Hint.TLabel").pack(anchor="w", pady=(0, 2))
    command = text_area(terminal, height=3, wrap="word", size=9)
    command.pack(fill="x")
    show_text(command, f"python tools/{tool.NAME}.py run SETTINGS.json --out FOLDER\n", (),
              "(shown in full when you press Run)", ("muted",))
    command.tag_configure("muted", foreground=MUTED)

    def on_progress(text):
        """A 'k/n what' progress line: the progress bar and status."""
        done, _, what = text.partition(" ")
        k, _, n = done.partition("/")
        if k.isdigit() and n.isdigit() and int(n):
            progress.configure(maximum=int(n), value=int(k))
            status.set(f"Running: {k} of {n} {what}")

    def on_done(code):
        """The command ended: after a run, show its results."""
        pause_btn.configure(text="Pause")
        running(False)
        if code == 0 and state["folder"]:
            status.set(f"Done: {state['folder']}")
            open_results(state["folder"])
            nb.select(results)
        elif code != 0:
            status.set(f"Stopped or failed (exit code {code}); see the output below")

    runner = Runner(win, log, on_progress, on_done)

    def run():
        """Check the form's settings, save them in a new folder and run the tool on them (the command shown)."""
        try:
            settings = form.get()
            n = int(workers.get())
            if n < 1:
                raise ValueError("Worker processes: give at least 1")
            kit.check_settings(tool, settings)
        except (ValueError, SystemExit) as e:
            messagebox.showerror("Run", str(e), parent=win)
            return
        if runner.busy():                     # before making the folder: a refused run leaves nothing
            return
        folder = os.path.join(save_dir.get(), f"{tool.NAME}_{time.strftime('%Y-%m-%d_%H%M%S')}")
        path = os.path.join(folder, "settings.json")
        try:
            os.makedirs(folder, exist_ok=True)
            kit.save_settings(tool, settings, path)
        except OSError as e:
            messagebox.showerror("Run", f"Cannot write the results folder {folder}: {e.strerror}.\n\nPress "
                                        f"Choose… beside Save in to pick a folder you can write to.", parent=win)
            return
        argv = [sys.executable, f"tools/{tool.NAME}.py", "run", path, "--out", folder, "--workers", str(n)]
        show_text(command, shown(argv))
        state["folder"] = folder
        progress.configure(value=0)
        status.set("Running")
        if runner.run(argv):
            running(True)

    def pause():
        """Pause or resume the run."""
        if runner.proc is None:
            return
        paused = runner.pause()
        pause_btn.configure(text="Resume" if paused else "Pause")
        status.set("Paused: press Resume to go on" if paused else "Running")

    def back():
        """Stop any run, close the window and show the launcher."""
        runner.stop()
        if root is not None:
            root.deiconify()
        win.destroy()
    run_btn = ttk.Button(buttons, text="▶  Run", command=run, default="active", width=10)
    run_btn.pack(side="left")
    pause_btn = ttk.Button(buttons, text="Pause", command=pause)
    pause_btn.pack(side="left", padx=4)
    stop_btn = ttk.Button(buttons, text="Stop", command=runner.stop)
    stop_btn.pack(side="left")
    ttk.Button(buttons, text="← Back", command=back).pack(side="right")

    def running(on):
        """Run while idle; Pause (not on Windows) and Stop while a command runs."""
        run_btn.configure(state="disabled" if on else "normal")
        pause_btn.configure(state="normal" if on and os.name != "nt" else "disabled")
        stop_btn.configure(state="normal" if on else "disabled")
    running(False)
    Tooltip(run_btn, f"Save the settings in a new folder and run them ({'⌘' if MAC else 'Ctrl+'}Return)")

    # keyboard: run, stop, open and save settings
    mod = "Command" if MAC else "Control"
    win.bind(f"<{mod}-Return>", lambda e: run())
    win.bind(f"<{mod}-period>", lambda e: runner.stop())
    win.bind(f"<{mod}-o>", lambda e: load_json())
    win.bind(f"<{mod}-s>", lambda e: save_json())
    win.bind("<Destroy>", lambda e: runner.stop() if e.widget is win else None, add="+")

    # ---- Results: summary on the left, plots on the right
    bar = ttk.Frame(results, padding=(4, 6, 4, 8))
    bar.pack(fill="x")
    folder_label = ttk.Label(bar, style="Status.TLabel")

    def choose_results():
        """Open a results folder chosen in a dialog."""
        path = filedialog.askdirectory(parent=win, initialdir=start_folder())
        if path:
            open_results(path)
    ttk.Button(bar, text="Open Results Folder…", command=choose_results).pack(side="left")

    def save_plots():
        """Run the tool's show command on the open folder: summary.txt and plots/*.png."""
        if state["folder"] and runner.run([sys.executable, f"tools/{tool.NAME}.py", "show", state["folder"]]):
            status.set(f"Saving plots in {os.path.join(state['folder'], 'plots')}")
    ttk.Button(bar, text="Save Plots as PNG", command=save_plots).pack(side="left")

    def reveal():
        """Open the results folder in the system's file browser."""
        if state["folder"]:
            opener = {"darwin": ["open"], "win32": ["explorer"]}.get(sys.platform, ["xdg-open"])
            subprocess.Popen(opener + [state["folder"]])
    ttk.Button(bar, text="Show Folder", command=reveal).pack(side="left")
    folder_label.pack(side="left", padx=10)
    panes = ttk.PanedWindow(results, orient="horizontal")
    panes.pack(fill="both", expand=True, padx=4, pady=(0, 4))
    summary_frame, summary = scrolled_text(panes, size=9, wrap="none", width=104)   # the widest summary table
    summary.tag_configure("heading", font=(MONO, 9, "bold"), wrap="word")                # tables do not wrap
    summary.tag_configure("muted", foreground=MUTED, wrap="word")                         # notes wrap; tables do not
    show_text(summary, "Results show here when a run ends.\n\nTo look at an earlier run, press Open Results Folder… "
                       "and choose its folder (inside the save folder on the Setup tab).", ("muted",))
    plot_side = ttk.Frame(panes, padding=(8, 0, 0, 0))
    panes.add(summary_frame, weight=1)
    panes.add(plot_side, weight=1)

    def first_split(_):
        """The first time the Results tab shows: the summary as wide as its widest table, but at most 65%."""
        results.unbind("<Map>")
        panes.update_idletasks()
        panes.sashpos(0, min(summary_frame.winfo_reqwidth(), int(0.65 * panes.winfo_width())))
    results.bind("<Map>", first_split)
    plot_row = ttk.Frame(plot_side)
    plot_row.pack(fill="x", pady=(0, 6))
    ttk.Label(plot_row, text="Plot").pack(side="left", padx=(0, 8))
    chooser = ttk.Combobox(plot_row, state="readonly")
    chooser.pack(side="left", fill="x", expand=True)
    plot_area = ttk.Frame(plot_side)
    plot_area.pack(fill="both", expand=True)

    def show_plot(_=None):
        """Draw the chosen plot."""
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        for child in plot_area.winfo_children():
            child.destroy()
        if chooser.current() < 0:
            return
        fig = state["figures"][chooser.current()][1]
        canvas = FigureCanvasTkAgg(fig, master=plot_area)
        NavigationToolbar2Tk(canvas, plot_area).update()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        canvas.draw()
    chooser.bind("<<ComboboxSelected>>", show_plot)

    def open_results(folder):
        """Show a results folder's summary, settings and plots; another tool's folder is refused with a message."""
        try:
            kit.saved_settings(tool, folder)                    # stops if another tool's
            text = tool.summary(folder)
            state["figures"] = tool.plots(folder)
        except (OSError, KeyError, ValueError, SystemExit) as e:
            messagebox.showerror("Results", f"{folder}: not a results folder of this tool ({e})", parent=win)
            return
        state["folder"] = folder
        folder_label.configure(text=nice_path(folder))
        parts, aside = [], False
        for i, line in enumerate(text.splitlines(keepends=True)):     # a paragraph's first line is its heading
            first = i == 0 or not parts[-2].strip()
            if first:                                                  # comparisons with the recorded data: muted
                aside = line.lstrip().startswith(("Recorded", "Changed ranges"))
            parts += [line, ("muted",) if aside else ("heading",) if first and line.strip() else ()]
        try:
            with open(os.path.join(folder, "settings.json")) as f:
                settings = "\n".join(flat(json.load(f)))
            parts += ["\n\nSettings of this run (settings.json; blank ones left out)\n", ("heading",), settings,
                      ("muted",)]
        except OSError:
            pass
        show_text(summary, *parts)
        summary.xview_moveto(0)                                         # from the start of the lines and the top
        summary.yview_moveto(0)
        chooser.configure(values=[title for title, _ in state["figures"]])
        if state["figures"]:
            chooser.current(0)
        show_plot()

    # test hooks (tests/gui_smoke.py, smoke/checks/gui.py)
    win.analysis = dict(form=form, run=run, stop=runner.stop, pause=pause, back=back, runner=runner,
                        load_preset=load_preset, preset=preset, save_dir=save_dir, open_results=open_results,
                        command=lambda: command.get("1.0", "end").strip(), state=state, status=status,
                        workers=workers, load_json=load_json, save_json=save_json, defaults=defaults,
                        save_plots=save_plots, choose_results=choose_results, chooser=chooser, show_plot=show_plot,
                        plot_area=plot_area, summary=summary, notebook=nb, results=results,
                        choose_folder=choose_folder, show_folder=show_folder, reveal=reveal)
