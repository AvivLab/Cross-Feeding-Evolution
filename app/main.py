"""The desktop app: a launcher listing the paper's analyses, each with a button that opens its window (window.py).

    python app/main.py
"""
# AI-WRITTEN (Claude Code, 2026-12), from the lab app's launcher (MCCP_Enzymes/Minimal/gui/launcher.py), with only the
# paper's analyses.
import importlib
import os
import sys
import tkinter as tk
from tkinter import ttk

# Hide the multiprocessing resource_tracker's shutdown warnings in the runs the windows start.
os.environ["PYTHONWARNINGS"] = ",".join(filter(None, [os.environ.get("PYTHONWARNINGS"),
                                                      "ignore::UserWarning:multiprocessing.resource_tracker"]))

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from window import TOOLS, analysis_gui, look  # noqa: E402


def launcher():
    """Open the launcher: each analysis's question and a button for its window (the launcher hides while the window is
    open), and Quit."""
    root = tk.Tk()
    root.title("No Built-In Winners: Cross-Feeding from a Neutral Trade-Off")
    root.resizable(False, False)
    look(root)

    def opener(name):
        """A button command: hide the launcher and open the analysis window (closing it shows the launcher again)."""
        def go():
            root.withdraw()
            win = tk.Toplevel(root)
            analysis_gui(win, root, tool_name=name)

            def on_close():
                root.deiconify()
                win.destroy()
            win.protocol("WM_DELETE_WINDOW", on_close)
        return go

    page = ttk.Frame(root, padding=(24, 18, 24, 16))
    page.pack(fill="both", expand=True)
    ttk.Label(page, text="No Built-In Winners: Cross-Feeding from a Neutral Trade-Off", style="Title.TLabel").pack(anchor="w")
    ttk.Label(page, text="Cross-feeding from a neutral trade-off: seven analyses of the chemostat model",
              style="Subtitle.TLabel").pack(anchor="w")
    ttk.Label(page, text="Each opens in its own window: choose settings, run the simulations, and see the results.",
              style="Hint.TLabel").pack(anchor="w", pady=(6, 14))
    analyses = ttk.Frame(page)                         # a row per analysis: its button, then its question
    analyses.pack(fill="x")
    for i, name in enumerate(TOOLS):
        tool = importlib.import_module(name)
        ttk.Button(analyses, text=tool.TITLE, width=26, command=opener(name)).grid(row=i, column=0, sticky="ew", pady=5)
        ttk.Label(analyses, text=tool.QUESTION, wraplength=540).grid(row=i, column=1, sticky="w", padx=(16, 0))
    ttk.Separator(page).pack(fill="x", pady=(14, 10))
    ttk.Button(page, text="Quit", command=sys.exit).pack(anchor="e")
    root.mainloop()


if __name__ == "__main__":
    launcher()
