"""Shared by the figure scripts: data and output folders, colours, percentages with Wilson intervals, population size
from a run's event counts, panel letters, and a copy of printed output to a file.

CF_DATA and CF_OUT set other data and output folders (a data folder written by simulation/collect.py, for example).
"""
# AI-WRITTEN (Claude Code, 2026-12), helpers collected from the paper's plotting and analysis scripts.
import csv
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "simulation"))   # model.py, scoring.py, experiments.py, stats.py
DATA = os.path.abspath(os.environ.get("CF_DATA") or os.path.join(ROOT, "data"))
if not os.path.isdir(DATA):
    sys.exit(f"CF_DATA folder not found: {DATA}")
OUT = os.path.abspath(os.environ.get("CF_OUT") or os.path.join(ROOT, "output"))
os.makedirs(OUT, exist_ok=True)

# Colours of the reproduction rules: constant (null model), graded (energy-graded), threshold (hard-threshold).
GREEN, PURPLE, ORANGE = "#59a14f", "#b07aa1", "#f28e2b"
NULL_N0 = 1000   # the null-model baseline starts with 1000 organisms, the size that maximizes its rate (Methods)

from stats import Z95, mcnemar, wilson  # noqa: E402,F401  (simulation/stats.py; the scripts import them from here)


def read(name):
    """Rows of the CSV file name in the data folder, as dicts of strings."""
    with open(os.path.join(DATA, name), newline="") as f:
        return list(csv.DictReader(f))


def pct(k, n):
    """k of n as a percentage, with its 95% Wilson interval: (p, low, high), in %."""
    return tuple(100 * x for x in wilson(k, n))


def sizes_after_steps(p, result):
    """Population size N after each time step of a run, from its event counts: N0 + births - deaths - washed out."""
    events = np.array(result.events)   # per step: deaths, births, mutations, washed out
    return p.N0 + np.cumsum(events[:, 1] - events[:, 0] - events[:, 3])


def panel_letter(ax, letter, x=-0.12, y=1.0):
    """'(letter)' at the top left of ax, outside the axes (x, y in axes coordinates)."""
    ax.text(x, y, f"({letter})", transform=ax.transAxes, ha="right", va="top", fontsize=14,
            fontweight="bold", clip_on=False, zorder=10)


class _Tee:
    """A stream that writes to stream and to the file at path."""

    def __init__(self, path, stream):
        self.file, self.stream = open(path, "w"), stream

    def write(self, s):
        self.stream.write(s)
        self.file.write(s)

    def flush(self):
        self.stream.flush()
        self.file.flush()


def tee(name):
    """Print as usual, and also write everything printed to OUT/name."""
    sys.stdout = _Tee(os.path.join(OUT, name), sys.stdout)
