"""Each tool's settings cut to a few simulations of 200 steps, so that a run takes seconds (checks/tools.py, gui.py,
external.py)."""
from harness import tool_module, tool_settings

SHORT = {"steps": 200}          # instead of the paper's 1000

# The changes to each tool's defaults that cut it to a few runs.
CHANGES = {
    "hit_rates": {"simulations": dict(SHORT, variant="e", Y="1.0, 10.0", count=4)},
    "reruns": {"simulations": dict(SHORT, source="runs", runs="e 10 3; e 10 4"), "reruns": {"n": 3}},
    "restarts": {"simulations": SHORT, "restart": {"n_fresh": 8, "n_focal": 1, "n_restarts": 2, "restart_steps": "0, 100",
                                                   "n_continued": 1, "lengths": "200, 300"}},
    "persistence": {"simulations": dict(SHORT, count=3), "continue": {"lengths": "200, 300"}},
    "event_order": {"simulations": dict(SHORT, Y="10.0", first=1000, count=3)},
    "population_size": {"simulations": dict(SHORT, variant="a", Y="1.0", count=3),
                        "size": {"mode": "start", "values": "30, 60"}},
    "population_time": {"simulations": dict(SHORT, Y="1.0", count=4), "dead_cells": {"window": 50},
                        "plot": {"examples": 2}},
    "trait_dynamics": {"simulations": dict(SHORT, runs="e 10 3; e 10 4"),
                       "detail": {"runs": 1, "bins": 10, "p_nr": False}},
}
PRESET_OF = {"restarts": "graded_Y10"}      # restarts needs a parameter vector: start from a Fig. 4 condition

# The files each tool's results must hold, besides settings.json and summary.txt.
FILES = {
    "hit_rates": ["runs.csv"],
    "reruns": ["points.csv", "reruns.csv"],         # design.csv too when the source is the sampled design
    "restarts": ["fresh.csv", "restarts.csv", "continued.csv"],
    "persistence": ["runs.csv"],
    "event_order": ["runs.csv"],
    "population_size": ["runs.csv"],
    "population_time": ["runs.csv", "sizes.npz"],
    "trait_dynamics": ["runs.csv", "traits.npz", "dynamics.npz"],
}


def settings_for(name, **extra):
    """The cut-down settings of tool name, with the sections in extra merged in."""
    settings = tool_settings(name, CHANGES[name], PRESET_OF.get(name))
    return tool_module("toolkit").merged(settings, extra)
