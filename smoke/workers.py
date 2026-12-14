"""Functions the checks run in worker processes (they must live in a module the workers can import by name)."""
# AI-WRITTEN (Claude Code, 2026-12), new for the release.
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "simulation"))


def scored_hit(job):
    """(run i of block 0, Y, scoring thresholds) -> whether that run of the energy-graded model is a hit."""
    import experiments as ex
    import model as m
    import scoring as sc
    i, Y, scoring = job
    p = ex.draw_params("e", Y, i + 1)[i]
    return sc.score(p, m.simulate(p, ex.run_seed(0, i)), *scoring)["hit"]
