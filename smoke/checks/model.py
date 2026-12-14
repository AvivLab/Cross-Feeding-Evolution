"""The model and its scoring (simulation/): invariants, determinism, edge cases, seeds and parameter draws."""
# AI-WRITTEN (Claude Code, 2026-12), new for the release.
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from harness import ROOT, check, read_csv, use
from workers import scored_hit

use("simulation")
import experiments as ex  # noqa: E402
import model as m  # noqa: E402
import scoring as sc  # noqa: E402

LETTERS = "abcdefghi"           # Fig. 2's variants
# Stricter scoring than the paper's (n_min, s_min, p_min, drift runs) = (50, 0.3, 95, 100): one threshold raised each.
STRICTER = [(100, 0.3, 95.0, 100), (50, 0.5, 95.0, 100), (50, 0.3, 99.0, 100)]
# Edge values of the parameters: (name, changes to a sampled vector).
EDGE = [("Y tiny", dict(Y=1e-4)), ("Y large", dict(Y=100.0)), ("no outflow", dict(phi=0.0)),
        ("high outflow", dict(phi=0.5)), ("no inflow", dict(inflow=0.0)), ("one cell", dict(N0=1)),
        ("no cost", dict(cost=0.0)), ("no starting energy", dict(E0=0.0)), ("A0 = 0", dict(A0=0.0)),
        ("A0 = 1", dict(A0=1.0)), ("big start", dict(N0=2000, inflow=2000.0)), ("one step", dict(steps=1)),
        ("zero steps", dict(steps=0))]


def sample(variant, n=4, Y=1.0, steps=300, b=0, **fixed):
    """The first n parameter vectors the paper draws for variant, Y and block b, each run for `steps` steps."""
    return [replace(p, steps=steps) for p in ex.draw_params(variant, Y, n, b, **fixed)]


def invariants(p, res, where):
    """Problems with one finished simulation, as a list of texts."""
    bad = []
    ev = np.array(res.events, dtype=float).reshape(-1, 4)       # per step: deaths, births, mutations, washouts
    if (ev < 0).any() or not np.all(ev == np.round(ev)):
        bad.append(f"{where}: negative or fractional event counts")
    N = p.N0 + np.cumsum(ev[:, 1] - ev[:, 0] - ev[:, 3])
    if (N < 0).any():
        bad.append(f"{where}: population below zero from its events")
    if len(res.A):
        if not np.all(np.isfinite(res.A)) or res.A.min() < 0 or res.A.max() > 1:
            bad.append(f"{where}: traits outside [0, 1] or not finite")
        if int(N[-1]) != len(res.A):
            bad.append(f"{where}: {len(res.A)} cells but events give {int(N[-1])}")
        if res.task_a is not None and len(res.task_a) != int(N[-1] - (ev[-1, 1] - ev[-1, 0] - ev[-1, 3])):
            bad.append(f"{where}: throughputs not of the cells alive when the last step's metabolism ran")
    if res.extinct and len(res.A):
        bad.append(f"{where}: extinct but {len(res.A)} cells")
    if not res.extinct and len(res.events) != p.steps:
        bad.append(f"{where}: {len(res.events)} steps recorded, {p.steps} run")
    if res.pools is not None and (res.pools[0] < -1e-9 or res.pools[1] < -1e-9):
        bad.append(f"{where}: negative medium {res.pools}")
    if res.task_a is not None and ((res.task_a < -1e-12).any() or (res.task_b < -1e-12).any()):
        bad.append(f"{where}: negative throughput")
    return bad


@check()
def every_variant_runs_cleanly(ctx):
    """All nine variants, four sampled vectors each at Y = 1 for 300 steps: no errors, and every invariant of the run
    holds (event counts, population size, traits, medium, throughputs)."""
    bad, n, extinct = [], 0, 0
    for v in LETTERS:
        for i, p in enumerate(sample(v)):
            res = m.simulate(p, ex.run_seed(0, i))
            bad += invariants(p, res, f"{v} run {i}")
            n += 1
            extinct += res.extinct
    ctx.expect(not bad, "; ".join(bad[:6]))
    return f"{n} runs of 300 steps, {extinct} died out"


@check()
def variants_are_the_nine_rule_pairs(ctx):
    """VARIANTS holds each of the nine (death, reproduction) rule pairs of Fig. 2 exactly once, under letters a-i,
    with a the null model, e energy-graded and i hard-threshold."""
    pairs = [(d, r) for _, d, r in m.VARIANTS.values()]
    want = {(d, r) for d in ("none", "graded", "threshold") for r in ("constant", "graded", "threshold")}
    ctx.expect(sorted(m.VARIANTS) == list(LETTERS) and set(pairs) == want and len(pairs) == 9, f"{m.VARIANTS}")
    ctx.equal(m.VARIANTS["a"][1:], ("none", "constant"), "variant a (null model)")
    ctx.equal(m.VARIANTS["e"][1:], ("graded", "graded"), "variant e (energy-graded)")
    ctx.equal(m.VARIANTS["i"][1:], ("threshold", "threshold"), "variant i (hard-threshold)")


@check()
def same_seed_same_run(ctx):
    """A seed gives the same simulation (events and traits) every time; a different seed gives different events."""
    p = sample("e", 1, Y=10.0, steps=400)[0]
    a, b, c = m.simulate(p, 12345), m.simulate(p, 12345), m.simulate(p, 12346)
    ctx.expect(a.events == b.events and np.array_equal(a.A, b.A), "same seed, different runs")
    ctx.expect(a.events != c.events, "different seeds, same run")


@check()
def longer_run_extends_shorter(ctx):
    """Variants a, e and i: running a seed for 600 steps repeats the events of its 250-step run exactly, where that
    run survives (what continued runs rely on)."""
    for v in "aei":
        p = sample(v, 1, Y=3.16, steps=250)[0]
        short, long = m.simulate(p, 99), m.simulate(replace(p, steps=600), 99)
        if not short.extinct:
            ctx.expect(long.events[:250] == short.events, f"variant {v}: the first 250 steps differ")


@check()
def save_and_restart(ctx):
    """A state saved at step 150 holds the run's first 150 steps; a run restarted from it keeps those steps and its
    invariants hold; a state saved at the last step holds the final traits."""
    p = sample("e", 1, Y=10.0, steps=400)[0]
    seed = next(s for s in range(50) if not m.simulate(p, s).extinct)
    res = m.simulate(p, seed, save_at=(150, 400))
    ctx.expect(150 in res.states, "no state saved at step 150")
    st = res.states[150]
    ctx.equal(len(st.events), 150, "events in the state at step 150")
    ctx.equal(st.events, res.events[:150], "the saved events")
    again = m.simulate(p, seed + 1000, start=st)
    ctx.equal(again.events[:150], st.events, "a restart's first 150 steps")
    bad = invariants(p, again, "restart") if not again.extinct else []
    ctx.expect(not bad, "; ".join(bad))
    if 400 in res.states:
        ctx.expect(np.array_equal(res.states[400].A, res.A), "the final state differs from the final traits")


@check()
def reproduction_first_is_valid(ctx):
    """Reversing death and reproduction (Extended Data Table 3) changes at least one of four runs but keeps every
    invariant."""
    bad, differ = [], 0
    for i, p in enumerate(sample("e", 4, Y=10.0)):
        a, b = m.simulate(p, i), m.simulate(p, i, reproduction_first=True)
        bad += invariants(p, b, f"run {i} reversed")
        differ += a.events != b.events
    ctx.expect(not bad, "; ".join(bad))
    ctx.expect(differ > 0, "reversing the order changed no run")


@check()
def no_mutation_keeps_the_starting_trait(ctx):
    """With mutation probability 0 every surviving cell keeps A0; with mutation scale 0 likewise."""
    for change in ({"mu": 0.0}, {"sigma": 0.0}):
        p = replace(sample("e", 1, Y=1.0, steps=300)[0], **change)
        res = m.simulate(p, 7)
        if len(res.A):
            ctx.expect(np.all(res.A == p.A0), f"{change}: traits changed")


@check()
def edge_parameters(ctx):
    """Edge values (Y tiny or large, no or high outflow, no inflow, one cell, no cost, no starting energy, A0 at 0
    or 1, a big start, one or zero steps) run without errors in variants a, c, e, g and i; runs of at least one step
    keep every invariant and can be scored."""
    bad, done = [], 0
    for v in "acegi":
        base = sample(v, 1, Y=1.0, steps=150)[0]
        for name, change in EDGE:
            p = replace(base, **change)
            try:
                res = m.simulate(p, 3)
            except Exception as e:
                bad.append(f"{v}, {name}: {type(e).__name__}: {e}")
                continue
            done += 1
            if p.steps == 0:            # nothing ran: no throughputs to score (the tools refuse 0 steps)
                continue
            bad += invariants(p, res, f"{v}, {name}")
            try:
                sc.score(p, res, r=10)
            except Exception as e:
                bad.append(f"{v}, {name}: score: {type(e).__name__}: {e}")
    ctx.expect(not bad, "; ".join(bad[:8]))
    return f"{done} runs"


@check()
def no_inflow_dies_out(ctx):
    """With no inflow and a maintenance cost of at least 0.01, three energy-graded populations die out in 1000
    steps."""
    for i, p in enumerate(sample("e", 3, Y=1.0, steps=1000)):
        res = m.simulate(replace(p, inflow=0.0, cost=max(p.cost, 0.01)), i)
        ctx.expect(res.extinct, f"run {i} survived with no inflow ({len(res.A)} cells)")


@check()
def probabilities_stay_in_unit_interval(ctx):
    """Death and reproduction probabilities are finite and in [0, 1] for 20 vectors of every variant, at energies
    from -50 to 50; negative energy is always fatal except in variants without death."""
    E = np.linspace(-50, 50, 2001)
    for v in LETTERS:
        for p in sample(v, 20):
            for f in (m.death_probability, m.reproduction_probability):
                x = f(E.copy(), p)
                ctx.expect(np.all((x >= 0) & (x <= 1)) and np.all(np.isfinite(x)), f"{v}: {f.__name__} outside [0, 1]")
            at_minus_one = m.death_probability(np.array([-1.0, 0.0]), p)[0]
            ctx.expect(at_minus_one == (0 if p.death == "none" else 1), f"{v}: negative energy is not always fatal")


@check()
def metabolism_conserves_matter(ctx):
    """Task A turns M1 into M2 and Task B consumes M2: in 500 random media M1 + M2 falls by exactly the Task B total,
    no pool or throughput goes below 0, and no cell processes more than its capacity or the medium held."""
    rng = np.random.default_rng(0)
    for _ in range(500):
        A = rng.random(rng.integers(1, 300))
        if rng.random() < 0.1:
            A[:] = rng.choice([0.0, 1.0])
        m1, m2 = rng.random() * 300, rng.random() * 50
        ta, tb, m1b, m2b = m.metabolize(A, m1, m2)
        ctx.expect((ta >= 0).all() and (tb >= 0).all() and m1b >= 0 and m2b >= -1e-9, "negative throughput or pool")
        ctx.expect(abs((m1 + m2) - (m1b + m2b) - tb.sum()) < 1e-8 * (1 + m1 + m2), "matter not conserved")
        ctx.expect(ta.sum() <= m1 + 1e-9 and np.all(ta <= A + 1e-12) and np.all(tb <= 1 - A + 1e-12),
                   "a cell processed more than its capacity or the medium held")


@check()
def mutation_stays_in_bounds(ctx):
    """Redrawn traits stay in [0, 1] and within sigma of the parent, for sigma from 0 to 5; unselected cells keep
    theirs."""
    rng = np.random.default_rng(1)
    for sigma in (0.0, 0.01, 0.3, 1.0, 5.0):
        parents = rng.random(5000)
        chosen = rng.random(5000) < 0.5
        out = m.redraw_traits(parents, chosen, sigma, rng)
        ctx.expect(np.all((out >= 0) & (out <= 1)), f"sigma {sigma}: outside [0, 1]")
        ctx.expect(np.all(np.abs(out - parents) <= sigma + 1e-12), f"sigma {sigma}: moved more than sigma")
        ctx.expect(np.array_equal(out[~chosen], parents[~chosen]), f"sigma {sigma}: unselected traits changed")


@check()
def drift_runs_follow_the_event_counts(ctx):
    """A matched drift run has, at the start of every step, as many cells as the simulation had (variants a and e)."""
    for v in "ae":
        p = sample(v, 1, Y=1.0, steps=300)[0]
        res = next(r for r in (m.simulate(p, s) for s in range(40)) if not r.extinct)
        ev = np.array(res.events)
        sizes = p.N0 + np.concatenate(([0], np.cumsum(ev[:, 1] - ev[:, 0] - ev[:, 3])[:-1]))
        got = [len(A) for A in sc.drift_path(p, res.events, 5)]
        ctx.expect(got == [int(x) for x in sizes], f"variant {v}: drift-run sizes differ from the simulation's")


@check()
def score_fields_and_ranges(ctx):
    """score() returns extinct, N, S, P_nr and hit; N is the final cell count, S in [0, 1], P_nr in [0, 100] or
    undefined; a hit passes all three tests (eight energy-graded runs at Y = 10)."""
    for i, p in enumerate(sample("e", 8, Y=10.0, steps=1000)):
        res = m.simulate(p, ex.run_seed(0, i))
        s = sc.score(p, res, r=20)
        ctx.equal(set(s), {"extinct", "N", "S", "P_nr", "hit"}, "score fields")
        if not np.isnan(s["S"]):
            ctx.expect(0 <= s["S"] <= 1, f"S = {s['S']}")
        if not np.isnan(s["P_nr"]):
            ctx.expect(0 <= s["P_nr"] <= 100, f"P_nr = {s['P_nr']}")
        if s["hit"]:            # the paper's tests: N > 50, S > 0.3, P_nr > 95 (Methods, Scoring)
            ctx.expect(s["N"] > 50 and s["S"] > 0.3 and s["P_nr"] > 95, f"a hit that fails a test: {s}")
        ctx.equal(s["N"], len(res.A), "N")


@check(timeout=900)
def block0_hits_repeat(ctx):
    """The first 20 runs of block 0, energy-graded model at Y = 10, are hits exactly where block0_hits.csv says."""
    recorded = {int(r["run"]) for r in read_csv(os.path.join(ROOT, "data", "block0_hits.csv"))
                if r["variant"] == "e" and float(r["Y"]) == 10.0}
    with ProcessPoolExecutor(ctx.workers) as pool:
        hits = list(pool.map(scored_hit, [(i, 10.0, ()) for i in range(20)]))
    got = {i for i, h in enumerate(hits) if h}
    ctx.equal(got, {r for r in recorded if r < 20}, "hits among runs 0-19")
    return f"{len(got)} hits, as recorded"


@check(level="standard", timeout=1800)
def stricter_thresholds_never_add_hits(ctx):
    """Raising n_min to 100, s_min to 0.5 or p_min to 99 never makes a hit of a run that is not a hit under the
    paper's thresholds (block 0's first 40 runs, energy-graded model, Y = 10)."""
    scorings = [()] + STRICTER                     # () scores with the paper's thresholds
    jobs = [(i, 10.0, s) for i in range(40) for s in scorings]
    with ProcessPoolExecutor(ctx.workers) as pool:
        hits = list(pool.map(scored_hit, jobs))
    per_run = [hits[i * len(scorings):(i + 1) * len(scorings)] for i in range(40)]
    bad = []
    for i, (paper, *strict) in enumerate(per_run):
        if any(strict) and not paper:
            bad.append(i)
    ctx.expect(not bad, f"runs {bad}: a hit under stricter thresholds but not under the paper's")
    return f"paper {sum(p[0] for p in per_run)} hits; stricter: {[sum(p[k] for p in per_run) for k in (1, 2, 3)]}"


@check()
def seed_formulas(ctx):
    """Seeds follow Methods: block 20 + 10007 b; run block + 19 + 7919 r; re-run 900000001 + 10007 h + 7919 t; no
    run seed repeats in 100 blocks, no re-run seed for 40,000 hits, and none is both."""
    ctx.equal([ex.block_seed(b) for b in (0, 1, 99)], [20, 10027, 990713], "block seeds")
    ctx.equal(ex.run_seed(0, 0), 39, "run_seed(0, 0)")
    ctx.equal(ex.run_seed(3, 5), 20 + 3 * 10007 + 19 + 5 * 7919, "run_seed(3, 5)")
    ctx.equal(ex.rerun_seed(2, 3), 900000001 + 2 * 10007 + 3 * 7919, "rerun_seed(2, 3)")
    runs = {ex.run_seed(b, r) for b in range(100) for r in range(1000)}
    ctx.equal(len(runs), 100_000, "distinct run seeds in 100 blocks")
    reruns = {ex.rerun_seed(h, t) for h in range(40_000) for t in range(20)}
    ctx.equal(len(reruns), 800_000, "distinct re-run seeds for 40,000 hits")
    ctx.expect(not runs & reruns, "a re-run seed equals a main-set seed")


def in_sampled_units(p, name):
    """Parameter name of p in the units of sampled_bounds (phi in percent)."""
    return getattr(p, name) * (100 if name == "phi" else 1)


@check()
def parameter_draws(ctx):
    """For every variant, 300 draws stay inside Extended Data Table 1's ranges and repeat exactly; a range fixed to
    one value fixes that parameter and changes no other; N0 = 1000 and inflow = 500 change nothing else; blocks 0
    and 1 draw differently."""
    for v in LETTERS:
        a = ex.draw_params(v, 1.0, 300)
        ctx.expect(a == ex.draw_params(v, 1.0, 300), f"{v}: draws do not repeat")
        bounds = ex.sampled_bounds(v)
        for name, low, high in bounds:
            x = np.array([in_sampled_units(p, name) for p in a])
            ctx.expect(x.min() >= low and x.max() <= high, f"{v}: {name} outside [{low}, {high}]")
        for name, low, high in bounds:
            fixed = ex.draw_params(v, 1.0, 50, bounds={name: (low, low)})
            others = [k for k, _, _ in bounds if k != name]
            for p, q in zip(fixed, a):
                ctx.expect(abs(in_sampled_units(p, name) - low) < 1e-12, f"{v}: {name} not fixed")
                ctx.expect(all(getattr(p, k) == getattr(q, k) for k in others),
                           f"{v}: fixing {name} changed another parameter")
        big = ex.draw_params(v, 1.0, 20, N0=1000, inflow=500.0)
        ctx.expect(all(p.N0 == 1000 and p.inflow == 500.0 for p in big) and
                   all(replace(p, N0=100, inflow=100.0) == q for p, q in zip(big, a)),
                   f"{v}: N0 and inflow changed other parameters")
    ctx.expect(ex.draw_params("e", 1.0, 5, b=1) != ex.draw_params("e", 1.0, 5, b=0), "blocks 0 and 1 draw the same")


@check()
def job_lists_match_their_descriptions(ctx):
    """experiments.py's job lists: main has 1000 runs per block, labelled 1000 block + run and seeded
    run_seed(block, run); scale k = 10 has N0 = inflow = 1000 and n_min 500; order has 1500 jobs in its three arms,
    the new-seed arm seeded run_seed + 7,777,777; size has the N0 and number of runs asked for."""
    main = list(ex.jobs_main("e", 1.0, [0, 2]))
    ctx.equal(len(main), 2000, "main jobs for two blocks")
    ctx.equal([j[0]["run"] for j in main[:2] + main[-1:]], [0, 1, 2999], "main run labels")
    ctx.equal(main[1001][2], ex.run_seed(2, 1), "seed of block 2 run 1")
    scale = list(ex.jobs_scale("e", 10.0, 10, [0]))
    ctx.expect(all(j[1].N0 == 1000 and j[1].inflow == 1000.0 and j[3] == {"n_min": 500} for j in scale), "scale k = 10")
    order = list(ex.jobs_order(10.0))
    ctx.equal(len(order), 1500, "order jobs")
    ctx.equal({j[0]["arm"] for j in order}, {"death_first", "reproduction_first", "new_seeds"}, "order arms")
    shifted = [j for j in order if j[0]["arm"] == "new_seeds"][0]
    ctx.equal(shifted[2], ex.run_seed(0, 1000) + 7_777_777, "new-seed arm's seed")
    size = list(ex.jobs_size(30, 10))
    ctx.expect(len(size) == 10 and all(j[1].N0 == 30 for j in size), "size jobs")
