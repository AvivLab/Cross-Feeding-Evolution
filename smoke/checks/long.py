"""The full tests of tests/ (each tens of minutes): level long only."""
# AI-WRITTEN (Claude Code, 2026-12), new for the release.
import os

from harness import ROOT, check


def whole_test(script, args, end, writes=(), needs=()):
    """Register a check that runs tests/<script> with args and expects its last line of output to start with end."""
    def fn(ctx):
        p = ctx.run(["python", os.path.join(ROOT, "tests", script), *args], timeout=10_000)
        last = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
        ctx.expect(last.startswith(end), f"last line {last!r}, expected {end!r}")
        return last
    fn.__name__ = script[:-3].replace("-", "_")
    fn.__doc__ = f"{' '.join(['tests/' + script, *args])} exits 0 and its last line starts {end!r}."
    return check(level="long", timeout=10_800, writes=writes, needs=needs)(fn)


whole_test("reproduce_recorded.py", ["40"], "ALL REPRODUCED")
whole_test("compare_with_full_code.py", ["8"], "ALL IDENTICAL", needs=("full_code",))   # the lab's code, outside
whole_test("reproduce_path.py", ["--only", "fig4"], "all matched")
whole_test("gui_smoke.py", [], "ALL PASSED", needs=("display",))
# writes: results/ is never guarded anyway (harness.IGNORED)
whole_test("gui_matches_terminal.py", [], "ALL IDENTICAL", writes=("results/",), needs=("display",))
