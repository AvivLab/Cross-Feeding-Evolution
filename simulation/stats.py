"""The two statistics the paper reports: Wilson intervals for proportions and the exact McNemar test.

Used by the figure scripts (figures/common.py) and the analysis tools (tools/toolkit.py), so both compute them the
same way.
"""
# AI-WRITTEN (Claude Code, 2026-12).
import math

Z95 = 1.959964      # two-sided 95% normal quantile


def wilson(k, n, z=Z95):
    """Proportion k / n and its 95% Wilson score interval: (p, low, high). NaN for all three when n = 0."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, centre - half, centre + half


def mcnemar(b, c):
    """Exact two-sided McNemar test (binomial, p = 1/2) from the two discordant counts b and c."""
    n = b + c
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.0
