"""Multiple-comparisons control. Every detector runs many tests; a raw p-value
is never reported on its own (see CLAUDE.md)."""

from __future__ import annotations

from wxledger.findings import Finding


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    """Return BH-adjusted q-values in the input order. Monotone, capped at 1."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    q = [0.0] * m
    running = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        running = min(running, p_values[i] * m / rank)
        q[i] = min(running, 1.0)
    return q


def apply_fdr(findings: list[Finding]) -> list[Finding]:
    """Set q_value and n_tests on every finding that carries a p_value.
    Findings without a p_value are descriptive and left alone."""
    tested = [f for f in findings if f.p_value is not None]
    qs = benjamini_hochberg([f.p_value for f in tested])
    for f, q in zip(tested, qs, strict=True):
        f.q_value = q
        f.n_tests = len(tested)
    return findings
