"""Multiple-comparisons control. Every detector runs many tests; a raw p-value
is never reported on its own (see CLAUDE.md).

Two procedures, chosen per detector by a module-level `FDR` constant that the
CLI reads (default "bh"):

- **Benjamini-Hochberg** controls the false-discovery rate when the tests are
  independent or positively dependent (PRDS). Every question-led detector's
  family is of that shape.
- **Benjamini-Yekutieli** controls it under ANY dependence, at the price of
  multiplying every p by c(m) = 1 + 1/2 + ... + 1/m, about ln(m) + 0.58.

Why the second exists. The sweep engine tests both tails of every statistic,
so "days above the 90th percentile" and "days below the 10th" of the same
element move in opposite directions. That is negative dependence, which voids
BH's guarantee. Measured on 500 draws of a network with no signal anywhere, BH
over the sweep's family rejected at least one series in 0.106 [0.082, 0.136]
of draws. Under a null with no signal every rejection is false, so that figure
IS the false-discovery rate: double the nominal 0.05, on the engine whose whole
value depends on not manufacturing findings.

The value is chosen by the detector, not the caller, because only the detector
knows the shape of its family. A detector that gates its own titles on a
within-run q must call `adjust` with the same method, or its titles and its
stored q-values will disagree.
"""

from __future__ import annotations

from wxledger.findings import Finding

METHODS = ("bh", "by")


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


def by_constant(m: int) -> float:
    """c(m) = sum over k of 1/k, the factor Benjamini-Yekutieli pays for
    holding under arbitrary dependence. 1 for m <= 1."""
    return sum(1.0 / k for k in range(1, m + 1)) if m > 1 else 1.0


def benjamini_yekutieli(p_values: list[float]) -> list[float]:
    """BY-adjusted q-values in the input order: BH applied to c(m) * p.

    Scaling every p by the same positive constant preserves their order, so
    this is exactly min over j >= i of c(m) * m * p_(j) / j, capped at 1.
    """
    c = by_constant(len(p_values))
    return benjamini_hochberg([p * c for p in p_values])


def adjust(p_values: list[float], method: str = "bh") -> list[float]:
    """q-values by the named procedure. Raises on an unknown method rather
    than silently falling back, since a silent fallback to BH is exactly the
    under-correction this module exists to prevent."""
    if method == "bh":
        return benjamini_hochberg(p_values)
    if method == "by":
        return benjamini_yekutieli(p_values)
    raise ValueError(f"unknown FDR method {method!r}; expected one of {METHODS}")


def floor_factor(m: int, method: str = "bh") -> float:
    """What the procedure multiplies the smallest p by when it stands ALONE:
    m for BH, m * c(m) for BY. That is the rank-1 case -- one significant test
    among m unremarkable ones -- and it is the WORST case, not the best.

    Do not call this the smallest q a family could reach; it overstates that by
    a factor of m and can declare an attainable bar unreachable. Use
    best_case_floor_factor for a reachability claim.
    """
    return m * (by_constant(m) if method == "by" else 1.0)


def best_case_floor_factor(m: int, method: str = "bh") -> float:
    """What the smallest p becomes when EVERY test in the family sits at its
    floor: 1 for BH, c(m) for BY. This is the right factor for "could this
    family reach the bar at all", because a step-up procedure minimises
    m * p_(j) / j over ranks j and that minimum is at j = m, not j = 1."""
    return by_constant(m) if method == "by" else 1.0


def apply_fdr(findings: list[Finding], method: str = "bh") -> list[Finding]:
    """Set q_value and n_tests on every finding that carries a p_value.
    Findings without a p_value are descriptive and left alone."""
    tested = [f for f in findings if f.p_value is not None]
    qs = adjust([f.p_value for f in tested], method)
    for f, q in zip(tested, qs, strict=True):
        f.q_value = q
        f.n_tests = len(tested)
    return findings
