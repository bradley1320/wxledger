"""Benjamini-Hochberg and the FDR pass over a list of findings.

CLAUDE.md calls multiple comparisons "the core problem, not a footnote": every
q-value the ledger reports comes out of `benjamini_hochberg`, and the report
only prints a detail paragraph when q clears a threshold. So the reference
implementation here is written from the BH definition rather than imported
from scipy: a test that asserts two libraries agree only pins that both were
wrong the same way, and scipy is not what ships in the report.
"""

from __future__ import annotations

import random

import pytest

from wxledger.fdr import (
    adjust,
    apply_fdr,
    benjamini_hochberg,
    benjamini_yekutieli,
    by_constant,
    floor_factor,
)
from wxledger.findings import Finding


def reference_bh(p_values: list[float]) -> list[float]:
    """BH q-values straight from the definition, O(m^2) and deliberately not
    the shipped algorithm: with p sorted ascending as p_(1) .. p_(m),

        q_(i) = min(1, min over j >= i of m * p_(j) / j)

    The shipped version walks the ranks downward carrying a running minimum.
    This one takes the minimum over the tail explicitly at every rank, so a
    bug in the running-min bookkeeping cannot be shared between them."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    out = [0.0] * m
    for i in range(m):
        tail = [m * p_values[order[j]] / (j + 1) for j in range(i, m)]
        out[order[i]] = min(1.0, min(tail))
    return out


def bh_rejections(p_values: list[float], alpha: float) -> set[int]:
    """The classic step-up decision rule, independent of any q-value: find the
    largest rank k with p_(k) <= k * alpha / m and reject those k hypotheses.
    `q <= alpha` must select exactly this set."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    k = 0
    for rank in range(1, m + 1):
        if p_values[order[rank - 1]] <= rank * alpha / m:
            k = rank
    return set(order[:k])


def _random_vectors(n: int, seed: int) -> list[list[float]]:
    """Random p-vectors, plus shapes that break naive implementations: heavy
    ties, exact zeros and ones, and singletons."""
    rng = random.Random(seed)
    out = [[0.0], [1.0], [0.5, 0.5], [0.0, 0.0, 1.0], [1.0] * 6, [0.04] * 25]
    for _ in range(n):
        m = rng.randint(1, 40)
        style = rng.randint(0, 2)
        if style == 0:
            out.append([rng.random() for _ in range(m)])
        elif style == 1:  # mostly null with a few small p's
            out.append(
                [rng.random() if rng.random() < 0.8 else rng.random() ** 6 for _ in range(m)]
            )
        else:  # coarse grid, so ties are common
            out.append([rng.randrange(0, 21) / 20 for _ in range(m)])
    return out


# ------------------------------------------------------- benjamini_hochberg


def test_hand_worked_example_where_the_monotonicity_clamp_bites():
    # m = 5. Ranks 5, 4, 3 give 0.9*5/5 = 0.9, 0.9*5/4 = 1.125, 0.9*5/3 = 1.5;
    # the step-up carries the smallest of those downward, so all three 0.9s
    # come out at 0.9 rather than at 1.0. Rank 2 is 0.02*5/2 = 0.05 and rank 1
    # is 0.01*5/1 = 0.05, and the clamp holds the smaller p at 0.05 too.
    q = benjamini_hochberg([0.01, 0.02, 0.9, 0.9, 0.9])
    assert q == pytest.approx([0.05, 0.05, 0.9, 0.9, 0.9])
    # Without the clamp the three large p's would read 1.0, 1.0, 0.9 -- higher
    # q for a smaller p, which is not a q-value.
    assert q[2] < 1.0


def test_hand_worked_example_of_the_correction_factor():
    # m = 7, ascending, so rank i gets p * 7 / i before the downward clamp:
    #   0.001*7/1=0.007  0.008*7/2=0.028  0.039*7/3=0.091
    #   0.041*7/4=0.07175  0.042*7/5=0.0588  0.06*7/6=0.07  0.5*7/7=0.5
    # The clamp pulls ranks 3 and 4 down to rank 5's 0.0588.
    p = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.5]
    q = benjamini_hochberg(p)
    assert q == pytest.approx([0.007, 0.028, 0.0588, 0.0588, 0.0588, 0.07, 0.5])
    # Two findings clear 0.05, not five. Inverting the factor to p * rank / m
    # would give 0.007/0.0023/0.0167/0.0234/0.03/0.0514/0.5 and report five.
    assert sum(x <= 0.05 for x in q) == 2


def test_q_is_never_smaller_than_its_own_p():
    # BH only ever moves a p-value up: q_i >= p_i for every i, whatever the
    # rest of the vector holds. An inverted correction factor (p * rank / m
    # instead of p * m / rank) shrinks almost every q below its p.
    for p in _random_vectors(200, seed=11):
        q = benjamini_hochberg(p)
        assert all(qi >= pi - 1e-12 for pi, qi in zip(p, q, strict=True)), p


def test_q_is_monotone_in_p_and_capped_at_one():
    # Sorting by p must sort by q: a smaller p can never come out with a
    # larger q. Dropping the running-minimum clamp breaks exactly this.
    for p in _random_vectors(200, seed=12):
        q = benjamini_hochberg(p)
        by_p = [q[i] for i in sorted(range(len(p)), key=lambda i: p[i])]
        assert by_p == sorted(by_p), p
        assert all(0.0 <= qi <= 1.0 for qi in q), p
    assert benjamini_hochberg([1.0, 1.0, 1.0]) == [1.0, 1.0, 1.0]
    assert max(benjamini_hochberg([0.99] * 5)) <= 1.0


def test_agrees_with_an_independently_written_step_up():
    for p in _random_vectors(200, seed=13):
        assert benjamini_hochberg(p) == pytest.approx(reference_bh(p), abs=1e-12), p


def test_q_at_alpha_selects_exactly_the_step_up_rejection_set():
    # The q-value's whole job: thresholding it at alpha must reproduce the
    # Benjamini-Hochberg decision, computed here from the p-values alone.
    for p in _random_vectors(150, seed=14):
        q = benjamini_hochberg(p)
        for alpha in (0.01, 0.05, 0.1):
            selected = {i for i, qi in enumerate(q) if qi <= alpha + 1e-12}
            assert selected == bh_rejections(p, alpha), (p, alpha)


def test_result_follows_the_value_not_the_position():
    p = [0.04, 0.001, 0.6, 0.02, 0.3]
    q = benjamini_hochberg(p)
    assert len(q) == len(p)
    perm = [3, 0, 4, 1, 2]
    permuted = benjamini_hochberg([p[i] for i in perm])
    assert permuted == pytest.approx([q[i] for i in perm])
    reversed_q = benjamini_hochberg(list(reversed(p)))
    assert reversed_q == pytest.approx(list(reversed(q)))


def test_ties_get_the_same_q_whatever_their_order():
    p = [0.02, 0.5, 0.02, 0.5, 0.02]
    q = benjamini_hochberg(p)
    assert q[0] == q[2] == q[4]
    assert q[1] == q[3]
    # equal p's share the rank the step-up gives the last of them
    assert q == pytest.approx(reference_bh(p))


def test_empty_and_singleton_inputs():
    assert benjamini_hochberg([]) == []
    assert benjamini_hochberg([0.031]) == pytest.approx([0.031])  # m = 1: q is p
    assert benjamini_hochberg([0.0]) == [0.0]


# ---------------------------------------------------------------- apply_fdr


def _finding(title: str, p: float | None) -> Finding:
    return Finding(
        detector="records",
        area="test area",
        subject="S",
        title=title,
        p_value=p,
    )


def test_apply_fdr_leaves_descriptive_findings_alone():
    tested_a = _finding("tested a", 0.001)
    descriptive = _finding("descriptive", None)
    tested_b = _finding("tested b", 0.5)
    out = apply_fdr([tested_a, descriptive, tested_b])

    # the same objects in the input order, annotated in place
    assert [id(f) for f in out] == [id(tested_a), id(descriptive), id(tested_b)]
    assert descriptive.q_value is None and descriptive.n_tests is None
    assert tested_a.q_value == pytest.approx(0.002) and tested_b.q_value == pytest.approx(0.5)


def test_n_tests_counts_only_the_tested_subset():
    findings = [_finding(f"d{i}", None) for i in range(8)]
    findings += [_finding("t1", 0.01), _finding("t2", 0.2)]
    apply_fdr(findings)

    tested = [f for f in findings if f.p_value is not None]
    assert [f.n_tests for f in tested] == [2, 2]  # not 10, the length of the list
    # and the q-values are BH over those two alone: m = 2, not 10
    assert [f.q_value for f in tested] == pytest.approx(benjamini_hochberg([0.01, 0.2]))
    assert all(f.n_tests is None and f.q_value is None for f in findings if f.p_value is None)


def test_apply_fdr_matches_bh_over_the_tested_p_values_in_order():
    ps = [0.7, None, 0.001, 0.02, None, 0.04, 0.9, 0.03]
    findings = [_finding(f"f{i}", p) for i, p in enumerate(ps)]
    out = apply_fdr(findings)

    assert [f.title for f in out] == [f"f{i}" for i in range(len(ps))]
    expected = iter(benjamini_hochberg([p for p in ps if p is not None]))
    for f in out:
        if f.p_value is None:
            assert f.q_value is None and f.n_tests is None
        else:
            assert f.q_value == pytest.approx(next(expected))
            assert f.n_tests == 6
            assert f.q_value >= f.p_value - 1e-12


def test_a_p_value_of_zero_is_tested_not_descriptive():
    # The split is `p_value is not None`, never truthiness. p = 0.0 is the
    # strongest result there is, not a missing one: an underflowed permutation
    # or binomial p reaches it (the smallest on file today is 1.3e-08, so this
    # is a latent trap rather than a live one). Reading it as descriptive would
    # drop it from m, shrinking everyone else's correction, and print the
    # ledger's most significant row with no q-value at all.
    zero = _finding("underflowed to zero", 0.0)
    other = _finding("tested", 0.4)
    descriptive = _finding("descriptive", None)
    apply_fdr([zero, other, descriptive])

    assert zero.q_value == 0.0 and zero.n_tests == 2  # not None, and m counts it
    assert other.n_tests == 2 and other.q_value == pytest.approx(0.4)
    assert descriptive.q_value is None and descriptive.n_tests is None


def test_apply_fdr_on_empty_and_all_descriptive_lists():
    assert apply_fdr([]) == []
    only_descriptive = [_finding("a", None), _finding("b", None)]
    out = apply_fdr(only_descriptive)
    assert [f.q_value for f in out] == [None, None]
    assert [f.n_tests for f in out] == [None, None]


# ----------------------------------------------------- benjamini_yekutieli


def reference_by(p_values: list[float]) -> list[float]:
    """BY q-values from the definition, sharing nothing with the shipped code:

        c(m)  = sum over k = 1 .. m of 1/k
        q_(i) = min(1, min over j >= i of c(m) * m * p_(j) / j)

    The harmonic sum is computed here by its own loop, so an off-by-one in the
    shipped by_constant (summing to m - 1, or from 0) cannot be shared."""
    m = len(p_values)
    if m == 0:
        return []
    c = 0.0
    for k in range(1, m + 1):
        c += 1.0 / k
    order = sorted(range(m), key=lambda i: p_values[i])
    out = [0.0] * m
    for i in range(m):
        tail = [c * m * p_values[order[j]] / (j + 1) for j in range(i, m)]
        out[order[i]] = min(1.0, min(tail))
    return out


def test_by_constant_is_the_harmonic_number():
    assert by_constant(0) == 1.0 and by_constant(1) == 1.0
    assert by_constant(2) == pytest.approx(1.5)
    assert by_constant(4) == pytest.approx(1 + 1 / 2 + 1 / 3 + 1 / 4)
    # the sweep's Van Buren family: about ln(765) + 0.5772
    assert by_constant(765) == pytest.approx(7.217, abs=1e-3)


def test_by_agrees_with_an_independently_written_reference():
    for ps in _random_vectors(300, seed=11):
        assert benjamini_yekutieli(ps) == pytest.approx(reference_by(ps), abs=1e-12)


def test_by_is_never_less_conservative_than_bh():
    """The whole point: BY may only ever raise a q, never lower it."""
    for ps in _random_vectors(300, seed=12):
        for q_by, q_bh in zip(benjamini_yekutieli(ps), benjamini_hochberg(ps), strict=True):
            assert q_by >= q_bh - 1e-15


def test_by_hand_worked_example():
    # m = 4, c(4) = 25/12, so c * m = 25/3. Sorted p: 0.001, 0.01, 0.02, 0.5.
    # raw (25/3) * p / j:  rank 1 = 1/120, rank 2 = 1/24, rank 3 = 1/18,
    #                      rank 4 = 25/24 -> capped at 1.
    # The downward clamp changes nothing here: the raw values already rise.
    ps = [0.02, 0.5, 0.001, 0.01]
    assert benjamini_yekutieli(ps) == pytest.approx([1 / 18, 1.0, 1 / 120, 1 / 24])
    # BH on the same vector is exactly c(4) = 25/12 times smaller, below the cap
    bh = benjamini_hochberg(ps)
    assert bh[2] * 25 / 12 == pytest.approx(1 / 120)


def test_adjust_dispatches_and_refuses_an_unknown_method():
    ps = [0.001, 0.04, 0.2]
    assert adjust(ps) == benjamini_hochberg(ps)
    assert adjust(ps, "bh") == benjamini_hochberg(ps)
    assert adjust(ps, "by") == benjamini_yekutieli(ps)
    # A silent fallback to BH is the under-correction this module guards against.
    with pytest.raises(ValueError):
        adjust(ps, "bonferroni")


def test_floor_factor_is_the_multiplier_on_the_smallest_p():
    assert floor_factor(10, "bh") == 10
    assert floor_factor(10, "by") == pytest.approx(10 * by_constant(10))
    # A permutation floor of 2e-6 over 765 series: reachable under BH, and
    # still reachable under BY, which is what the sweep's refinement is for.
    assert 2e-6 * floor_factor(765, "by") < 0.05


def test_apply_fdr_honours_the_method():
    fs = [_finding("a", 0.001), _finding("b", 0.01), _finding("c", 0.3)]
    apply_fdr(fs, method="by")
    want = benjamini_yekutieli([0.001, 0.01, 0.3])
    assert [f.q_value for f in fs] == pytest.approx(want)
    assert all(f.n_tests == 3 for f in fs)


def test_the_sweep_declares_by_and_the_cli_reads_it():
    """The declaration and the read are both load-bearing: drop either and the
    sweep's family is corrected by BH, whose guarantee its negatively dependent
    tails void."""
    import inspect

    from wxledger import cli, sweep

    assert sweep.FDR == "by"
    body = inspect.getsource(cli.cmd_scan)
    assert 'getattr(mod, "FDR", "bh")' in body
