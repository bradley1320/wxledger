"""Sweep detector: the engine writes the questions, not a person.

`trend.py` tests six annual series that somebody chose: annual precipitation,
the two annual mean temperatures, 100 F days, frost days, 1-inch rain days.
Every one of those is a human decision about what is interesting, and two of
them carry a human constant (37.8 C, 25.4 mm) that means nothing outside the
climate it was picked in.

This module enumerates instead. Every element in the store with enough
coverage, crossed with every calendar window (the year, the four seasons, the
twelve months), crossed with every statistic the enumeration knows how to
compute (mean, sum, maximum, minimum, standard deviation, mean day-to-day
change, and, at thresholds taken from percentiles of the station's OWN
distribution, counts, longest runs and the first and last crossing), is a
series. Several hundred survive the validity filters. Each one gets the same
treatment `trend` gives its six -- Theil-Sen slope, a distribution-free trend
test, a changepoint, a balanced-panel regional composite, a circular block
permutation null, station coherence and window sensitivity -- and
Benjamini-Hochberg decides what is left.

Nothing here names a place, a month, a threshold or a question. The only
choices are structural: to grid the calendar at all, to take thresholds from
percentiles, to require a station to have `min_years` years. Where a number
had to be picked it is a property of the arithmetic (a count needs at least
three expected events to have any variance to trend) rather than of a
climate.

**Two things this module is honest about and a reader must carry.**

First, the multiple-comparisons problem is now the whole game, and the tests
are nowhere near independent: annual mean TMAX and July mean TMAX share their
days. Benjamini-Hochberg still controls the expected false discovery rate
under the positive dependence these series have, but the realised proportion
in any one run varies far more than it would under independence, and the
family is much smaller than its count. The summary finding reports an
effective number of independent series from the eigenvalue spectrum of the
between-series correlation matrix, so the reader can judge.

Second, a wide unled search leans entirely on its calibration, so the
calibration is measured rather than asserted. See METHOD for the numbers and
`tests/test_sweep.py` for the command that reproduces them.

**Coupling to trend.py.** The definitions this shares with `trend` -- the
balanced window, the restriction and standardization, the composite, the
window-sensitivity rule, the spatial halves, the coherence and title rules,
the block permutation -- come from it, and the small ones (`_apply_breaks`,
`_trend_sign`, `_names`, `_num`, `_pv`, `_sign`, and every constant above) are
imported directly, private names included, so the two cannot drift apart.

Five things are rewritten rather than imported, and every one of them is
pinned to the original by an equality test in `tests/test_sweep.py`.
`_theil_sen`, `_mann_kendall`, `_best_split` and `_balanced_window` are
vectorized twins of kernels that cost 1.9 ms, 0.3 ms, 1.3 ms and 4 ms a call
in `trend` and `homogeneity`; at 39 stations times several hundred series
that is over an hour of arithmetic. `_block_pair_tables` is the same
permutation `trend` builds, read off a table instead of a shuffled array, and
the test drives `trend._block_permutation_index` with a stub generator and
compares draw for draw.

One thing is deliberately **different**, and METHOD says why at length: the
test statistic is the Mann-Kendall score rather than `trend`'s Theil-Sen
slope, and the number of permutations is adaptive rather than a flat 2000.
Both changes exist for the same reason -- with several hundred tests, a p
floor of 5e-4 makes a q of 0.05 arithmetically unreachable, so a sweep built
on `trend`'s null would report nothing, ever, and would look like an answer.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import math
from dataclasses import dataclass
from typing import Any

import duckdb
import numpy as np

from wxledger import fdr, homogeneity, trend
from wxledger.findings import Finding

DETECTOR = "sweep"
# Benjamini-Yekutieli, not Hochberg. The sweep tests both tails of every
# statistic, and "days above the 90th percentile" and "days below the 10th"
# of one element move in opposite directions: negative dependence, which voids
# BH's guarantee. Under BH, 500 draws of a network with no signal rejected
# something in 0.106 [0.082, 0.136] of them, and with no signal anywhere that
# figure is the false-discovery rate itself. The CLI reads this constant, and
# the within-run title gate below uses it too, so a title and its stored q are
# always computed by the same procedure.
FDR = "by"

# --- shared with trend, imported so the two cannot drift ------------------
MIN_STATIONS = trend.MIN_STATIONS  # 3
BLOCK = trend.BLOCK  # 8 years per permutation block
WINDOW_AGREEMENT = trend.WINDOW_AGREEMENT  # 2/3 of balanced windows
TITLE_Q = trend.TITLE_Q  # 0.05
HALF_P = trend.HALF_P  # 0.1 per spatial half
PANEL_COVERAGE = 0.9  # share of a window's years a station needs to join it
CHANGEPOINT_MIN_SEGMENT = trend.CHANGEPOINT_MIN_SEGMENT
CHANGEPOINT_MIN_T = trend.CHANGEPOINT_MIN_T
CHANGEPOINT_BREAK_WINDOW = trend.CHANGEPOINT_BREAK_WINDOW

# --- this module's own -----------------------------------------------------
PERCENTILES = (5, 10, 25, 75, 90, 95, 99)
DAY_COVERAGE = 0.9  # of a window's days, for a station-year to count at all
RUN_COVERAGE = 0.95  # for runs and crossing days, which cannot be rescaled
MIN_EXPECTED_EVENTS = 3.0  # expected days in the rarer tail, or no variance
MIN_RUN_WINDOW = 60  # days; a run inside a month is bounded by the month
# The null is adaptive: every series gets N_PERM_START draws, and a series
# still beyond all but MIN_HITS of them is redrawn, four times as many at a
# time, up to N_PERM_MAX. A p floor of 1/(N_PERM_MAX + 1) = 2e-6 leaves BH room
# to reject at the top rank of a family of tens of thousands; at 2000 draws, as
# trend uses for its six series, the floor alone would cap a 765-series sweep's
# best attainable q at 0.38 and no finding could ever be significant.
N_PERM_START = 5_000
N_PERM_MAX = 500_000
MIN_HITS = 20
FULL_EVIDENCE = 40  # findings that carry the composite and station rows
MEFF_MIN_YEARS = 25  # years a series needs to enter the correlation matrix

_LEVEL_STATS = ("mean", "sum", "max", "min", "sd", "mean_abs_delta")
_THRESHOLD_STATS = ("count", "run", "first_cross", "last_cross")
_MONTHS = (
    ("January", 31),
    ("February", 28),
    ("March", 31),
    ("April", 30),
    ("May", 31),
    ("June", 30),
    ("July", 31),
    ("August", 31),
    ("September", 30),
    ("October", 31),
    ("November", 30),
    ("December", 31),
)
_UNIT_WORD = {"mm": "mm", "degC": "C", "days": "days", "day": "days", "raw": ""}

METHOD = """\
**The engine writes the questions.** No series in this detector was chosen by a
person. The enumeration is the cross product of four axes and every valid cell
is tested.

*Elements* are discovered from the store, not listed: every element in
`daily_obs` for which at least three of the area's stations hold `min_years`
calendar years with at least 90 percent of the days present. In this region that
admits PRCP, SNOW, SNWD, TMAX, TMIN and TOBS and rejects the rest -- the weather-
type flags (WT01, WT03), the pan-evaporation and wind elements -- on coverage
alone.

*Windows* are the calendar year, the four seasons (DJF, MAM, JJA, SON; a winter
is labelled by the year its January falls in) and the twelve months: seventeen.

*Statistics* are the mean, the sum, the maximum, the minimum, the standard
deviation, the mean absolute day-to-day change, and, at a threshold, the count
of days above and below it, the longest run above and below it, and the day the
threshold is first and last crossed in the window (as days from the start of the
window, so a winter window does not wrap through the new year). The count above
and the count below one threshold are the same test with a sign between them --
one is the window length minus the other minus the days that tie it exactly --
so only the rarer tail is enumerated: below for a percentile under 50, above for
one over. Runs and crossing days are not complements of each other and both
directions of those are kept.

*Thresholds are percentiles of the station's own distribution* for that element
and window -- the 5th, 10th, 25th, 75th, 90th, 95th and 99th of every day that
station recorded in that window -- never a human constant. Each station gets its
own threshold, so the same series means the same thing at a cold station and a
warm one, and the enumeration ports to any climate.

**What is skipped, and why.** A cell is dropped when the arithmetic makes it
empty rather than because it looked uninteresting.

- A threshold statistic needs at least 3 expected days in the rarer tail:
  `min(p, 1-p)` times the window length must be at least 3. The 99th percentile
  of a month is 0.3 expected days, which cannot trend.
- Runs and crossing days need a window of at least 60 days: the longest run
  inside a 31-day month is bounded by 31 and is mostly 0 or 1.
- **Exact duplicates are collapsed.** After each station's series is
  standardized against its own mean and standard deviation, two series that
  produce identical (or exactly sign-flipped) values are the same test. This
  removes the window sum everywhere, because with a completeness requirement the
  sum is the mean times the window length; it removes the count below a
  threshold on the rare occasions the tail rule keeps both; and it collapses the
  low percentiles
  of SNOW and SNWD, whose 5th through 90th percentiles are all zero. The
  summary finding reports how many cells each rule removed. Nothing is dropped
  for being uninteresting, only for being arithmetically the same test or the
  same series.
- A series is dropped when fewer than three stations reach `min_years` years of
  it, or when its balanced panel is shorter than `min_years` years or than three
  permutation blocks (24 years), which is the shortest series the null can be
  built on.
- **A cell that survives the enumeration and still cannot be tested is counted
  and named**, by reason, in the summary finding: too few stations after the
  break cut, no balanced window, a balanced panel too thin, a composite too
  short. On the Van Buren area 612 of 1,377 surviving cells die there, 501 of
  them for want of a balanced window, and that takes every TOBS series with it.
  A reader must be able to see that the sweep said nothing about TOBS because
  it could not, rather than because it looked and found nothing -- an
  enumerating engine that drops a whole element silently is claiming coverage
  it does not have.

**`max_series` is a cap, and a cap is a lie unless it is named.** With
`max_series` set, the enumeration is truncated in its fixed order -- elements by
descending station coverage, then window, then statistic, then percentile -- and
whatever is cut is cut in whole groups at the tail rather than thinned evenly.
The summary finding lists every dropped cell by element and window and says the
cap did it. The default is no cap; a run with one has looked at less than
everything and says so.

**Coverage.** A station-year enters a window when at least 90 percent of the
window's days are present (95 percent for runs and crossing days, which cannot
be rescaled). Sums and counts are then scaled to a complete window (value times
window length over days present), so a station whose record grows less gappy
over the decades does not show a spurious rise; this is also why the sum is an
exact multiple of the mean and collapses into it. February 29 is dropped from
the calendar so that every window is the same set of days in every year.

**Station breaks.** Elements stored in degC (TMAX, TMIN, TOBS) are cut at the
last suspected step in `station_breaks` before anything is fitted, exactly as
`trend` does, and a station left with fewer than `min_years` years after the cut
is excluded and named. The homogeneity screen only runs on TMAX and TMIN, so
TOBS is cut at the last step found in either of those: a station move moves the
thermometer for every element on it. **TOBS carries a trap the screen cannot
see**: a change in the hour of observation shifts TOBS directly and is not a
step against neighbours in TMAX or TMIN, so a TOBS finding is a candidate about
bookkeeping until the observation history is checked (CLAUDE.md).

**What the break screen cannot catch, and this enumeration walks straight into.**
`station_breaks` tests for a step in the MEAN against neighbours. Three of the
statistics enumerated here are not means: the standard deviation, the mean
day-to-day change, and the longest run. An instrument change that leaves the
mean alone but smooths the record -- the liquid-in-glass to MMTS conversion that
went through this network in the 1980s is the obvious one -- lowers all three
with no step for the screen to find, and the sweep will report it as a trend.
The same goes for a change in the hour of observation, which moves TOBS
directly. Treat a falling day-to-day change or standard deviation as a
candidate about the instrument until the station history says otherwise; the
per-station changepoint years are in the evidence for exactly that check.

**Per station.** Theil-Sen slope per decade (the median of the pairwise slopes),
Kendall's tau with the Mann-Kendall normal-approximation two-sided p, and one
changepoint (the split maximising the two-sample t between segment means, at
least ten years each side, reported at |t| >= 4 and flagged when it lands within
two years of a break the screen already found). Station p-values are for
orientation: neighbouring stations share one weather history, so they are far
from independent, and none of them enters the FDR step.

**Regional composite.** Identical to `trend`, including the parts its audit
forced. A balanced window is chosen by stations times years and never by any
p-value; only stations covering it join the composite, while every qualifying
station still contributes its own trend to the coherence count. Inside the
window each station is standardized against its own window mean and standard
deviation and the years are averaged across stations, keeping years with at
least three stations.

**The null is a circular block permutation**, as in `trend`: a random rotation
cut into blocks of eight consecutive years, the blocks shuffled, every year used
exactly once. Resampling blocks with replacement instead is what made `trend`
reject a true null at 0.101 while claiming 0.05.

**The statistic is the Mann-Kendall score S** of the composite -- the sum over
year pairs of the sign of the change -- rather than `trend`'s Theil-Sen slope,
and that choice is what makes the whole sweep affordable. A block permutation
never reorders years inside a block, so S splits exactly into the pairs that
stay inside a block (fixed once the rotation is) and a table of block-against-
block sums. One draw is then a sum over the 36 pairs of blocks instead of the
2415 pairs of years, about seventy times cheaper, with no approximation
anywhere: `tests/test_sweep.py` checks the decomposition against `trend`'s own
permutation builder draw for draw.

**The p floor, not the p, is what decides whether a wide search can find
anything.** A permutation p cannot go below 1 / (draws + 1), and the FDR step
multiplies the top-ranked p by the family size -- and, under the
Benjamini-Yekutieli procedure this engine uses, by c(m) = 1 + 1/2 + ... + 1/m
on top, about 7.2 for 765 series. At `trend`'s 2000 draws the floor is 5e-4,
which over 765 series caps the best attainable q at 0.38 even before that
factor: nothing could ever be significant, whatever the data said. That is exactly the arithmetic
that hid the one real seasonality finding for weeks, so it is checked out loud
-- the summary finding prints the finest floor in the run, the smallest q the
family could reach with it, and whether that clears the bar. The finest floor
is the one that matters: a series left on a coarse null was left there because
it already had twenty exceedances, so its floor is nowhere near its p.

The cheap decomposition is what buys the resolution. Every series gets 5,000
draws; a series still beyond all but twenty of them has its draws **thrown away
and redrawn** four times larger, up to 500,000. Discarding rather than
accumulating is what keeps the p exact: the sample the p is finally computed on
is independent of the decision to draw it, so conditional on its size it is an
ordinary permutation p and not a test that sampled until it liked the answer.
On the Van Buren run 40 of 765 series escalated at all and the whole null cost
about 25 of the 55 seconds.

The normal-tail p implied by the same draws is published beside the exact one
(`p_normal_tail`), along with the null's standard deviation, skew and excess
kurtosis, and it is **not** what the FDR step sees. The block permutation null
of S is distinctly light-tailed -- with a 70-year composite there are only nine
blocks to shuffle, and the measured excess kurtosis runs to -0.4 -- so the
normal tail overstates the p by a factor of ten or more exactly where it
matters. On the area's strongest series the exact p is 1e-4 and the normal tail
says 1.6e-3; taking the normal tail would have left the whole sweep with
nothing significant.

**Measured calibration** (2026-09-10, `WXLEDGER_SLOW=1 pytest tests/test_sweep.py
-k calibration`, 1 h 6 min). 500 draws of a stationary synthetic network (8
stations with staggered start years, 70 years, one shared regional AR(1) anomaly
at lag-1 0, 0.2, 0.4 or 0.6 plus independent station noise, no trend anywhere),
swept exactly as real data with about 324 series per draw. Per-series rejection
at p < 0.05: 0.0509 [0.0498, 0.0520] Wilson, so each test is calibrated on
average; by persistence it is 0.045, 0.041 and 0.044 at lag-1 0 to 0.4 and
0.074 [0.071, 0.076] at 0.6, the same residual `trend`'s block permutation
carries on strongly persistent series. **Under Benjamini-Yekutieli, draws with
at least one q < 0.05: 0 of 500, 0 [0, 0.0076]**, and titles naming a direction
0 of 162,081 series. Under Benjamini-Hochberg the same harness gave 0.106
[0.082, 0.136], which with no signal anywhere is the false-discovery rate
itself; that is why this engine declares `FDR = "by"`. Yekutieli over-corrects
here, well below the nominal 0.05, which is the price of a guarantee that holds
under any dependence rather than only positive dependence.

**Measured power, and it is what the guarantee costs** (`-k power`, 30 draws per
row, lag-1 0.4). A linear trend is planted in the daily values, in units of the
daily noise standard deviation of 4.0 degrees. In July only: 0 of 30 recovered
(q < 0.05 and direction named) at 0.1 and at 0.15 sd per decade, 2 of 30 at 0.2
and at 0.25, and 10 of 30 at 0.3 -- that is, a July-only trend of 1.2 degrees
per decade is found a third of the time. All year: 0 of 30 at 0.05, 1 of 30 at
0.1 and 8 of 30 at 0.15. No other month named a direction in any July draw, so
what the enumeration finds, it finds in the right place. An earlier version of
this paragraph quoted 84 percent at 0.4 and 98 percent at 0.5 for July and 91
percent at 0.2 all year; the shipped harness does not run those sizes, so those
figures were not reproducible and are withdrawn rather than carried forward.
**Read a silence from this engine as weak evidence**: it now almost never
invents a trend, and it needs a large one to report it.

**Multiple comparisons under correlation, and why this engine uses
Benjamini-Yekutieli.** Benjamini-Hochberg controls the expected false
discovery rate when the tests are independent or positively dependent. This
family is neither. It tests both tails of every statistic, so "days above the
90th percentile" and "days below the 10th" of one element move in opposite
directions: negative dependence, which voids BH's guarantee. The measurement
showed it. Under BH, 500 draws of a network with no signal anywhere rejected
at least one series in 0.106 [0.082, 0.136] of them, and when there is no
signal every rejection is false, so that figure is the false-discovery rate
itself: double the nominal 0.05. An earlier version of this text excused it
as the clumping a family-wise reading of FDR must expect; that is wrong under
a global null, where the false-discovery rate and the chance of any rejection
are one quantity. Benjamini-Yekutieli controls the rate under any dependence,
at the price of multiplying every p by c(m). The CLI reads `FDR` from this
module and the within-run title gate uses the same constant, so a title and
its stored q are always the same procedure.

None of this gives control of the realised proportion in any one run, nor
family-wise control, and the family is nothing like its own count: the summary
finding reports the effective number of independent series from the
eigenvalue spectrum of the between-series correlation matrix (Li and Ji's
count, and the participation ratio), typically a fifth to a tenth of the
nominal m. Read q as "roughly this share of what is listed is noise", not as a
statement about any one line.

**Ranking.** With hundreds of survivors, significance sorts badly: it rewards
long records. Every finding carries an `interest` score, the product of three
numbers that are each in the evidence:
`signal` (the absolute composite slope per decade in units of the stations' own
standard deviations -- effect size relative to the series' own variability, and
unlike a p-value it does not grow with the length of the record),
`coherence` (2 * agree / stations - 1, floored at 0, so a network split down the
middle scores zero) and
`robustness` (2 * share of balanced windows agreeing in sign - 1, floored at 0).
It contains no p-value and no sample size. It is not a significance ranking and
must not be read as one; sort by it to see what is large and consistent, and
read q to see what is distinguishable from noise.

**When a title names a direction.** The same three gates as `trend`: more than
half the qualifying stations trend the composite's way, at least two thirds of
the balanced windows share its sign, and the composite's own p clears a
Benjamini-Yekutieli bar of q <= 0.05 over the sweep's whole family. A title that
fails says which gate failed and still prints the rate, the station count and
the agreement count.

**Holdout** is spatial, as in `trend`: stations split into odd and even ranks by
id, the composite rebuilt on each half, `confirmed` when both halves give a
Mann-Kendall p below 0.1 with the composite's sign.

**Evidence size.** A run of this detector produces several hundred findings and
the full evidence of one is several kilobytes. The composite series, the
per-station rows and the per-window sensitivity rows are carried on the findings
that name a direction and on the 40 highest-interest findings; the rest carry
their numbers and a note saying so. Nothing that enters the FDR step is
withheld: every tested series returns its p-value, so the family the correction
sees is the family that was tested.

**Not here on purpose.** Storm report counts are not swept. They rose
severalfold after about 1990 from radar, spotter networks and population, and a
mechanical enumeration over them would manufacture findings at scale.
"""


# ----------------------------------------------------------- small helpers


def _num(x: Any, nd: int = 3) -> float | None:
    return trend._num(x, nd)


def _pv(x: Any) -> float | None:
    return trend._pv(x)


def _sign(x: float | None) -> int:
    return trend._sign(x)


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial share. Used by the calibration
    harness in tests and by anything reporting a rate out of this module."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


# ------------------------------------------- vectorized twins of trend's
# Each of these is pinned to the reference implementation by a test in
# tests/test_sweep.py. They exist only because the reference costs 0.3 to 4 ms
# per call and the sweep makes hundreds of thousands of calls.


def _theil_sen(years: np.ndarray, values: np.ndarray, pairs: tuple | None = None) -> float:
    """Theil-Sen slope per decade: the median of the pairwise slopes. Identical
    to trend._slope_per_decade (scipy.stats.theilslopes), 45 times faster.
    `pairs` is the precomputed (i, j, year difference) for a fixed year grid."""
    if years.size < 2:
        return 0.0
    if pairs is None:
        i, j = np.triu_indices(years.size, 1)
        dy = (years[j] - years[i]).astype(float)
    else:
        i, j, dy = pairs
    return float(np.median((values[j] - values[i]) / dy)) * 10.0


def _mk_score(values: np.ndarray) -> float:
    """The Mann-Kendall score S = sum over i<j of sign(v[j] - v[i]), with the
    years already in ascending order. Gaps in the years do not matter: S uses
    only the ordering."""
    d = values[None, :] - values[:, None]
    return float(np.sign(d)[np.triu_indices(values.size, 1)].sum())


def _mann_kendall(years: np.ndarray, values: np.ndarray) -> tuple[float, float]:
    """Kendall's tau-b and the two-sided Mann-Kendall p from the normal
    approximation with a continuity correction and the tie correction.

    trend uses scipy.stats.kendalltau, which for these sample sizes computes
    the same asymptotic p; the two agree to about 1e-3 on the p and exactly on
    tau (tests/test_sweep.py pins both). A constant series has no tau: tau 0,
    p 1, as trend does it.
    """
    n = values.size
    if n < 3:
        return 0.0, 1.0
    s = _mk_score(values)
    _, counts = np.unique(values, return_counts=True)
    ties = counts[counts > 1].astype(float)
    n0 = n * (n - 1) / 2.0
    n1 = float((ties * (ties - 1) / 2.0).sum())
    var = (n * (n - 1) * (2 * n + 5) - float((ties * (ties - 1) * (2 * ties + 5)).sum())) / 18.0
    denom = math.sqrt(max(n0 - n1, 0.0) * n0)
    tau = 0.0 if denom <= 0 else s / denom
    if var <= 0 or s == 0:
        return tau, 1.0
    z = (abs(s) - 1.0) / math.sqrt(var)
    p = math.erfc(max(z, 0.0) / math.sqrt(2.0))
    return tau, min(1.0, max(p, 0.0))


def _best_split(values: np.ndarray, *, min_segment: int) -> tuple[int, float, float] | None:
    """Vectorized homogeneity.best_split(min_shift=0): index, shift and t of the
    two-segment mean shift with the largest |t|, first one winning a tie."""
    n = values.size
    if n < 2 * min_segment:
        return None
    v = values - values.mean()  # exact same t, better conditioned
    c1 = np.concatenate([[0.0], np.cumsum(v)])
    c2 = np.concatenate([[0.0], np.cumsum(v * v)])
    i = np.arange(min_segment, n - min_segment + 1)
    na = i.astype(float)
    nb = float(n) - na
    sa, sb = c1[i], c1[n] - c1[i]
    ssa = c2[i] - sa * sa / na
    ssb = (c2[n] - c2[i]) - sb * sb / nb
    shift = sb / nb - sa / na
    sd = np.sqrt(np.maximum(ssa + ssb, 0.0) / max(n - 2, 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = shift / (sd * np.sqrt(1.0 / na + 1.0 / nb))
    t = np.where(sd > 0, t, np.where(shift != 0, np.inf, 0.0))
    k = int(np.argmax(np.abs(t)))
    return int(i[k]), float(shift[k]), float(t[k])


def _balanced_window(
    years: np.ndarray, mask: np.ndarray, *, min_stations: int, min_years: int
) -> tuple[int, int] | None:
    """trend._balanced_window on a dense (stations x years) presence mask.

    The window always ends at the last year any member holds, so a candidate is
    named by its start year and the count of members covering it is a suffix
    sum. Ties go to the earliest start, as trend's strict `>` does.
    """
    have = mask.any(axis=1)
    if not have.any():
        return None
    last = np.where(mask.any(axis=0))[0].max()
    suffix = np.cumsum(mask[:, : last + 1][:, ::-1], axis=1)[:, ::-1]  # count from each start
    starts = sorted({int(np.argmax(mask[m])) for m in range(mask.shape[0]) if have[m]})
    best: tuple[int, int, int] | None = None
    for lo in starts:
        span = last - lo + 1
        if span < min_years:
            continue
        n = int((suffix[:, lo] >= PANEL_COVERAGE * span).sum())
        if n < min_stations:
            continue
        score = n * span
        if best is None or score > best[0]:
            best = (score, lo, last)
    if best is None:
        return None
    return int(years[best[1]]), int(years[best[2]])


def _block_pair_tables(sgn: np.ndarray, *, block: int) -> tuple[np.ndarray, np.ndarray, int]:
    """The circular block permutation null, in closed form.

    A permutation built the way `trend` builds one -- rotate by `off`, cut into
    blocks of `block` consecutive positions, shuffle the blocks -- moves whole
    blocks and never reorders inside one. So the Mann-Kendall score of a draw is

        S = C[off] + sum over order positions a < b of T[off][order[a], order[b]]

    where `C[off]` collects the pairs that stay inside a block (fixed once the
    rotation is fixed) and `T[off][a, b]` collects the pairs between blocks a
    and b (whichever way round the shuffle puts them). That turns one draw from
    a sum over all n(n-1)/2 pairs of years into a sum over the 36-odd pairs of
    blocks: about seventy times cheaper, and exact rather than approximate.

    It is what makes half a million permutations affordable per series, which is
    what the sweep needs -- see METHOD on why the p floor, not the p, is the
    thing that decides whether a wide search can find anything at all.
    """
    n = sgn.shape[0]
    nb = -(-n // block)
    bidx = np.arange(n) // block
    tables = np.zeros((n, nb, nb))
    const = np.zeros(n)
    for off in range(n):
        rotated = (np.arange(n) + off) % n
        g = np.zeros((n, nb))
        g[rotated, bidx] = 1.0
        tables[off] = g.T @ sgn @ g
        c = 0.0
        for a in range(nb):
            mem = rotated[bidx == a]
            c += float(np.triu(sgn[np.ix_(mem, mem)], 1).sum())
        const[off] = c
    return tables, const, nb


def _permutation_null(
    values: np.ndarray,
    *,
    block: int,
    seed: int,
    n_start: int = N_PERM_START,
    n_max: int = N_PERM_MAX,
    min_hits: int = MIN_HITS,
    chunk: int = 50_000,
) -> dict[str, float]:
    """Two-sided permutation p for a trend in the composite, from the circular
    block permutation null of the Mann-Kendall score.

    The draw count is adaptive: `n_start` permutations, and while the observed
    score is still beyond all but a handful of them the whole set is **thrown
    away and redrawn** four times larger, up to `n_max`. Discarding rather than
    accumulating is what keeps the p honest: the sample the p is finally
    computed on is then independent of the decision to draw it, so conditional
    on its size it is an ordinary permutation p, with none of the optimism of a
    test that keeps sampling until it likes the answer.

    A series that is obviously flat costs the cheap pass; the few that might
    matter get the resolution Benjamini-Hochberg needs from them. The floor left
    at the end, 1 / (n + 1), is published on every finding and the summary
    finding checks it against the family size.
    """
    n = values.size
    obs = _mk_score(values)
    sgn = np.sign(values[None, :] - values[:, None])
    tables, const, nb = _block_pair_tables(sgn, block=block)
    ia, ib = np.triu_indices(nb, 1)
    rng = np.random.default_rng(seed)
    target = n_start
    while True:
        drawn: list[np.ndarray] = []
        done = 0
        while done < target:
            k = min(chunk, target - done)
            rot = rng.integers(0, n, size=k)
            order = np.argsort(rng.random((k, nb)), axis=1)
            drawn.append(const[rot] + tables[rot[:, None], order[:, ia], order[:, ib]].sum(axis=1))
            done += k
        all_draws = np.concatenate(drawn)
        mu = float(all_draws.mean())
        hits = int((np.abs(all_draws - mu) >= abs(obs - mu)).sum())
        n_perm = target
        if hits >= min_hits or target >= n_max:
            break
        target = min(n_max, target * 4)
    sd = float(all_draws.std(ddof=1))
    centred = all_draws - mu
    m2 = float((centred**2).mean())
    skew = float((centred**3).mean() / m2**1.5) if m2 > 0 else 0.0
    kurt = float((centred**4).mean() / (m2 * m2) - 3.0) if m2 > 0 else 0.0
    z = 0.0 if sd <= 0 else (obs - mu) / sd
    return {
        "s": obs,
        "z": z,
        "p": (1 + hits) / (n_perm + 1),
        "p_normal_tail": 1.0 if sd <= 0 else math.erfc(abs(z) / math.sqrt(2.0)),
        "n_perm": float(n_perm),
        "p_floor": 1.0 / (n_perm + 1),
        "null_sd": sd,
        "null_skew": skew,
        "null_excess_kurtosis": kurt,
    }


# ----------------------------------------------------------- the calendar


def _windows() -> dict[str, tuple[int, int, bool, str]]:
    """name -> (start day, length, wraps, kind) on a 365-day calendar with
    February 29 removed. Built from the month lengths, not typed out."""
    starts: list[int] = []
    acc = 0
    for _, length in _MONTHS:
        starts.append(acc)
        acc += length
    out: dict[str, tuple[int, int, bool, str]] = {"annual": (0, 365, False, "year")}
    seasons = (
        ("winter (DJF)", 11, 90, True),
        ("spring (MAM)", 2, 92, False),
        ("summer (JJA)", 5, 92, False),
        ("autumn (SON)", 8, 91, False),
    )
    for name, first_month, length, wrap in seasons:
        out[name] = (starts[first_month], length, wrap, "season")
    for m, (name, length) in enumerate(_MONTHS):
        out[name] = (starts[m], length, False, "month")
    return out


WINDOWS = _windows()


def _window_slice(
    a: np.ndarray, years: np.ndarray, start: int, length: int, wrap: bool
) -> tuple[np.ndarray, np.ndarray]:
    """(stations, years, 365) -> (stations, window years, length) plus the year
    label of each row. A wrapping window (DJF) takes its December from the
    previous row, so its first year is dropped and Dec 31 stays adjacent to
    Jan 1 for the run and day-to-day statistics."""
    if not wrap:
        return a[:, :, start : start + length], years
    head = a[:, :-1, start:365]
    tail = a[:, 1:, 0 : length - (365 - start)]
    return np.concatenate([head, tail], axis=2), years[1:]


# ------------------------------------------------------- series construction


@dataclass
class _Series:
    """One enumerated question and the (stations x years) panel answering it."""

    key: str
    element: str
    window: str
    stat: str
    direction: str | None
    pct: int | None
    unit: str  # the unit of the STATISTIC: days for a count, the element's otherwise
    element_unit: str  # the unit of the daily values, and so of the threshold
    values: np.ndarray  # (stations, years), NaN where the station-year fails
    # The window's own year labels. A winter is labelled by the year its
    # January falls in and takes its December from the row before, so a DJF
    # series is one year shorter than the element's panel.
    years: np.ndarray
    thresholds: np.ndarray | None  # per station, in the element's unit
    station_years: int = 0
    label: str = ""

    @property
    def sort_key(self) -> tuple:
        # Calendar order for the window, not alphabetical: this is the order a
        # max_series cap truncates in, and "April before annual" would make a
        # capped run's coverage unreadable.
        return (
            self.element,
            list(WINDOWS).index(self.window),
            self.stat,
            self.direction or "",
            self.pct or 0,
        )


def _label(s: _Series) -> str:
    """The human name of a series, and the first thing in its title."""
    what = {
        "mean": "mean",
        "sum": "total",
        "max": "maximum",
        "min": "minimum",
        "sd": "standard deviation",
        "mean_abs_delta": "mean day-to-day change",
    }.get(s.stat)
    if what is None:
        side = "above" if s.direction == "above" else "below"
        what = {
            "count": f"days {side} the {s.pct}th percentile",
            "run": f"longest run {side} the {s.pct}th percentile",
            "first_cross": f"first day {side} the {s.pct}th percentile",
            "last_cross": f"last day {side} the {s.pct}th percentile",
        }[s.stat]
    return f"{s.element} {s.window} {what}"


def _fingerprint(values: np.ndarray) -> str:
    """A hash of the per-station standardized panel, so two cells that are the
    same test collapse. Sign-flipped panels hash the same, because a series and
    its exact complement carry one test between them."""
    z = np.full(values.shape, np.nan, dtype=np.float64)
    for s in range(values.shape[0]):
        row = values[s].astype(np.float64)
        ok = np.isfinite(row)
        if ok.sum() < 2:
            continue
        sd = row[ok].std(ddof=1)
        if sd <= 0:
            continue
        z[s, ok] = (row[ok] - row[ok].mean()) / sd
    z = np.round(z, 9) + 0.0
    a = np.nan_to_num(z, nan=-9e18).tobytes()
    b = np.nan_to_num(-z, nan=-9e18).tobytes()
    return min(
        hashlib.blake2b(a, digest_size=16).hexdigest(),
        hashlib.blake2b(b, digest_size=16).hexdigest(),
    )


def _finite_stat(values: np.ndarray, fn: Any) -> float | None:
    """fn over the finite entries, or None. np.nanmedian of an all-NaN vector
    warns and returns NaN; a station with too few years has no threshold."""
    ok = values[np.isfinite(values)]
    return float(fn(ok)) if ok.size else None


def _longest_run(mask: np.ndarray) -> np.ndarray:
    """Longest run of True along the last axis. A missing day is False, so a
    gap breaks a run, which is why runs carry the stricter coverage floor."""
    cur = np.zeros(mask.shape[:-1], dtype=np.int32)
    best = np.zeros(mask.shape[:-1], dtype=np.int32)
    for d in range(mask.shape[-1]):
        cur = np.where(mask[..., d], cur + 1, 0)
        best = np.maximum(best, cur)
    return best.astype(float)


def _enumerate_element(
    element: str,
    unit: str,
    years: np.ndarray,
    panel: np.ndarray,
    *,
    min_years: int,
) -> tuple[list[_Series], dict[str, int]]:
    """Every valid cell for one element, with its (stations x years) panel.

    Returns the series and a tally of what the validity rules removed, so the
    summary finding can say what was skipped rather than implying the sweep
    looked at everything.
    """
    out: list[_Series] = []
    skipped = {"expected_events": 0, "short_window": 0, "too_few_stations": 0}
    n_stations = panel.shape[0]

    def add(**kw: Any) -> None:
        s = _Series(element_unit=unit, **kw)
        s.label = _label(s)
        out.append(s)

    for wname, (start, length, wrap, _kind) in WINDOWS.items():
        w, wyears = _window_slice(panel, years, start, length, wrap)
        present = np.isfinite(w)
        n_present = present.sum(axis=2)
        ok_level = n_present >= math.ceil(DAY_COVERAGE * length)
        ok_run = n_present >= math.ceil(RUN_COVERAGE * length)
        scale = np.where(n_present > 0, length / np.maximum(n_present, 1), np.nan)
        filled = np.where(present, w, 0.0)
        s1 = filled.sum(axis=2)
        s2 = (filled * filled).sum(axis=2)
        safe_n = np.maximum(n_present, 1)

        def keep(v: np.ndarray, ok: np.ndarray = ok_level) -> np.ndarray:
            return np.where(ok, v, np.nan)

        with np.errstate(invalid="ignore", divide="ignore"):
            level = {
                "mean": keep(s1 / safe_n),
                "sum": keep(s1 * scale),
                "max": keep(np.where(present, w, -np.inf).max(axis=2)),
                "min": keep(np.where(present, w, np.inf).min(axis=2)),
                "sd": keep(
                    np.sqrt(np.maximum(s2 - s1 * s1 / safe_n, 0.0) / np.maximum(n_present - 1, 1))
                ),
            }
            d = np.abs(w[:, :, 1:] - w[:, :, :-1])
            pair = present[:, :, 1:] & present[:, :, :-1]
            npair = pair.sum(axis=2)
            level["mean_abs_delta"] = keep(
                np.where(pair, d, 0.0).sum(axis=2) / np.maximum(npair, 1)
            )
        for stat in _LEVEL_STATS:
            add(
                key=f"{element}|{wname}|{stat}",
                element=element,
                window=wname,
                stat=stat,
                direction=None,
                pct=None,
                unit=unit,
                values=level[stat],
                years=wyears,
                thresholds=None,
            )
        # Thresholds: percentiles of this station's own days in this window,
        # pooled over the years that pass the coverage floor.
        thr = np.full((n_stations, len(PERCENTILES)), np.nan)
        for s in range(n_stations):
            if int(ok_level[s].sum()) < min_years:
                continue
            pool = w[s][ok_level[s]]
            pool = pool[np.isfinite(pool)]
            if pool.size:
                thr[s] = np.percentile(pool, PERCENTILES)
        long_enough = length >= MIN_RUN_WINDOW
        per_pct = 1 + (6 if long_enough else 0)  # one count, plus runs and crossings
        if not long_enough:
            skipped["short_window"] += 6 * len(PERCENTILES)
        for k, pct in enumerate(PERCENTILES):
            if min(pct, 100 - pct) / 100.0 * length < MIN_EXPECTED_EVENTS:
                skipped["expected_events"] += per_pct
                if not long_enough:
                    skipped["short_window"] -= 6
                continue
            t = thr[:, k][:, None, None]
            # The count below a threshold is the window length minus the count
            # above it minus the days that tie it exactly, so the two are one
            # test with a sign between them, not two. The enumeration keeps the
            # rarer tail -- below for a percentile under 50, above for one over
            # -- because that is the side the events are on. Runs and crossing
            # days are NOT complements of each other, so both directions of
            # those are enumerated.
            count_side = "above" if pct > 50 else "below"
            for direction in ("above", "below"):
                m = present & ((w > t) if direction == "above" else (w < t))
                if direction == count_side:
                    add(
                        key=f"{element}|{wname}|count_{direction}|p{pct}",
                        element=element,
                        window=wname,
                        stat="count",
                        direction=direction,
                        pct=pct,
                        unit="days",
                        values=keep(m.sum(axis=2) * scale),
                        years=wyears,
                        thresholds=thr[:, k].copy(),
                    )
                if not long_enough:
                    continue
                add(
                    key=f"{element}|{wname}|run_{direction}|p{pct}",
                    element=element,
                    window=wname,
                    stat="run",
                    direction=direction,
                    pct=pct,
                    unit="days",
                    values=keep(_longest_run(m), ok_run),
                    years=wyears,
                    thresholds=thr[:, k].copy(),
                )
                any_hit = m.any(axis=2)
                first = np.where(any_hit, m.argmax(axis=2).astype(float), np.nan)
                rev = m[:, :, ::-1].argmax(axis=2).astype(float)
                last = np.where(any_hit, (m.shape[2] - 1) - rev, np.nan)
                for stat, v in (("first_cross", first), ("last_cross", last)):
                    add(
                        key=f"{element}|{wname}|{stat}_{direction}|p{pct}",
                        element=element,
                        window=wname,
                        stat=stat,
                        direction=direction,
                        pct=pct,
                        unit="day",
                        values=keep(v, ok_run),
                        years=wyears,
                        thresholds=thr[:, k].copy(),
                    )
    # A series nobody can test: fewer than MIN_STATIONS stations reach
    # min_years of it. Counted, not silently dropped.
    kept: list[_Series] = []
    for s in out:
        n_ok = np.isfinite(s.values).sum(axis=1)
        s.station_years = int(np.isfinite(s.values).sum())
        if int((n_ok >= min_years).sum()) < MIN_STATIONS:
            skipped["too_few_stations"] += 1
            continue
        kept.append(s)
    kept.sort(key=lambda s: s.sort_key)
    return kept, skipped


# ------------------------------------------------------------- the store


def _qualifying_elements(
    con: duckdb.DuckDBPyConnection, stations: list[str], *, min_years: int, current_year: int
) -> list[tuple[str, str]]:
    """Elements discovered from the store, most-covered first: at least
    MIN_STATIONS stations with min_years calendar years holding at least
    DAY_COVERAGE of the days. No element list is written down anywhere."""
    ph = ", ".join("?" for _ in stations)
    need = math.ceil(DAY_COVERAGE * 365)
    rows = con.execute(
        f"""
        WITH per AS (
            SELECT station_id, element, any_value(unit) AS unit,
                   year(date) AS y, count(DISTINCT date) AS nd
            FROM daily_obs
            WHERE station_id IN ({ph}) AND NOT isnan(value) AND year(date) < ?
            GROUP BY 1, 2, 4
        ), ok AS (
            SELECT station_id, element, any_value(unit) AS unit FROM per WHERE nd >= ?
            GROUP BY 1, 2 HAVING count(*) >= ?
        )
        SELECT element, count(*) AS n_stations, any_value(unit) AS unit
        FROM ok GROUP BY 1 HAVING count(*) >= ? ORDER BY 2 DESC, 1
        """,
        [*stations, current_year, need, min_years, MIN_STATIONS],
    ).fetchall()
    return [(r[0], r[2] or "raw") for r in rows]


def _load_panel(
    con: duckdb.DuckDBPyConnection, stations: list[str], element: str, *, current_year: int
) -> tuple[np.ndarray, np.ndarray]:
    """(years, (stations x years x 365) values) for one element.

    February 29 is dropped so that day d of the window is the same calendar day
    in every year; daily_obs has no primary key, so a date carrying two rows is
    averaged first, as series.load_series does.
    """
    ph = ", ".join("?" for _ in stations)
    res = con.execute(
        f"SELECT station_id, date, avg(value) AS value FROM daily_obs "
        f"WHERE station_id IN ({ph}) AND element = ? AND NOT isnan(value) "
        "GROUP BY 1, 2",
        [*stations, element],
    ).fetchnumpy()
    if not len(res["date"]):
        return np.zeros(0, dtype=int), np.zeros((len(stations), 0, 365))
    sid = np.asarray(res["station_id"]).astype("U16")
    day = np.asarray(res["date"], dtype="datetime64[D]")
    val = np.asarray(res["value"], dtype=float)
    jan1 = day.astype("datetime64[Y]").astype("datetime64[D]")
    yr = day.astype("datetime64[Y]").astype(int) + 1970
    doy = (day - jan1).astype(int)
    leap = ((yr % 4 == 0) & (yr % 100 != 0)) | (yr % 400 == 0)
    keep = (yr < current_year) & ~(leap & (doy == 59))
    doy = doy - (leap & (doy > 59)).astype(int)
    yr, doy, val, sid = yr[keep], doy[keep], val[keep], sid[keep]
    if not yr.size:
        return np.zeros(0, dtype=int), np.zeros((len(stations), 0, 365))
    years = np.arange(int(yr.min()), int(yr.max()) + 1)
    order = np.argsort(np.asarray(stations, dtype="U16"))
    ordered = np.asarray(stations, dtype="U16")[order]
    si = order[np.searchsorted(ordered, sid)]
    panel = np.full((len(stations), years.size, 365), np.nan)
    panel[si, yr - years[0], doy] = val
    return years, panel


# ------------------------------------------------------- per-series analysis


def _members(
    s: _Series,
    years: np.ndarray,
    stations: list[str],
    names: dict[str, str | None],
    breaks: dict[str, list[dict[str, Any]]],
    *,
    screened: bool,
    min_years: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Qualifying stations for one series, temperature cut at the last break.

    Returns the members (each with its years, values and per-station statistics)
    and the stations excluded because the segment after a break was too short.
    """
    members: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for k, sid in enumerate(stations):
        row = s.values[k].astype(float)
        ok = np.isfinite(row)
        if int(ok.sum()) < min_years:
            continue
        ys, vs = years[ok], row[ok]
        station_breaks = breaks.get(sid, [])
        # trend cuts TMAX at TMAX's steps and TMIN at TMIN's. The screen only
        # runs on those two, so TOBS -- which is a thermometer reading on the
        # same instrument at the same site -- is cut at the last step found in
        # either of them.
        el_breaks = [
            b
            for b in station_breaks
            if (b["element"] == s.element)
            or (s.element not in homogeneity.ELEMENTS and b["element"] in homogeneity.ELEMENTS)
        ]
        info: dict[str, Any] = {"segment": None, "note": None, "excluded": False, "breaks": []}
        if screened and el_breaks:
            ys, vs, info = trend._apply_breaks(
                ys, vs, el_breaks, element=s.element, min_years=min_years
            )
        if ys.size < min_years:
            if info.get("excluded"):
                excluded.append(
                    {
                        "station_id": sid,
                        "name": names.get(sid),
                        "years": int(ys.size),
                        "segment": info.get("segment"),
                        "reason": info.get("note"),
                    }
                )
            continue
        sd = float(vs.std(ddof=1))
        if sd <= 0:
            continue
        tau, p = _mann_kendall(ys, vs)
        stats: dict[str, Any] = {
            "years": int(ys.size),
            "span": [int(ys[0]), int(ys[-1])],
            "mean": float(vs.mean()),
            "sd": sd,
            "slope_per_decade": _theil_sen(ys, vs),
            "mk_tau": tau,
            "mk_p": p,
            "changepoint_year": None,
            "changepoint_shift": None,
            "changepoint_t": None,
            "changepoint_near_break": None,
        }
        split = _best_split(vs, min_segment=CHANGEPOINT_MIN_SEGMENT)
        if split is not None and abs(split[2]) >= CHANGEPOINT_MIN_T:
            i, shift, t = split
            year = int(ys[i])
            near = sorted(
                {
                    int(b["break_year"])
                    for b in station_breaks
                    if abs(int(b["break_year"]) - year) <= CHANGEPOINT_BREAK_WINDOW
                }
            )
            stats.update(
                changepoint_year=year,
                changepoint_shift=float(shift),
                changepoint_t=float(t) if math.isfinite(t) else None,
                changepoint_near_break=near or None,
            )
        members.append(
            {
                "station_id": sid,
                "name": names.get(sid),
                "index": k,
                "years": ys,
                "values": vs,
                "stats": stats,
                "info": info,
            }
        )
    return members, excluded


def _dense(members: list[dict[str, Any]], years: np.ndarray) -> np.ndarray:
    """Members back onto the common year grid, NaN where a member has no year
    (either it never reported or the break cut removed it)."""
    out = np.full((len(members), years.size), np.nan)
    for i, m in enumerate(members):
        out[i, np.searchsorted(years, m["years"])] = m["values"]
    return out


def _standardize(vals: np.ndarray, lo: int, hi: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """trend._restrict: members covering at least PANEL_COVERAGE of [lo, hi] with
    non-zero variance on it, clipped and standardized against their WINDOW mean
    and standard deviation -- the window's, not the whole record's, which is
    what `trend` re-standardizes to and what the effect size is scaled by.
    Returns the kept rows' indices, their z values and their window sd."""
    sub = vals[:, lo : hi + 1]
    ok = np.isfinite(sub)
    span = hi - lo + 1
    n = ok.sum(axis=1)
    with np.errstate(invalid="ignore"):
        mean = np.where(n > 0, np.where(ok, sub, 0.0).sum(axis=1) / np.maximum(n, 1), np.nan)
        var = np.where(
            n > 1,
            (np.where(ok, sub, 0.0) ** 2).sum(axis=1) - n * mean**2,
            np.nan,
        ) / np.maximum(n - 1, 1)
    sd = np.sqrt(np.maximum(var, 0.0))
    keep = (n >= PANEL_COVERAGE * span) & (sd > 0)
    idx = np.where(keep)[0]
    if not idx.size:
        return idx, np.zeros((0, span)), np.zeros(0)
    z = (sub[idx] - mean[idx, None]) / sd[idx, None]
    return idx, z, sd[idx]


def _composite(z: np.ndarray, *, min_stations: int) -> tuple[np.ndarray, np.ndarray]:
    """trend._composite: the across-station mean of standardized values, keeping
    years with at least min_stations present. Returns a column mask and the
    composite values on the kept columns."""
    ok = np.isfinite(z)
    n = ok.sum(axis=0)
    take = n >= min_stations
    with np.errstate(invalid="ignore"):
        vals = np.where(ok, z, 0.0).sum(axis=0)[take] / np.maximum(n[take], 1)
    return take, vals


def _window_rows(vals: np.ndarray, years: np.ndarray, *, min_years: int) -> list[dict[str, Any]]:
    """trend._window_sensitivity's per-window rows: every balanced start year
    refitted, so the reader sees how much the answer depends on the window."""
    mask = np.isfinite(vals)
    if not mask.any():
        return []
    last = int(np.where(mask.any(axis=0))[0].max())
    starts = sorted({int(np.argmax(mask[m])) for m in range(mask.shape[0]) if mask[m].any()})
    rows: list[dict[str, Any]] = []
    for lo in starts:
        span = last - lo + 1
        if span < min_years:
            continue
        idx, z, _ = _standardize(vals, lo, last)
        if idx.size < MIN_STATIONS:
            continue
        take, cz = _composite(z, min_stations=MIN_STATIONS)
        cy = years[lo : last + 1][take]
        if cy.size < min_years:
            continue
        rows.append(
            {
                "window": [int(years[lo]), int(years[last])],
                "stations": int(idx.size),
                "years": int(cy.size),
                "slope_per_decade": _num(_theil_sen(cy, cz), 4),
                "mk_p": _pv(_mann_kendall(cy, cz)[1]),
            }
        )
    return rows


def _half_p(
    vals: np.ndarray, years: np.ndarray, rows: np.ndarray, *, min_years: int
) -> dict[str, Any]:
    """trend._half: one spatial half's composite, no floor on stations per year.
    A half of one station reports no p and so can never confirm: it would be
    asking whether that station agrees with itself."""
    out: dict[str, Any] = {"stations": int(rows.size), "years": 0, "p": None, "slope": None}
    if not rows.size:
        return out
    take, cz = _composite(vals[rows], min_stations=1)
    cy = years[take]
    out["years"] = int(cy.size)
    if rows.size >= 2 and cy.size >= min_years:
        out["p"] = _mann_kendall(cy, cz)[1]
        out["slope"] = _theil_sen(cy, cz)
    return out


def _analyse(
    s: _Series,
    stations: list[str],
    names: dict[str, str | None],
    breaks: dict[str, list[dict[str, Any]]],
    *,
    screened: bool,
    min_years: int,
    seed: int,
) -> dict[str, Any] | str:
    """One series, end to end: members, balanced panel, composite, null,
    coherence, window sensitivity, halves, interest.

    Returns a REASON STRING rather than None when the series cannot be tested,
    so run() can tally why. A silent drop here is how a whole element can
    vanish from a sweep that claims to have looked at everything: on the Van
    Buren area every TOBS series dies at `too_few_stations_after_breaks`,
    because the screen cuts each TOBS record at the last temperature step and
    fewer than three stations keep thirty years."""
    years = s.years
    members, excluded = _members(
        s, years, stations, names, breaks, screened=screened, min_years=min_years
    )
    if len(members) < MIN_STATIONS:
        return "too_few_stations_after_breaks"
    vals = _dense(members, years)
    mask = np.isfinite(vals)
    win = _balanced_window(years, mask, min_stations=MIN_STATIONS, min_years=min_years)
    if win is None:
        return "no_balanced_window"
    lo = int(np.searchsorted(years, win[0]))
    hi = int(np.searchsorted(years, win[1]))
    idx, z, window_sd = _standardize(vals, lo, hi)
    if idx.size < MIN_STATIONS:
        return "balanced_panel_too_thin"
    take, cz = _composite(z, min_stations=MIN_STATIONS)
    cy = years[lo : hi + 1][take]
    if cy.size < max(min_years, 3 * BLOCK):
        return "composite_too_short"

    null = _permutation_null(cz, block=BLOCK, seed=seed)
    z_slope = _theil_sen(cy, cz)
    scale = float(window_sd.mean())
    effect = scale * z_slope
    sign = _sign(z_slope) or _sign(null["s"])

    signs = [trend._trend_sign(m["stats"]) for m in members]
    agree = sum(1 for x in signs if sign != 0 and x == sign)
    disagree = sum(1 for x in signs if sign != 0 and x == -sign)
    significant = sum(1 for m in members if m["stats"]["mk_p"] < 0.05)
    significant_agree = sum(
        1 for m, x in zip(members, signs, strict=True) if m["stats"]["mk_p"] < 0.05 and x == sign
    )
    median_slope = float(np.median([m["stats"]["slope_per_decade"] for m in members]))
    station_coherent = sign != 0 and agree * 2 > len(members)

    rows = _window_rows(vals, years, min_years=min_years)
    if rows:
        primary = max(rows, key=lambda r: r["stations"] * (r["window"][1] - r["window"][0] + 1))
        ref = _sign(primary["slope_per_decade"] or 0.0)
        same = sum(1 for r in rows if _sign(r["slope_per_decade"] or 0.0) == ref and ref != 0)
        share = round(same / len(rows), 2)
    else:
        same, share = 0, 1.0
    window_coherent = share >= WINDOW_AGREEMENT
    coherent = bool(station_coherent and window_coherent)

    window_years = years[lo : hi + 1]
    order = np.argsort([members[i]["station_id"] for i in idx])
    half_a = _half_p(z, window_years, order[0::2], min_years=min_years)
    half_b = _half_p(z, window_years, order[1::2], min_years=min_years)
    confirmed = sign != 0 and all(
        h["p"] is not None and h["p"] < HALF_P and _sign(h["slope"]) == sign
        for h in (half_a, half_b)
    )

    # A changepoint that lands on a year the homogeneity screen already flagged
    # is the station, not the weather (CLAUDE.md). One such member does not
    # invalidate a composite of a dozen, so it is counted rather than used as a
    # tag, and named in the detail.
    on_a_break = [m["station_id"] for m in members if m["stats"].get("changepoint_near_break")]
    coherence = max(0.0, 2.0 * agree / len(members) - 1.0)
    robustness = max(0.0, 2.0 * share - 1.0)
    signal = abs(z_slope)
    counts = np.isfinite(z).sum(axis=0)[take]
    per_year = {int(y): int(c) for y, c in zip(cy.tolist(), counts.tolist(), strict=True)}
    return {
        "series": s.key,
        "label": s.label,
        "element": s.element,
        "window": s.window,
        "statistic": s.stat,
        "direction": s.direction,
        "percentile": s.pct,
        "unit": s.unit,
        "n_stations": len(members),
        "n_composite_stations": int(idx.size),
        "station_years": s.station_years,
        "composite_window": [int(win[0]), int(win[1])],
        "composite_years": int(cy.size),
        "agree": int(agree),
        "disagree": int(disagree),
        "composite_sign": int(sign),
        "station_coherent": bool(station_coherent),
        "window_coherent": bool(window_coherent),
        "coherent": coherent,
        "significant": int(significant),
        "significant_agree": int(significant_agree),
        "median_station_slope_per_decade": _num(median_slope, 3),
        "slope_per_decade": _num(effect, 3),
        "composite_slope_per_decade": _num(z_slope, 4),
        "p_value": float(null["p"]),
        "p_basis": "standardized anomaly, Mann-Kendall score against a block permutation null",
        "n_permutations": int(null["n_perm"]),
        "p_floor": _pv(null["p_floor"]),
        "p_normal_tail": _pv(null["p_normal_tail"]),
        "mk_score": _num(null["s"], 1),
        "null_z": _num(null["z"], 3),
        "null_sd": _num(null["null_sd"], 2),
        "null_skew": _num(null["null_skew"], 3),
        "null_excess_kurtosis": _num(null["null_excess_kurtosis"], 3),
        "composite_mk_p": _pv(_mann_kendall(cy, cz)[1]),
        "interest": _num(signal * coherence * robustness, 4),
        "interest_parts": {
            "signal": _num(signal, 4),
            "coherence": _num(coherence, 3),
            "robustness": _num(robustness, 3),
        },
        "window_sensitivity": {
            "n_windows": len(rows),
            "same_sign": int(same),
            "share_same_sign": share,
            "slope_min": min((r["slope_per_decade"] for r in rows), default=None),
            "slope_max": max((r["slope_per_decade"] for r in rows), default=None),
            "p_min": min((r["mk_p"] for r in rows), default=None),
            "p_max": max((r["mk_p"] for r in rows), default=None),
        },
        "halves": {
            "scale": "standardized anomaly",
            "a": {
                k: _pv(v) if k == "p" else (_num(v, 4) if k == "slope" else v)
                for k, v in half_a.items()
            },
            "b": {
                k: _pv(v) if k == "p" else (_num(v, 4) if k == "slope" else v)
                for k, v in half_b.items()
            },
        },
        "thresholds": (
            None
            if s.thresholds is None
            else {
                "percentile": s.pct,
                "median": _num(_finite_stat(s.thresholds, np.median), 3),
                "min": _num(_finite_stat(s.thresholds, np.min), 3),
                "max": _num(_finite_stat(s.thresholds, np.max), 3),
                # The threshold is a value of the ELEMENT (a temperature, a
                # depth), never of the statistic: "days above the 95th
                # percentile" counts days, but the percentile itself is degC.
                "unit": s.element_unit,
            }
        ),
        "confirmed": bool(confirmed),
        "members_on_a_break": on_a_break,
        "excluded": excluded,
        "_full": {
            "composite": {
                int(y): _num(v, 3) for y, v in zip(cy.tolist(), cz.tolist(), strict=True)
            },
            "stations_per_year": per_year,
            "windows": rows,
            "stations": [
                {
                    "station_id": m["station_id"],
                    "name": m["name"],
                    "years": m["stats"]["years"],
                    "span": m["stats"]["span"],
                    "mean": _num(m["stats"]["mean"], 3),
                    "sd": _num(m["stats"]["sd"], 3),
                    "slope_per_decade": _num(m["stats"]["slope_per_decade"], 3),
                    "mk_tau": _num(m["stats"]["mk_tau"], 3),
                    "mk_p": _pv(m["stats"]["mk_p"]),
                    "changepoint_year": m["stats"]["changepoint_year"],
                    "changepoint_shift": _num(m["stats"]["changepoint_shift"], 3),
                    "changepoint_near_break": m["stats"]["changepoint_near_break"],
                    "segment": m["info"].get("segment"),
                    "threshold": (
                        None if s.thresholds is None else _num(s.thresholds[m["index"]], 3)
                    ),
                    "in_composite": bool(m["index"] in {members[i]["index"] for i in idx}),
                }
                for m in members
            ],
        },
        "_begin": int(cy[0]),
        "_end": int(cy[-1]),
        "_composite_values": (cy, cz),
    }


# ------------------------------------------------------- titles and detail


def _incoherence(ev: dict[str, Any]) -> tuple[str, str]:
    sens = ev["window_sensitivity"]
    same, n_win = sens["same_sign"], sens["n_windows"]
    if not ev["composite_sign"]:
        return (
            "the composite slope is flat",
            "The composite's slope is exactly zero, so there is no direction for the stations "
            "or the start years to agree with. The title reports no direction.",
        )
    clauses, sentences = [], []
    if not ev["station_coherent"]:
        clauses.append("fewer than half the stations agree")
        sentences.append(
            f"Fewer than half the stations trend the composite's way ({ev['agree']} of "
            f"{ev['n_stations']}), so the direction is a property of the station roster."
        )
    if not ev["window_coherent"]:
        where = f"{same} of {n_win}" if n_win else "too few"
        clauses.append(f"only {where} start years agree")
        sentences.append(
            f"The direction depends on where the balanced window starts: {where} windows share "
            f"it, below the {WINDOW_AGREEMENT:.0%} bar."
        )
    return " and ".join(clauses), " ".join(sentences) + " The title reports no direction."


def _title(ev: dict[str, Any]) -> str:
    label = ev["label"]
    unit = _UNIT_WORD.get(ev["unit"], ev["unit"])
    effect = ev["slope_per_decade"] or 0.0
    rate = f"composite {effect:+.2f} {unit} per decade".replace("  ", " ")
    tail = f"across {ev['n_stations']} stations, {ev['agree']} agree"
    if not ev["coherent"]:
        return f"{label}: no coherent trend ({_incoherence(ev)[0]}), {rate} {tail}"
    if not ev["names_direction"]:
        return f"{label}: not distinguishable from no trend, {rate} {tail}"
    if abs(effect) < 0.005:
        return f"{label} changed under 0.01 {unit} per decade {tail}".replace("  ", " ")
    verb = "rose" if effect > 0 else "fell"
    return f"{label} {verb} {abs(effect):.2f} {unit} per decade {tail}".replace("  ", " ")


def _detail(ev: dict[str, Any]) -> str:
    unit = _UNIT_WORD.get(ev["unit"], ev["unit"])
    half_a, half_b = ev["halves"]["a"], ev["halves"]["b"]
    thr = ev["thresholds"]
    detail = (
        f"Composite of {ev['n_composite_stations']} stations, "
        f"{ev['composite_window'][0]}-{ev['composite_window'][1]} "
        f"({ev['composite_years']} years with at least {MIN_STATIONS} stations). "
        f"Station trends: {ev['agree']} of {ev['n_stations']} with the composite's sign, "
        f"{ev['disagree']} against; median station slope "
        f"{ev['median_station_slope_per_decade']:+.3f} {unit} per decade. Individually "
        f"significant (MK p < 0.05): {ev['significant']}, of which {ev['significant_agree']} "
        f"in the composite's direction. Spatial halves: p = {half_a['p']} "
        f"({half_a['stations']} stations) and p = {half_b['p']} ({half_b['stations']} stations)."
    )
    if thr is not None:
        word = _UNIT_WORD.get(thr["unit"], thr["unit"])
        detail += (
            f" The threshold is each station's own {thr['percentile']}th percentile of this "
            f"element in this window: {thr['median']} {word} at the median station, "
            f"{thr['min']} to {thr['max']} across them, so no two stations are asked the "
            "same question in absolute units."
        )
    if not ev["coherent"]:
        detail += " " + _incoherence(ev)[1]
    elif not ev["names_direction"]:
        detail += (
            f" The composite's own p ({_pv(ev['p_value'])}) does not clear the within-run FDR "
            f"bar (q = {_pv(ev['q_within_run'])} against {TITLE_Q}) over the "
            f"{ev['n_within_run']} series swept here, so the title names no direction."
        )
    detail += (
        f" Interest {ev['interest']} = signal {ev['interest_parts']['signal']} x coherence "
        f"{ev['interest_parts']['coherence']} x robustness "
        f"{ev['interest_parts']['robustness']}; it carries no p-value (see METHOD)."
    )
    if ev["members_on_a_break"]:
        ids = ", ".join(ev["members_on_a_break"])
        detail += (
            f" {len(ev['members_on_a_break'])} station(s) put their changepoint within "
            f"{CHANGEPOINT_BREAK_WINDOW} years of a break the homogeneity screen already found "
            f"({ids}), so that much of this series is the station, not the weather."
        )
    if ev["excluded"]:
        ids = ", ".join(e["station_id"] for e in ev["excluded"])
        detail += f" Excluded after a suspected break: {ids}."
    return detail


def _apply_within_run_q(f: Finding, q: float, m: int) -> Finding:
    ev = f.evidence
    ev["q_within_run"] = _pv(q)
    ev["n_within_run"] = m
    ev["names_direction"] = bool(ev["coherent"] and ev["q_within_run"] <= TITLE_Q)
    f.title = _title(ev)
    f.detail = _detail(ev)
    return f


# ------------------------------------------------------------- effective m


def _effective_tests(composites: list[tuple[np.ndarray, np.ndarray]]) -> dict[str, Any]:
    """How many independent series the family really holds.

    The composites overlap in time but not exactly, so the correlation matrix is
    computed on the years covered by at least 80 percent of the series, over the
    series complete on those years. Li and Ji's count and the participation
    ratio are both reported; both are approximations and neither is a licence to
    treat the tests as independent.
    """
    if len(composites) < 2:
        return {"n_series": len(composites), "note": "too few series to estimate"}
    counts: dict[int, int] = {}
    for cy, _ in composites:
        for y in cy.tolist():
            counts[int(y)] = counts.get(int(y), 0) + 1
    need = 0.8 * len(composites)
    years = sorted(y for y, c in counts.items() if c >= need)
    if len(years) < MEFF_MIN_YEARS:
        return {"n_series": len(composites), "note": "no common window of at least 25 years"}
    yidx = {y: i for i, y in enumerate(years)}
    rows = []
    for cy, cz in composites:
        v = np.full(len(years), np.nan)
        for y, z in zip(cy.tolist(), cz.tolist(), strict=True):
            if int(y) in yidx:
                v[yidx[int(y)]] = z
        if np.isfinite(v).all() and v.std() > 0:
            rows.append(v)
    if len(rows) < 2:
        return {"n_series": len(composites), "note": "no series complete on the common window"}
    x = np.asarray(rows)
    c = np.corrcoef(x)
    lam = np.clip(np.linalg.eigvalsh(c), 0.0, None)
    m = len(rows)
    li_ji = float(sum(1.0 if v >= 1 else 0.0 for v in lam) + sum(v - math.floor(v) for v in lam))
    part = float((lam.sum() ** 2) / max((lam**2).sum(), 1e-12))
    return {
        "n_series": len(composites),
        "n_in_matrix": m,
        "common_window": [years[0], years[-1]],
        "m_eff_li_ji": _num(min(li_ji, m), 1),
        "m_eff_participation_ratio": _num(part, 1),
        "mean_abs_correlation": _num(float(np.abs(c[np.triu_indices(m, 1)]).mean()), 3),
    }


# -------------------------------------------------------------------- run


def _summary(
    area: str,
    *,
    elements: list[tuple[str, str]],
    enumerated: int,
    collapsed: int,
    skipped: dict[str, int],
    dropped: list[str],
    tested: int,
    meff: dict[str, Any],
    top: list[dict[str, Any]],
    census: dict[str, dict[str, int]],
    untestable: dict[str, int],
    untestable_by_element: dict[str, dict[str, int]],
    min_years: int,
    max_series: int | None,
    span: tuple[int, int] | None,
    p_floor: float | None,
) -> Finding:
    """The finding that says what the sweep looked at. Descriptive: it carries
    no p-value, so it never enters the FDR family it is describing."""
    detail = (
        f"{enumerated} cells enumerated over {len(elements)} elements "
        f"({', '.join(e for e, _ in elements)}), {len(WINDOWS)} calendar windows and "
        f"{len(_LEVEL_STATS) + 1 + 2 * (len(_THRESHOLD_STATS) - 1)} statistics, thresholds "
        f"taken from "
        f"each station's own {', '.join(str(p) for p in PERCENTILES)}th percentiles. "
        f"{collapsed} collapsed as exact duplicates of another cell (the window sum is the "
        "window mean times its length; a count below a threshold is the complement of the count "
        "above it where nothing ties it; the low percentiles of a mostly-zero element are the "
        f"same number). {skipped['expected_events']} skipped for fewer than "
        f"{MIN_EXPECTED_EVENTS:.0f} expected days in the rarer tail, {skipped['short_window']} "
        f"for a window under {MIN_RUN_WINDOW} days carrying a run or a crossing day, "
        f"{skipped['too_few_stations']} for fewer than {MIN_STATIONS} stations with "
        f"{min_years} years. {tested} series were tested and carry a p-value."
    )
    if untestable:
        named = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in sorted(untestable.items()))
        gone = sorted(e for e in untestable_by_element if e not in census)
        detail += (
            f" {sum(untestable.values())} survived the enumeration but could not be tested: "
            f"{named}."
        )
        if gone:
            detail += (
                f" That took every series of {', '.join(gone)} with it, so this sweep says "
                "nothing about them at all -- which is not the same as finding nothing there."
            )
    if dropped:
        detail += (
            f" A max_series cap of {max_series} cut {len(dropped)} enumerated cells that were "
            "otherwise valid, in enumeration order, so this run did NOT look at everything: "
            f"{', '.join(dropped[:6])}{' ...' if len(dropped) > 6 else ''}."
        )
    # Two reachability figures, with the procedure the q-values were made with.
    # BH and BY minimise m * p_(j) / j over ranks, and the minimum is at j = m,
    # every series at the floor together: best_case_floor_factor, c(m) under BY.
    # That is the smallest q the family could reach, and the only honest basis
    # for "no finding could have been significant". floor_factor is the rank-1
    # case, a lone series among m, which is m times larger: whether a single
    # genuine series could have been named. This used floor_factor for the
    # first claim, overstating it by a factor of m (found 2026-09-12; ocean
    # shipped the fix, this is the same fix).
    reach = None if p_floor is None else p_floor * fdr.best_case_floor_factor(tested, FDR)
    lone = None if p_floor is None else p_floor * fdr.floor_factor(tested, FDR)
    if reach is not None:
        # The gate that has to be checked out loud. A permutation p cannot go
        # below 1/(draws + 1), so a coarse null plus a wide sweep can make
        # q <= 0.05 arithmetically impossible -- which is how the one real
        # seasonality finding stayed invisible for weeks. The floor that can
        # bind is the FINEST one in the run: a series left on a coarse null was
        # left there because it already had twenty exceedances, so its own
        # floor is nowhere near its p.
        detail += (
            f" The finest permutation null here has a p floor of {_pv(p_floor)}, so the "
            f"smallest q this family of {tested} could reach, every series at that floor "
            f"together, is {_pv(reach)}, and a single series standing alone among them "
            f"could reach no lower than {_pv(lone)}"
        )
        if reach > TITLE_Q:
            detail += (
                f", both ABOVE the {TITLE_Q} bar: no finding in this run could have been "
                "significant whatever the data said, and every q here should be read as that "
                "arithmetic, not as evidence."
            )
        elif lone > TITLE_Q:
            detail += (
                "; the bar is reachable, but only by several series clearing it together: "
                "one genuine series standing alone could not have been named however strong."
            )
        else:
            detail += "; the significance bar is reachable, even by one series alone."
    if meff.get("m_eff_li_ji"):
        detail += (
            f" The {meff['n_in_matrix']} series complete on {meff['common_window'][0]}-"
            f"{meff['common_window'][1]} have mean |correlation| "
            f"{meff['mean_abs_correlation']}, giving an effective "
            f"{meff['m_eff_li_ji']} independent series by Li and Ji and "
            f"{meff['m_eff_participation_ratio']} by the participation ratio: the family is far "
            "smaller than its count, and BH's guarantee is on the expected false discovery rate, "
            "not on this run's."
        )
    return Finding(
        detector=DETECTOR,
        area=area,
        subject=area,
        title=f"Sweep enumeration: {tested} series tested over {len(elements)} elements",
        detail=detail,
        begin_date=dt.date(span[0], 1, 1) if span else None,
        end_date=dt.date(span[1], 12, 31) if span else None,
        evidence={
            "elements": [{"element": e, "unit": u} for e, u in elements],
            "windows": list(WINDOWS),
            "level_statistics": list(_LEVEL_STATS),
            "threshold_statistics": list(_THRESHOLD_STATS),
            "percentiles": list(PERCENTILES),
            "enumerated": enumerated,
            "collapsed_duplicates": collapsed,
            "skipped": skipped,
            "untestable": untestable,
            "untestable_by_element": untestable_by_element,
            "max_series": max_series,
            "dropped_by_cap": dropped,
            "tested": tested,
            "best_p_floor": _pv(p_floor),
            "smallest_reachable_q": _pv(reach),
            "lone_reachable_q": _pv(lone),
            "effective_tests": meff,
            "top_by_interest": top,
            # element -> window -> series tested, so the report can print how
            # wide the search was without recounting the ledger.
            "census": census,
            "min_years": min_years,
        },
    )


def run(
    con: duckdb.DuckDBPyConnection,
    sel: Any,
    *,
    min_years: int = 30,
    max_series: int | None = None,
    seed: int = 0,
) -> list[Finding]:
    """One tested finding per enumerated series, plus one descriptive summary.

    sel is duck-typed (`stations`, `area.label`). See METHOD for the
    enumeration, the null, the measured calibration and the caveats.
    """
    area = sel.area.label
    stations = list(dict.fromkeys(sel.stations))
    if not stations:
        return []
    names = trend._names(con, stations)
    breaks = {sid: homogeneity.breaks_for(con, sid) for sid in stations}
    current_year = dt.date.today().year
    elements = _qualifying_elements(con, stations, min_years=min_years, current_year=current_year)

    seen: set[str] = set()
    collapsed = 0
    enumerated = 0
    skipped = {"expected_events": 0, "short_window": 0, "too_few_stations": 0}
    dropped: list[str] = []
    findings: list[Finding] = []
    composites: list[tuple[np.ndarray, np.ndarray]] = []
    tested_rows: list[dict[str, Any]] = []
    census: dict[str, dict[str, int]] = {}
    untestable: dict[str, int] = {}
    untestable_by_element: dict[str, dict[str, int]] = {}
    span: tuple[int, int] | None = None

    for element, unit in elements:
        years, panel = _load_panel(con, stations, element, current_year=current_year)
        if not years.size:
            continue
        series, tally = _enumerate_element(element, unit, years, panel, min_years=min_years)
        for key, n in tally.items():
            skipped[key] += n
        del panel
        for s in series:
            enumerated += 1
            fp = _fingerprint(s.values)
            if fp in seen:
                collapsed += 1
                continue
            seen.add(fp)
            if max_series is not None and len(findings) >= max_series:
                dropped.append(s.key)
                continue
            ev = _analyse(
                s,
                stations,
                names,
                breaks,
                screened=(unit == "degC"),
                min_years=min_years,
                # A per-series seed, from a STABLE hash: Python's own hash of a
                # string is salted per process, so seeding with it would make
                # two runs of the same scan disagree on every p-value.
                seed=seed + int(hashlib.blake2b(s.key.encode(), digest_size=4).hexdigest(), 16),
            )
            if isinstance(ev, str):
                untestable[ev] = untestable.get(ev, 0) + 1
                by_el = untestable_by_element.setdefault(element, {})
                by_el[ev] = by_el.get(ev, 0) + 1
                continue
            cy, cz = ev.pop("_composite_values")
            composites.append((cy, cz))
            begin, end = ev.pop("_begin"), ev.pop("_end")
            span = (begin, end) if span is None else (min(span[0], begin), max(span[1], end))
            full = ev.pop("_full")
            f = Finding(
                detector=DETECTOR,
                area=area,
                subject=area,
                title="",
                effect_size=ev["slope_per_decade"],
                p_value=ev["p_value"],
                begin_date=dt.date(begin, 1, 1),
                end_date=dt.date(end, 12, 31),
                holdout="confirmed" if ev["confirmed"] else "unconfirmed",
                evidence=ev,
            )
            f.evidence["_full"] = full  # trimmed below; never written as is
            findings.append(f)
            census.setdefault(s.element, {})[s.window] = (
                census.setdefault(s.element, {}).get(s.window, 0) + 1
            )
            tested_rows.append(ev)

    if findings:
        qs = fdr.adjust([f.p_value for f in findings], FDR)
        for f, q in zip(findings, qs, strict=True):
            _apply_within_run_q(f, q, len(findings))
        # Evidence is trimmed after the titles are written, so a trimmed finding
        # is worded from the same numbers a full one is.
        rank = sorted(
            range(len(findings)),
            key=lambda i: -(findings[i].evidence["interest"] or 0.0),
        )
        keep_full = set(rank[:FULL_EVIDENCE])
        for i, f in enumerate(findings):
            full = f.evidence.pop("_full")
            if i in keep_full or f.evidence["names_direction"]:
                f.evidence.update(full)
            else:
                f.evidence["evidence_trimmed"] = (
                    "composite series, per-station rows and per-window rows are carried on the "
                    f"{FULL_EVIDENCE} highest-interest findings and on every finding that names "
                    "a direction; this one is neither. Every number the test used is above."
                )

    top = [
        {
            "series": r["series"],
            "interest": r["interest"],
            "slope_per_decade": r["slope_per_decade"],
            "unit": r["unit"],
            "p_value": _pv(r["p_value"]),
            "agree": r["agree"],
            "n_stations": r["n_stations"],
        }
        for r in sorted(tested_rows, key=lambda r: -(r["interest"] or 0.0))[:20]
    ]
    summary = _summary(
        area,
        elements=elements,
        enumerated=enumerated,
        collapsed=collapsed,
        skipped=skipped,
        dropped=dropped,
        tested=len(findings),
        meff=_effective_tests(composites),
        top=top,
        census=census,
        untestable=untestable,
        untestable_by_element=untestable_by_element,
        min_years=min_years,
        max_series=max_series,
        span=span,
        p_floor=min((r["p_floor"] for r in tested_rows), default=None),
    )
    return [summary, *findings]
