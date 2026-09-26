"""Scan detector: Kulldorff's scan statistic over storm reports, spatial and space-time.

METHOD below is the reader-facing description, rendered once per report; this
docstring is for maintainers.

Why this detector exists: every other detector in the project answers a question
somebody chose in advance ("does this county's flood calendar differ", "is annual
precipitation rising"). The scan statistic chooses nothing. It sweeps a window over
every centre and every size, takes the maximum likelihood ratio over that whole
sweep, and tests THAT maximum by Monte Carlo, so the multiplicity of searching
everywhere sits inside the null rather than being bolted on afterwards. Nobody names
a place, a radius or a span of years.

Design notes that are not obvious from the code:

- **The baseline is other storm reports, never area.** Storm reports track people,
  roads and observers. A scan whose expectation is "events per square kilometre"
  rediscovers where the towns are. The default expectation for a cell is its share
  of ALL point-located reports, so the question becomes "given that this place
  reports storms at this rate, does it report THIS type disproportionately". The
  `area` and `uniform` baselines exist, are documented, and are wrong here on
  purpose.

- **The unit is the episode-cell and the null is blocked by episode. Everything
  else in this module is bookkeeping around that.** Storm reports are not
  independent draws: one squall line is thirty of them. Written the textbook way --
  reports as units, labels exchangeable across the whole area -- this detector
  returned the Monte Carlo floor on 30 of its 32 Van Buren tests, and on a synthetic
  field with no spatial structure at all it rejected a true null at 13 percent while
  claiming 5. Deduplicating to (episode, cell, year) and moving a type label only
  between the cells one episode touched puts it back on 5. `block` keeps the wrong
  version reachable so the number can be re-measured rather than believed.

- **What that costs: the between-episode signal.** A pure or single-cell episode is
  fixed under this null, so "this county gets more hail episodes than that one" is
  not a question this detector can answer -- only "when one storm reaches both, which
  gets the hail". Do not read a quiet stratum as evidence the first question has a
  negative answer; it was never asked.

- **The space-time null conditions on the year margin as a side effect.** The NWS
  raised the hail reporting threshold to one inch in 2010 and the modern schema
  starts in 1996, so the share of reports that are hail changes over time for
  procedural reasons. Because an episode lies inside a year, blocking on episodes
  holds the case count per year, which is Kulldorff's space-time permutation null and
  keeps any purely temporal effect out of the null distribution.

- **The statistic is the Poisson form; the null is exact.** LLR is c log(c/mu) +
  (C-c) log((C-c)/(C-mu)); the relabelling is a multivariate hypergeometric inside
  each block. The Poisson likelihood only approximates the Bernoulli one when the
  case share is large, but the p-value comes from the relabelling, so the test stays
  exact and only power is at stake.

- **A window must expect two units before it can be a cluster.** Without that floor
  the maximum over the sweep is a three-unit window that happened to be all one type,
  which beats every real cluster in the area, so the null and the power both end up
  describing three-unit windows. It also prunes most of the sweep out of the
  simulation loop, which is where the running time went.

- **The Monte Carlo never evaluates a logarithm.** For a fixed threshold T, LLR is
  monotone in c on each side of mu, so every window has an integer count at which it
  would beat T. The count-to-expectation boundary is inverted once for the whole
  sweep (_mu_bound_high / _mu_bound_low) and each window's threshold is one
  searchsorted into it; the simulations then only compare int16. Windows that cannot
  reach the loosest threshold are dropped from the loop, and the interval sweep reads
  contiguous slices of the year prefix rather than fancy-indexing its ends. Those
  four together are the difference between 90 seconds and 20 minutes on Van Buren.

- **Mis-keyed coordinates are real and they matter.** About one percent of the AR/OK
  county-type rows carry a begin_lat/lon hundreds of km from the county they are
  filed under. A spatial scan takes those literally. They are dropped and counted.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, field
from typing import Any

import duckdb
import numpy as np

from wxledger.fdr import benjamini_hochberg, best_case_floor_factor, floor_factor
from wxledger.findings import Finding

DETECTOR = "scan"
SOURCE = "ncei_storm_events"

# All 48 Storm Events types start in 1996; before that the file is tornado, hail and
# wind only, so an earlier start would put a schema change on the time axis.
ERA_START = 1996
EARTH_KM = 6371.0

RATED_TORNADO = ("F1", "F2", "F3", "F4", "F5", "EF1", "EF2", "EF3", "EF4", "EF5")
MEASURED_WIND = ("MG", "MS")  # measured gust / measured sustained; EG and ES are estimates
MEASURED_WIND_KEY = "Thunderstorm Wind (measured)"
SEVERE_HAIL_IN = 1.0
HAIL_THRESHOLD_YEAR = 2010  # the NWS raised the hail reporting threshold to one inch

# Rounding event coordinates to a grid is the one structural choice here: it bounds
# the number of candidate centres. The rung is picked from the data, as the finest
# that leaves at most MAX_CELLS occupied cells, so a county-sized area gets a fine
# grid and a state a coarse one without anyone choosing a scale.
GRID_LADDER = (0.05, 0.1, 0.2, 0.25, 0.5, 1.0)
MAX_CELLS = 400  # purely spatial
MAX_CELLS_ST = 120  # space-time: the sweep costs cells x sizes x time intervals

MIN_CASES = 2  # a single unit is not a cluster
# A window has to expect at least this much of the type before it can be called a
# cluster of it, in either direction. Without the floor the maximum over the sweep
# is set by windows holding three reports: three of three is a relative risk of
# 2.6 and a likelihood ratio of 1.9, which beats every real cluster in the area,
# and both the null distribution and the power then belong to those windows rather
# than to the weather. It is the same floor in both directions and the same
# reasoning as MIN_CASES.
MIN_EXPECTED = 2.0
MIN_CELLS = 4
MAX_CLUSTERS = 3  # primary plus two secondaries
TITLE_Q = 0.05  # within-run BH q at or below which a title may name a cluster
HOLDOUT_P = 0.1  # second-half one-sided p the holdout must beat
COUNTY_OFFSET_FACTOR = 4.0  # multiples of the mapped county's own equivalent radius
COUNTY_OFFSET_MIN_KM = 50.0
ID_SAMPLE = 50  # event ids carried in evidence before it becomes a count
WORK = 8_000_000  # elements per vectorised batch; sets memory, not results
BASELINES = ("reports", "parent", "area", "uniform")
BLOCKS = ("episode", "day", "none")
FAMILIES = ("spatial", "space-time")
MIN_UNITS = MIN_CASES  # a stratum needs at least this many units to be scanned at all

METHOD = """\
**The scan statistic chooses the question.** Every window this detector tests is \
generated mechanically: a centre, a radius, and for the space-time family a run of \
years. Nothing in the code names a place, a size, a span or an event type. What is \
reported is the maximum log likelihood ratio over that entire sweep, and its p-value \
is the Monte Carlo probability that a relabelling of the same data produces a maximum \
at least that large. Because the null distribution is of the maximum over the whole \
sweep, searching everywhere is already paid for: there is no separate correction for \
the number of windows, only for the number of separate scans.

**What is scanned.** Point-located NCEI Storm Events rows of county type (`cz_type` \
'C') inside the selection's counties, 1996 onward. Zone-type rows carry a forecast \
zone rather than a point and are one bookkeeping row per zone per episode, so they \
are excluded outright: they hold no coordinates in this store and their county \
membership is a copy shared with every neighbour. Rows whose coordinates lie more \
than four times the mapped county's equivalent radius (or 50 km, whichever is larger) \
from that county's centroid are dropped as mis-keyed and counted in the evidence \
(`reports_dropped_offset`): 80 of the Van Buren area's 6,125, some of them 250 km out.

**The unit is the storm episode in a cell, not the report.** 239 Crawford County hail \
reports fall on 137 days and eleven of them on one afternoon; a squall line drops \
thirty wind reports along a hundred-kilometre line and that is one storm, not thirty \
draws. So reports are collapsed to one unit per (NCEI episode, grid cell, year) and \
every count in this detector -- observed, expected, baseline -- is a count of those \
units. In the Van Buren area the 6,045 surviving point-located reports become 5,103 \
units across 1,855 episodes, and only 89 of those episodes both reach more than one \
cell and mix measured thunderstorm wind with something else.

**Enumeration.** Report coordinates are rounded to a grid, chosen as the finest rung \
of 0.05, 0.1, 0.2, 0.25, 0.5, 1.0 degrees that leaves at most 400 occupied cells (120 \
for the space-time family, whose sweep is larger by the number of time intervals). \
Candidate centres are every occupied cell plus every county centroid in the \
selection. From each centre the cells are taken in nearest-neighbour order, and every \
prefix of that order whose baseline is at most `max_frac` (0.25) of the total is a \
window: every radius the data can distinguish is tested and none is chosen. For the \
space-time family each circle is crossed with every contiguous run of years up to \
half the record, giving cylinders. Both families are reported separately. A window \
has to expect at least two units of the type before it can be a cluster of it, in \
either direction; without that floor the maximum over the sweep belongs to windows \
holding three units, where three of three is a likelihood ratio that beats anything \
real in the area, and the null distribution and the power then describe those windows \
rather than the weather.

**The baseline is other reports, not area.** Storm reports track people, roads and \
observers: hail and wind counts rose severalfold after about 1990 for procedural \
reasons and lightning is logged only when it damages something, so it maps \
population. The default expectation for a cell is its share of ALL point-located \
reports in the same cells and years, which makes the question "given that this place \
reports storms at this rate, does it report THIS type disproportionately". Every \
finding records `baseline` in its evidence, and every finding produced by a default \
run carries `reports`. Three alternatives exist as documented options and are not run \
by default: `parent` (share of the parent event type only, which isolates severity \
for the magnitude strata), `area` (expectation proportional to the land area of the \
cell's counties) and `uniform` (equal per occupied cell). The last two are the naive \
spatial baselines and they will find towns; they are also not episode-blocked, \
because the cases are then not a subset of the weights, so their null is a plain \
multinomial and inherits the over-rejection described below.

**Strata.** Every event type with at least `min_events` (50) point-located reports in \
the selection is scanned; the list comes from the data, not from a list in the code. \
Three least-biased subsets are scanned as strata of their own wherever they clear the \
same floor: tornadoes rated F1/EF1 and above, hail with a measured size of at least \
one inch, and thunderstorm wind whose `magnitude_type` says the speed was measured \
(MG or MS) rather than estimated. These are the three documented reporting-bias \
corrections in this project's notes, applied wherever the data supports them.

**Statistic.** For a window with `c` case units where `mu` were expected out of `C` \
overall, the likelihood ratio is the standard Kulldorff Poisson form, c log(c/mu) + \
(C-c) log((C-c)/(C-mu)), evaluated only where c exceeds mu (the high-rate family) or \
only where it falls short (the low-rate family). A place that gets unusually FEW of \
something is a finding too, and the two families are swept and reported separately, \
each with its own maximum and its own p-value.

**The null relabels inside one storm episode, and that is the whole detector.** The \
Monte Carlo moves a type label only between the cells one episode actually touched, \
holding that episode's own count of the type: a multivariate hypergeometric within \
each block, the exact conditional null for "within one storm, what gets reported here \
does not depend on where here is". The expectation follows the same conditioning -- an \
episode with c of the type spread over m cells expects c/m in each -- so a window's \
expectation is that sum over every episode reaching it. p = (1 + #{simulated maximum \
>= observed}) / (n_sim + 1).

Relabelling reports independently instead, which is the textbook form of the test, is \
not defensible on this data and the difference is not small. On a synthetic field \
built out of episodes carrying no spatial structure at all -- footprints placed \
independently of type, each episode's type share drawn from a Beta so that storm modes \
vary the way real ones do -- the unblocked null rejected a true null at the 0.05 level \
in 13.4 percent [11.4, 15.7] of 1,000 draws while the episode-blocked null rejected \
in 5.3 percent [4.1, 6.9]. On the real Van Buren data the unblocked null puts 28 of \
the 32 tests below q = 0.05 with a median p of 0.006; the episode-blocked one names \
six, and its median p is 0.178. \
`block` selects between them ('episode', 'day', 'none') so the cost of the \
choice can be measured rather than asserted, and every finding records which it used \
and how many episodes the null could actually move (`n_free_blocks`).

Because episodes sit inside years, blocking by episode also holds the number of cases \
per year at its observed value, so no purely temporal change in reporting -- the 2010 \
hail threshold, the 1996 schema start -- can enter the space-time null. That is \
Kulldorff's space-time permutation null arriving as a consequence of the right spatial \
one.

What this costs is the between-episode signal. An episode that reported only hail, or \
reported in only one cell, is fixed: it contributes to the observed counts and to the \
expectation but has no say in the null. So "this county sees more hail episodes than \
that one" is not a question this detector answers. What it answers is "when one storm \
reaches both places, which of them does it hail on", and only that. A stratum with no \
mixed multi-cell episode at all is reported as untestable rather than dropped.

**Secondary clusters.** After the primary, the best window sharing no cell with any \
cluster already taken is reported, up to two of them, each with its own p-value \
against the same simulated null. Removing the primary's cells rather than only its \
centre is the strict reading; a secondary in the same place at a different time is \
therefore not reported by the space-time family.

**Calibration, measured.** Three nulls, each with an explicit generator, `alpha` \
0.05, and a Wilson interval on every rate. `scan.calibrate_episodes`, \
`scan.calibrate` and the `test_the_relabelling_test_is_exact_against_its_own_null` \
test reproduce them.

*The one that decides the detector*: a field built out of episodes with no spatial \
structure of any kind -- footprints placed independently of type, per-episode type \
share from a Beta -- 1,000 draws, purely spatial. Episode-blocked: 5.3 percent [4.1, \
6.9] high and 4.1 percent [3.0, 5.5] low, mean p 0.506 and 0.501. Unblocked on the \
same data: 13.4 percent [11.4, 15.7] and 11.6 percent [9.8, 13.7], mean p 0.378 and \
0.408. Space-time on the same generator (10 years, 300 draws): 3.7 percent [2.1, 6.5] \
high, 8.7 percent [6.0, 12.4] low blocked, against 28.0 percent [23.2, 33.3] and 23.3 \
percent [18.9, 28.4] unblocked.

*Independent reports* (the older, wrong picture of the data, kept because it isolates \
the arithmetic from the clustering), purely spatial, 2,000 draws: 4.9 percent [4.0, \
5.9] high and 5.7 percent [4.7, 6.8] low, mean p 0.505 and 0.508.

*The machinery on its own terms.* Draw the observed data by the very mechanism the \
Monte Carlo uses and the observed maximum is exchangeable with the simulated ones by \
construction, so the rejection rate has to be nominal or the code is wrong. Spatial, \
400 draws: 6.0 percent [4.1, 8.8] high, 5.2 percent [3.5, 7.9] low, mean p 0.503 and \
0.498. Space-time over 10 years, 300 draws: 5.0 percent [3.1, 8.1] and 6.3 percent \
[4.1, 9.7], mean p 0.512 and 0.482. Every interval brackets 0.05, so the p-value \
machinery is exact and the ties are handled the conservative way round.

Read together: everything brackets the nominal level except the space-time low-rate \
family on the Beta generator, at 8.7 percent [6.0, 12.4] over 300 draws. The same \
family on the exact null at the same size gives 6.3 percent [4.1, 9.7], so the \
machinery is not the cause and 300 draws cannot separate a real one-and-a-half-fold \
inflation from noise. **Treat a space-time deficit as the least-verified thing this \
detector reports** until that is measured at a few thousand draws.

**Power, measured** (`scan.power_episodes`). A circle is planted in the same clustered \
field and the units inside it have their ODDS of carrying the type multiplied, so the \
signal is the within-episode one the blocked null can see. Each row reports the \
realised risk ratio the planting actually produced, because that and the odds ratio \
only agree at small base rates, and a probability-scale multiplier clips at 1 and \
makes every large effect look identical. Detection is p <= 0.05, 200 to 300 draws.

The smallest realised risk ratio found at least 80 percent of the time is about **2.1, \
at a cluster holding a sixth of the baseline** (77.5 percent [71, 83]; 2.32 reaches \
96.5 percent and 1.88 only 43 percent). At a tenth of the baseline: 1.24 gives 4.7 \
percent, 1.69 gives 13.3, 2.8 gives 72.7. At a fiftieth: nothing at any size tried. \
Below a realised risk ratio of about 1.4 this detector finds essentially nothing \
anywhere.

Power falls again for clusters larger than `max_frac`. One holding 31 percent of the \
baseline scores 33 percent at a risk ratio of 2.1 where a sixth-sized one scores 77, \
because no window in the sweep may exceed a quarter of the baseline and the scan can \
only ever see part of such a cluster. That is a deliberate limit of the enumeration, \
not a defect, but it means a region-wide gradient is invisible to this detector by \
construction.

Blunt, in short, and the bluntness is the price of the blocked null: a pure or \
single-cell episode contributes nothing, so the effective sample is the mixed \
multi-cell episodes alone -- 89 of the Van Buren area's 1,855 for measured \
thunderstorm wind, 400 for thunderstorm wind overall, and every finding prints that \
count as `n_free_blocks`. Read a silence from this detector as "no within-storm \
contrast of about twofold in a cluster the sweep can enclose", not as "nothing here".

**What the p-value does not cover.** The scan's own null absorbs the multiplicity of \
the window sweep but not of running several scans. Each (family, stratum, direction) \
is one test; all of them are returned, significant or not, so the caller's \
Benjamini-Hochberg step sees the whole family, and the two directions on one stratum \
count as the two tests they are. A title names a cluster only when the within-run q is \
at or below 0.05; otherwise it reports the best window found and says plainly that it \
is not distinguishable from chance. The Monte Carlo p has a floor of 1 / (n_sim + 1). \
Under Benjamini-Hochberg a lone cluster at that floor among `m` tests reaches q = m / \
(n_sim + 1), which at the default 999 relabellings stays under the title gate up to 50 \
tests; past that one strong cluster alone cannot be named, though several at the floor \
together still can, down to q = 1 / (n_sim + 1). Every finding carries both, \
`p_floor_q` (every test at the floor: whether anything could be named) and \
`lone_floor_q` (one alone), with `p_floor_blocks_title` on the first, so neither can \
be silent -- the lone-test arithmetic is what made a real seasonality finding \
unreachable for weeks. This paragraph used to call m / (n_sim + 1) the best q anything \
could reach, which is the lone case read as the family's.

**Holdout.** For the purely spatial family the era is cut in half, the scan is re-run \
on the first half alone, and its primary cluster -- chosen without ever seeing the \
second half -- is tested on the second half by the same episode-blocked relabelling, \
restricted to the second half's own episodes. `confirmed` needs the same direction and \
p below 0.1. Choosing the cluster on the whole record and re-checking its sign \
confirms noise most of the time, which is why the selection happens on the first half \
only; and the second-half test is a block permutation rather than a hypergeometric for \
the same reason the main null is. The space-time family has no holdout: its cluster is \
a span of years, so there is no second sample to hold out.

**Reporting checks carried on every finding.** The share of the cluster's reports \
belonging to one NWS forecast office, against that office's share outside it: a \
cluster that stops at a WFO boundary is an office, not a storm. The same for state \
lines. The distance to the nearest wind-measuring station, because a gust is only \
'measured' where something was measuring -- the strongest cluster in the Van Buren \
run is measured thunderstorm wind 3.5 km from the Fort Smith airport ASOS, which is \
the anemometer and not the weather. And for space-time, whether the year window \
opens at 1996 (the schema change), \
runs to the last year on file, or straddles 2010 for a hail stratum (the reporting \
threshold change). These are flags in `reporting_flags`, not filters: they say what \
to distrust.

**Known limits.** The between-episode question is out of reach, as above: this \
detector cannot say that one place gets more storms of a type than another, only that \
one storm treats two places differently. Circles on a grid, not county polygons. The \
severity strata inherit whatever spatial pattern the parent type has under the default \
baseline, so a "severe hail cluster" can be a hail cluster; the `parent` baseline \
separates the two and is not run by default. A cluster's radius is accurate to about \
one cell of whichever grid rung the data picked. And the detector sees only the \
point-located half of the event log: drought, heat, winter storm and the other zone \
types carry no coordinates at all in this store, so nothing here can speak about \
them."""


# ----------------------------------------------------------------- small helpers


def _num(x: Any, nd: int = 3) -> float | None:
    """JSON-native rounded float; None for missing or non-finite."""
    if x is None:
        return None
    x = float(x)
    if not math.isfinite(x):
        return None
    return round(x, nd) + 0.0


def _pv(x: Any) -> float | None:
    """p-values keep three significant figures so 1e-4 does not round to 0."""
    if x is None:
        return None
    x = float(x)
    if not math.isfinite(x):
        return None
    return float(f"{x:.3g}")


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials. (0.0, 1.0) when n == 0."""
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    d = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def _haversine_km(lat1: Any, lon1: Any, lat2: Any, lon2: Any) -> np.ndarray:
    p1 = np.radians(np.asarray(lat1, dtype=np.float64))
    p2 = np.radians(np.asarray(lat2, dtype=np.float64))
    dl = np.radians(np.asarray(lon2, dtype=np.float64) - np.asarray(lon1, dtype=np.float64))
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2.0 * EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _log_ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a * log(a / b), with the 0 log 0 limit taken as 0.

    Written with `where` rather than boolean indexing: this runs inside a bisection
    over millions of windows and boolean indexing allocates twice per call.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    sa = np.where(a > 0.0, a, 1.0)
    sb = np.where(b > 0.0, b, 1.0)
    return np.where(a > 0.0, sa * np.log(sa / sb), 0.0)


def _llr(c: Any, mu: np.ndarray, total: float) -> np.ndarray:
    """Kulldorff's Poisson log likelihood ratio: `c` cases where `mu` were expected,
    out of `total` overall. Zero at c == mu and positive either side of it."""
    c = np.asarray(c, dtype=np.float64)
    return _log_ratio(c, mu) + _log_ratio(total - c, total - mu)


def _mu_bound_high(total: float, t: float) -> np.ndarray:
    """For each case count c = 1..total, the largest expectation at which c cases
    still reach a log likelihood ratio of `t`.

    This inverts the statistic once instead of per window. LLR falls as the
    expectation rises (for mu below c), so the boundary is a single root, and the
    boundary rises with c, so a window's own threshold is one `searchsorted` into
    this array. That replaces a twelve-step bisection over every one of a million
    cylinders with one lookup, which is most of what makes 999 relabellings of a
    space-time sweep take seconds.
    """
    t = max(float(t), 1e-12)
    c = np.arange(1, int(total) + 1, dtype=np.float64)
    lo = np.full(c.shape, 1e-12)
    hi = c.copy()
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        ok = _llr(c, mid, total) >= t
        lo = np.where(ok, mid, lo)
        hi = np.where(ok, hi, mid)
    return np.maximum.accumulate(lo)


def _mu_bound_low(total: float, t: float) -> np.ndarray:
    """For each case count c = 0..total-1, the smallest expectation at which c
    cases are a deficit reaching `t`. The mirror of _mu_bound_high."""
    t = max(float(t), 1e-12)
    c = np.arange(0, int(total), dtype=np.float64)
    lo = c + 1e-12
    hi = np.full(c.shape, float(total) * (1.0 - 1e-12))
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        ok = _llr(c, mid, total) >= t
        hi = np.where(ok, mid, hi)
        lo = np.where(ok, lo, mid)
    return np.maximum.accumulate(hi)


def _threshold_high(
    mu: np.ndarray, total: float, t: float, cap: np.ndarray, bound: np.ndarray | None = None
) -> np.ndarray:
    """Smallest integer count above `mu` whose LLR reaches `t`; total+1 when none.

    `cap` is the largest count the window can physically hold; above it the window
    is unreachable and gets a threshold nothing can meet, which is what prunes it
    out of the simulation loop.
    """
    bound = _mu_bound_high(total, t) if bound is None else bound
    mu = np.asarray(mu, dtype=np.float64)
    idx = np.searchsorted(bound, mu, side="left")
    cmin = np.maximum(idx + 1, MIN_CASES)
    cap = np.asarray(cap, dtype=np.int64)
    unreachable = (idx >= bound.size) | (cmin > cap) | (mu < MIN_EXPECTED)
    return np.where(unreachable, int(total) + 1, cmin).astype(np.int64)


def _threshold_low(
    mu: np.ndarray, total: float, t: float, bound: np.ndarray | None = None
) -> np.ndarray:
    """Largest integer count below `mu` whose LLR reaches `t`; -1 when none.

    A window expecting fewer than MIN_EXPECTED cases can show no visible
    deficit and is excluded outright.
    """
    bound = _mu_bound_low(total, t) if bound is None else bound
    mu = np.asarray(mu, dtype=np.float64)
    cmax = np.searchsorted(bound, mu, side="right") - 1
    return np.where(mu >= MIN_EXPECTED, cmax, -1).astype(np.int64)


# --------------------------------------------------------------------- the data


@dataclass
class _Reports:
    """Point-located, county-type storm reports inside the selection."""

    ids: np.ndarray
    etype: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    year: np.ndarray
    magnitude: np.ndarray
    mag_type: np.ndarray
    f_scale: np.ndarray
    wfo: np.ndarray
    state: np.ndarray
    fips: np.ndarray
    land_sqkm: np.ndarray
    episode: np.ndarray
    day: np.ndarray
    n_offset_dropped: int = 0

    @property
    def n(self) -> int:
        return int(self.lat.size)


_REPORT_SQL = """
SELECT e.source_id, e.event_type, e.begin_lat, e.begin_lon, year(e.begin_ts),
       e.magnitude, e.magnitude_type, e.tor_f_scale, e.wfo, e.state,
       ec.county_fips, c.lat, c.lon, c.land_sqkm,
       e.episode_id, datediff('day', DATE '1970-01-01', CAST(e.begin_ts AS DATE))
FROM events e
JOIN event_counties ec ON ec.source = e.source AND ec.source_id = e.source_id
LEFT JOIN counties c ON c.county_fips = ec.county_fips
WHERE e.source = ? AND e.cz_type = 'C'
  AND e.begin_lat IS NOT NULL AND e.begin_lon IS NOT NULL
  AND e.begin_ts IS NOT NULL AND year(e.begin_ts) BETWEEN ? AND ?
  AND {area}
ORDER BY e.source_id
"""


def _empty_reports() -> _Reports:
    f = np.zeros(0, dtype=np.float64)
    o = np.empty(0, dtype=object)
    i = np.zeros(0, dtype=np.int64)
    return _Reports(o, o, f, f, i, f, o, o, o, o, o, f, o, i)


def _area_clause(sel: Any) -> tuple[str, list[Any]]:
    counties = [str(c) for c in (getattr(sel, "counties", None) or [])]
    states = [str(s) for s in (getattr(sel, "states", None) or [])]
    if counties:
        return "ec.county_fips IN ({})".format(", ".join("?" * len(counties))), counties
    if states:
        return "e.state IN ({})".format(", ".join("?" * len(states))), states
    return "1 = 0", []


def _load_reports(
    con: duckdb.DuckDBPyConnection, sel: Any, *, era_start: int, era_end: int
) -> _Reports:
    """Every point-located county-type report in the selection, coordinate-screened.

    A row filed under a county whose centroid is more than four county radii away
    is a mis-keyed FIPS, not a storm 250 km from where it was logged; those are
    dropped and counted. `fetchall` is safe here because the query is bounded by
    the selection's counties, never the whole table.
    """
    clause, params = _area_clause(sel)
    if not params:
        return _empty_reports()
    rows = con.execute(
        _REPORT_SQL.format(area=clause), [SOURCE, era_start, era_end, *params]
    ).fetchall()
    seen: set[str] = set()
    keep: list[tuple] = []
    dropped = 0
    for r in rows:
        sid = str(r[0])
        if sid in seen:
            continue
        seen.add(sid)
        clat, clon, sqkm = r[11], r[12], r[13]
        if clat is not None and clon is not None:
            eq_r = math.sqrt(float(sqkm) / math.pi) if sqkm else 0.0
            if float(_haversine_km(clat, clon, r[2], r[3])) > max(
                COUNTY_OFFSET_MIN_KM, COUNTY_OFFSET_FACTOR * eq_r
            ):
                dropped += 1
                continue
        keep.append(r)
    if not keep:
        out = _empty_reports()
        out.n_offset_dropped = dropped
        return out

    def text(i: int) -> np.ndarray:
        return np.array(["" if r[i] is None else str(r[i]) for r in keep], dtype=object)

    def real(i: int) -> np.ndarray:
        return np.array([np.nan if r[i] is None else float(r[i]) for r in keep], dtype=np.float64)

    return _Reports(
        ids=text(0),
        etype=text(1),
        lat=real(2),
        lon=real(3),
        year=np.array([int(r[4]) for r in keep], dtype=np.int64),
        magnitude=real(5),
        mag_type=text(6),
        f_scale=text(7),
        wfo=text(8),
        state=text(9),
        fips=text(10),
        land_sqkm=real(13),
        episode=text(14),
        day=np.array([int(r[15]) for r in keep], dtype=np.int64),
        n_offset_dropped=dropped,
    )


@dataclass
class _Stratum:
    key: str
    label: str
    parent: str
    mask: np.ndarray
    n: int


def _strata(rep: _Reports, *, min_events: int) -> list[_Stratum]:
    """Every event type over the floor, plus the three least-biased subsets.

    The types come from the data, not from a list in the code: whatever the
    selection holds at least `min_events` of is scanned.
    """
    out: list[_Stratum] = []
    types, counts = np.unique(rep.etype, return_counts=True)
    for t, n in sorted(zip(types, counts, strict=True), key=lambda x: (-int(x[1]), str(x[0]))):
        if int(n) >= min_events:
            out.append(_Stratum(str(t), str(t), str(t), rep.etype == t, int(n)))
    subsets = (
        ("Tornado", "Tornado (F1/EF1+)", np.isin(rep.f_scale, RATED_TORNADO)),
        (
            "Hail",
            f"Hail (>= {SEVERE_HAIL_IN:g} in)",
            np.nan_to_num(rep.magnitude, nan=-1.0) >= SEVERE_HAIL_IN,
        ),
        ("Thunderstorm Wind", MEASURED_WIND_KEY, np.isin(rep.mag_type, MEASURED_WIND)),
    )
    for parent, label, sub in subsets:
        mask = (rep.etype == parent) & sub
        n = int(mask.sum())
        if n >= min_events:
            out.append(_Stratum(label, label, parent, mask, n))
    return out


# -------------------------------------------------------------- the window sweep


def _grid_keys(lat: np.ndarray, lon: np.ndarray, grid_deg: float) -> np.ndarray:
    return np.round(lat / grid_deg).astype(np.int64) * 100003 + np.round(lon / grid_deg).astype(
        np.int64
    )


def _choose_grid(lat: np.ndarray, lon: np.ndarray, max_cells: int) -> float:
    for g in GRID_LADDER:
        if np.unique(_grid_keys(lat, lon, g)).size <= max_cells:
            return g
    return GRID_LADDER[-1]


@dataclass
class _Cells:
    cell_of: np.ndarray  # (n_reports,) index into the cell arrays
    lat: np.ndarray
    lon: np.ndarray
    grid_deg: float

    @property
    def n(self) -> int:
        return int(self.lat.size)


def _cells(lat: np.ndarray, lon: np.ndarray, grid_deg: float) -> _Cells:
    """Round to the grid, then place each cell at the mean of its own reports.

    The grid only bounds the number of candidate centres; using the reports' own
    mean rather than the grid corner keeps the centre where the data is.
    """
    _, inv = np.unique(_grid_keys(lat, lon, grid_deg), return_inverse=True)
    inv = np.asarray(inv, dtype=np.int64).ravel()
    n = int(inv.max()) + 1 if inv.size else 0
    cnt = np.maximum(np.bincount(inv, minlength=n).astype(np.float64), 1.0)
    return _Cells(
        inv,
        np.bincount(inv, weights=lat, minlength=n) / cnt,
        np.bincount(inv, weights=lon, minlength=n) / cnt,
        grid_deg,
    )


@dataclass
class _Windows:
    """Every (centre, size) circle, as prefixes of each centre's distance order."""

    order: np.ndarray  # (n_centres, max_k) cell indices, nearest first
    valid: np.ndarray  # (n_centres, max_k) bool
    radius: np.ndarray  # (n_centres, max_k) km to the farthest included cell
    centre_lat: np.ndarray
    centre_lon: np.ndarray
    centre_label: list[str]
    row_centre: np.ndarray  # (W,) flat row -> centre index
    row_k: np.ndarray  # (W,) flat row -> number of cells
    row_index: np.ndarray  # (W,) flat row -> position in the raveled (centre, k) grid

    @property
    def n_rows(self) -> int:
        return int(self.row_centre.size)


def _build_windows(
    cell_lat: np.ndarray,
    cell_lon: np.ndarray,
    cell_base: np.ndarray,
    centre_lat: np.ndarray,
    centre_lon: np.ndarray,
    centre_label: list[str],
    max_frac: float,
) -> _Windows:
    total = float(cell_base.sum())
    d = _haversine_km(
        centre_lat[:, None], centre_lon[:, None], cell_lat[None, :], cell_lon[None, :]
    )
    order = np.argsort(d, axis=1, kind="stable")
    sortd = np.take_along_axis(d, order, axis=1)
    ok = np.cumsum(cell_base[order], axis=1) <= max_frac * total
    kmax = ok.sum(axis=1).astype(np.int64)
    max_k = int(kmax.max()) if kmax.size else 0
    if max_k <= 0:
        z = np.zeros((centre_lat.size, 0), dtype=np.int64)
        e = np.zeros(0, dtype=np.int64)
        return _Windows(
            z, z.astype(bool), z.astype(np.float64), centre_lat, centre_lon, centre_label, e, e, e
        )
    order = np.ascontiguousarray(order[:, :max_k], dtype=np.int64)
    valid = np.arange(max_k)[None, :] < kmax[:, None]
    idx = np.nonzero(valid.ravel())[0]
    rc, rk = np.divmod(idx, max_k)
    return _Windows(
        order, valid, sortd[:, :max_k], centre_lat, centre_lon, centre_label, rc, rk + 1, idx
    )


# ------------------------------------------------------------------- the scanner


@dataclass
class _Cluster:
    row: int
    start: int
    end: int  # exclusive index into the time axis
    llr: float
    observed: int
    expected: float
    baseline: int
    radius_km: float
    cells: np.ndarray
    p_value: float | None = None


@dataclass
class _ScanResult:
    high: list[_Cluster] = field(default_factory=list)
    low: list[_Cluster] = field(default_factory=list)
    n_windows: int = 0
    n_rows_kept_high: int = 0
    n_rows_kept_low: int = 0
    total_cases: int = 0
    total_base: int = 0
    n_blocks: int = 0
    n_free_blocks: int = 0


def _prefixes(win: _Windows, mat: np.ndarray, dtype: Any) -> np.ndarray:
    """(W, T+1) cumulative-over-cells then cumulative-over-time sums, so an
    interval [s, e) is one subtraction."""
    n_t = mat.shape[1]
    g = np.array(mat[win.order], dtype=dtype)  # (n_centres, max_k, T)
    np.cumsum(g, axis=1, out=g)
    flat = g.reshape(-1, n_t)[win.row_index]
    out = np.zeros((flat.shape[0], n_t + 1), dtype=dtype)
    np.cumsum(flat, axis=1, out=out[:, 1:])
    return out


def _intervals(n_bins: int, space_time: bool) -> tuple[np.ndarray, np.ndarray]:
    """Contiguous runs of years up to half the record; one interval when the
    family is purely spatial. Ordered by start year, which is what lets the
    sweep read a whole start's worth of ends as a contiguous slice."""
    if not space_time or n_bins <= 1:
        return np.array([0], dtype=np.int64), np.array([n_bins], dtype=np.int64)
    max_len = max(1, n_bins // 2)
    starts, ends = [], []
    for s in range(n_bins):
        for length in range(1, min(max_len, n_bins - s) + 1):
            starts.append(s)
            ends.append(s + length)
    return np.array(starts, dtype=np.int64), np.array(ends, dtype=np.int64)


def _groups(starts: np.ndarray, ends: np.ndarray) -> list[tuple[int, int, int, int]]:
    """(start bin, first end bin, slice lo, slice hi) per start year.

    Every interval sharing a start year is a contiguous run of end years, so a
    window's counts for all of them are `prefix[..., e0:e0+n] - prefix[..., s]`:
    one slice and one broadcast subtraction. Taking the ends by fancy index
    instead copies about five times as much memory, and in the space-time sweep
    that gather is the single most expensive thing the Monte Carlo does.
    """
    out: list[tuple[int, int, int, int]] = []
    lo = 0
    while lo < starts.size:
        s = int(starts[lo])
        hi = lo
        while hi < starts.size and int(starts[hi]) == s:
            hi += 1
        out.append((s, int(ends[lo]), lo, hi))
        lo = hi
    return out


def _null_draws(
    base: np.ndarray,
    cases_per_bin: np.ndarray,
    weight: np.ndarray | None,
    n_sim: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """(n_sim, n_cells, T) relabellings: which reports are cases, bin by bin.

    With the report baseline this is a multivariate hypergeometric over the bin's
    own cell counts -- the exact conditional null for an exchangeable type label.
    With an `area` or `uniform` expectation the cases are not a subset of the
    weights, so the null becomes a multinomial over them instead; either way the
    simulation matches the expectation the statistic was computed against.
    """
    n_cells, n_bins = base.shape
    out = np.zeros((n_sim, n_cells, n_bins), dtype=np.int32)
    for t in range(n_bins):
        c = int(cases_per_bin[t])
        if c <= 0:
            continue
        if weight is None:
            col = base[:, t].astype(np.int64)
            if col.sum() <= 0:
                continue
            out[:, :, t] = rng.multivariate_hypergeometric(col, c, size=n_sim).astype(np.int32)
        else:
            w = np.asarray(weight[:, t], dtype=np.float64)
            if w.sum() <= 0:
                continue
            out[:, :, t] = rng.multinomial(c, w / w.sum(), size=n_sim).astype(np.int32)
    return out


@dataclass
class _BlockNull:
    """Where the null is allowed to move a type label, and where it is not.

    Storm reports arrive in episodes: one squall line drops thirty wind reports
    along a hundred-kilometre line and that is one draw, not thirty. A null that
    relabels reports independently draws a far smoother field than the weather can
    produce, so every window looks extreme against it -- on the real Van Buren
    data that null rejected 30 of 32 tests at the Monte Carlo floor. This one
    moves a type label only among the cells one storm episode actually touched,
    holding each episode's own count of that type. An episode confined to a single
    cell, or one whose cells are all of the type or none of them, is then fixed:
    it contributes to the observed counts and to the expectation but has no say in
    the null, which is right, because a single storm is one observation.

    `pos` is a flat cell * n_bins + bin index. `fixed` holds the case counts the
    null cannot move; `free_pos` the movable units, laid out block by block.
    """

    n_pos: int
    n_bins: int
    fixed: np.ndarray  # (n_pos,) int32
    free_pos: np.ndarray  # (n_free,) int64, grouped by block
    free_size: np.ndarray  # (n_free_blocks,) units in each free block
    free_cases: np.ndarray  # (n_free_blocks,) cases in each free block
    weight: np.ndarray  # (n_pos,) block-conditional expectation
    total: int
    n_blocks: int

    @property
    def n_free_blocks(self) -> int:
        return int(self.free_size.size)


def _block_null(
    unit_pos: np.ndarray,
    unit_block: np.ndarray,
    case_unit: np.ndarray,
    n_pos: int,
    n_bins: int,
    n_blocks: int,
) -> _BlockNull:
    """Split the units into the ones the null may shuffle and the ones it may not.

    The expectation follows from the same conditioning: a block with `c` cases
    spread over `m` cells expects c/m of them in each, so a window's expectation is
    the sum of c_b * (cells of b inside the window) / m_b over every block.
    """
    size = np.bincount(unit_block, minlength=n_blocks).astype(np.int64)
    ncase = np.bincount(unit_block, weights=case_unit.astype(np.float64), minlength=n_blocks)
    ncase = np.rint(ncase).astype(np.int64)
    free_block = (size >= 2) & (ncase > 0) & (ncase < size)
    order = np.argsort(unit_block, kind="stable")
    pos_s, blk_s, case_s = unit_pos[order], unit_block[order], case_unit[order]
    movable = free_block[blk_s]
    with np.errstate(divide="ignore", invalid="ignore"):
        per_unit = np.where(size > 0, ncase / np.maximum(size, 1), 0.0)
    return _BlockNull(
        n_pos=n_pos,
        n_bins=n_bins,
        fixed=np.bincount(pos_s[case_s & ~movable], minlength=n_pos).astype(np.int32),
        free_pos=pos_s[movable].astype(np.int64),
        free_size=size[free_block],
        free_cases=ncase[free_block],
        weight=np.bincount(unit_pos, weights=per_unit[unit_block], minlength=n_pos),
        total=int(case_unit.sum()),
        n_blocks=int(n_blocks),
    )


def _block_draws(bn: _BlockNull, n_sim: int, rng: np.random.Generator) -> np.ndarray:
    """(n_sim, n_free) 0/1: which movable unit is a case in each relabelling.

    One `permuted` per free block gives an exact uniform subset of the block's
    cells of the right size, which is the conditional null. Drawing all the
    simulations for a block at once keeps this to a few hundred numpy calls per
    stratum rather than a few hundred per batch.
    """
    draws = np.zeros((n_sim, int(bn.free_pos.size)), dtype=np.int8)
    off = 0
    for m, c in zip(bn.free_size, bn.free_cases, strict=True):
        m, c = int(m), int(c)
        ind = np.zeros(m, dtype=np.int8)
        ind[:c] = 1
        draws[:, off : off + m] = rng.permuted(np.broadcast_to(ind, (n_sim, m)), axis=1)
        off += m
    return draws


def _block_expand(bn: _BlockNull, draws: np.ndarray, n_cells: int) -> np.ndarray:
    """(b, n_cells, n_bins) case counts for a slice of the block relabellings."""
    b = draws.shape[0]
    out = np.repeat(bn.fixed[None, :], b, axis=0).astype(np.int32)
    if bn.free_pos.size:
        flat = (np.arange(b, dtype=np.int64)[:, None] * bn.n_pos + bn.free_pos[None, :]).ravel()
        add = np.bincount(flat, weights=draws.ravel(), minlength=b * bn.n_pos)
        out += np.rint(add).astype(np.int32).reshape(b, bn.n_pos)
    return out.reshape(b, n_cells, bn.n_bins)


def _best_per_row(
    obs: np.ndarray,
    mu: np.ndarray,
    total: float,
    groups: list[tuple[int, int, int, int]],
    high: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Best LLR and its interval index for each window row, one start year at a time."""
    best = np.full(obs.shape[0], -np.inf)
    which = np.zeros(obs.shape[0], dtype=np.int64)
    for s, e0, lo, hi in groups:
        n = hi - lo
        c = (obs[:, e0 : e0 + n] - obs[:, s : s + 1]).astype(np.float64)
        m = mu[:, e0 : e0 + n] - mu[:, s : s + 1]
        llr = _llr(c, m, total)
        if high:
            llr = np.where((c > m) & (c >= MIN_CASES) & (m >= MIN_EXPECTED), llr, -np.inf)
        else:
            llr = np.where((c < m) & (m >= MIN_EXPECTED), llr, -np.inf)
        idx = np.argmax(llr, axis=1)
        val = np.take_along_axis(llr, idx[:, None], axis=1).ravel()
        better = val > best
        which = np.where(better, idx + lo, which)
        best = np.where(better, val, best)
    return best, which


def _pick_rows(best: np.ndarray, win: _Windows, max_clusters: int, n_cells: int) -> list[int]:
    """Primary plus secondaries sharing no cell with a cluster already taken."""
    used = np.zeros(n_cells, dtype=bool)
    picked: list[int] = []
    scores = best.copy()
    if scores.size == 0:
        return picked
    for _ in range(max_clusters):
        row = int(np.argmax(scores))
        if not math.isfinite(float(scores[row])):
            break
        picked.append(row)
        centre, k = int(win.row_centre[row]), int(win.row_k[row])
        used[win.order[centre, :k]] = True
        overlap = np.cumsum(used[win.order], axis=1).ravel()[win.row_index] > 0
        scores = np.where(overlap, -np.inf, best)
    return picked


def _levels(
    mu: np.ndarray,
    cap: np.ndarray | None,
    groups: list[tuple[int, int, int, int]],
    n_int: int,
    total: float,
    t: float,
    high: bool,
) -> np.ndarray:
    """Per-window integer count at which the window would beat threshold `t`.

    `cap` is the prefix array of the window baselines, the largest count a window
    can hold under the hypergeometric null. Passing None means the null is a
    multinomial, where a window can in principle hold every case, so the cap is
    the case total. The expectation-to-count boundary is inverted once for the
    whole sweep, not per window.
    """
    out = np.empty((mu.shape[0], n_int), dtype=np.int32)
    bar = max(t * (1 - 1e-12), 1e-12)
    bound = _mu_bound_high(total, bar) if high else _mu_bound_low(total, bar)
    for s, e0, lo, hi in groups:
        n = hi - lo
        m = mu[:, e0 : e0 + n] - mu[:, s : s + 1]
        if not high:
            out[:, lo:hi] = _threshold_low(m, total, bar, bound)
            continue
        room = (
            np.full(m.shape, int(total), dtype=np.int64)
            if cap is None
            else np.minimum(cap[:, e0 : e0 + n] - cap[:, s : s + 1], int(total))
        )
        out[:, lo:hi] = _threshold_high(m, total, bar, room, bound)
    return out


def scan_counts(
    win: _Windows,
    base: np.ndarray,
    cases: np.ndarray,
    *,
    n_sim: int,
    seed: Any = 0,
    space_time: bool,
    max_clusters: int = MAX_CLUSTERS,
    expectation: np.ndarray | None = None,
    blocks: _BlockNull | None = None,
    rng: np.random.Generator | None = None,
) -> _ScanResult:
    """The scan itself: sweep every window, take the maximum, test it by relabelling.

    `base` and `cases` are (n_cells, T) counts. `blocks` says which units the null
    may shuffle the type label between (see _BlockNull); without it the label is
    exchangeable across every unit in a time bin, which is only defensible when the
    units are already independent. The expectation follows the null: the block's
    share when blocks are given, the bin's share otherwise, or `expectation` for
    the `area` and `uniform` baselines. Returns the primary and secondary clusters
    of both directions, each with a Monte Carlo p-value; with n_sim = 0 the clusters
    come back with p_value None.
    """
    res = _ScanResult()
    n_bins = base.shape[1]
    cases_per_bin = cases.sum(axis=0)
    base_per_bin = base.sum(axis=0)
    total = float(cases.sum())
    res.total_cases = int(total)
    res.total_base = int(base.sum())
    if total < MIN_CASES or win.n_rows == 0 or res.total_base <= total:
        return res
    if expectation is not None:
        weight = np.asarray(expectation, dtype=np.float64)
        blocks = None
    elif blocks is not None:
        weight = blocks.weight.reshape(base.shape)
    else:
        share = np.where(base_per_bin > 0, cases_per_bin / np.maximum(base_per_bin, 1), 0.0)
        weight = base.astype(np.float64) * share[None, :]

    starts, ends = _intervals(n_bins, space_time)
    groups = _groups(starts, ends)
    n_int = int(starts.size)
    res.n_windows = int(win.n_rows * n_int)
    obs = _prefixes(win, cases, np.int64)
    bse = _prefixes(win, base, np.int64)
    mu = _prefixes(win, weight, np.float64)

    picks: dict[str, list[_Cluster]] = {}
    for name, is_high in (("high", True), ("low", False)):
        best, which = _best_per_row(obs, mu, total, groups, is_high)
        out = []
        for row in _pick_rows(best, win, max_clusters, base.shape[0]):
            centre, k = int(win.row_centre[row]), int(win.row_k[row])
            s, e = int(starts[which[row]]), int(ends[which[row]])
            out.append(
                _Cluster(
                    row=row,
                    start=s,
                    end=e,
                    llr=float(best[row]),
                    observed=int(obs[row, e] - obs[row, s]),
                    expected=float(mu[row, e] - mu[row, s]),
                    baseline=int(bse[row, e] - bse[row, s]),
                    radius_km=float(win.radius[centre, k - 1]),
                    cells=win.order[centre, :k].copy(),
                )
            )
        picks[name] = out
    res.high, res.low = picks["high"], picks["low"]
    if n_sim <= 0 or (not picks["high"] and not picks["low"]):
        return res

    cap = bse if expectation is None else None
    lv_hi = [_levels(mu, cap, groups, n_int, total, c.llr, True) for c in picks["high"]]
    lv_lo = [_levels(mu, None, groups, n_int, total, c.llr, False) for c in picks["low"]]
    keep_hi = (lv_hi[-1] <= int(total)).any(axis=1) if lv_hi else np.zeros(win.n_rows, dtype=bool)
    keep_lo = (lv_lo[-1] >= 0).any(axis=1) if lv_lo else np.zeros(win.n_rows, dtype=bool)
    keep = keep_hi | keep_lo
    res.n_rows_kept_high = int(keep_hi.sum())
    res.n_rows_kept_low = int(keep_lo.sum())
    rows_kept = np.nonzero(keep)[0]
    # int16 where the case total allows it. The simulation loop is entirely memory
    # bound -- a subtraction and a handful of comparisons over tens of millions of
    # cylinder counts per batch -- so halving the width of every array in it is
    # worth about a third of the running time.
    ctype = np.int16 if total < 30000 else np.int32
    lv_hi = [
        np.where(keep_hi[rows_kept][:, None], a[rows_kept], int(total) + 1).astype(ctype)
        for a in lv_hi
    ]
    lv_lo = [np.where(keep_lo[rows_kept][:, None], a[rows_kept], -1).astype(ctype) for a in lv_lo]

    hits_hi = np.zeros(len(lv_hi), dtype=np.int64)
    hits_lo = np.zeros(len(lv_lo), dtype=np.int64)
    if rows_kept.size:
        rng = rng if rng is not None else np.random.default_rng(seed)
        gather = win.row_index[rows_kept]
        per_sim = max(1, win.order.size * n_bins)
        batch = max(1, min(n_sim, int(WORK // per_sim)))
        block_draws = _block_draws(blocks, n_sim, rng) if blocks is not None else None
        done = 0
        while done < n_sim:
            b = min(batch, n_sim - done)
            sims = (
                _block_expand(blocks, block_draws[done : done + b], base.shape[0])
                if blocks is not None
                else _null_draws(
                    base, cases_per_bin, None if expectation is None else weight, b, rng
                )
            )
            g = sims[:, win.order, :]  # (b, n_centres, max_k, T)
            np.cumsum(g, axis=2, out=g)
            flat = g.reshape(b, -1, n_bins)[:, gather]
            pre = np.zeros((b, rows_kept.size, n_bins + 1), dtype=ctype)
            np.cumsum(flat, axis=2, out=pre[:, :, 1:], dtype=ctype)
            # One boolean per simulation and threshold, OR-ed across the interval
            # chunks. Summing per chunk instead counts a simulation once for every
            # chunk it beats the threshold in, which pushes p above 1.
            hit_hi = np.zeros((len(lv_hi), b), dtype=bool)
            hit_lo = np.zeros((len(lv_lo), b), dtype=bool)
            for s0, e0, lo, hi in groups:
                n = hi - lo
                cnt = pre[:, :, e0 : e0 + n] - pre[:, :, s0 : s0 + 1]
                # Once every simulation in the batch has beaten a threshold there
                # is nothing left for it to learn from the remaining intervals.
                for j, arr in enumerate(lv_hi):
                    if not hit_hi[j].all():
                        hit_hi[j] |= (cnt >= arr[None, :, lo:hi]).any(axis=(1, 2))
                for j, arr in enumerate(lv_lo):
                    if not hit_lo[j].all():
                        hit_lo[j] |= (cnt <= arr[None, :, lo:hi]).any(axis=(1, 2))
            hits_hi += hit_hi.sum(axis=1)
            hits_lo += hit_lo.sum(axis=1)
            done += b
    for j, c in enumerate(picks["high"]):
        c.p_value = (1.0 + int(hits_hi[j])) / (n_sim + 1.0)
    for j, c in enumerate(picks["low"]):
        c.p_value = (1.0 + int(hits_lo[j])) / (n_sim + 1.0)
    return res


# ------------------------------------------------------------------- the detector


@dataclass
class _Units:
    """One unit per (storm episode, cell, time bin), the reports deduplicated.

    239 Crawford County hail reports fall on 137 days and eleven of them on one
    afternoon (CLAUDE.md); counting reports as independent draws is how a test
    finds significance that vanishes at one row per place and spell. The unit here
    is "this episode reported something in this cell", and a stratum's cases are
    the units where what it reported included that type.
    """

    unit_of: np.ndarray  # (n_reports_selected,) report -> unit index
    pos: np.ndarray  # (n_units,) flat cell * n_bins + bin
    block: np.ndarray  # (n_units,) episode index
    cell: np.ndarray  # (n_units,)
    bin: np.ndarray  # (n_units,)
    which: np.ndarray  # (n_reports_selected,) index of the report inside `rep`
    n_cells: int
    n_bins: int
    n_blocks: int

    @property
    def n(self) -> int:
        return int(self.pos.size)

    def matrix(self, case_unit: np.ndarray | None = None) -> np.ndarray:
        pos = self.pos if case_unit is None else self.pos[case_unit]
        return np.bincount(pos, minlength=self.n_cells * self.n_bins).reshape(
            self.n_cells, self.n_bins
        )


def _build_units(
    cell_of: np.ndarray,
    bin_of: np.ndarray,
    block_of: np.ndarray,
    keep: np.ndarray,
    n_cells: int,
    n_bins: int,
) -> _Units:
    which = np.nonzero(keep)[0]
    n_pos = n_cells * n_bins
    pos = cell_of[which] * n_bins + bin_of[which]
    blocks, blk = np.unique(block_of[which], return_inverse=True)
    blk = np.asarray(blk, dtype=np.int64).ravel()
    key = blk * n_pos + pos
    uniq, unit_of = np.unique(key, return_inverse=True)
    return _Units(
        unit_of=np.asarray(unit_of, dtype=np.int64).ravel(),
        pos=uniq % n_pos,
        block=uniq // n_pos,
        cell=(uniq % n_pos) // n_bins,
        bin=(uniq % n_pos) % n_bins,
        which=which,
        n_cells=n_cells,
        n_bins=n_bins,
        n_blocks=int(blocks.size),
    )


def _block_ids(rep: _Reports, block: str, bins: np.ndarray) -> np.ndarray:
    """The exchangeability block each report belongs to.

    'episode' is NCEI's own EPISODE_ID -- its grouping of the reports one weather
    system produced, which is exactly the unit a relabelling must respect. Rows
    with no episode id fall back to their own date. 'day' blocks by calendar day
    and 'none' by time bin, which for the purely spatial family means no blocking
    at all; both exist so the cost of the choice can be measured rather than
    asserted.
    """
    if block == "episode":
        raw = np.where(
            rep.episode != "",
            np.char.add("e", rep.episode.astype(str)),
            np.char.add("d", rep.day.astype(str)),
        )
    elif block == "day":
        raw = rep.day
    else:
        raw = bins
    _, idx = np.unique(raw, return_inverse=True)
    return np.asarray(idx, dtype=np.int64).ravel()


def _case_units(units: _Units, mask: np.ndarray) -> np.ndarray:
    """Which units hold at least one report the stratum mask selects."""
    out = np.zeros(units.n, dtype=bool)
    sel = mask[units.which]
    if sel.any():
        out[units.unit_of[sel]] = True
    return out


def _county_breakdown(rep: _Reports, member: np.ndarray) -> list[dict[str, Any]]:
    if not member.any():
        return []
    fips, counts = np.unique(rep.fips[member], return_counts=True)
    order = np.argsort(-counts, kind="stable")
    return [{"county_fips": str(fips[i]), "n": int(counts[i])} for i in order[:12]]


def _share(values: np.ndarray) -> tuple[str, float]:
    if values.size == 0:
        return "", 0.0
    u, c = np.unique(values, return_counts=True)
    i = int(np.argmax(c))
    return str(u[i]), float(c[i]) / float(values.size)


WIND_ELEMENTS = ("AWND", "WSF2", "WSF5", "WSFG", "WSFI", "WSFM")


def _wind_stations(con: duckdb.DuckDBPyConnection, states: list[str]) -> np.ndarray:
    """(n, 2) lat/lon of stations that measure wind speed.

    A thunderstorm wind report is only 'measured' where something was measuring, so
    the measured-wind stratum has an excess wherever an anemometer sits. That is a
    real property of the reporting network and the scan will find it -- in the Van
    Buren area the strongest cluster of the whole run lands 3.5 km from the Fort
    Smith airport ASOS -- so the distance to the nearest instrument travels with
    every finding.
    """
    if not states:
        return np.zeros((0, 2), dtype=np.float64)
    rows = con.execute(
        "SELECT DISTINCT s.lat, s.lon FROM stations s JOIN station_inventory i "
        "ON i.station_id = s.station_id WHERE s.state IN ({}) AND i.element IN ({})".format(
            ", ".join("?" * len(states)), ", ".join("?" * len(WIND_ELEMENTS))
        ),
        [*states, *WIND_ELEMENTS],
    ).fetchall()
    return np.array([[float(r[0]), float(r[1])] for r in rows], dtype=np.float64).reshape(-1, 2)


def _reporting_flags(
    rep: _Reports,
    inside: np.ndarray,
    stratum: _Stratum,
    years: list[int],
    y0: int,
    y1: int,
    space_time: bool,
    centre: tuple[float, float] | None = None,
    radius_km: float = 0.0,
    wind_stations: np.ndarray | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Cheap checks that a cluster is bookkeeping rather than weather."""
    flags: list[str] = []
    outside = ~inside
    n_out = max(1, int(outside.sum()))
    wfo_in, wfo_share_in = _share(rep.wfo[inside])
    wfo_share_out = float((rep.wfo[outside] == wfo_in).sum()) / n_out if wfo_in else 0.0
    st_in, st_share_in = _share(rep.state[inside])
    st_share_out = float((rep.state[outside] == st_in).sum()) / n_out if st_in else 0.0
    if wfo_in and wfo_share_in >= 0.95 and wfo_share_out <= 0.6:
        flags.append(
            f"the cluster is {wfo_share_in:.0%} NWS {wfo_in} reports against "
            f"{wfo_share_out:.0%} outside it, so check the office boundary before the weather"
        )
    if st_in and st_share_in >= 0.95 and st_share_out <= 0.6:
        flags.append(
            f"the cluster is {st_share_in:.0%} {st_in} reports against {st_share_out:.0%} "
            "outside it, and a state line is a reporting boundary"
        )
    if space_time:
        if y0 == years[0]:
            flags.append(
                f"the window opens at {years[0]}, the first year of the modern Storm Events schema"
            )
        if y1 == years[-1]:
            flags.append(f"the window runs to {years[-1]}, the last year on file")
        if stratum.parent == "Hail" and y0 <= HAIL_THRESHOLD_YEAR <= y1:
            flags.append(
                f"the window straddles {HAIL_THRESHOLD_YEAR}, when the NWS raised the hail "
                "reporting threshold to one inch"
            )
    nearest_wind = None
    if centre is not None and wind_stations is not None and wind_stations.size:
        nearest_wind = float(
            _haversine_km(centre[0], centre[1], wind_stations[:, 0], wind_stations[:, 1]).min()
        )
        if stratum.key == MEASURED_WIND_KEY and nearest_wind <= max(radius_km, 15.0):
            flags.append(
                f"a wind-measuring station sits {nearest_wind:.0f} km from the centre, and a "
                "gust is only 'measured' where something was measuring: this stratum's "
                "excesses follow the anemometers"
            )
    return flags, {
        "nearest_wind_station_km": _num(nearest_wind, 1),
        "wfo_inside": wfo_in,
        "wfo_share_inside": _num(wfo_share_in),
        "wfo_share_outside": _num(wfo_share_out),
        "state_inside": st_in,
        "state_share_inside": _num(st_share_in),
        "state_share_outside": _num(st_share_out),
    }


def _holdout(
    win: _Windows,
    units: _Units,
    case_unit: np.ndarray,
    years: list[int],
    n_perm: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Choose a cluster on the first half of the era, test it on the second.

    Selection never sees the second half, which is the whole point: re-checking a
    cluster chosen on the full record confirms noise most of the time. The second
    half is judged by the same episode-blocked relabelling as the scan, restricted
    to the second half's own episodes, not by a hypergeometric that would take the
    units for independent.
    """
    n_years = len(years)
    if n_years < 6:
        return {"status": "n/a", "note": "fewer than six years in the era"}
    half = n_years // 2
    first, second = units.bin < half, units.bin >= half
    if int((case_unit & first).sum()) < MIN_CASES * 5:
        return {"status": "n/a", "note": "too few cases in the first half of the era"}
    if int((case_unit & second).sum()) < MIN_CASES * 5:
        return {"status": "n/a", "note": "too few cases in the second half of the era"}
    n_c = units.n_cells
    b1 = np.bincount(units.cell[first], minlength=n_c)[:, None]
    c1 = np.bincount(units.cell[first & case_unit], minlength=n_c)[:, None]
    picked = scan_counts(win, b1, c1, n_sim=0, space_time=False, max_clusters=1)
    if not picked.high:
        return {"status": "n/a", "note": "no high-rate cluster on the first half"}
    cl = picked.high[0]
    inside = np.isin(units.cell, cl.cells)
    n2 = int(second.sum())
    big_c = int((second & case_unit).sum())
    n_in = int((second & inside).sum())
    observed = int((second & inside & case_unit).sum())
    if n_in < MIN_CASES or n_in >= n2:
        return {"status": "n/a", "note": "the first-half cluster has no second-half sample"}
    keep = np.nonzero(second)[0]
    _, blk = np.unique(units.block[keep], return_inverse=True)
    bn = _block_null(
        units.cell[keep],
        np.asarray(blk, dtype=np.int64).ravel(),
        case_unit[keep],
        n_c,
        1,
        int(np.asarray(blk).max()) + 1,
    )
    in_cluster = np.isin(np.arange(n_c), cl.cells)
    hits = int(in_cluster.dot(bn.fixed))
    draws = _block_draws(bn, n_perm, rng)
    counts = np.full(n_perm, hits, dtype=np.int64)
    if bn.free_pos.size:
        counts = counts + draws[:, in_cluster[bn.free_pos]].sum(axis=1)
    p = float((1 + int((counts >= observed).sum())) / (n_perm + 1))
    rate_in = observed / n_in
    rate_out = (big_c - observed) / (n2 - n_in)
    return {
        "status": "confirmed" if (p <= HOLDOUT_P and rate_in > rate_out) else "unconfirmed",
        "split_year": int(years[half]),
        "first_half_years": [int(years[0]), int(years[half - 1])],
        "second_half_years": [int(years[half]), int(years[-1])],
        "first_half_radius_km": _num(cl.radius_km, 1),
        "second_half_observed": observed,
        "second_half_baseline": n_in,
        "second_half_rate_inside": _num(rate_in, 4),
        "second_half_rate_outside": _num(rate_out, 4),
        "n_permutations": int(n_perm),
        "p_value": _pv(p),
    }


def _expectation_matrix(
    baseline: str, rep: _Reports, cells: _Cells, cases: np.ndarray
) -> np.ndarray | None:
    """Weights for the non-default baselines; None means "use the report share"."""
    if baseline in ("reports", "parent"):
        return None
    n_cells, n_bins = cells.n, cases.shape[1]
    if baseline == "uniform":
        w = np.ones(n_cells, dtype=np.float64)
    elif baseline == "area":
        w = np.zeros(n_cells, dtype=np.float64)
        seen: set[tuple[int, str]] = set()
        for cell, fips, sqkm in zip(cells.cell_of, rep.fips, rep.land_sqkm, strict=True):
            key = (int(cell), str(fips))
            if key in seen:
                continue
            seen.add(key)
            if math.isfinite(sqkm):
                w[key[0]] += float(sqkm)
        w = np.maximum(w, 1.0)
    else:
        raise ValueError(f"unknown baseline {baseline!r}")
    share = (w / w.sum())[:, None]
    return np.repeat(share, n_bins, axis=1) * cases.sum(axis=0).astype(np.float64)[None, :]


def _baseline_words(baseline: str) -> str:
    return {
        "reports": "all point-located storm reports in the same cells and years",
        "parent": "the parent event type's own reports",
        "area": "county land area (documented option, reporting-biased)",
        "uniform": "equal weight per occupied cell (documented option, reporting-biased)",
    }[baseline]


def _extent(ev: dict[str, Any]) -> str:
    """How to say where a cluster is. A one-cell window has a radius of zero, and
    "within 0 km of Sebastian County" reads as a bug rather than as the smallest
    thing the grid can resolve."""
    if float(ev["radius_km"] or 0.0) < 1.0:
        g = ev.get("grid_deg")
        return f"in one {f'{g:g} degree ' if g else ''}cell at {ev['centre_label']}"
    return f"within {ev['radius_km']:.0f} km of {ev['centre_label']}"


def _centre_label(lat: float, lon: float, meta: dict[str, Any]) -> str:
    if not meta["name"]:
        return f"{lat:.2f}, {lon:.2f}"
    return meta["name"][int(np.argmin(_haversine_km(lat, lon, meta["lat"], meta["lon"])))]


def _county_meta(con: duckdb.DuckDBPyConnection, fips: list[str]) -> dict[str, Any]:
    rows = (
        con.execute(
            "SELECT county_fips, name, state, lat, lon FROM counties "
            "WHERE county_fips IN ({}) ORDER BY county_fips".format(", ".join("?" * len(fips))),
            fips,
        ).fetchall()
        if fips
        else []
    )
    return {
        "fips": [str(r[0]) for r in rows],
        "name": [f"{r[1]}, {r[2]}" for r in rows],
        "lat": np.array([float(r[3]) for r in rows], dtype=np.float64),
        "lon": np.array([float(r[4]) for r in rows], dtype=np.float64),
    }


def _relative_risk(observed: float, expected: float, total: float) -> float | None:
    """Relative risk as a scan statistic defines it: observed over expected
    inside the window, against observed over expected outside it, on the
    stratum's own baseline -- the quantity the likelihood ratio tests.

    Not the share of units inside against the share outside, which is what the
    titles quoted until 2026-09-24. That ignores the baseline the expectation is
    built on and ran about three times larger on the first real scan: 18
    measured-wind reports where 5.27 were expected is a relative risk of about
    3.5, and the share ratio said 10.9."""
    out_expected = total - expected
    if expected <= 0 or out_expected <= 0:
        return None
    return (observed / expected) / ((total - observed) / out_expected)


def _cluster_evidence(
    cl: _Cluster,
    win: _Windows,
    rep: _Reports,
    cells: _Cells,
    stratum: _Stratum,
    years: list[int],
    space_time: bool,
    total_base: int,
    total_cases: int,
    with_ids: bool,
) -> dict[str, Any]:
    centre = int(win.row_centre[cl.row])
    y0 = years[cl.start] if space_time else years[0]
    y1 = years[cl.end - 1] if space_time else years[-1]
    member = np.isin(cells.cell_of, cl.cells)
    if space_time:
        member &= (rep.year >= y0) & (rep.year <= y1)
    rate_in = cl.observed / cl.baseline if cl.baseline else 0.0
    out_base = total_base - cl.baseline
    rate_out = (total_cases - cl.observed) / out_base if out_base > 0 else 0.0
    ev: dict[str, Any] = {
        "centre_lat": _num(win.centre_lat[centre], 4),
        "centre_lon": _num(win.centre_lon[centre], 4),
        "centre_label": win.centre_label[centre],
        "radius_km": _num(cl.radius_km, 1),
        "n_cells": int(cl.cells.size),
        "years": [int(y0), int(y1)],
        "observed": int(cl.observed),
        "expected": _num(cl.expected, 2),
        "baseline_units": int(cl.baseline),
        "relative_risk": _num(_relative_risk(cl.observed, cl.expected, total_cases), 3),
        # The raw shares, kept because a reader may want them, under a name
        # that says what they are.
        "share_ratio": _num((rate_in / rate_out) if rate_out > 0 else None, 3),
        "rate_inside": _num(rate_in, 4),
        "rate_outside": _num(rate_out, 4),
        "log_likelihood_ratio": _num(cl.llr, 2),
        "p_value": _pv(cl.p_value),
        "counties": _county_breakdown(rep, member & stratum.mask),
    }
    if with_ids:
        ids = [str(x) for x in rep.ids[member & stratum.mask]]
        ev["event_ids"] = ids[:ID_SAMPLE]
        ev["n_event_ids"] = len(ids)
    return ev


def _title(
    stratum: _Stratum, ev: dict[str, Any], *, high: bool, named: bool, space_time: bool
) -> str:
    rr = ev["relative_risk"]
    ratio = f"{rr:g}x" if rr is not None else "an unmeasurable multiple of"
    where = _extent(ev)
    span = f"{ev['years'][0]}-{ev['years'][1]}"
    family = "space-time" if space_time else "spatial"
    if not named:
        return (
            f"No {family} {stratum.label} {'excess' if high else 'deficit'} stands out from "
            f"local reporting effort (best {ratio} {where})"
        )
    if not high and rr is not None and rr < 0.005:
        # "runs 0x the local rate" is arithmetically right and reads as a bug.
        when = f"in {span} alone" if space_time else f"over {span}"
        return f"No {stratum.label} at all {where} {when}, where {ev['expected']:g} were expected"
    if space_time:
        return (
            f"{stratum.label} reports ran {ratio} the local reporting rate {where} in {span} alone"
        )
    return f"{stratum.label} reports run {ratio} the local reporting rate {where} ({span})"


def _detail(
    stratum: _Stratum,
    ev: dict[str, Any],
    *,
    family: str,
    high: bool,
    baseline: str,
    n_sim: int,
    seed: int,
    res: _ScanResult,
    secondaries: list[dict[str, Any]],
    flags: list[str],
    holdout: dict[str, Any],
    grid_deg: float,
    years: list[int],
) -> str:
    lines = [
        f"Kulldorff {family} scan of {stratum.label}, baseline {_baseline_words(baseline)}, "
        f"{years[0]}-{years[-1]}: {res.n_windows:,} windows from {ev['n_cells_swept']} cells "
        f"on a {grid_deg:g} degree grid; {res.total_cases:,} of {res.total_base:,} "
        "episode-cell units are this stratum.",
        f"Best {'high' if high else 'low'}-rate window is {_extent(ev)} "
        f"({ev['centre_lat']}, {ev['centre_lon']}), "
        f"{ev['years'][0]}-{ev['years'][1]}, holding {ev['baseline_units']:,} of the "
        f"{res.total_base:,} units; observed {ev['observed']} against {ev['expected']} "
        f"expected, relative risk {ev['relative_risk']} (observed over expected inside against "
        f"the same outside; the raw share of units, {ev['rate_inside']} inside against "
        f"{ev['rate_outside']} outside, ignores that baseline), log likelihood ratio "
        f"{ev['log_likelihood_ratio']}, p {ev['p_value']} from {n_sim} relabellings blocked "
        f"on {res.n_blocks:,} storm episodes, {res.n_free_blocks:,} of which the null can "
        f"move (seed {seed}).",
    ]
    if secondaries:
        lines.append(
            "Secondary clusters: "
            + "; ".join(
                f"{_extent(sec)} ({sec['observed']} against "
                f"{sec['expected']} expected, p {sec['p_value']})"
                for sec in secondaries
            )
            + "."
        )
    if holdout.get("status") in ("confirmed", "unconfirmed"):
        lines.append(
            f"Holdout: the cluster chosen on {holdout['first_half_years'][0]}-"
            f"{holdout['first_half_years'][1]} alone holds "
            f"{holdout['second_half_observed']} of {holdout['second_half_baseline']} units "
            f"in {holdout['second_half_years'][0]}-{holdout['second_half_years'][1]} "
            f"({holdout['second_half_rate_inside']} inside against "
            f"{holdout['second_half_rate_outside']} outside), p {holdout['p_value']}: "
            f"{holdout['status']}."
        )
    elif holdout.get("note"):
        lines.append(f"Holdout not run: {holdout['note']}.")
    if flags:
        lines.append("Reporting checks: " + "; ".join(flags) + ".")
    return " ".join(lines)


def _why_untestable(n_units: int, n_cases: int, baseline: str) -> str | None:
    """Why a stratum that cleared the report floor still cannot be scanned."""
    if n_cases < MIN_UNITS:
        return f"only {n_cases} episode-cell unit(s) survive the deduplication"
    if n_units <= n_cases:
        if baseline == "parent":
            return (
                "under the 'parent' baseline the stratum is its own baseline, so there is "
                "nothing to compare it against"
            )
        return "every unit in the area is this stratum, so there is no contrast to test"
    return None


def _untestable_entry(
    family: str,
    stratum: _Stratum,
    grid: float,
    base: np.ndarray,
    cases: np.ndarray,
    units: _Units,
    n_free_blocks: int,
    years: list[int],
    reason: str,
) -> dict[str, Any]:
    return {
        "family": family,
        "stratum": stratum,
        "grid": _num(grid, 4),
        "n_units": int(base.sum()),
        "n_case_units": int(cases.sum()),
        "n_blocks": int(units.n_blocks),
        "n_free_blocks": int(n_free_blocks),
        "era": [int(years[0]), int(years[-1])],
        "reason": reason,
    }


def _untestable_findings(
    entries: list[dict[str, Any]], area: str, baseline: str, block: str
) -> list[Finding]:
    """Descriptive rows for strata the null has no room to move.

    A stratum whose episodes each reported only that type, or only in one cell,
    has no within-episode contrast for the relabelling to use. That is a real
    answer about the data, not an error, and it carries no p-value so the FDR step
    ignores it -- but it has to be said, or the stratum simply disappears from the
    report and the reader cannot tell silence from absence.
    """
    out: list[Finding] = []
    for e in entries:
        s = e["stratum"]
        out.append(
            Finding(
                detector=DETECTOR,
                area=area,
                subject=f"{s.label} ({e['family']})",
                title=f"{s.label} cannot be scanned {e['family']}: {e['reason']}",
                detail=(
                    f"{e['n_case_units']:,} of {e['n_units']:,} episode-cell units in "
                    f"{e['era'][0]}-{e['era'][1]} are {s.label}, spread over {e['n_blocks']:,} "
                    f"episodes, but only {e['n_free_blocks']:,} of those episodes both reach "
                    "more than one cell and mix this type with another. The episode-blocked "
                    "null can only move a type label between the cells one episode touched, "
                    "so with no mixed multi-cell episode there is nothing to test and no "
                    "p-value is reported. Raising the grid rung or scanning a wider area "
                    "would give the episodes room to span more than one cell."
                    if e["n_free_blocks"] == 0
                    else ""
                ),
                begin_date=dt.date(int(e["era"][0]), 1, 1),
                end_date=dt.date(int(e["era"][1]), 12, 31),
                evidence={
                    "reason": e["reason"],
                    "family": e["family"],
                    "stratum": s.label,
                    "parent_type": s.parent,
                    "baseline": baseline,
                    "block": block,
                    "grid_deg": e["grid"],
                    "era": e["era"],
                    "total_units": e["n_units"],
                    "total_case_units": e["n_case_units"],
                    "n_blocks": e["n_blocks"],
                    "n_free_blocks": e["n_free_blocks"],
                    "testable": False,
                },
            )
        )
    return out


def run(
    con: duckdb.DuckDBPyConnection,
    sel: Any,
    *,
    n_sim: int = 999,
    max_frac: float = 0.25,
    seed: int = 0,
    min_events: int = 50,
    baseline: str = "reports",
    block: str = "episode",
    families: tuple[str, ...] = FAMILIES,
    max_clusters: int = MAX_CLUSTERS,
    era_start: int = ERA_START,
) -> list[Finding]:
    """One finding per (family, stratum, direction). See METHOD.

    Every test the detector ran is returned, significant or not, so the caller's
    Benjamini-Hochberg step sees the whole family; a title names a cluster only
    when the within-run q clears TITLE_Q.
    """
    if baseline not in BASELINES:
        raise ValueError(f"baseline must be one of {BASELINES}, not {baseline!r}")
    if block not in BLOCKS:
        raise ValueError(f"block must be one of {BLOCKS}, not {block!r}")
    if n_sim < 1:
        raise ValueError("n_sim must be at least 1: the p-value is the Monte Carlo")
    area = sel.area.label
    rep = _load_reports(con, sel, era_start=era_start, era_end=dt.date.today().year)
    if rep.n < min_events:
        return []
    strata = _strata(rep, min_events=min_events)
    if not strata:
        return []
    meta = _county_meta(con, [str(c) for c in (getattr(sel, "counties", None) or [])])
    wind_xy = _wind_stations(con, [str(x) for x in (getattr(sel, "states", None) or [])])
    years = list(range(int(rep.year.min()), int(rep.year.max()) + 1))
    bin_of = (rep.year - years[0]).astype(np.int64)
    n_years = len(years)
    rng = np.random.default_rng([seed, 7777])

    rows: list[dict[str, Any]] = []
    untestable: list[dict[str, Any]] = []
    for fi, family in enumerate(families):
        space_time = family == "space-time"
        n_bins = n_years if space_time else 1
        bins = bin_of if space_time else np.zeros(rep.n, dtype=np.int64)
        grid = _choose_grid(rep.lat, rep.lon, MAX_CELLS_ST if space_time else MAX_CELLS)
        cells = _cells(rep.lat, rep.lon, grid)
        if cells.n < MIN_CELLS:
            continue
        block_of = _block_ids(rep, block, bins)
        all_units = _build_units(
            cells.cell_of, bins, block_of, np.ones(rep.n, dtype=bool), cells.n, n_bins
        )
        year_units = (
            all_units
            if space_time
            else _build_units(
                cells.cell_of, bin_of, block_of, np.ones(rep.n, dtype=bool), cells.n, n_years
            )
        )
        base_all = all_units.matrix()
        labels = [_centre_label(a, b, meta) for a, b in zip(cells.lat, cells.lon, strict=True)] + [
            str(x) for x in meta["name"]
        ]
        win = _build_windows(
            cells.lat,
            cells.lon,
            base_all.sum(axis=1).astype(np.float64),
            np.concatenate([cells.lat, meta["lat"]]),
            np.concatenate([cells.lon, meta["lon"]]),
            labels,
            max_frac,
        )
        if win.n_rows == 0:
            continue
        for si, stratum in enumerate(strata):
            units = (
                all_units
                if baseline != "parent"
                else _build_units(
                    cells.cell_of, bins, block_of, rep.etype == stratum.parent, cells.n, n_bins
                )
            )
            case_unit = _case_units(units, stratum.mask)
            base, cases = units.matrix(), units.matrix(case_unit)
            note = _why_untestable(int(base.sum()), int(cases.sum()), baseline)
            if note:
                untestable.append(
                    _untestable_entry(family, stratum, grid, base, cases, units, 0, years, note)
                )
                continue
            expect = _expectation_matrix(baseline, rep, cells, cases)
            bn = (
                None
                if expect is not None
                else _block_null(
                    units.pos, units.block, case_unit, cells.n * n_bins, n_bins, units.n_blocks
                )
            )
            res = scan_counts(
                win,
                base,
                cases,
                n_sim=n_sim,
                seed=[seed, fi, si],
                space_time=space_time,
                max_clusters=max_clusters,
                expectation=expect,
                blocks=bn,
            )
            res.n_free_blocks = bn.n_free_blocks if bn is not None else 0
            res.n_blocks = units.n_blocks
            if not res.high and not res.low:
                # No window can depart from its expectation at all: every episode
                # reporting this type reported nothing else, or reported it in one
                # cell only. Worth saying, because the alternative is the stratum
                # vanishing from the report with no explanation.
                untestable.append(
                    _untestable_entry(
                        family,
                        stratum,
                        grid,
                        base,
                        cases,
                        units,
                        res.n_free_blocks,
                        years,
                        "no storm episode reported it alongside anything else in another place",
                    )
                )
                continue
            hold = (
                {"status": "n/a", "note": "the cluster is itself a span of years"}
                if space_time
                else _holdout(
                    win,
                    year_units,
                    _case_units(year_units, stratum.mask),
                    years,
                    max(199, n_sim),
                    rng,
                )
            )
            for name, clusters in (("high", res.high), ("low", res.low)):
                if not clusters:
                    continue
                rows.append(
                    {
                        "family": family,
                        "space_time": space_time,
                        "stratum": stratum,
                        "high": name == "high",
                        "clusters": clusters,
                        "res": res,
                        "win": win,
                        "cells": cells,
                        "grid": grid,
                        "holdout": hold
                        if name == "high"
                        else {"status": "n/a", "note": "the holdout is run on excesses only"},
                    }
                )
    if not rows:
        return _untestable_findings(untestable, area, baseline, block)
    ps = [float(r["clusters"][0].p_value or 1.0) for r in rows]
    qs = benjamini_hochberg(ps)
    # Two floors from the Monte Carlo p floor, as sweep and ocean publish them: every
    # test at the floor together is the smallest q this family can reach, and above the
    # title gate nothing can ever be named however strong it is; one test alone at the
    # floor is what a lone real cluster reaches. Both have to be visible, not inferred.
    p_floor = 1.0 / (n_sim + 1.0)
    floor_q = p_floor * best_case_floor_factor(len(rows), "bh")
    lone_q = p_floor * floor_factor(len(rows), "bh")

    findings: list[Finding] = []
    for r, p, q in zip(rows, ps, qs, strict=True):
        cl, win, cells, stratum, res = (
            r["clusters"][0],
            r["win"],
            r["cells"],
            r["stratum"],
            r["res"],
        )
        ev = _cluster_evidence(
            cl,
            win,
            rep,
            cells,
            stratum,
            years,
            r["space_time"],
            res.total_base,
            res.total_cases,
            with_ids=True,
        )
        ev["n_cells_swept"] = int(cells.n)
        ev["grid_deg"] = _num(r["grid"], 4)
        member = np.isin(cells.cell_of, cl.cells)
        if r["space_time"]:
            member &= (rep.year >= ev["years"][0]) & (rep.year <= ev["years"][1])
        flags, checks = _reporting_flags(
            rep,
            member,
            stratum,
            years,
            ev["years"][0],
            ev["years"][1],
            r["space_time"],
            centre=(ev["centre_lat"], ev["centre_lon"]),
            radius_km=float(ev["radius_km"] or 0.0),
            wind_stations=wind_xy,
        )
        secondaries = [
            _cluster_evidence(
                c,
                win,
                rep,
                cells,
                stratum,
                years,
                r["space_time"],
                res.total_base,
                res.total_cases,
                with_ids=False,
            )
            for c in r["clusters"][1:]
        ]
        named = q <= TITLE_Q
        title = _title(stratum, ev, high=r["high"], named=named, space_time=r["space_time"])
        detail = _detail(
            stratum,
            ev,
            family=r["family"],
            high=r["high"],
            baseline=baseline,
            n_sim=n_sim,
            seed=seed,
            res=res,
            secondaries=secondaries,
            flags=flags,
            holdout=r["holdout"],
            grid_deg=r["grid"],
            years=years,
        )
        ev.update(
            {
                "family": r["family"],
                "direction": "high" if r["high"] else "low",
                "stratum": stratum.label,
                "parent_type": stratum.parent,
                "baseline": baseline,
                "baseline_description": _baseline_words(baseline),
                "block": block,
                "n_blocks": int(res.n_blocks),
                "n_free_blocks": int(res.n_free_blocks),
                "unit": "one storm episode reporting in one grid cell"
                + ("" if not r["space_time"] else " in one year"),
                "n_sim": int(n_sim),
                "seed": int(seed),
                "max_frac": _num(max_frac),
                "grid_deg": _num(r["grid"], 4),
                "n_centres": int(win.centre_lat.size),
                "n_windows": int(res.n_windows),
                "n_windows_simulated": int(
                    res.n_rows_kept_high if r["high"] else res.n_rows_kept_low
                ),
                "era": [int(years[0]), int(years[-1])],
                "total_case_units": int(res.total_cases),
                "total_units": int(res.total_base),
                "total_reports": int(rep.n),
                "reports_dropped_offset": int(rep.n_offset_dropped),
                "secondary_clusters": secondaries,
                "reporting_flags": flags,
                "reporting_checks": checks,
                "holdout_detail": r["holdout"],
                "q_within_run": _pv(q),
                "n_within_run": len(rows),
                "p_floor_q": _pv(floor_q),
                "lone_floor_q": _pv(lone_q),
                "p_floor_blocks_title": bool(floor_q > TITLE_Q),
                "names_cluster": bool(named),
            }
        )
        findings.append(
            Finding(
                detector=DETECTOR,
                area=area,
                subject=(f"{ev['centre_lat']:.3f},{ev['centre_lon']:.3f} r={cl.radius_km:.0f}km"),
                title=title,
                detail=detail,
                effect_size=ev["relative_risk"],
                p_value=_pv(p),
                begin_date=dt.date(int(ev["years"][0]), 1, 1),
                end_date=dt.date(int(ev["years"][1]), 12, 31),
                holdout=str(r["holdout"].get("status", "n/a")),
                evidence=ev,
            )
        )
    return findings + _untestable_findings(untestable, area, baseline, block)


# ------------------------------------------------------- calibration and power


def _synthetic_field(
    n_cells: int, n_reports: int, n_years: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cell positions and a heavy-tailed reporting-effort baseline with no signal."""
    lat = 35.0 + rng.uniform(-1.0, 1.0, n_cells)
    lon = -94.0 + rng.uniform(-1.2, 1.2, n_cells)
    effort = rng.lognormal(0.0, 1.0, n_cells)
    effort /= effort.sum()
    base = np.zeros((n_cells, n_years), dtype=np.int64)
    for t in range(n_years):
        base[:, t] = rng.multinomial(n_reports // n_years, effort)
    return lat, lon, base


def _synthetic_windows(
    lat: np.ndarray, lon: np.ndarray, base: np.ndarray, max_frac: float
) -> _Windows:
    return _build_windows(
        lat,
        lon,
        base.sum(axis=1).astype(np.float64),
        lat,
        lon,
        [f"{a:.2f},{b:.2f}" for a, b in zip(lat, lon, strict=True)],
        max_frac,
    )


def calibrate(
    *,
    n_draws: int = 500,
    n_sim: int = 199,
    n_cells: int = 120,
    n_reports: int = 4000,
    case_frac: float = 0.3,
    n_years: int = 1,
    max_frac: float = 0.25,
    alpha: float = 0.05,
    seed: int = 12345,
) -> dict[str, Any]:
    """Rejection rate under an explicit null with no spatial structure at all.

    The field is fixed once (cells, positions, a heavy-tailed reporting effort);
    each draw relabels which reports are cases, within year, exactly as the null
    hypothesis says. Anything the scan then finds is chance.
    """
    rng = np.random.default_rng(seed)
    space_time = n_years > 1
    lat, lon, base = _synthetic_field(n_cells, n_reports, n_years, rng)
    win = _synthetic_windows(lat, lon, base, max_frac)
    hi_p: list[float] = []
    lo_p: list[float] = []
    for _ in range(n_draws):
        cases = np.zeros_like(base)
        for t in range(n_years):
            cases[:, t] = rng.multivariate_hypergeometric(
                base[:, t], int(round(base[:, t].sum() * case_frac))
            )
        res = scan_counts(
            win, base, cases, n_sim=n_sim, space_time=space_time, max_clusters=1, rng=rng
        )
        hi_p.append(float(res.high[0].p_value) if res.high else 1.0)
        lo_p.append(float(res.low[0].p_value) if res.low else 1.0)
    out: dict[str, Any] = {
        "n_draws": n_draws,
        "n_sim": n_sim,
        "n_cells": n_cells,
        "n_reports": n_reports,
        "n_years": n_years,
        "case_frac": case_frac,
        "alpha": alpha,
        "family": "space-time" if space_time else "spatial",
        "seed": seed,
    }
    for name, ps in (("high", hi_p), ("low", lo_p)):
        arr = np.array(ps)
        k = int((arr <= alpha).sum())
        lo, hi = wilson(k, n_draws)
        out[name] = {
            "rejections": k,
            "rate": _num(k / n_draws, 4),
            "wilson_95": [_num(lo, 4), _num(hi, 4)],
            "mean_p": _num(float(arr.mean()), 4),
        }
    return out


def power_probe(
    *,
    n_draws: int = 200,
    n_sim: int = 199,
    n_cells: int = 120,
    n_reports: int = 4000,
    case_frac: float = 0.3,
    radii_km: tuple[float, ...] = (25.0, 50.0, 75.0),
    rr_values: tuple[float, ...] = (1.2, 1.3, 1.5, 2.0, 2.5),
    max_frac: float = 0.25,
    alpha: float = 0.05,
    seed: int = 999,
) -> dict[str, Any]:
    """Detection rate for a planted circular cluster of known relative risk.

    The field is the same null field. Inside the planted circle a report is a case
    with probability `case_frac * rr` (capped below 1), outside with `case_frac`,
    so the total number of cases moves with the signal exactly as a real excess
    does; the test conditions on whatever total it is given.
    """
    rng = np.random.default_rng(seed)
    lat, lon, base = _synthetic_field(n_cells, n_reports, 1, rng)
    win = _synthetic_windows(lat, lon, base, max_frac)
    centre = int(np.argmin(_haversine_km(35.0, -94.0, lat, lon)))
    d = _haversine_km(lat[centre], lon[centre], lat, lon)
    total = float(base.sum())
    out: dict[str, Any] = {
        "n_draws": n_draws,
        "n_sim": n_sim,
        "alpha": alpha,
        "n_cells": n_cells,
        "n_reports": n_reports,
        "case_frac": case_frac,
        "seed": seed,
        "cells": [],
    }
    for r in radii_km:
        inside = d <= r
        frac = float(base[inside].sum()) / total
        for rr in rr_values:
            probs = np.where(inside, min(0.95, case_frac * rr), case_frac)
            hits = 0
            for _ in range(n_draws):
                cases = rng.binomial(base[:, 0], probs)[:, None]
                res = scan_counts(
                    win, base, cases, n_sim=n_sim, space_time=False, max_clusters=1, rng=rng
                )
                if res.high and float(res.high[0].p_value) <= alpha:
                    hits += 1
            lo, hi = wilson(hits, n_draws)
            out["cells"].append(
                {
                    "radius_km": _num(r, 1),
                    "baseline_frac": _num(frac, 3),
                    "relative_risk": _num(rr, 2),
                    "power": _num(hits / n_draws, 3),
                    "wilson_95": [_num(lo, 3), _num(hi, 3)],
                }
            )
    return out


def _episode_field(
    n_cells: int,
    n_episodes: int,
    n_bins: int,
    rng: np.random.Generator,
    *,
    geom_p: float = 0.45,
    max_footprint: int = 25,
) -> dict[str, np.ndarray]:
    """A synthetic report field built out of episodes, not independent reports.

    Each episode picks a centre with probability proportional to a heavy-tailed
    reporting effort and covers its nearest cells, with a footprint size drawn from
    a geometric distribution: about 45 percent of episodes touch one cell and the
    mean is a little over two, which is the shape the Van Buren area actually has
    (927 of its 1,857 episodes touch a single 0.1 degree cell). Nothing about an
    episode's position depends on what type it reports, which is what makes this an
    explicit null.
    """
    lat = 35.0 + rng.uniform(-1.0, 1.0, n_cells)
    lon = -94.0 + rng.uniform(-1.2, 1.2, n_cells)
    effort = rng.lognormal(0.0, 1.0, n_cells)
    effort /= effort.sum()
    d = _haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    order = np.argsort(d, axis=1, kind="stable")
    centres = rng.choice(n_cells, size=n_episodes, p=effort)
    sizes = np.minimum(rng.geometric(geom_p, n_episodes), min(max_footprint, n_cells))
    bins = rng.integers(0, n_bins, n_episodes)
    return {
        "lat": lat,
        "lon": lon,
        "unit_cell": np.concatenate(
            [order[c, :m] for c, m in zip(centres, sizes, strict=True)]
        ).astype(np.int64),
        "unit_block": np.repeat(np.arange(n_episodes, dtype=np.int64), sizes),
        "unit_bin": np.repeat(bins.astype(np.int64), sizes),
    }


def _episode_cases(
    field: dict[str, np.ndarray],
    n_episodes: int,
    case_frac: float,
    overdispersion: float,
    rng: np.random.Generator,
    *,
    hot: np.ndarray | None = None,
    rr: float = 1.0,
) -> np.ndarray:
    """Which units are cases.

    Each episode draws its own type share from a Beta, so the share is overdispersed
    between episodes exactly as real storm modes make it -- a derecho is nearly all
    wind, a supercell day nearly all hail -- but that share never depends on where
    the episode is unless `hot` and `rr` plant a dependence.

    The planted excess multiplies the ODDS, not the probability. Multiplying the
    probability and clipping at 1 makes every large `rr` collapse onto the same
    realised excess -- at a 35 percent base rate anything from 2.8 upward plants an
    identical cluster -- and a power curve that flattens for that reason says
    nothing about the detector.
    """
    a = max(1e-6, case_frac * overdispersion)
    b = max(1e-6, (1.0 - case_frac) * overdispersion)
    p = rng.beta(a, b, n_episodes)[field["unit_block"]]
    if hot is not None and rr != 1.0:
        odds = np.clip(p, 1e-9, 1 - 1e-9)
        odds = odds / (1.0 - odds) * rr
        p = np.where(hot[field["unit_cell"]], odds / (1.0 + odds), p)
    return rng.random(p.size) < p


def _episode_scan(
    field: dict[str, np.ndarray],
    case: np.ndarray,
    win: _Windows,
    base: np.ndarray,
    n_cells: int,
    n_bins: int,
    block: str,
    n_sim: int,
    rng: np.random.Generator,
) -> _ScanResult:
    pos = field["unit_cell"] * n_bins + field["unit_bin"]
    if block == "episode":
        blk = field["unit_block"]
        n_blocks = int(blk.max()) + 1
    else:  # 'none': the time bin is the only conditioning left
        blk = field["unit_bin"]
        n_blocks = n_bins
    bn = _block_null(pos, blk, case, n_cells * n_bins, n_bins, n_blocks)
    cases = np.bincount(pos[case], minlength=n_cells * n_bins).reshape(n_cells, n_bins)
    return scan_counts(
        win, base, cases, n_sim=n_sim, space_time=n_bins > 1, max_clusters=1, blocks=bn, rng=rng
    )


def calibrate_episodes(
    *,
    n_draws: int = 500,
    n_sim: int = 199,
    n_cells: int = 120,
    n_episodes: int = 1800,
    n_years: int = 1,
    case_frac: float = 0.35,
    overdispersion: float = 4.0,
    blocks: tuple[str, ...] = ("episode", "none"),
    max_frac: float = 0.25,
    alpha: float = 0.05,
    seed: int = 4242,
) -> dict[str, Any]:
    """Rejection rate on clustered data that carries no spatial structure.

    This is the calibration that decides the detector, because storm reports are not
    independent draws: they arrive in episodes whose type share varies from one
    storm mode to the next. The field is generated with episode footprints and an
    overdispersed per-episode type share, both independent of location, so every
    cluster the scan reports here is chance. Running it for each blocking is what
    shows the cost of the choice instead of asserting it.
    """
    rng = np.random.default_rng(seed)
    n_bins = n_years
    field = _episode_field(n_cells, n_episodes, n_bins, rng)
    pos = field["unit_cell"] * n_bins + field["unit_bin"]
    base = np.bincount(pos, minlength=n_cells * n_bins).reshape(n_cells, n_bins)
    win = _synthetic_windows(field["lat"], field["lon"], base, max_frac)
    out: dict[str, Any] = {
        "n_draws": n_draws,
        "n_sim": n_sim,
        "n_cells": n_cells,
        "n_episodes": n_episodes,
        "n_units": int(pos.size),
        "n_years": n_years,
        "case_frac": case_frac,
        "overdispersion": overdispersion,
        "alpha": alpha,
        "seed": seed,
    }
    tallies: dict[str, dict[str, list[float]]] = {b: {"high": [], "low": []} for b in blocks}
    for _ in range(n_draws):
        case = _episode_cases(field, n_episodes, case_frac, overdispersion, rng)
        for b in blocks:
            res = _episode_scan(field, case, win, base, n_cells, n_bins, b, n_sim, rng)
            tallies[b]["high"].append(float(res.high[0].p_value) if res.high else 1.0)
            tallies[b]["low"].append(float(res.low[0].p_value) if res.low else 1.0)
    for b in blocks:
        out[b] = {}
        for side in ("high", "low"):
            arr = np.array(tallies[b][side])
            k = int((arr <= alpha).sum())
            lo, hi = wilson(k, n_draws)
            out[b][side] = {
                "rejections": k,
                "rate": _num(k / n_draws, 4),
                "wilson_95": [_num(lo, 4), _num(hi, 4)],
                "mean_p": _num(float(arr.mean()), 4),
            }
    return out


def power_episodes(
    *,
    n_draws: int = 200,
    n_sim: int = 199,
    n_cells: int = 120,
    n_episodes: int = 1800,
    case_frac: float = 0.35,
    overdispersion: float = 4.0,
    radii_km: tuple[float, ...] = (25.0, 50.0, 75.0),
    rr_values: tuple[float, ...] = (1.5, 2.0, 3.0, 5.0),
    block: str = "episode",
    max_frac: float = 0.25,
    alpha: float = 0.05,
    seed: int = 5150,
) -> dict[str, Any]:
    """Detection rate for a planted circle in the clustered field.

    Inside the circle a unit's odds of carrying the type are multiplied by `rr`, so
    the signal is a within-episode one: episodes that reach the circle report the
    type there more often than they do elsewhere. That is the only kind of excess an
    episode-blocked null can see, and this says how large it has to be. Each row
    reports the realised risk ratio the planting actually produced beside the odds
    ratio asked for, because the two only coincide when the base rate is small.
    """
    rng = np.random.default_rng(seed)
    field = _episode_field(n_cells, n_episodes, 1, rng)
    pos = field["unit_cell"]
    base = np.bincount(pos, minlength=n_cells).reshape(n_cells, 1)
    win = _synthetic_windows(field["lat"], field["lon"], base, max_frac)
    centre = int(np.argmin(_haversine_km(35.0, -94.0, field["lat"], field["lon"])))
    d = _haversine_km(field["lat"][centre], field["lon"][centre], field["lat"], field["lon"])
    out: dict[str, Any] = {
        "n_draws": n_draws,
        "n_sim": n_sim,
        "alpha": alpha,
        "n_cells": n_cells,
        "n_episodes": n_episodes,
        "case_frac": case_frac,
        "overdispersion": overdispersion,
        "block": block,
        "seed": seed,
        "cells": [],
    }
    for r in radii_km:
        hot = d <= r
        frac = float(base[hot].sum()) / float(base.sum())
        hot_unit = hot[field["unit_cell"]]
        for rr in rr_values:
            hits = 0
            rate_in, rate_out = 0.0, 0.0
            for _ in range(n_draws):
                case = _episode_cases(
                    field, n_episodes, case_frac, overdispersion, rng, hot=hot, rr=rr
                )
                rate_in += float(case[hot_unit].mean())
                rate_out += float(case[~hot_unit].mean())
                res = _episode_scan(field, case, win, base, n_cells, 1, block, n_sim, rng)
                if res.high and float(res.high[0].p_value) <= alpha:
                    hits += 1
            lo, hi = wilson(hits, n_draws)
            out["cells"].append(
                {
                    "radius_km": _num(r, 1),
                    "baseline_frac": _num(frac, 3),
                    "odds_ratio": _num(rr, 2),
                    "realised_risk_ratio": _num(rate_in / rate_out if rate_out else None, 3),
                    "power": _num(hits / n_draws, 3),
                    "wilson_95": [_num(lo, 3), _num(hi, 3)],
                }
            )
    return out
