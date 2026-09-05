"""Seasonality detector: does a county's storm-day calendar differ from its neighbours'?

METHOD below is the reader-facing description and is rendered once per report;
this docstring is for maintainers.

Design notes that are not obvious from the code:
- The unit is the storm DAY, never the report row. Storm Events logs one row
  per report (eleven hail rows from one afternoon, one flood per closed road)
  and a test that treats rows as independent draws finds significance that
  vanishes at one row per county-day (CLAUDE.md).
- Zone-type rows (cz_type 'Z') are bookkeeping copies shared by every county
  in the forecast zone; a county-versus-neighbours test on them is void, so
  the type is skipped when more than half of the county's in-era rows are Z.
- The baseline is a ring of neighbouring counties (200 km, widened to 300, then
  the whole loaded state set), not the pooled states: the first ledger's
  "peaks earlier" findings were the Arkansas-versus-Oklahoma gradient.
- The permutation relabels EPISODES, not days. Storm days come in multi-day
  spells (1.106 days per 3-day episode over 15,452 AR/OK hail county-days), so
  a day-level relabelling draws a smoother null than the data can produce: in
  simulation it rejects a true null at 0.028 to 0.108 as the clustering runs
  from 1.07 to 1.26 days per episode. Relabelling whole blocks holds between
  0.016 and 0.025 across that range, in two simulations of it built
  independently. Conservative, and deliberately so, in two roughly equal
  parts: the pooled neighbour ring, whose counties share outbreak days, and
  the blocking itself, which cannot tell a spell from the adjacency one
  season shape throws up by chance. Closing that needs a different null, not
  a different unit.
- The p floor 1/(n_perm + 1) is a resolution limit on BH: j tests tied at the
  floor can reach no better than q = m / ((n_perm + 1) * j), so with m = 216
  and n_perm = 2000 a single extreme county could never be named. run() sizes
  a second, high-resolution pass from the family size (see FLOOR_HEADROOM).
- The holdout chooses its window on the first half only and re-tests on the
  second half alone; choosing on the full sample and re-checking the sign
  "confirmed" pure noise 72 to 89 percent of the time.
"""

from __future__ import annotations

import calendar
import hashlib
import math
from datetime import date, timedelta
from typing import Any

import duckdb
import numpy as np

from wxledger.fdr import benjamini_hochberg
from wxledger.findings import Finding

DETECTOR = "seasonality"
SOURCE = "ncei_storm_events"
GRID = 365
MODERN_START = 1996
TORNADO_SPLIT_YEAR = 2000
MIN_HALF = 10  # storm days a holdout half needs, on each side, before it is judged
MIN_SHOWN = 5  # distinct days a type needs to appear in the calendar table
RING_KM = 200
RING_KM_WIDE = 300
HOLDOUT_P = 0.1  # second-half permutation p the holdout must beat
TITLE_Q = 0.05  # within-run BH q at or below which the title names the departure
RATED_TORNADO = ("F1", "F2", "F3", "F4", "F5", "EF1", "EF2", "EF3", "EF4", "EF5")
# Storm days at most this far apart are one episode, and the episode is what
# the permutation relabels. Same convention as records.EPISODE_GAP_DAYS; kept
# local so the two detectors can be tuned apart.
EPISODE_GAP_DAYS = 3
# Resolution of the second pass. A lone test can only be named when the p floor
# sits below TITLE_Q / m, so the high-resolution n_perm is sized to put the
# floor this many times below it; without headroom the +1 correction and Monte
# Carlo noise decide the borderline case.
FLOOR_HEADROOM = 5
# A first-pass p within this factor of TITLE_Q / m is close enough to the gate
# that the floor, not the evidence, may be what is holding it back.
REFINE_FACTOR = 20

METHOD = """\
**Seasonality** asks whether one county's calendar of storm days for one event type differs \
from the calendar of the same type in its neighbouring counties. Every county in a region peaks \
in the same month, so the comparison is always against the regional curve, never against a \
flat year.

*Samples.* The unit is the storm day: a distinct calendar date on which at least one Storm \
Events row of the type began in the county. A flood logged once per closed highway, or eleven \
hail reports from one afternoon, count once. The baseline is the set of distinct (county, day) \
pairs over the neighbouring counties, taken from events that do not also touch the target \
county (zone rows fan out to several counties, and the same row must not sit in both samples). \
Eras follow the reporting record: tornadoes rated F1/EF1 and stronger over all years since \
1950, because weak-tornado reporting rose severalfold with radar and spotter networks; every \
other type from 1996, when Storm Events became one database with all event types. Types that \
Storm Events logs per NWS forecast zone rather than per county (Drought, Excessive Heat, Heat, \
Cold/Wind Chill, Winter Storm, Ice Storm, Heavy Snow, Winter Weather, Dense Fog, Frost/Freeze, \
High Wind and similar) are not tested: a county's zone rows are copies of its neighbours' and \
of the baseline, so the test is void by construction. The rule is mechanical: a type is skipped \
when more than half of the county's in-era rows carry cz_type 'Z'. Such types still appear in \
the calendar table, flagged as zone bookkeeping rows.

*Baseline ring.* Neighbours are the other counties of the loaded states whose centroid lies \
within 200 km of the target county's centroid. When they supply fewer storm days than the \
minimum (200 by default) the ring widens to 300 km, then falls back to every loaded county; \
each finding records which rule applied, how many counties it covered and how many county-days \
it supplied.

*Statistic.* Both samples become circular gaussian kernel densities (sd 15 days by default) on \
a 365-day grid, with Feb 29 folded onto Feb 28 so every later day keeps its grid cell. The \
effect size is the total variation distance TV = 0.5 * sum |f_county - f_neighbours| over the \
grid, in percent: the share of the county's storm days that would have to move to another date \
for its calendar to match the neighbours' (evidence: tv_percent). D = max \
|f_county - f_neighbours| is kept in the evidence beside it. The p-value is a permutation test \
on TV, and the thing it relabels is the storm EPISODE, not the storm day: within one county, \
days at most 3 apart are one spell, and a spell is moved between the county and the neighbour \
label whole. Each of the n_perm relabellings fills the county label with whole episodes drawn at \
random until it holds the county's own number of storm days exactly, trimming the leading days \
off one last spell only when no shorter one is left; p = (1 + exceedances) / (n_perm + 1). Storm \
days come in spells (1.106 days per 3-day episode over 15,452 Arkansas and Oklahoma hail \
county-days, 1.19 for Flood), and relabelling single days draws a null smoother \
than the county's own calendar can be. Simulated on that measured hail season over 3,000 \
draws at each setting, one county of about a hundred storm days against a forty-county ring, and \
then repeated in a second simulation built independently of the first: relabelling days rejects a \
true null at about 0.028, 0.045, 0.065 and 0.108 as the sample runs from 1.07 to 1.26 days per \
episode, so its error rate is a function of how clustered the weather is; relabelling episodes \
holds between 0.016 and 0.025 across the same range and does not track the clustering at all. \
That is conservative, not exact, and two things make it so in roughly equal measure. One is the \
neighbour ring: its counties share their outbreak days, and pooling them makes any relabelling \
test on the pool cautious. The other is the blocking itself, which cannot tell a real spell from \
the adjacency one season shape throws up by chance -- with the sharing switched off the day test \
measures 0.056 to 0.059, around nominal, while the episode test still reads 0.024 to 0.033. \
Closing that gap needs a different null, not a different unit. What the test costs is power, and \
less than the calibration it buys: against a planted circular shift of the county's calendar the \
episode test finds 74 to 95 percent of what the day test finds (a 10-day shift 0.29 against 0.39 \
in one simulation and 0.16 against 0.25 in the other, a 20-day shift 0.89 against 0.94 and 0.68 \
against 0.78). The absolute rate depends on the sample and on how the departure is planted; the \
retained share is what the two simulations agree on. \
TV was chosen over D because it reads as a share of days and is less \
sensitive to one spike. A p at the floor 1/(n_perm + 1) is a ceiling on the true p, not an \
estimate of it, and the detail line writes it as 'p <= ...' when it is. The scan applies \
Benjamini-Hochberg across every test in the run and sets q.

*Resolution.* The floor also limits what BH can resolve: j tests tied at 1/(n_perm + 1) out of m \
reach no better than q = m / ((n_perm + 1) * j), so at m = 216 tests and n_perm = 2000 a single \
county, however extreme, could not be named however strong its evidence. Every test is therefore \
run once at n_perm relabellings, and any test whose p lands within a factor of 20 of the \
TITLE_Q / m a lone test would need, or on the first pass's floor, is then re-run at \
5 * m / TITLE_Q relabellings, which puts the floor five times below that requirement. A run \
small enough that the first pass already resolves the gate -- fewer than n_perm / 100 tests -- \
gets no second pass at all. The holdout is never re-run: it needs no resolution past 0.1. Each \
finding records the count it was judged on. The second pass is capped (100,000 relabellings by \
default), so past about 5,000 tests in one run the gate is resolution-limited again and the cap \
has to be raised with the family.

*Departure window.* The contiguous run of days around the largest difference where the \
difference keeps its sign and exceeds half its peak, reported as a county excess or deficit. \
Both densities integrate to one, so a deficit in one window is an excess somewhere else and \
the deficit may be the sharper feature. The shift in peak day between county and neighbours is \
descriptive only and stays out of titles: for the same county it read 4 days against Arkansas \
alone and 21 against Oklahoma alone.

*Split-sample holdout.* The record is split by year: 2000 for tornadoes, the median year of the \
county's storm days otherwise. The departure window and its sign are chosen on the first half \
alone. On the second half alone, the sign of (county - neighbours) at the first-half peak day \
must agree, and a permutation test with half the first pass's relabellings on the second half \
must give p < 0.1; the high-resolution second pass re-measures the full-sample p only and never \
the holdout, which needs no resolution past 0.1, so a finding's two counts differ and the \
evidence records both. Both are needed for 'confirmed'. 'unconfirmed' carries the reason: 'too \
few events' when either half has fewer than 10 storm days on the county or the neighbour side, \
else 'sign' or 'p'. Sign agreement alone was rejected: it confirms pure noise about half the time.

*Titles.* A test whose within-run q is at most 0.05 is titled from the tested feature, the \
departure window: 'more (or fewer) storm days than its neighbours from Mar 20 to Apr 18'. Every \
other test is titled 'calendar not separable from its neighbours', which is what failing to \
reject means; it is not a claim that the two calendars agree, and a q of 0.06 says almost \
nothing either way. Baseline wording names the rule: 'its neighbours within 200 km' (or 300 km), \
or 'the rest of <states>' on fallback.

*Calendar finding.* One per county: distinct storm days per type and month, expressed as days \
per year over the years the loaded record covers for that type, beside the median neighbouring \
county's rate for the same month, so a county that is stormier than its neighbours shows up as \
well as one whose season sits elsewhere. That neighbour rate counts every in-era day of the \
neighbouring county, episodes it shares with the target included, because the question there is \
how often the neighbour is hit; the test above instead drops rows that also touch the target, so \
the two neighbour numbers in one report come from different sets of rows. The rate also uses the \
tightest ring that holds any county, which for a type that fell back to a wider baseline is not \
the set that type was tested against. Types with fewer than 5 storm days are omitted, and \
each calendar names the reporting-definition changes that touch its own types: only tornado, \
hail and wind exist before the 1996 schema, and the severe-hail threshold rose from 0.75 to 1 \
inch in January 2010, so counts across either date are definitions changing, not weather.

*Caveats.* Reporting artifacts stop at county and NWS office boundaries; a real signal is \
spatially coherent, so check the neighbouring counties and the WFO before believing a finding. \
Storm report counts rose severalfold after about 1990 with radar, spotters and population; this \
test compares calendar shapes within an era and never trends counts.
"""

# One expression shared by every query, so the county sample, the baseline and
# the calendar agree on what "in-era" means.
_ERA_SQL = (
    "((e.event_type = 'Tornado' AND e.tor_f_scale IN ({scales})) "
    "OR (e.event_type <> 'Tornado' AND year(e.begin_ts) >= {start}))"
).format(scales=", ".join(f"'{s}'" for s in RATED_TORNADO), start=MODERN_START)
_IN_ERA = f"e.source = '{SOURCE}' AND e.begin_ts IS NOT NULL AND {_ERA_SQL}"
_JOIN = (
    "FROM events e JOIN event_counties ec ON ec.source = e.source AND ec.source_id = e.source_id"
)

_COUNTY_CALENDAR_SQL = f"""
SELECT e.event_type, month(e.begin_ts), count(*), count(DISTINCT CAST(e.begin_ts AS DATE)),
       sum(CASE WHEN e.cz_type = 'Z' THEN 1 ELSE 0 END),
       min(year(e.begin_ts)), max(year(e.begin_ts))
{_JOIN}
WHERE {_IN_ERA} AND ec.county_fips = ?
GROUP BY 1, 2
"""
_COUNTY_DAYS_SQL = f"""
SELECT DISTINCT e.event_type AS t, CAST(e.begin_ts AS DATE) AS d
{_JOIN}
WHERE {_IN_ERA} AND ec.county_fips = ? AND e.event_type IN ({{types}})
"""
_BASELINE_DAYS_SQL = f"""
SELECT DISTINCT e.event_type AS t, ec.county_fips AS f, CAST(e.begin_ts AS DATE) AS d
{_JOIN}
WHERE {_IN_ERA} AND e.event_type IN ({{types}}) AND ec.county_fips IN ({{fips}})
  AND NOT EXISTS (
      SELECT 1 FROM event_counties x
      WHERE x.source = e.source AND x.source_id = e.source_id AND x.county_fips = ?)
"""
_NEIGHBOUR_MONTHS_SQL = f"""
SELECT e.event_type, ec.county_fips, month(e.begin_ts), count(DISTINCT CAST(e.begin_ts AS DATE))
{_JOIN}
WHERE {_IN_ERA} AND ec.county_fips IN ({{fips}}) AND e.event_type IN ({{types}})
GROUP BY 1, 2, 3
"""
_SPAN_SQL = f"""
SELECT e.event_type, min(year(e.begin_ts)), max(year(e.begin_ts))
FROM events e
WHERE {_IN_ERA} AND e.state IN ({{states}})
GROUP BY 1
"""
_RING_SQL = """
SELECT county_fips,
       2 * 6371.0 * asin(sqrt(pow(sin(radians(lat - ?) / 2), 2)
           + cos(radians(?)) * cos(radians(lat)) * pow(sin(radians(lon - ?) / 2), 2))) AS km
FROM counties
WHERE state IN ({states}) AND county_fips <> ?
"""
_STATE_COUNTIES_SQL = (
    "SELECT county_fips FROM counties WHERE state IN ({states}) AND county_fips <> ?"
)


def era_label(event_type: str) -> str:
    """The era one type is tested on, as a short label for evidence and detail."""
    if event_type == "Tornado":
        return "F1/EF1+ tornadoes, all years"
    return f"{MODERN_START} onward"


def doy365(dates: np.ndarray) -> np.ndarray:
    """Day of year on a fixed 365-day grid, 1..365.

    Feb 29 maps to 59 and every later day of a leap year shifts back one, so
    Mar 1 is always 60 and Dec 31 always 365. Without this a leap year puts
    every summer storm one grid cell late.
    """
    d = np.asarray(dates, dtype="datetime64[D]")
    years = d.astype("datetime64[Y]")
    doy = (d - years).astype(np.int64) + 1
    y = years.astype(np.int64) + 1970
    leap = (y % 4 == 0) & ((y % 100 != 0) | (y % 400 == 0))
    return np.where(leap & (doy >= 60), doy - 1, doy)


def years_of(dates: np.ndarray) -> np.ndarray:
    return np.asarray(dates, dtype="datetime64[D]").astype("datetime64[Y]").astype(np.int64) + 1970


def months_of(dates: np.ndarray) -> np.ndarray:
    """Month 1..12 of each date."""
    d = np.asarray(dates, dtype="datetime64[D]")
    return (d.astype("datetime64[M]") - d.astype("datetime64[Y]")).astype(np.int64) + 1


def kernel_matrix(bandwidth_days: float, n: int = GRID) -> np.ndarray:
    """n x n circular gaussian kernel.

    Row i is the mass one event on grid day i spreads over the year, wrapped by
    summing the shifts -n, 0, +n (enough for sd << n) and normalised to sum 1,
    so counts @ K / counts.sum() is already a probability mass over the grid.
    Built once per run: a density is then a bincount and one matrix product.
    """
    i = np.arange(n)
    delta = (i[None, :] - i[:, None]).astype(float)
    k = np.zeros((n, n))
    for shift in (-n, 0, n):
        k += np.exp(-0.5 * ((delta + shift) / bandwidth_days) ** 2)
    return k / k.sum(axis=1, keepdims=True)


def density(doys: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    counts = np.bincount(np.asarray(doys) - 1, minlength=kernel.shape[0]).astype(float)
    return (counts @ kernel) / counts.sum()


def tv_distance(f_a: np.ndarray, f_b: np.ndarray) -> float:
    """Total variation distance between two probability masses, in [0, 1]."""
    return 0.5 * float(np.abs(np.asarray(f_a) - np.asarray(f_b)).sum())


def circular_days(a: int, b: int, n: int = GRID) -> int:
    """Signed shortest distance a - b around a year of n days, in (-n/2, n/2]."""
    d = (int(a) - int(b)) % n
    return d - n if d > n // 2 else d


def doy_label(doy: int) -> str:
    """'May 5' for grid day 125, using a non-leap year so the grid matches the calendar."""
    d = date(2001, 1, 1) + timedelta(days=int(doy) - 1)
    return f"{d:%b} {d.day}"


def episode_ids(
    dates: np.ndarray,
    groups: np.ndarray | None = None,
    *,
    gap_days: int = EPISODE_GAP_DAYS,
) -> np.ndarray:
    """Episode label per row: within one group, days at most gap_days apart are
    one spell. Labels are 0..n_episodes-1 in the caller's row order.

    `groups` is the county each (county, day) pair belongs to. It matters: the
    baseline pools forty counties onto the same outbreak dates, and treating
    that as one series would merge a whole spring into one episode.
    """
    d = np.asarray(dates, dtype="datetime64[D]").astype(np.int64)
    if d.size == 0:
        return np.zeros(0, dtype=np.int64)
    if groups is None:
        g = np.zeros(d.size, dtype=np.int64)
    else:
        g = np.unique(np.asarray(groups), return_inverse=True)[1].astype(np.int64).ravel()
    order = np.lexsort((d, g))
    ds, gs = d[order], g[order]
    start = np.empty(d.size, dtype=bool)
    start[0] = True
    start[1:] = (gs[1:] != gs[:-1]) | ((ds[1:] - ds[:-1]) > gap_days)
    out = np.empty(d.size, dtype=np.int64)
    out[order] = np.cumsum(start) - 1
    return out


def _pooled_labels(county_blocks: np.ndarray, baseline_blocks: np.ndarray) -> np.ndarray:
    """One 0..B-1 label space over both samples, compacted so unused labels
    (a holdout half sees only part of each side's episodes) cost nothing."""
    ci = np.unique(np.asarray(county_blocks), return_inverse=True)[1].astype(np.int64).ravel()
    bi = np.unique(np.asarray(baseline_blocks), return_inverse=True)[1].astype(np.int64).ravel()
    offset = int(ci.max()) + 1 if ci.size else 0
    return np.concatenate([ci, bi + offset])


def _block_draw_counts(
    lab: np.ndarray,
    doys: np.ndarray,
    n_c: int,
    n_grid: int,
    size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """(size x n_grid) per-day counts of `size` block relabellings.

    Each draw shuffles the pooled episodes and hands them to the county label
    in that order while they fit inside the county's own day budget, then tops
    the budget up: first from spare single-day episodes, and when the pool has
    none left, from the leading days of a spare spell. Only the last day or two
    of a draw is constrained that way, so multi-day spells are drawn
    essentially uniformly, and every draw holds exactly the county's number of
    storm days. That last fallback is not decoration: on the real Van Buren
    selection 0.4 percent of relabellings ran out of spare singletons, and a
    pool whose spells are all long (a baseline whose episodes were not grouped
    per county, say) can empty a draw altogether, whereupon cc.sum() is 0, the
    density is 0/0, and the relabelling drops out of the exceedance count
    silently and anti-conservatively.

    Only the first n_c episodes of the shuffle are ever needed, since every
    episode holds at least one day, and drawing that prefix rather than
    permuting all of them is most of what makes this affordable: 139 us a draw
    against 401 for a 3,300-episode pool. The days of the chosen episodes are
    gathered by offset out of a block-sorted copy rather than by masking the
    whole pooled sample, which is the rest of it.
    """
    n_blocks = int(lab.max()) + 1 if lab.size else 0
    out = np.zeros((size, n_grid), dtype=float)
    if n_blocks == 0:
        return out
    order = np.argsort(lab, kind="stable")
    lab_s, doy_s = lab[order], doys[order]
    sizes = np.bincount(lab_s, minlength=n_blocks)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    singleton = sizes == 1
    k_max = min(n_blocks, n_c)
    for i in range(size):
        # replace=False keeps the default shuffle=True: the ORDER has to be
        # random too, not just the set, or the prefix is not a random prefix.
        pick = rng.choice(n_blocks, size=k_max, replace=False)
        s = sizes[pick]
        cs = np.cumsum(s)
        k = int(np.searchsorted(cs, n_c, side="right"))
        short = n_c - (int(cs[k - 1]) if k else 0)
        take, ts = pick[:k], s[:k]
        if short > 0:
            spare = pick[k:]
            extra = spare[singleton[spare]][:short]
            take = np.concatenate([take, extra])
            ts = np.concatenate([ts, np.ones(extra.size, dtype=ts.dtype)])
            short -= int(extra.size)
            if short > 0:
                # No spare singleton left to close the budget. Take the
                # leading days of the next spare spells instead. The spares
                # always hold enough days (the pool is the county's days plus
                # the baseline's, and only n_c blocks were drawn from it), so
                # this branch always finishes; without it the draw is either
                # short of the county's size or -- when every spell is longer
                # than the whole budget -- empty, and an empty draw divides by
                # zero downstream and vanishes from the exceedance count.
                rest = spare[~singleton[spare]]
                need = int(np.searchsorted(np.cumsum(sizes[rest]), short, side="left")) + 1
                rest, rs = rest[:need], sizes[rest[:need]].copy()
                rs[-1] -= int(rs.sum()) - short
                take = np.concatenate([take, rest])
                ts = np.concatenate([ts, rs.astype(ts.dtype)])
        if ts.size == 0:
            continue
        ends = np.cumsum(ts)
        idx = np.repeat(starts[take] - (ends - ts), ts) + np.arange(int(ends[-1]))
        out[i] = np.bincount(doy_s[idx] - 1, minlength=n_grid)
    return out


def permutation_test(
    county: np.ndarray,
    baseline: np.ndarray,
    kernel: np.ndarray,
    *,
    n_perm: int,
    rng: np.random.Generator,
    county_blocks: np.ndarray | None = None,
    baseline_blocks: np.ndarray | None = None,
    batch: int = 4096,
) -> tuple[float, float, float]:
    """(TV, D, p) with p from a label permutation on TV.

    The pooled sample is relabelled n_perm times keeping the county's size; p
    carries the +1 correction so it is never 0.

    The exchangeable unit is the EPISODE when block labels are given: storm
    days arrive in spells, so relabelling single days draws a null whose
    densities are smoother than any real county's and the test rejects a true
    null at a rate that tracks the clustering (0.028 to 0.108 as a simulated
    county goes from 1.06 to 1.27 days per 3-day episode) instead of the
    nominal 0.05. Whole blocks are dealt to the county label until its day
    budget is full, which holds that rate at 0.020 to 0.025 over the same
    range: conservative, and no longer a function of the dependence.

    With no blocks every day is its own unit, which is the plain label shuffle:
    TV and D then depend on the samples only through their per-grid-day counts
    and the county's count vector is exactly multivariate hypergeometric
    (colours = pooled counts per day, draw = county_n), so it is drawn directly
    at O(N) in C per relabelling with no (n_perm x N) array. Both paths finish
    with one (n_perm x 365) @ (365 x 365) product per batch.
    """
    n_c, n_b = int(county.size), int(baseline.size)
    n = kernel.shape[0]
    c = np.asarray(county, dtype=np.int64)
    b = np.asarray(baseline, dtype=np.int64)
    total = np.bincount(np.concatenate([c, b]) - 1, minlength=n)
    diff_obs = density(c, kernel) - density(b, kernel)
    tv_obs = 0.5 * float(np.abs(diff_obs).sum())
    d_obs = float(np.abs(diff_obs).max())
    if county_blocks is None or baseline_blocks is None:
        cc = rng.multivariate_hypergeometric(total, n_c, size=n_perm, method="count").astype(float)
        diff = (cc / n_c - (total - cc) / n_b) @ kernel
        exceed = int((0.5 * np.abs(diff).sum(axis=1) >= tv_obs - 1e-12).sum())
        return tv_obs, d_obs, (1 + exceed) / (n_perm + 1)
    lab = _pooled_labels(county_blocks, baseline_blocks)
    doys = np.concatenate([c, b])
    exceed = 0
    for start in range(0, n_perm, batch):
        cc = _block_draw_counts(lab, doys, n_c, n, min(batch, n_perm - start), rng)
        bb = total - cc
        diff = (cc / cc.sum(axis=1, keepdims=True) - bb / bb.sum(axis=1, keepdims=True)) @ kernel
        exceed += int((0.5 * np.abs(diff).sum(axis=1) >= tv_obs - 1e-12).sum())
    return tv_obs, d_obs, (1 + exceed) / (n_perm + 1)


def departure_window(diff: np.ndarray) -> dict[str, Any]:
    """The contiguous circular run around the largest |difference| where the
    difference keeps that sign and exceeds half its size.

    The sign is reported because a deficit is as much a departure as an
    excess: both densities sum to 1, so a county short of events in one window
    has them somewhere else, and the deficit may be the sharper feature.
    """
    n = diff.size
    pos, neg = int(diff.argmax()), int(diff.argmin())
    # Prefer the excess when excess and deficit tie to within rounding. A pure
    # shift of the season produces both with equal size; argmax over |diff|
    # then picks a side by floating-point noise, and the side differed between
    # Windows and Linux in CI.
    scale = max(abs(diff[pos]), abs(diff[neg]), 1e-300)
    if diff[pos] >= -diff[neg] - 1e-9 * scale:
        peak, sign = pos, 1
    else:
        peak, sign = neg, -1
    above = sign * diff > abs(diff[peak]) / 2
    lo = hi = peak
    while above[(lo - 1) % n] and hi - lo < n - 1:
        lo -= 1
    while above[(hi + 1) % n] and hi - lo < n - 1:
        hi += 1
    centre = int(round((lo + hi) / 2)) % n
    return {
        "peak_doy": peak + 1,
        "sign": "excess" if sign > 0 else "deficit",
        "begin_doy": lo % n + 1,
        "end_doy": hi % n + 1,
        "centre_doy": centre + 1,
        "width_days": hi - lo + 1,
        "begin": doy_label(lo % n + 1),
        "end": doy_label(hi % n + 1),
        "centre": doy_label(centre + 1),
    }


def holdout_check(
    c_doys: np.ndarray,
    c_years: np.ndarray,
    b_doys: np.ndarray,
    b_years: np.ndarray,
    kernel: np.ndarray,
    *,
    split_year: int,
    n_perm: int,
    rng: np.random.Generator,
    c_blocks: np.ndarray | None = None,
    b_blocks: np.ndarray | None = None,
) -> dict[str, Any]:
    """Split-sample holdout (see METHOD).

    The departure window and its sign come from the first half alone; the
    second half alone must agree in sign at that peak day AND reject at
    HOLDOUT_P on its own permutation test. The baseline is split by the same
    year so a reporting trend that both samples share cannot manufacture
    agreement.
    """
    cm, bm = c_years <= split_year, b_years <= split_year
    first: dict[str, Any] = {"county_n": int(cm.sum()), "baseline_n": int(bm.sum())}
    second: dict[str, Any] = {"county_n": int((~cm).sum()), "baseline_n": int((~bm).sum())}
    out: dict[str, Any] = {"rule": "split-sample", "split_year": int(split_year)}
    if min(first["county_n"], first["baseline_n"], second["county_n"], second["baseline_n"]) < (
        MIN_HALF
    ):
        first.update(window=None, sign=None)
        second.update(sign=None, p_value=None, tv_percent=None, n_perm=None)
        out.update(first=first, second=second, result="unconfirmed", reason="too few events")
        return out
    diff1 = density(c_doys[cm], kernel) - density(b_doys[bm], kernel)
    w1 = departure_window(diff1)
    idx = w1["peak_doy"] - 1
    diff2 = density(c_doys[~cm], kernel) - density(b_doys[~bm], kernel)
    sign2 = "excess" if diff2[idx] > 0 else ("deficit" if diff2[idx] < 0 else None)
    n2 = max(1, n_perm // 2)
    tv2, _d2, p2 = permutation_test(
        c_doys[~cm],
        b_doys[~bm],
        kernel,
        n_perm=n2,
        rng=rng,
        county_blocks=None if c_blocks is None else c_blocks[~cm],
        baseline_blocks=None if b_blocks is None else b_blocks[~bm],
    )
    first.update(window=w1, sign=w1["sign"])
    second.update(
        sign=sign2, p_value=round(float(p2), 6), tv_percent=round(100 * tv2, 2), n_perm=n2
    )
    sign_ok = sign2 == w1["sign"]
    ok = sign_ok and p2 < HOLDOUT_P
    out.update(
        first=first,
        second=second,
        result="confirmed" if ok else "unconfirmed",
        reason=None if ok else ("sign" if not sign_ok else "p"),
    )
    return out


def _digest(text: str) -> int:
    return int.from_bytes(hashlib.sha1(text.encode()).digest()[:4], "big")


def _rng(seed: int, fips: str, event_type: str) -> np.random.Generator:
    """One stream per (county, type) so adding a type does not reseed the others.

    county_fips is a VARCHAR and every other function here survives one it can
    neither parse nor name (_county_info falls back to the raw string, _ring to
    the state set). This was the one line that did not: int('05033') is 5033 but
    int() on anything else raised and took the whole scan down with it. Digits
    still enter the seed as their number, so p-values do not move.
    """
    n = int(fips) if fips.isdigit() else _digest(fips)
    return np.random.default_rng([int(seed), n, _digest(f"{fips}|{event_type}")])


def _monthly_pair(county: np.ndarray, baseline: np.ndarray) -> dict[str, list[int]]:
    """{'Jan': [county days, baseline county-days], ...}."""
    out = {}
    cc = np.bincount(months_of(county) - 1, minlength=12) if county.size else np.zeros(12, int)
    bc = np.bincount(months_of(baseline) - 1, minlength=12) if baseline.size else np.zeros(12, int)
    for m in range(12):
        out[calendar.month_abbr[m + 1]] = [int(cc[m]), int(bc[m])]
    return out


def compare_calendars(
    county_dates: np.ndarray,
    baseline_dates: np.ndarray,
    kernel: np.ndarray,
    *,
    event_type: str,
    n_perm: int,
    rng: np.random.Generator,
    baseline_groups: np.ndarray | None = None,
) -> dict[str, Any]:
    """Everything the finding reports about one (county, type) pair, as plain
    Python values ready for the evidence JSON. Dates are distinct storm days
    (county) and distinct county-days (baseline); baseline_groups is the county
    each baseline pair came from, and None means they all came from one."""
    c_doys, b_doys = doy365(county_dates), doy365(baseline_dates)
    c_years, b_years = years_of(county_dates), years_of(baseline_dates)
    c_blocks = episode_ids(county_dates)
    b_blocks = episode_ids(baseline_dates, baseline_groups)
    f_c, f_b = density(c_doys, kernel), density(b_doys, kernel)
    tv_obs, d_obs, p = permutation_test(
        c_doys,
        b_doys,
        kernel,
        n_perm=n_perm,
        rng=rng,
        county_blocks=c_blocks,
        baseline_blocks=b_blocks,
    )
    peak_c, peak_b = int(f_c.argmax()) + 1, int(f_b.argmax()) + 1
    window = departure_window(f_c - f_b)
    split = TORNADO_SPLIT_YEAR if event_type == "Tornado" else int(np.median(c_years))
    holdout = holdout_check(
        c_doys,
        c_years,
        b_doys,
        b_years,
        kernel,
        split_year=split,
        n_perm=n_perm,
        rng=rng,
        c_blocks=c_blocks,
        b_blocks=b_blocks,
    )
    return {
        "county_n": int(c_doys.size),
        "baseline_n": int(b_doys.size),
        "county_episodes": int(np.unique(c_blocks).size),
        "baseline_episodes": int(np.unique(b_blocks).size),
        "episode_gap_days": int(EPISODE_GAP_DAYS),
        "n_perm": int(n_perm),
        "p_at_floor": bool(p <= 1.0 / (n_perm + 1) + 1e-15),
        # TV in percent: the share of the county's storm days that would have
        # to move to another date to match the neighbours. The report reads
        # this key, 'baseline_label' and the per-type 'months' by name.
        "tv_percent": round(100 * tv_obs, 2),
        "D": round(d_obs, 6),
        "p_value": round(float(p), 8),
        "peak_doy_county": peak_c,
        "peak_doy_baseline": peak_b,
        "peak_county": doy_label(peak_c),
        "peak_baseline": doy_label(peak_b),
        "peak_shift_days": circular_days(peak_c, peak_b),
        "window": window,
        "monthly_counts": _monthly_pair(county_dates, baseline_dates),
        "years_county": [int(c_years.min()), int(c_years.max())],
        "years_baseline": [int(b_years.min()), int(b_years.max())],
        "holdout": holdout,
    }


# --- store access ---------------------------------------------------------------


def _placeholders(items: list[Any]) -> str:
    return ", ".join("?" * len(items))


def _county_info(con: duckdb.DuckDBPyConnection, fips: str, states: list[str]) -> dict[str, Any]:
    """Name, state and centroid. Falls back to the fips when the gazetteer row
    is missing so a scan never dies on a county it merely cannot name."""
    row = con.execute(
        "SELECT name, state, lat, lon FROM counties WHERE county_fips = ?", [fips]
    ).fetchone()
    if row is None:
        st = states[0] if states else "??"
        return {"fips": fips, "short": fips, "full": fips, "state": st, "lat": None, "lon": None}
    full, st, lat, lon = row
    # The gazetteer's own name in detail, not short + " County": Louisiana has
    # parishes, Alaska boroughs, Virginia independent cities.
    short = full[: -len(" County")] if full.endswith(" County") else full
    return {"fips": fips, "short": short, "full": full, "state": st, "lat": lat, "lon": lon}


def _ring(
    con: duckdb.DuckDBPyConnection, info: dict[str, Any], states: list[str]
) -> dict[str, float]:
    """{county_fips: km from the target centroid} for every other county of the
    loaded states; inf for all of them when the target has no gazetteer row,
    so only the state-set fallback can apply."""
    if not states:
        return {}
    ph = _placeholders(states)
    if info["lat"] is None:
        rows = con.execute(
            _STATE_COUNTIES_SQL.format(states=ph), [*states, info["fips"]]
        ).fetchall()
        return {r[0]: float("inf") for r in rows}
    rows = con.execute(
        _RING_SQL.format(states=ph), [info["lat"], info["lat"], info["lon"], *states, info["fips"]]
    ).fetchall()
    return {r[0]: float(r[1]) for r in rows}


def _county_calendar(con: duckdb.DuckDBPyConnection, fips: str) -> dict[str, dict[str, Any]]:
    """{type: {n_rows, n_days, n_zone, first, last, months[12] distinct days}} over
    in-era county events."""
    out: dict[str, dict[str, Any]] = {}
    for etype, month, n_rows, n_days, n_zone, first, last in con.execute(
        _COUNTY_CALENDAR_SQL, [fips]
    ).fetchall():
        rec = out.setdefault(
            etype,
            {
                "n_rows": 0,
                "n_days": 0,
                "n_zone": 0,
                "first": first,
                "last": last,
                "months": [0] * 12,
            },
        )
        rec["n_rows"] += int(n_rows)
        rec["n_days"] += int(n_days)
        rec["n_zone"] += int(n_zone or 0)
        rec["first"] = min(rec["first"], first)
        rec["last"] = max(rec["last"], last)
        rec["months"][int(month) - 1] += int(n_days)
    return out


def _fetch_days(
    con: duckdb.DuckDBPyConnection, sql: str, params: list[Any]
) -> dict[str, np.ndarray]:
    """Columns of one DISTINCT-days query as numpy arrays; 'd' as datetime64[D]."""
    cols = con.execute(sql, params).fetchnumpy()
    out = {k: np.asarray(v) for k, v in cols.items()}
    out["d"] = out["d"].astype("datetime64[D]")
    return out


def _county_days(
    con: duckdb.DuckDBPyConnection, fips: str, types: list[str]
) -> dict[str, np.ndarray]:
    if not types:
        return {}
    cols = _fetch_days(con, _COUNTY_DAYS_SQL.format(types=_placeholders(types)), [fips, *types])
    return {t: np.sort(cols["d"][cols["t"] == t]) for t in types}


def _baseline_days(
    con: duckdb.DuckDBPyConnection,
    fips: str,
    types: list[str],
    ring: dict[str, float],
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """{type: (km of each pair's county from the target, that county's fips,
    pair dates)} over every other county of the loaded states; the ring rule
    masks by km afterwards. The fips column is what the permutation groups
    days into episodes by: two counties hit on the same outbreak day are two
    episodes, not one."""
    if not types or not ring:
        return {}
    fips_list = list(ring)
    sql = _BASELINE_DAYS_SQL.format(types=_placeholders(types), fips=_placeholders(fips_list))
    cols = _fetch_days(con, sql, [*types, *fips_list, fips])
    km_all = np.array([ring.get(f, float("inf")) for f in cols["f"].tolist()], dtype=float)
    out = {}
    for t in types:
        m = cols["t"] == t
        order = np.argsort(cols["d"][m], kind="stable")
        out[t] = (km_all[m][order], cols["f"][m][order], cols["d"][m][order])
    return out


def choose_baseline(
    km: np.ndarray, ring: dict[str, float], min_baseline: int
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Mask of the candidate (county, day) pairs to keep under the first rule
    that reaches min_baseline days: 200 km ring, 300 km ring, whole state set.
    (None, meta of the last attempt) when none does."""
    meta: dict[str, Any] = {}
    for rule_km in (RING_KM, RING_KM_WIDE, None):
        if rule_km is None:
            mask = np.ones(km.size, dtype=bool)
            meta = {"rule": "states", "km": None, "n_counties": len(ring)}
        else:
            mask = km <= rule_km
            meta = {
                "rule": "ring",
                "km": rule_km,
                "n_counties": sum(1 for v in ring.values() if v <= rule_km),
            }
        meta["n_days"] = int(mask.sum())
        if meta["n_days"] >= min_baseline:
            return mask, meta
    return None, meta


def _calendar_ring(ring: dict[str, float]) -> dict[str, Any]:
    """The tightest non-empty ring for the calendar's neighbour rates."""
    for rule_km in (RING_KM, RING_KM_WIDE):
        fips = [f for f, km in ring.items() if km <= rule_km]
        if fips:
            return {"rule": "ring", "km": rule_km, "n_counties": len(fips), "fips": fips}
    return {"rule": "states", "km": None, "n_counties": len(ring), "fips": list(ring)}


def _spans(con: duckdb.DuckDBPyConnection, states: list[str]) -> dict[str, tuple[int, int]]:
    """{type: (first, last year)} of in-era events in the loaded states: the
    denominator for days-per-year rates, shared by county and neighbours."""
    if not states:
        return {}
    rows = con.execute(_SPAN_SQL.format(states=_placeholders(states)), states).fetchall()
    return {t: (int(a), int(b)) for t, a, b in rows}


def _span_years(etype: str, spans: dict[str, tuple[int, int]], rec: dict[str, Any]) -> int:
    first, last = spans.get(etype, (rec["first"], rec["last"]))
    return max(1, int(last) - int(first) + 1)


def _neighbour_rates(
    con: duckdb.DuckDBPyConnection,
    fips_list: list[str],
    types: list[str],
    spans: dict[str, tuple[int, int]],
    cal: dict[str, dict[str, Any]],
) -> dict[str, list[float]]:
    """{type: median over the ring counties of distinct days per year, per month}.
    Counties with no days of a type count as zeros; that is what 'the median
    neighbour' means."""
    if not fips_list or not types:
        return {t: [0.0] * 12 for t in types}
    sql = _NEIGHBOUR_MONTHS_SQL.format(fips=_placeholders(fips_list), types=_placeholders(types))
    idx = {f: i for i, f in enumerate(fips_list)}
    counts = {t: np.zeros((len(fips_list), 12)) for t in types}
    for t, f, m, n in con.execute(sql, [*fips_list, *types]).fetchall():
        counts[t][idx[f], int(m) - 1] = n
    out = {}
    for t in types:
        med = np.median(counts[t] / _span_years(t, spans, cal[t]), axis=0)
        out[t] = [round(float(v), 3) for v in med]
    return out


# --- findings -----------------------------------------------------------------------


def baseline_label(meta: dict[str, Any], states: list[str]) -> str:
    if meta["rule"] == "ring":
        return f"its neighbours within {meta['km']} km"
    return f"the rest of {', '.join(states)}" if states else "the loaded states"


def _title(info: dict[str, Any], etype: str, res: dict[str, Any], label: str, named: bool) -> str:
    if named:
        w = res["window"]
        word = "more" if w["sign"] == "excess" else "fewer"
        return (
            f"{etype} in {info['short']}, {info['state']}: {word} storm days than {label} "
            f"from {w['begin']} to {w['end']}"
        )
    # Not "calendar matches": failing to reject is not evidence of agreement,
    # and at q 0.06 the test has said almost nothing. The old wording asserted
    # the opposite of its own evidence on the two Arkansas findings whose p sat
    # at the permutation floor.
    return f"{etype} in {info['short']}, {info['state']}: calendar not separable from {label}"


def _test_finding(
    *,
    area: str,
    info: dict[str, Any],
    states: list[str],
    event_type: str,
    res: dict[str, Any],
    meta: dict[str, Any],
    zone_share: float,
    q_within_run: float,
    seed: int,
    bandwidth_days: float,
) -> Finding:
    label = baseline_label(meta, states)
    named = q_within_run <= TITLE_Q
    shift = res["peak_shift_days"]
    direction = "earlier" if shift < 0 else "later"
    w, h = res["window"], res["holdout"]
    if h["result"] == "confirmed":
        h_text = f"second half agrees in sign, p {h['second']['p_value']:.3f}: confirmed"
    elif h["reason"] == "too few events":
        h_text = "too few storm days in one half: unconfirmed"
    else:
        h_text = (
            f"second half {'disagrees' if h['reason'] == 'sign' else 'agrees'} in sign, "
            f"p {h['second']['p_value']:.3f}: unconfirmed ({h['reason']})"
        )
    # A p at the floor is a ceiling on the true p; printing it as an estimate
    # invites the reader to compare it with one that is not censored.
    p_text = (
        f"p <= {res['p_value']:.6f} (the permutation floor)"
        if res.get("p_at_floor")
        else f"p {res['p_value']:.4f}"
    )
    detail = (
        f"{res['county_n']} {event_type} days in {info['full']}, {info['state']} "
        f"({res['years_county'][0]}-{res['years_county'][1]}) in "
        f"{res['county_episodes']} episodes against {res['baseline_n']} "
        f"county-days in {meta['n_counties']} counties ({label}, "
        f"{res['years_baseline'][0]}-{res['years_baseline'][1]}); era {era_label(event_type)}. "
        f"TV {res['tv_percent']:.1f}% of days displaced (D {res['D']:.4f}), "
        f"{p_text} from {res['n_perm']} episode "
        f"relabellings; county peaks {res['peak_county']}, neighbours {res['peak_baseline']} "
        f"({abs(shift)} days {direction}, descriptive); largest departure a county {w['sign']} "
        f"from {w['begin']} to {w['end']}; split-sample holdout at {h['split_year']}: {h_text}."
    )
    evidence = {
        "name": info["full"],
        "state": info["state"],
        "event_type": event_type,
        "era": era_label(event_type),
        "baseline": meta,
        "baseline_label": label,
        "zone_share": round(zone_share, 3),
        "q_within_run": round(float(q_within_run), 6),
        "seed": int(seed),
        "bandwidth_days": float(bandwidth_days),
        **res,
    }
    return Finding(
        detector=DETECTOR,
        area=area,
        subject=info["fips"],
        title=_title(info, event_type, res, label, named),
        detail=detail,
        effect_size=res["tv_percent"],
        p_value=res["p_value"],
        begin_date=None,
        end_date=None,
        holdout=h["result"],
        evidence=evidence,
    )


def _definition_notes(cal: dict[str, dict[str, Any]], shown: list[str]) -> list[str]:
    """The two reporting-definition changes that shape these counts, added only
    when this county's own types are affected (CLAUDE.md).

    A count that changes because the definition changed is not weather, and the
    calendar table is where a reader meets the numbers.
    """
    out = []
    if any(t != "Tornado" for t in shown):
        out.append(
            f"Every type but Tornado is counted from {MODERN_START} on: Storm Events carries "
            f"only tornado, hail and wind before then, so a {MODERN_START} first year is the "
            "schema, not the first event."
        )
    hail = cal.get("Hail")
    if "Hail" in shown and hail and hail["first"] < 2010 <= hail["last"]:
        out.append(
            "Hail: the severe-hail threshold rose from 0.75 to 1 inch in January 2010, so hail "
            f"days over {hail['first']}-2009 and 2010-{hail['last']} count different storms."
        )
    return out


def _calendar_finding(
    *,
    area: str,
    info: dict[str, Any],
    cal: dict[str, dict[str, Any]],
    shown: list[str],
    status: dict[str, str],
    nb_ring: dict[str, Any],
    nb_rates: dict[str, list[float]],
    spans: dict[str, tuple[int, int]],
    notes: list[str],
    min_events: int,
    min_baseline: int,
) -> Finding:
    years = [
        min((r["first"] for r in cal.values()), default=None),
        max((r["last"] for r in cal.values()), default=None),
    ]
    total_days = sum(r["n_days"] for r in cal.values())
    span = f"{years[0]}-{years[1]}, {total_days} storm days" if total_days else "none"
    ring_text = (
        f"the median county within {nb_ring['km']} km ({nb_ring['n_counties']} counties)"
        if nb_ring["rule"] == "ring"
        else f"the median loaded county ({nb_ring['n_counties']} counties)"
    )
    lines = [
        f"**{info['full']}, {info['state']}: event calendar.** In-era events {span}; types "
        f"with fewer than {MIN_SHOWN} days omitted. Rates are distinct days per year over the "
        f"loaded span; neighbours = {ring_text}.",
        "",
        "| Type | days | years | days/yr | neighbours | peak month | status |",
        "|---|---:|---|---:|---:|---|---|",
    ]
    table: dict[str, dict[str, Any]] = {}
    for t in shown:
        rec = cal[t]
        n_years = _span_years(t, spans, rec)
        rate = [round(m / n_years, 3) for m in rec["months"]]
        nb = nb_rates.get(t, [0.0] * 12)
        peak_month = calendar.month_abbr[int(np.argmax(rec["months"])) + 1]
        zone = rec["n_zone"] * 2 > rec["n_rows"]
        lines.append(
            f"| {t} | {rec['n_days']} | {rec['first']}-{rec['last']} | {sum(rate):.2f} | "
            f"{sum(nb):.2f} | {peak_month} | {status[t]} |"
        )
        table[t] = {
            "n_days": rec["n_days"],
            "n_rows": rec["n_rows"],
            "years": [int(rec["first"]), int(rec["last"])],
            "rate_years": list(spans.get(t, (rec["first"], rec["last"]))),
            "months": [int(m) for m in rec["months"]],
            "county_days_per_year": rate,
            "neighbours_median_per_year": nb,
            "zone_type": zone,
            "zone_share": round(rec["n_zone"] / rec["n_rows"], 3) if rec["n_rows"] else 0.0,
            "status": status[t],
        }
    tested = [t for t in shown if status[t] == "tested"]
    if tested:
        lines += ["", f"Tested (>= {min_events} days): {', '.join(tested)}."]
    notes = notes + _definition_notes(cal, shown)
    if notes:
        lines += ["", "Notes:"] + [f"- {n}" for n in notes]
    return Finding(
        detector=DETECTOR,
        area=area,
        subject=info["fips"],
        title=f"{info['short']}, {info['state']}: event calendar",
        detail="\n".join(lines),
        holdout="n/a",
        evidence={
            "name": info["full"],
            "state": info["state"],
            "years_covered": years,
            "calendar": table,
            "neighbours": {k: v for k, v in nb_ring.items() if k != "fips"},
            "tested": tested,
            "zone_types": [t for t in shown if table[t]["zone_type"]],
            "notes": notes,
            "min_events": int(min_events),
            "min_baseline": int(min_baseline),
        },
    )


def refined_n_perm(m: int, n_perm: int, n_perm_max: int) -> int:
    """Relabellings the second pass needs so a lone test can reach TITLE_Q.

    j tests tied at the floor 1/(n_perm + 1) get q = m / ((n_perm + 1) * j)
    from BH, so at m = 216 and n_perm = 2000 the best a single test can do is
    0.108 and the best two tied tests can do is 0.054: the Arkansas run had
    exactly two, and both were titled as matches. FLOOR_HEADROOM puts the floor
    five times below the TITLE_Q / m a lone test needs. Capped, and never below
    the first pass, so a small family does not pay for a large one's problem.
    """
    if m <= 0:
        return n_perm
    want = math.ceil(FLOOR_HEADROOM * m / TITLE_Q)
    return max(int(n_perm), min(int(n_perm_max), want))


def refine_threshold(m: int, n_perm: int) -> float:
    """First-pass p at or below which a test is re-run at high resolution.

    A test can only be named at BH rank 1 when its p is at most TITLE_Q / m, so
    anything within REFINE_FACTOR of that is a candidate: at n_perm = 2000 and
    m = 216 that is nine exceedances or fewer, and nine exceedances in 2,000 is
    consistent with a true p under TITLE_Q / m. Everything above it is far
    enough from the gate that more relabellings cannot move its title. A test
    sitting on the first pass's own floor is a candidate whatever m is, or a
    family large enough to push TITLE_Q / m under that floor would refine
    nothing and the gate would be unreachable again for exactly the runs that
    need it most.
    """
    return max(REFINE_FACTOR * TITLE_Q / max(int(m), 1), 1.0 / (n_perm + 1))


def _refine(
    tests: list[dict[str, Any]],
    kernel: np.ndarray,
    *,
    n_perm: int,
    n_perm_max: int,
    seed: int,
) -> list[int]:
    """Re-run, at high resolution, the tests the p floor could be holding back.

    Mutates the candidates' res in place and returns their indices; the holdout
    is not re-run, since HOLDOUT_P is 0.1 and the first pass already resolves
    that by two orders of magnitude.
    """
    m = len(tests)
    high = refined_n_perm(m, n_perm, n_perm_max)
    if m == 0 or high <= n_perm:
        return []
    near = refine_threshold(m, n_perm)
    done = []
    for i, t in enumerate(tests):
        if t["res"]["p_value"] > near:
            continue
        res, etype = t["res"], t["event_type"]
        _tv, _d, p = permutation_test(
            t["county_doys"],
            t["baseline_doys"],
            kernel,
            n_perm=high,
            rng=_rng(seed, t["fips"], f"{etype}|refine"),
            county_blocks=t["county_blocks"],
            baseline_blocks=t["baseline_blocks"],
        )
        res["p_value"] = round(float(p), 8)
        res["n_perm"] = int(high)
        res["p_at_floor"] = bool(p <= 1.0 / (high + 1) + 1e-15)
        done.append(i)
    return done


def run(
    con: duckdb.DuckDBPyConnection,
    sel: Any,
    *,
    min_events: int = 30,
    min_baseline: int = 200,
    n_perm: int = 2000,
    n_perm_max: int = 100_000,
    bandwidth_days: float = 15,
    seed: int = 0,
) -> list[Finding]:
    """One calendar finding per county plus one tested finding per (county,
    type) with enough storm days on both sides. p_values are raw; the scan
    applies FDR (the within-run BH here decides wording only). sel is
    duck-typed: .counties, .states, .area.label.

    Two passes: every test at n_perm, then the handful whose p landed near the
    resolution the title gate needs re-run at refined_n_perm(). Without the
    second pass the family size alone can stop any single county being named.
    """
    area = sel.area.label
    states = list(dict.fromkeys(sel.states))
    kernel = kernel_matrix(bandwidth_days)
    spans = _spans(con, states)
    per_county: list[tuple[Finding, list[int]]] = []
    tests: list[dict[str, Any]] = []
    for fips in dict.fromkeys(sel.counties):
        info = _county_info(con, fips, states)
        cal = _county_calendar(con, fips)
        ring = _ring(con, info, states)
        shown = sorted(t for t, r in cal.items() if r["n_days"] >= MIN_SHOWN)
        status: dict[str, str] = {}
        notes: list[str] = []
        to_test: list[str] = []
        for t in shown:
            rec = cal[t]
            if rec["n_zone"] * 2 > rec["n_rows"]:
                status[t] = "zone bookkeeping rows, not onsets"
                if rec["n_days"] >= min_events:
                    notes.append(
                        f"{t}: {rec['n_days']} days, but {rec['n_zone']} of {rec['n_rows']} rows "
                        "are forecast-zone entries shared with the neighbours; not tested."
                    )
            elif rec["n_days"] < min_events:
                status[t] = f"fewer than {min_events} days"
            else:
                status[t] = "tested"
                to_test.append(t)
        county_days = _county_days(con, fips, to_test)
        base = _baseline_days(con, fips, to_test, ring)
        my_tests: list[int] = []
        for t in to_test:
            empty: tuple[np.ndarray, np.ndarray, np.ndarray] = (
                np.zeros(0),
                np.zeros(0, dtype=object),
                np.zeros(0, dtype="datetime64[D]"),
            )
            km, b_fips, dates = base.get(t, empty)
            mask, meta = choose_baseline(km, ring, min_baseline)
            if mask is None:
                status[t] = "baseline too small"
                notes.append(
                    f"{t}: {cal[t]['n_days']} county days but only {meta['n_days']} county-days "
                    f"in {baseline_label(meta, states)} (< {min_baseline}); not tested."
                )
                continue
            res = compare_calendars(
                county_days[t],
                dates[mask],
                kernel,
                event_type=t,
                n_perm=n_perm,
                rng=_rng(seed, fips, t),
                baseline_groups=b_fips[mask],
            )
            my_tests.append(len(tests))
            tests.append(
                {
                    "info": info,
                    "event_type": t,
                    "res": res,
                    "meta": meta,
                    "zone_share": cal[t]["n_zone"] / cal[t]["n_rows"],
                    # Kept for the second pass, because the alternative is
                    # re-querying the store per candidate. What is kept is the
                    # four int64 arrays the permutation actually needs, not the
                    # dates and the county-fips column they came from: DuckDB
                    # hands back fips as a numpy object array whose strings are
                    # a separate 46-byte object per row, so holding those for
                    # every test cost 33 MB of the Arkansas run's 38 and would
                    # be gigabytes nationwide. This form is 10 MB for the same
                    # run and saves the second pass recomputing them.
                    "fips": fips,
                    "county_doys": doy365(county_days[t]),
                    "baseline_doys": doy365(dates[mask]),
                    "county_blocks": episode_ids(county_days[t]),
                    "baseline_blocks": episode_ids(dates[mask], b_fips[mask]),
                }
            )
        nb_ring = _calendar_ring(ring)
        nb_rates = _neighbour_rates(con, nb_ring["fips"], shown, spans, cal)
        per_county.append(
            (
                _calendar_finding(
                    area=area,
                    info=info,
                    cal=cal,
                    shown=shown,
                    status=status,
                    nb_ring=nb_ring,
                    nb_rates=nb_rates,
                    spans=spans,
                    notes=notes,
                    min_events=min_events,
                    min_baseline=min_baseline,
                ),
                my_tests,
            )
        )
    _refine(tests, kernel, n_perm=n_perm, n_perm_max=n_perm_max, seed=seed)
    qs = benjamini_hochberg([t["res"]["p_value"] for t in tests])
    out: list[Finding] = []
    for cal_finding, idxs in per_county:
        out.append(cal_finding)
        for i in idxs:
            t = tests[i]
            out.append(
                _test_finding(
                    area=area,
                    info=t["info"],
                    states=states,
                    event_type=t["event_type"],
                    res=t["res"],
                    meta=t["meta"],
                    zone_share=t["zone_share"],
                    q_within_run=qs[i],
                    seed=seed,
                    bandwidth_days=bandwidth_days,
                )
            )
    return out
