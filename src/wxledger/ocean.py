"""Does any local series move with any ocean basin? -- the covariate engine.

Every other detector here reads land data against itself: a station against its
own past, a county against its neighbours. This one asks whether what happens
here tracks what the ocean is doing, and it enumerates its own questions rather
than answering one a person chose -- every local series the store can build,
against every named basin, at every plausible lag.

WHY THE SERIES ARE DETRENDED FIRST, which is the whole design.

Two warming series always co-trend. Arkansas nights are warming and so is the
Gulf of Mexico, so their correlation is near 1 and means nothing: it is one
fact about the century counted twice. Reporting that as a discovery would be
the most misleading thing this program could do, because it looks exactly like
a mechanism and is not one.

So both sides have their linear trend removed and the test is on what is left:
do the year-to-year DEPARTURES line up? That is a real question with a real
answer, and it is the one a mechanism would show up in. The shared trend is
still reported, as a description, with no p-value attached to it ever.

Linear only, not a high-pass, so that slow variability survives -- but it
survives imperfectly and the cost is worth stating rather than assuming.
Measured on a sine plus a line: a swing completing two or more cycles inside
the record keeps 92 per cent or more of its amplitude, and four cycles keeps
98. A swing whose period is about the record's whole length is the bad case,
because over part of its phase it IS very nearly a line: there it keeps as
little as 63 per cent. The Atlantic's multidecadal swing is roughly 60 to 70
years against records here of 66 to 84, which is exactly that bad case, so a
real AMO-shaped signal is damped by this detector and its correlation is a
floor, not an estimate. A swing shorter than about half the record is barely
touched.

The detrending is also what makes the null valid at all. An AAFT surrogate
preserves the power spectrum, and a monotone trend is not periodic, so
surrogates of a trending series carry big low-frequency swings but no trend:
the null would be too easy to beat and the test anti-conservative. That failure
has happened twice in this codebase already -- trend's bootstrap rejected a
true null at 0.101 against a nominal 0.05, sweep's at 0.106 -- and both times
it was a null that did not preserve what the data actually had. See
surrogate.py, which states the limit at its own door.

THE LAG SEARCH IS ABSORBED, NOT CORRECTED. For one basin there are eight
candidate predictors of a local year: each of the four seasons, in the same
year or the one before. Picking the best of eight and reporting its p would be
the oldest mistake in this file's subject. Instead the statistic IS the best of
the eight, and every surrogate draw is scored the same way, so the null already
knows how easy it is to win eight lotteries. scan.py absorbs its spatial search
the same way.

WHAT A FINDING HERE IS AND IS NOT. A correlation between detrended departures
is a statement that two things move together, nothing more. The ocean is not
randomised here; nothing is intervened on. A real basin link and a third thing
driving both look identical to this detector, and the Pacific drives an
enormous amount of both. Read a finding as "worth explaining", never as "the
ocean did this".
"""

from __future__ import annotations

import calendar
from typing import Any

import duckdb
import numpy as np

from wxledger import ersst, fdr, homogeneity, surrogate, trend
from wxledger.findings import Finding

DETECTOR = "ocean"

# Benjamini-Yekutieli, and the honest reason is that the dependence here cannot
# be argued either way rather than that it is known to be negative. Each test is
# ONE two-sided max-|r| statistic, so sign never enters a p-value and the
# both-tails argument sweep and tracks make does not apply. The basins overlap
# -- tropical_atlantic lies inside north_atlantic, the Caribbean box straddles
# the North Atlantic box's western edge, and every box lies inside global --
# and sea surface temperature is spatially coherent besides, which is positive
# dependence and would license BH on that axis alone. (An earlier version of
# this comment called the boxes nested, Caribbean inside tropical Atlantic;
# their coordinates say otherwise.) But the family also crosses local series that
# are related by construction and in opposite directions (frost days against
# mean daily low), and BH's PRDS condition has to hold across the WHOLE family,
# not one axis of it. BY costs power, measured in METHOD; it is the price of not
# asserting a dependence structure nobody has checked.
FDR = "by"

SEASONS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}
# Same year, or the season before the local year began. Eight candidates.
OFFSETS = (0, 1)
BASELINE = (1901, 2000)
MIN_OVERLAP = 40  # years of paired data before a correlation is worth a null
# The null is adaptive, in exactly sweep's pattern: every test gets N_SUR_START
# draws, and a test still beyond all but MIN_HITS of them is thrown away and
# redrawn four times larger, up to N_SUR_MAX. Redrawn, never topped up: the
# sample the p is finally computed on is then independent of the decision to
# draw it, so conditional on its size it is an ordinary Monte Carlo p, with none
# of the optimism of a test that keeps sampling until it likes the answer.
#
# Why it had to become adaptive. Seasonal series quadruple the family, and a
# LONE genuine link -- the realistic case, one real signal among many nulls --
# sits at rank 1, where BY needs p below 0.05 / (m * c(m)). At m = 96 that is
# 1.0e-4, under the 1.7e-4 floor of the 6,000 fixed draws this used before: no
# single real link could have been named, however strong it was.
N_SUR_START = 2_000
N_SUR_MAX = 512_000
MIN_HITS = 20
# Surrogates are drawn and scored this many at a time. Speed only, never a p:
# the draws are the same sequence at any block size (see _null_p). 64 measured
# fastest on a 146-year basin in isolation, 20 us a draw against 151 for the
# one-at-a-time loop it replaced (about 30 against 210 inside a real scan);
# blocks of 1,024 ran at 32, because the stack of candidate rows then outgrows
# the cache.
NULL_BATCH = 64

# A named link on one of these gets the day-night check beside it (_day_night).
DAY_NIGHT_BASES = ("tmin_mean", "tmax_mean")
# Far above any test's own seed, so the check never redraws a test's surrogates.
_DAY_NIGHT_SEED = 7_000_000

# Seasonal local series. Means and totals only: a season's threshold day-count
# is structurally zero in the wrong season (100 F days in winter, frost days in
# summer), carries no variance, and would only be dropped.
SEASONAL_BASE = ("prcp_total", "tmax_mean", "tmin_mean")
# Share of a season's days a station-season needs, matching trend's annual bars
# exactly (355 of 365 for precipitation, 330 of 365 for temperature).
SEASON_COVERAGE = {"PRCP": 355 / 365, "TMAX": 330 / 365, "TMIN": 330 / 365}
SEASON_WORD = {"DJF": "winter", "MAM": "spring", "JJA": "summer", "SON": "autumn"}
# How a basin is named in a published title. str.capitalize() would lowercase
# everything after the first letter, which is how a title came to read
# "Summer (jja) ... gulf of mexico".
REGION_NAME = {
    "global": "global",
    "gulf_of_mexico": "Gulf of Mexico",
    "caribbean": "Caribbean",
    "tropical_atlantic": "tropical Atlantic",
    "north_atlantic": "North Atlantic",
    "nino34": "Nino 3.4",
    "northeast_pacific": "northeast Pacific",
}
TITLE_Q = 0.05
SST_FIRST_YEAR = 1880  # before this ERSST is interpolation; see ersst.py
# Before about this year ERSST is filled by interpolation over sparse ship
# reports, so a finding whose window opens earlier says so (_early_sst_text).
ERSST_SPARSE_BEFORE = 1950

METHOD = """\
**What this asks.** For every series the area's stations can support, against
every named ocean basin, at every plausible lag: do the two move together? The
questions are enumerated rather than chosen, so the engine can find a link
nobody asked about -- and can report that there is none.

**The local side.** The same annual series `trend` builds (precipitation total,
mean daily high and low, 100 F days, frost days, 1-inch rain days), composited
across the area's stations on the balanced window `trend` picks by stations
times years -- and then restricted to the stations covering 90 per cent of that
window, by `trend`'s own filter. The restriction is not decoration: a window is
chosen by counting only stations that cover it, so compositing every station
that merely overlaps rebuilds the roster churn the window was picked to remove,
and does it in the one series the surrogate null never randomises, where it
cannot be paid for. Each station is standardized on that window before it joins,
or the composite follows whichever station is wettest rather than the weather.
A series needs at least three stations and 40 paired years. The station count
published with a finding is the panel's size, not the count in its best year.

Beside every annual series sit its four seasons: precipitation total and mean
daily high and low, averaged over December-February, March-May, June-August and
September-November. A winter is named for its January on land exactly as on the
ocean -- December 1999 belongs to DJF 2000 on both sides -- because if the two
ever disagreed, every winter candidate would align a year off and the lag would
read backwards while still looking plausible. Seasonal threshold day-counts are
left out: 100 F days in winter and frost days in summer are zero every year and
carry nothing. A season needs the same share of its days a year does (355 of 365
for precipitation, 330 of 365 for temperature), and a season in the current year
is never read as finished.

**The ocean side.** ERSST v5 monthly anomalies over the basin's box, averaged
by season, with December counted into the following year's winter. A season
missing a month is not a season and is dropped. The basins are geography, not
hypotheses: global, Gulf of Mexico, Caribbean, tropical Atlantic, North
Atlantic, Nino 3.4, northeast Pacific. The northeast Pacific was added on
2026-09-14, after a Washington scan, because it is the ocean on that state's own
coast and none of the other six touch it. Its edges are plain geography, fixed
from the ocean mask before any correlation with it was computed. A link between
it and a Pacific Northwest area is the least surprising thing it can report, and
weighs accordingly.

**Both sides are detrended first, and this is the design.** Two warming series
always co-trend; Arkansas nights and the Gulf of Mexico correlate at nearly one
for no reason other than that the century warmed. Testing that would be one
fact counted twice while looking exactly like a mechanism. So the linear trend
is removed from both and the test is on what remains -- whether the year-to-year
departures line up. The shared trend is still reported beside every finding, as
a description, and never carries a p-value. The local half of that description
is in station standard deviations per decade, not millimetres or degrees,
because the composite is a mean of z-scores; it is labelled as such, since
printed bare beside the ocean's degrees C it would read as degrees.

**What detrending costs.** Linear only, so slow variability survives, but not
untouched. Measured on a sine plus a line: a swing completing two or more
cycles inside the record keeps 92 per cent of its amplitude or more, and four
cycles keeps 98. A swing whose period is about the record's entire length keeps
as little as 63 per cent, because over part of its phase it is very nearly a
line. The Atlantic's multidecadal swing is roughly 60 to 70 years against
records here of 66 to 84, which is exactly that case -- so a real AMO-shaped
signal is damped, and a correlation reported for one is a floor rather than an
estimate. Each candidate is detrended over the window actually tested, not over
the index's full length; testing a detrended series against a still-trending
one measured 0.0708 [0.0576, 0.0868] against a nominal 0.05.

**The lag search is inside the statistic, not corrected afterwards.** A basin
offers eight candidate predictors of a local year: four seasons, in the same
year or the one before. The statistic IS the largest correlation among the
eight, and every surrogate draw is scored the same way, so the null already
knows how easy it is to win eight lotteries. Adding candidates therefore raises
the p attached to any fixed correlation rather than lowering it.

**The null.** The ocean is randomised, not the local series. One random Fourier
phase screen per draw, shared across the basin's four seasonal channels: shared
phases leave every cross-spectrum untouched, so the candidates stay exactly as
correlated with each other in the null as they are in the data, while their
alignment with the local series is destroyed. Randomising each channel
independently instead -- which also destroys the candidates' relationships with
each other, and so inflates a maximum taken over them -- put the mean p at 0.60
where a calibrated null gives 0.50.

**How many draws.** Adaptive, in `sweep`'s pattern. Every test gets 2,000, and a
test still beyond all but 20 of them has its whole sample discarded and redrawn
four times larger, up to 512,000. Discarded rather than topped up, so the sample
the p is finally computed on is independent of the decision to draw it. The
count is therefore not fixed, and is published on every finding. It had to
become adaptive when the seasons were added: at the fixed 6,000 draws used
before, a family of 96 could never name a single genuine link standing alone,
however strong it was, because BY's rank-1 bar sat below the p floor.

**Measured calibration.** 1,200 draws with no link planted, an ocean-like basin
(persistent, trending, multidecadal, its four seasons sharing most of their
variance) against an independently generated local series carrying its own
memory and its own trend, through the production null exactly (2,000 draws
escalating to 512,000): **72 rejections at p < 0.05, 0.0600 [0.0479, 0.0749]**,
mean p 0.4982. By the local series' lag-1 memory: 0.0400 at 0.0, 0.0600 at 0.3,
0.0700 at 0.6 and 0.0700 at 0.85. That rise is the honest
residual -- only the ocean side is randomised, so the local series' own memory
is not fully paid for, and against a strongly autocorrelated local series this
engine is mildly anti-conservative. The basin is not generated by phase
randomisation, or a null built the way the test randomises would be calibrated
by construction and prove nothing.

**Measured power, and what a silence means.** With a link planted, the share
found at p < 0.05: at a median observed correlation of 0.27, **0.217 [0.131,
0.336]**; at 0.34, **0.550 [0.425, 0.669]**; at 0.45, **0.850 [0.739, 0.919]**.
The power probe runs with escalation off, which cannot change any of those
answers: escalation only fires below p = 21/2001, where the p < 0.05 decision is
already made.
Real teleconnections live in exactly that band, so this engine will miss a
genuine one about half the time before multiplicity is charged at all. Read a
silence here as "not demonstrated", never as "not there".

**Multiple testing.** Benjamini-Yekutieli across the run's family. Not because
the dependence is known to be negative -- each test is one two-sided max-|r|
statistic, so sign never enters a p-value, and the basins overlap in a spatially
coherent ocean, which is positive dependence -- but because the family also
crosses local series
related in opposite directions by construction, and Benjamini-Hochberg's
condition has to hold across the whole family rather than one axis of it. BY is
the price of not asserting a dependence structure nobody has checked, and it
costs the power measured above.

A title names a direction only when the within-run q clears 0.05 AND the
family's p floor could have reached it. Two reachability figures are published,
because they answer different questions. The rank-m figure, every test at the
floor together, is c(m) times the floor for BY: it decides whether any finding
could have been named, and it gates the title. The rank-1 figure is m times
larger: it is whether a single genuine link standing alone among nulls could
have been, which is the realistic case -- and a family can pass the first while
failing the second. A finding that stays silent says every reason that applied,
and prints its own q when the bar was reachable; otherwise a row can carry a
small p under a heading saying no link was found, with nothing anywhere
reconciling them.

Adding the seasons roughly triples the family, and every test in it is paid for.
That cuts both ways. A signal carried by a season is diluted in an annual mean
and gains from being asked directly -- and several seasons carrying one signal
together is exactly what a step-up procedure rewards. A signal that is genuinely
annual now shares its correction with seasonal questions it did not need.

**Day and night, beside a named temperature link.** A link found in mean daily
lows alone reads as moisture holding nights warm, and it can as easily be one
warm air mass heating days and nights together, the lows scoring the higher r
only because they are quieter -- which is what one Oklahoma panel showed. So
beside every named link on a mean daily low or high, the stations that report
both are put on one panel over the same years, averaged in degrees rather than
standardized, and the lows, the highs and the day-night range between them are
each set against the same basin at the same lag, with a slope in degrees per
degree. Moisture narrows the range, one air mass leaves it where it was, and
drier, sunnier weather widens it. None of this enters the family or moves a q:
it is description, its lag is the one the search chose, and its p-values are
uncorrected. Where no such panel reaches 40 years, the finding says it cannot
tell the two apart.

**What a finding is not.** A correlation between detrended departures says two
things move together. Nothing is randomised in the world, so a real basin link
and a third thing driving both are identical to this engine -- and the Pacific
drives a great deal of both. Treat a finding as worth explaining, never as an
explanation.
"""


def _detrend(values: np.ndarray) -> np.ndarray:
    """Residuals after removing the least-squares line. Not a high-pass: a
    multidecadal swing survives this, and that is deliberate."""
    n = values.size
    x = np.arange(n, dtype=np.float64)
    slope, intercept = np.polyfit(x, values, 1)
    return values - (slope * x + intercept)


def _z(values: np.ndarray) -> np.ndarray | None:
    """Standardized, or None when there is nothing to standardize. The size
    guard is load-bearing: numpy returns NaN with a warning for an empty or
    one-element slice, and a NaN correlation would sort as a real one."""
    if values.size < 2:
        return None
    sd = float(values.std())
    if not np.isfinite(sd) or sd <= 0:
        return None
    return (values - values.mean()) / sd


def seasonal_index(
    con: duckdb.DuckDBPyConnection, region: str, *, baseline: tuple[int, int] = BASELINE
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """region -> {season: (years, mean anomaly)}.

    A DJF year is named for its January: December 1949 belongs to DJF 1950,
    the convention every seasonal index uses, because a winter that straddles
    New Year is one winter and splitting it at the calendar boundary would put
    half of each event in a different row.
    """
    frame = ersst.regional_series(con, region, baseline=baseline)
    yr = np.asarray(frame["year"], dtype=np.int64)
    mo = np.asarray(frame["month"], dtype=np.int64)
    an = np.asarray(frame["anomaly_c"], dtype=np.float64)
    # December belongs to the following year's winter.
    season_year = np.where(mo == 12, yr + 1, yr)
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, months in SEASONS.items():
        sel = np.isin(mo, months)
        years = season_year[sel]
        vals = an[sel]
        uniq = np.unique(years)
        # Only complete seasons: a DJF missing its December is not a winter.
        means, keep = [], []
        for y in uniq:
            v = vals[years == y]
            if v.size == len(months) and y >= SST_FIRST_YEAR:
                means.append(float(v.mean()))
                keep.append(int(y))
        if keep:
            out[name] = (np.asarray(keep, dtype=np.int64), np.asarray(means, dtype=np.float64))
    return out


def _row_detrend(mat: np.ndarray) -> np.ndarray:
    """Remove each row's least-squares line, over the row's OWN span.

    Load-bearing, and the reason is easy to miss. The basin's channels are
    detrended over the index's whole length, 1880 on; a local composite covers
    something like 1942-2025. Cutting a detrended 1880-2026 channel down to
    1942-2025 leaves a piece that still trends across the window actually being
    tested, while the local series has had its trend removed over exactly that
    window. Testing a de-trended series against a still-trending one is not the
    design, and it measured as a false-positive rate of 0.071 against a nominal
    0.05, worsening as the local series' memory lengthened.

    Rows run along the LAST axis, so a (draws, candidates, years) stack is
    detrended exactly as each of its (candidates, years) slices would be.
    """
    n = mat.shape[-1]
    xc = np.arange(n, dtype=np.float64)
    xc -= xc.mean()
    centred = mat - mat.mean(axis=-1, keepdims=True)
    slope = (centred @ xc) / float(xc @ xc)
    return centred - slope[..., None] * xc


def _row_z(mat: np.ndarray) -> np.ndarray:
    """Standardize each row, rows along the last axis. A row with no spread
    becomes zeros, never NaN: a NaN correlation would sort as the largest and
    win the maximum."""
    mu = mat.mean(axis=-1, keepdims=True)
    sd = mat.std(axis=-1, keepdims=True)
    bad = ~np.isfinite(sd) | (sd <= 0)
    out = (mat - mu) / np.where(bad, 1.0, sd)
    out[bad[..., 0]] = 0.0
    return out


class Candidates:
    """The lag candidates for one basin against one local series, held as the
    ocean's own seasonal CHANNELS plus the indices that cut them into
    candidates.

    Kept in this shape, rather than as eight finished arrays, so a surrogate
    can be drawn once for the whole basin and then cut the same way. That is
    what preserves the candidates' relationships with each other -- see
    surrogate.phase_randomize on why independent draws per candidate inflate a
    maximum, and by how much.
    """

    __slots__ = ("channels", "raw", "take", "chan_of", "labels", "local_keep")

    def __init__(self, channels, raw, take, chan_of, labels, local_keep):
        self.channels = channels  # (n_season, n_index_years), detrended
        self.raw = raw  # the same, undetrended, for the co-trend description
        self.take = take  # (n_candidate, n_local_years) index into the year axis
        self.chan_of = chan_of  # (n_candidate,) which season each uses
        self.labels = labels
        self.local_keep = local_keep  # which local years the basin can cover

    def cut(self, channels: np.ndarray) -> np.ndarray:
        """(..., n_candidate, n_local_years) from a (..., n_season,
        n_index_years) set; any leading axes, such as a block of surrogate
        draws, are carried through."""
        return channels[..., self.chan_of[:, None], self.take]

    def only(self, j: int) -> Candidates:
        """Candidate j alone. The basin's channels are kept whole, so a
        surrogate of it is drawn exactly as for the full set."""
        return Candidates(
            self.channels,
            self.raw,
            self.take[j : j + 1],
            self.chan_of[j : j + 1],
            [self.labels[j]],
            self.local_keep,
        )


def build_candidates(
    index: dict[str, tuple[np.ndarray, np.ndarray]], local_years: np.ndarray
) -> Candidates | None:
    """The basin's seasons on one common year grid, cut into every (season,
    offset) candidate, with the local years trimmed to what the basin covers.

    Two rules earn their place here. The seasons share ONE year grid, because a
    surrogate has to be a rectangle for its phase screen to be shared. And the
    LOCAL years are trimmed rather than candidates being dropped: a single
    local year the index cannot reach would otherwise delete every candidate
    that needs it, which silently emptied the whole detector when a December
    at the start of the record put winter one year behind the other seasons.
    Trimming also keeps the eight candidates on identical years, without which
    a maximum over them compares different spans.
    """
    seasons = sorted(index)
    if not seasons:
        return None
    common: set[int] | None = None
    for s in seasons:
        ys = set(index[s][0].tolist())
        common = ys if common is None else (common & ys)
    years_idx = np.array(sorted(common or ()), dtype=np.int64)
    if years_idx.size < MIN_OVERLAP:
        return None
    # Membership, not bounds. The index's years need not be contiguous -- a
    # year short of a month loses its season entirely (seasonal_index), and a
    # partially published year leaves an interior hole -- so a range test would
    # admit a local year whose shifted partner is missing and then raise
    # KeyError below, killing the detector for the whole area.
    pos = {int(y): i for i, y in enumerate(years_idx)}
    keep = np.array(
        [all((int(y) - off) in pos for off in OFFSETS) for y in local_years], dtype=bool
    )
    if int(keep.sum()) < MIN_OVERLAP:
        return None
    used = local_years[keep]
    raw = np.empty((len(seasons), years_idx.size), dtype=np.float64)
    for k, s in enumerate(seasons):
        ys, vs = index[s]
        lookup = dict(zip(ys.tolist(), vs.tolist(), strict=True))
        raw[k] = [lookup[int(y)] for y in years_idx]
    channels = np.vstack([_detrend(row) for row in raw])
    take, chan_of, labels = [], [], []
    for k, s in enumerate(seasons):
        for off in OFFSETS:
            take.append(np.array([pos[int(y) - off] for y in used], dtype=np.int64))
            chan_of.append(k)
            labels.append(f"{s} {'same year' if off == 0 else 'previous year'}")
    if len(labels) < 2:
        return None
    return Candidates(
        channels, raw, np.vstack(take), np.array(chan_of, dtype=np.int64), labels, keep
    )


def _best_lag(local_z: np.ndarray, cand: Candidates) -> tuple[float, int]:
    """(the signed correlation with the largest magnitude, its candidate index).

    The MAXIMUM over the candidates is the statistic, not the pick of them --
    the null below scores every surrogate draw the same way, so the search is
    paid for rather than hidden.
    """
    r = _row_z(_row_detrend(cand.cut(cand.channels))) @ local_z / local_z.size
    j = int(np.argmax(np.abs(r)))
    return float(r[j]), j


def _null_p(
    local_z: np.ndarray,
    cand: Candidates,
    observed: float,
    *,
    n_start: int,
    seed: int,
    n_max: int | None = None,
    min_hits: int = MIN_HITS,
    direction: int = 0,
) -> tuple[float, int]:
    """(p, the draw count that p was computed on). The OCEAN is randomised,
    not the local series: the null being rejected is "this basin's departures
    are unrelated to this place's", and randomising the side whose structure is
    better understood keeps the local series' own oddities out.

    direction 0 is two-sided, the largest |r| over the candidates, which is
    what every question this engine enumerates for itself gets. +1 or -1 is
    one-sided, the largest r in that direction, and exists for one case only:
    a question whose sign was stated before its data were seen (stated.py).
    Choosing the side after looking would halve a p for nothing.

    One phase screen per draw, shared across the basin's seasons, then cut into
    candidates exactly as the observation was -- so every draw is scored by the
    same best-of-eight, and the eight stay as correlated with each other in the
    null as they are in the data.

    Adaptive, in sweep's pattern: n_start draws, and while fewer than min_hits
    of them reach the observed statistic the whole sample is DISCARDED and
    redrawn four times larger, up to n_max. Discarding rather than topping up is
    what keeps the p honest -- the final sample is independent of the decision
    to draw it. The generator is not reset between passes, so each redraw is a
    fresh sample. n_max None means a fixed-size null of n_start.

    Drawn and scored NULL_BATCH at a time, which changes the speed and not the
    answer: phase_randomize_ensemble hands out the same surrogates in the same
    order however they are blocked, so every p is the one the one-draw-at-a-time
    loop returned -- the loop behind every p in the ledger before 2026-09-23,
    and behind the calibration METHOD quotes. test_the_batched_null_is_the_per_draw_null
    holds a copy of that loop and pins it.
    """
    if direction not in (-1, 0, 1):
        raise ValueError(f"direction must be -1, 0 or +1, not {direction!r}")
    cap = n_start if n_max is None else max(n_max, n_start)
    rng = np.random.default_rng(seed)
    n = local_z.size
    target = abs(observed) if direction == 0 else direction * observed
    size = n_start
    while True:
        hits = 0
        for start in range(0, size, NULL_BATCH):
            sur = surrogate.phase_randomize_ensemble(
                cand.channels, min(NULL_BATCH, size - start), rng
            )
            r = _row_z(_row_detrend(cand.cut(sur))) @ local_z / n
            stat = np.abs(r) if direction == 0 else direction * r
            hits += int(np.count_nonzero(stat.max(axis=-1) >= target))
        if hits >= min_hits or size >= cap:
            return (1 + hits) / (size + 1), size
        size = min(cap, size * 4)


def _reachable(m: int, n_max: int) -> dict[str, float | bool]:
    """Two reachability figures, at the finest p floor any test could reach.

    q_best is the rank-m case and gates naming: could ANY finding in this
    family have cleared the bar. q_lone is the rank-1 case: could a single
    genuine link standing alone among m nulls have cleared it. They differ by a
    factor of m, and it is the second that decides whether a real, isolated
    signal can ever be named -- a family can pass the first and fail the
    second, and then "reachable" is true in a way that helps nobody.

    seasonality once carried a title gate that arithmetic made impossible: at
    2000 draws the p floor over 216 tests capped the best attainable q at
    0.054, so no finding could ever be named, and a real one stayed hidden for
    weeks. Every engine that gates on a q now states this instead of assuming.

    Which figure is which matters. BH and BY minimise m * p_(j) / j over ranks
    j; the minimum is at j = m -- every test at the floor together -- giving
    c(m) * floor for BY. That is q_best, and the only honest basis for "no
    finding could have been significant". floor_factor is the rank-1 case, m
    times larger, and it is q_lone. Gating on the rank-1 figure printed that
    sentence over runs whose own q-values sat below the bar; reporting only the
    rank-m figure would hide that a lone real signal may be unnameable.
    """
    floor = 1.0 / (n_max + 1)
    best = floor * fdr.best_case_floor_factor(m, FDR)
    lone = floor * fdr.floor_factor(m, FDR)
    return {
        "p_floor": floor,
        "q_best": best,
        "q_lone": lone,
        "reachable": best <= TITLE_Q,
        "lone_reachable": lone <= TITLE_Q,
    }


def _co_trend(local: np.ndarray, index: np.ndarray) -> dict[str, float]:
    """The shared trend, described and never tested. Two warming series
    co-trend by construction; a p-value here would be theatre.

    The local composite is a mean of per-station z-scores, so its slope is in
    STATION STANDARD DEVIATIONS per decade and not in mm or degrees. The key
    says so, because printed unlabelled beside the ocean's degrees C it reads
    as degrees and overstates the local warming by whatever the station spread
    happens to be.
    """
    n = local.size
    x = np.arange(n, dtype=np.float64)
    return {
        "local_slope_sd_per_decade": float(np.polyfit(x, local, 1)[0] * 10),
        "index_slope_c_per_decade": float(np.polyfit(x, index, 1)[0] * 10),
    }


# ------------------------------------------------------------- the local side


def _season_days(season: str, season_year: int) -> int:
    """Days in one named season. DJF spans December of the year before, and
    carries February 29 when its season_year is a leap year."""
    if season == "DJF":
        return 31 + 31 + (29 if calendar.isleap(season_year) else 28)
    return {"MAM": 92, "JJA": 92, "SON": 91}[season]


def _seasonal(
    con: duckdb.DuckDBPyConnection, station_id: str, element: str, *, current_year: int
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Every seasonal series of one element for one station:
    name -> (season_years, values), complete seasons only.

    A DJF is named for its January -- December 1999 belongs to DJF 2000 --
    EXACTLY as seasonal_index names the ocean's. If the two conventions ever
    disagree, every winter candidate is aligned a year off: the lag reads
    backwards and the output still looks perfectly plausible. Seasons in the
    current year or later are dropped, as trend drops the current year, so a
    season still in progress is never read as a finished one. daily_obs has no
    primary key, so a duplicated date is averaged first, as trend does.
    """
    bases = [b for b in SEASONAL_BASE if trend.SERIES[b]["element"] == element]
    if not bases:
        return {}
    res = con.execute(
        """
        SELECT
            CASE WHEN month(date) = 12 THEN year(date) + 1 ELSE year(date) END AS sy,
            CASE WHEN month(date) IN (12, 1, 2) THEN 'DJF'
                 WHEN month(date) IN (3, 4, 5) THEN 'MAM'
                 WHEN month(date) IN (6, 7, 8) THEN 'JJA'
                 ELSE 'SON' END AS season,
            count(*) AS n,
            CAST(sum(value) AS DOUBLE) AS total,
            CAST(avg(value) AS DOUBLE) AS mean
        FROM (
            SELECT date, avg(value) AS value FROM daily_obs
            WHERE station_id = $sid AND element = $el AND NOT isnan(value)
            GROUP BY date
        )
        GROUP BY 1, 2 ORDER BY 1, 2
        """,
        {"sid": station_id, "el": element},
    ).fetchnumpy()
    sy = np.asarray(res["sy"], dtype=int)
    season = np.asarray(res["season"]).astype(str)
    n_days = np.asarray(res["n"], dtype=int)
    need = np.array(
        [
            int(SEASON_COVERAGE[element] * _season_days(s, int(y)))
            for s, y in zip(season, sy, strict=True)
        ],
        dtype=int,
    )
    complete = (n_days >= need) & (sy < current_year)
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for base in bases:
        column = "total" if trend.SERIES[base]["stat"] == "sum" else "mean"
        values = np.asarray(res[column], dtype=float)
        for name in SEASONS:
            keep = complete & (season == name)
            out[f"{base}_{name}"] = (sy[keep], values[keep])
    return out


def _label(series: str) -> str:
    """The reader's name for a series, annual or seasonal."""
    if series in trend.SERIES:
        return str(trend.SERIES[series]["label"])
    base, season = series.rsplit("_", 1)
    plain = str(trend.SERIES[base]["label"]).removeprefix("annual ")
    return f"{SEASON_WORD[season]} ({season}) {plain}"


def _station_members(
    con: duckdb.DuckDBPyConnection,
    sel: Any,
    *,
    min_years: int,
    current_year: int,
    seasonal: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    """series name -> one member per station that can carry it, after trend's
    break screen: {station, years, values, stats}.

    Kept apart from the compositing because a composite has forgotten which
    station said what, and the day-night check needs each station's highs
    beside that same station's lows.
    """
    stations = list(dict.fromkeys(sel.stations))
    names = list(trend.SERIES)
    if seasonal:
        names += [f"{b}_{s}" for b in SEASONAL_BASE for s in SEASONS]
    members: dict[str, list[dict[str, Any]]] = {name: [] for name in names}
    for sid in stations:
        station_breaks = homogeneity.breaks_for(con, sid)
        for element in trend.ELEMENTS:
            breaks = (
                [b for b in station_breaks if b["element"] == element]
                if element in trend.SCREENED
                else []
            )
            series = dict(trend._annual(con, sid, element, current_year=current_year))
            if seasonal:
                series.update(_seasonal(con, sid, element, current_year=current_year))
            for name, (years, values) in series.items():
                if years.size == 0:
                    continue
                years, values, _info = trend._apply_breaks(
                    years, values, breaks, element=element, min_years=min_years
                )
                if years.size >= min_years:
                    # "stats" is trend._restrict's contract, which fills it in.
                    members[name].append(
                        {"station": sid, "years": years, "values": values, "stats": {}}
                    )
    return members


def local_composites(
    con: duckdb.DuckDBPyConnection,
    sel: Any,
    *,
    min_years: int,
    current_year: int,
    seasonal: bool = True,
) -> dict[str, dict[str, Any]]:
    """series name -> {years, values, n_stations, window}, one area composite
    each, built by trend's own machinery so the two engines cannot drift apart.

    Station series are standardized before they are averaged: a composite of
    raw millimetres is dominated by whichever station is wettest, and a
    departure correlation should not be.
    """
    members = _station_members(
        con, sel, min_years=min_years, current_year=current_year, seasonal=seasonal
    )
    return _composites(members, min_years=min_years)


def _composites(
    members: dict[str, list[dict[str, Any]]], *, min_years: int
) -> dict[str, dict[str, Any]]:
    """The compositing half of local_composites, over _station_members."""
    out: dict[str, dict[str, Any]] = {}
    for name, rows in members.items():
        if len(rows) < trend.MIN_STATIONS:
            continue
        window = trend._balanced_window(rows, min_stations=trend.MIN_STATIONS, min_years=min_years)
        if window is None:
            continue
        lo, hi = window
        # trend._restrict, not a hand-rolled clip. _balanced_window picks the
        # window by counting only stations that cover 90 per cent of it, so
        # compositing every station that merely overlaps rebuilds the roster
        # churn the window was chosen to remove -- and does it in the one
        # series the surrogate null never randomises, where it cannot be paid
        # for. It also clips first, so each member is standardized over the
        # same span rather than over its own private one.
        panel = trend._restrict(rows, lo, hi)
        normed: list[tuple[np.ndarray, np.ndarray]] = []
        for m in panel:
            zs = _z(m["values"])
            if zs is not None:
                normed.append((m["years"], zs))
        if len(normed) < trend.MIN_STATIONS:
            continue
        years, values, counts = trend._composite(normed, min_stations=trend.MIN_STATIONS)
        if years.size >= MIN_OVERLAP:
            out[name] = {
                "years": years,
                "values": values,
                # The panel's size, not its luckiest year: counts.max() reports
                # the one year everyone reported and reads as the whole span.
                "n_stations": len(normed),
                "n_stations_min_year": int(counts.min()),
                "window": [lo, hi],
            }
    return out


# ------------------------------------------------------------ day and night


def _series_parts(series: str) -> tuple[str, str]:
    """(base, suffix): 'tmin_mean_SON' is ('tmin_mean', '_SON'), and an annual
    'tmax_mean' is ('tmax_mean', '')."""
    if series in trend.SERIES:
        return series, ""
    base, season = series.rsplit("_", 1)
    return base, f"_{season}"


def _day_night_panel(
    lows: list[dict[str, Any]], highs: list[dict[str, Any]], *, min_years: int
) -> dict[str, Any]:
    """Highs and lows on ONE panel: the stations reporting both, on the years
    each reports both, windowed and restricted as every composite here is, and
    averaged in DEGREES.

    Degrees, not the z-scores the detector composites. Whether days or nights
    respond more to the ocean is a question about degrees; standardizing each
    series first answers a different one, which series is quieter, and that is
    how a night-temperature link came to read as a humidity mechanism when the
    nights were merely less noisy. The window has to reach MIN_OVERLAP years on
    its own, because a shorter one could not carry a correlation at all.

    {"built": False, "reason": ...} when no such panel exists.
    """
    by_station = {m["station"]: m for m in highs}
    paired = []
    for low in lows:
        high = by_station.get(low["station"])
        if high is None:
            continue
        years, a, b = np.intersect1d(
            low["years"], high["years"], assume_unique=True, return_indices=True
        )
        if years.size >= min_years:
            # "values" are the lows, so trend._restrict clips and screens them;
            # the highs follow the same years, found again through "all_years".
            paired.append(
                {
                    "station": low["station"],
                    "years": years,
                    "values": low["values"][a],
                    "high": high["values"][b],
                    "all_years": years,
                    "stats": {},
                }
            )
    if len(paired) < trend.MIN_STATIONS:
        return {
            "built": False,
            "reason": (
                f"{len(paired)} station(s) here report highs and lows together for "
                f"{min_years} or more years, and a panel needs {trend.MIN_STATIONS}"
            ),
        }
    need = max(min_years, MIN_OVERLAP)
    window = trend._balanced_window(paired, min_stations=trend.MIN_STATIONS, min_years=need)
    if window is None:
        return {
            "built": False,
            "reason": (
                f"{len(paired)} stations report both, but no span of {need} or more years "
                f"has {trend.MIN_STATIONS} of them reporting together"
            ),
        }
    lo, hi = window
    low_rows, high_rows = [], []
    for m in trend._restrict(paired, lo, hi):
        high = m["high"][(m["all_years"] >= lo) & (m["all_years"] <= hi)]
        low_rows.append((m["years"], m["values"] - m["values"].mean()))
        high_rows.append((m["years"], high - high.mean()))
    years, low, _counts = trend._composite(low_rows, min_stations=trend.MIN_STATIONS)
    _years, high, _counts = trend._composite(high_rows, min_stations=trend.MIN_STATIONS)
    if years.size < MIN_OVERLAP:
        return {
            "built": False,
            "reason": (
                f"the {len(low_rows)} stations reporting both over {lo}-{hi} leave "
                f"{years.size} years with {trend.MIN_STATIONS} or more of them, under the "
                f"{MIN_OVERLAP} a correlation needs"
            ),
        }
    return {
        "built": True,
        "years": years,
        "low": low,
        "high": high,
        # Each station contributes its high and its low for the same years, so
        # the mean of the differences is the difference of the means.
        "range": high - low,
        "n_stations": len(low_rows),
        "window": [lo, hi],
    }


def _day_night(
    members: dict[str, list[dict[str, Any]]],
    ev: dict[str, Any],
    index: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    min_years: int,
    seed: int,
) -> dict[str, Any]:
    """Beside a named temperature link: on one panel of stations and years, do
    the lows, the highs and the range between them move with that basin at that
    lag, and by how many degrees per degree?

    Moisture holding nights warm lifts lows more than highs and so narrows the
    range; one warm air mass lifts both and leaves the range where it was.
    That is the only thing here that can tell them apart, and a named link on
    lows alone cannot. On the Oklahoma panel that prompted this, autumn lows
    tracked the Gulf at r +0.46 and highs at +0.36 while the range sat at
    +0.015: the lows scored higher because they were quieter, not because they
    moved more.

    DESCRIPTION, never a test. The three correlations are not in the family --
    adding them would change every q and the calibration -- the lag is the one
    the search chose for the finding, and each p is uncorrected, from the
    detector's own null at that single lag.
    """
    _base, suffix = _series_parts(ev["series"])
    panel = _day_night_panel(
        members.get(f"tmin_mean{suffix}", []),
        members.get(f"tmax_mean{suffix}", []),
        min_years=min_years,
    )
    if not panel["built"]:
        return {"built": False, "reason": panel["reason"]}
    cand = build_candidates(index, panel["years"])
    if cand is None or ev["lag_label"] not in cand.labels:
        return {
            "built": False,
            "reason": "the ocean record does not reach the paired panel's years at this lag",
        }
    one = cand.only(cand.labels.index(ev["lag_label"]))
    basin = _row_detrend(one.cut(one.channels))  # (1, n_years), degrees C
    out: dict[str, Any] = {
        "built": True,
        "n_stations": panel["n_stations"],
        "window": panel["window"],
        "n_years": int(cand.local_keep.sum()),
        "lag_label": ev["lag_label"],
    }
    for k, part in enumerate(("low", "high", "range")):
        departures = _detrend(panel[part][cand.local_keep])
        local_z = _z(departures)
        if local_z is None:
            out[part] = None
            continue
        r = float((_row_z(basin) @ local_z / local_z.size)[0])
        part_seed = _DAY_NIGHT_SEED + 3 * seed + k
        p, _draws = _null_p(local_z, one, r, n_start=N_SUR_START, seed=part_seed)
        out[part] = {
            "r": _fmt(r),
            "c_per_c": _fmt(float(np.polyfit(basin[0], departures, 1)[0])),
            "p": _fmt(p, 6),
        }
    return out


# ------------------------------------------------------------------- findings


def _fmt(x: float, nd: int = 3) -> float:
    return float(round(float(x), nd))


def _sentence(text: str) -> str:
    """Uppercase the first character and leave the rest alone. str.capitalize()
    lowercases every letter after the first, which turned "JJA" into "jja" and
    "Gulf of Mexico" into "gulf of mexico" in a published title."""
    return text[:1].upper() + text[1:]


def _title(ev: dict[str, Any]) -> str:
    label = _label(ev["series"])
    region = REGION_NAME.get(ev["region"], ev["region"].replace("_", " "))
    if not ev["names_direction"]:
        return f"{_sentence(label)} against {region} sea surface temperature: no link found"
    way = "rises" if ev["r"] > 0 else "falls"
    return (
        f"{_sentence(label)} {way} with {region} sea surface temperature "
        f"({ev['lag_label']}), r {ev['r']:+.2f} after both trends are removed"
    )


def _detail(ev: dict[str, Any]) -> str:
    label = _label(ev["series"])
    region = REGION_NAME.get(ev["region"], ev["region"].replace("_", " "))
    lines = [
        f"Area composite {label} against {region} sea surface temperature, "
        f"{ev['first_year']}-{ev['last_year']} ({ev['n_years']} years, "
        f"{ev['n_stations']} stations).",
        "",
        f"- Best of {ev['n_candidates']} lag candidates: **{ev['lag_label']}**, "
        f"r = {ev['r']:+.3f}.",
        f"- p = {ev['p_value']} from {ev['n_surrogates']:,} phase-randomised surrogates of "
        "the ocean index, each scored by the same best-of-candidates, so the lag search "
        "is paid for rather than hidden. The draw count is adaptive -- a test whose p "
        "is small is redrawn larger until it is resolved -- so it varies by finding.",
        f"- Both series had their linear trend removed first. Undetrended, the local "
        f"composite moves {ev['local_slope_sd_per_decade']:+.3f} station standard "
        f"deviations per decade (it is a mean of z-scores, so it has no physical unit) "
        f"and the ocean index {ev['index_slope_c_per_decade']:+.3f} C per decade; those "
        "two facts would correlate whether or not anything connects them, which is why "
        "they are not the test.",
    ]
    early = _early_sst_text(ev["first_year"])
    if early:
        lines.append(early)
    if not ev["reachable"]:
        lines.append(
            f"- The finest p floor here is {ev['p_floor']} and this family has "
            f"{ev['n_within_run']} tests, so the smallest q reachable is "
            f"{ev['q_reachable']}, ABOVE the {TITLE_Q} bar: no finding in this run could "
            "have been significant whatever the data said."
        )
    else:
        if not ev["names_direction"]:
            # Without this the title says "no link found" over a body quoting a
            # small p, and nothing anywhere reconciles the two.
            lines.append(
                f"- The title claims nothing because this p does not survive the family. "
                f"Across {ev['n_within_run']} tests in this run, {FDR.upper()} puts it at "
                f"q = {ev['q_within_run']:.4g}, above the {TITLE_Q} bar. The correlation is "
                "reported because it is what the data said; it is not named because one "
                "test of many at this p is what chance produces."
            )
        if not ev["lone_reachable"]:
            lines.append(
                "- At this family size a single genuine link standing alone could not "
                "have been named however strong it was: at the finest floor the rank-1 "
                f"bar is q {ev['q_lone_reachable']}, above {TITLE_Q}. Only several links "
                "clearing together could have been."
            )
    if ev.get("day_night") is not None:
        lines.append(_day_night_text(ev, ev["day_night"], region))
    lines += [
        "",
        "A correlation is not a mechanism. Nothing is randomised here, so a real "
        "basin link and a third thing driving both look identical to this detector.",
    ]
    return "\n".join(lines)


def _early_sst_text(first_year: int) -> str | None:
    """The caveat any finding whose window opens where ERSST is filled rather
    than measured has to carry, or None when the window opens later."""
    if first_year >= ERSST_SPARSE_BEFORE:
        return None
    return (
        f"- The window opens in {first_year}, before about {ERSST_SPARSE_BEFORE}, when ERSST "
        "is interpolation over sparse ship reports: the ocean side's year-to-year departures "
        "in those decades are filled rather than measured, and the least trustworthy part of "
        "this test."
    )


def _day_night_text(
    ev: dict[str, Any],
    dn: dict[str, Any],
    region: str,
    *,
    lag_origin: str = "the one the search chose for this finding",
) -> str:
    """The day-night check as the reader meets it, one bullet in the detail.
    lag_origin says where the lag came from, which differs between a searched
    link and a stated one."""
    _base, suffix = _series_parts(ev["series"])
    if not dn["built"]:
        return (
            f"- Day and night cannot be told apart here: {dn['reason']}. A link seen in "
            "highs or lows alone cannot separate moisture holding nights warm from one warm "
            "air mass heating days and nights together, so this finding says nothing about "
            "which."
        )

    def moves(label: str, part: dict[str, Any] | None) -> str:
        if part is None:
            return f"the {label} does not vary on this panel"
        return f"the {label} moves {part['c_per_c']:+.2f} C (r {part['r']:+.2f}, p {part['p']:.2g})"

    return (
        f"- Day and night, on one panel: the {dn['n_stations']} stations here reporting both, "
        f"{dn['window'][0]}-{dn['window'][1]} ({dn['n_years']} years), at the same lag. Per "
        f"degree of {region} departure, {moves(_label(f'tmin_mean{suffix}'), dn['low'])}; "
        f"{moves(_label(f'tmax_mean{suffix}'), dn['high'])}; and "
        f"{moves('day-night range', dn['range'])}. Moisture holding nights warm lifts lows "
        "more than highs and narrows the range; one warm air mass lifts both and leaves the "
        "range where it was; drier, sunnier weather widens it. Description, not a test: "
        f"none of the three is in the family, the lag is {lag_origin}, and each p is "
        "uncorrected."
    )


def _apply_within_run_q(f: Finding, q: float, m: int) -> Finding:
    ev = f.evidence
    # Eight places, so the number that decides naming is the q itself: rounded
    # to four, a q of 0.05004 published as 0.05 and was named. The detail prints
    # it to four figures.
    ev["q_within_run"] = _fmt(q, 8)
    ev["n_within_run"] = m
    ev["names_direction"] = bool(ev["reachable"] and ev["q_within_run"] <= TITLE_Q)
    f.title = _title(ev)
    f.detail = _detail(ev)
    return f


def run(
    con: duckdb.DuckDBPyConnection,
    sel: Any,
    *,
    min_years: int = 30,
    n_sur: int = N_SUR_START,
    n_sur_max: int = N_SUR_MAX,
    regions: tuple[str, ...] = tuple(ersst.REGIONS),
    baseline: tuple[int, int] = BASELINE,
    seasonal: bool = True,
    seed: int = 0,
) -> list[Finding]:
    """One tested finding per (local series, ocean basin). sel is duck-typed
    (stations, area.label); see METHOD for the definitions."""
    import datetime as dt  # noqa: PLC0415 -- module-level import kept light

    area = sel.area.label
    if not list(dict.fromkeys(sel.stations)):
        return []
    if con.execute("SELECT 1 FROM sst_grid LIMIT 1").fetchone() is None:
        return []  # nothing loaded; `fetch --sst` has not been run
    members = _station_members(
        con, sel, min_years=min_years, current_year=dt.date.today().year, seasonal=seasonal
    )
    locals_ = _composites(members, min_years=min_years)
    if not locals_:
        return []
    indices = {}
    for r in regions:
        try:
            indices[r] = seasonal_index(con, r, baseline=baseline)
        except ersst.RaggedBaseline:
            # A mis-set baseline, not a coverage fact. Skipping it would report
            # the ocean as asked and silent when it was never asked at all.
            raise
        except ValueError:
            # No cell in the box carries every baseline year. Normal for a
            # partial load; an anomaly needs a reference or it is not one.
            continue
    if not indices:
        return []

    findings: list[Finding] = []
    seeds: list[int] = []
    for si, (name, loc) in enumerate(sorted(locals_.items())):
        for ri, region in enumerate(sorted(indices)):
            if loc["years"].size < MIN_OVERLAP:
                continue
            cand = build_candidates(indices[region], loc["years"])
            if cand is None:
                continue
            years = loc["years"][cand.local_keep]
            values = loc["values"][cand.local_keep]
            local_z = _z(_detrend(values))
            if local_z is None:
                continue
            r, j = _best_lag(local_z, cand)
            test_seed = seed + 1000 * si + ri
            p, draws = _null_p(
                local_z,
                cand,
                r,
                n_start=n_sur,
                n_max=n_sur_max,
                seed=test_seed,
            )
            lag_label = cand.labels[j]
            trends = _co_trend(values, cand.cut(cand.raw)[j])
            ev: dict[str, Any] = {
                "series": name,
                "region": region,
                "r": _fmt(r),
                "lag_label": lag_label,
                "n_candidates": len(cand.labels),
                "p_value": _fmt(p, 8),  # at 5 places a resolved 2e-6 would print as 0.0
                "n_surrogates": int(draws),
                "n_years": int(years.size),
                "first_year": int(years.min()),
                "last_year": int(years.max()),
                "n_stations": loc["n_stations"],
                "window": loc["window"],
                "names_direction": False,
                **{k: _fmt(v) for k, v in trends.items()},
            }
            findings.append(
                Finding(
                    detector=DETECTOR,
                    area=area,
                    subject=area,
                    title=f"{name} vs {region}",  # replaced below, once q is known
                    p_value=float(p),
                    effect_size=float(r),
                    evidence=ev,
                )
            )
            seeds.append(test_seed)
    if not findings:
        return []
    reach = _reachable(len(findings), max(n_sur, n_sur_max))
    qs = fdr.adjust([f.p_value for f in findings], FDR)
    for f, q in zip(findings, qs, strict=True):
        f.evidence["p_floor"] = _fmt(reach["p_floor"], 8)
        f.evidence["q_reachable"] = _fmt(reach["q_best"], 6)
        f.evidence["q_lone_reachable"] = _fmt(reach["q_lone"], 6)
        f.evidence["reachable"] = bool(reach["reachable"])
        f.evidence["lone_reachable"] = bool(reach["lone_reachable"])
        _apply_within_run_q(f, q, len(findings))
    # After the family is settled, and outside it: the check describes a named
    # link and must not become one more test in the family it was named by.
    for f, test_seed in zip(findings, seeds, strict=True):
        ev = f.evidence
        if ev["names_direction"] and _series_parts(ev["series"])[0] in DAY_NIGHT_BASES:
            ev["day_night"] = _day_night(
                members, ev, indices[ev["region"]], min_years=min_years, seed=test_seed
            )
            f.detail = _detail(ev)
    return findings
