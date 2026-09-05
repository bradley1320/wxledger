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
- The permutation null is drawn as a multivariate hypergeometric on per-grid-day
  counts, which equals label shuffling but costs O(N) in C per draw with no
  (n_perm x N) array; the n_perm densities are then one matrix product.
- The holdout chooses its window on the first half only and re-tests on the
  second half alone; choosing on the full sample and re-checking the sign
  "confirmed" pure noise 72 to 89 percent of the time.
"""

from __future__ import annotations

import calendar
import hashlib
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
on TV: the pooled days are relabelled county/neighbour n_perm times keeping both sample sizes \
(drawn as a multivariate hypergeometric \
on the per-day counts, which is the same null), and p = (1 + exceedances) / (n_perm + 1). TV \
was chosen over D because it reads as a share of days and is less sensitive to one spike. A p \
at the floor 1/(n_perm + 1) is a ceiling on the true p, not an estimate of it. The scan applies \
Benjamini-Hochberg across every test in the run and sets q.

*Departure window.* The contiguous run of days around the largest difference where the \
difference keeps its sign and exceeds half its peak, reported as a county excess or deficit. \
Both densities integrate to one, so a deficit in one window is an excess somewhere else and \
the deficit may be the sharper feature. The shift in peak day between county and neighbours is \
descriptive only and stays out of titles: for the same county it read 4 days against Arkansas \
alone and 21 against Oklahoma alone.

*Split-sample holdout.* The record is split by year: 2000 for tornadoes, the median year of the \
county's storm days otherwise. The departure window and its sign are chosen on the first half \
alone. On the second half alone, the sign of (county - neighbours) at the first-half peak day \
must agree, and a permutation test with n_perm / 2 relabellings on the second half must give \
p < 0.1. Both are needed for 'confirmed'. 'unconfirmed' carries the reason: 'too few events' \
when either half has fewer than 10 storm days on the county or the neighbour side, else 'sign' \
or 'p'. Sign agreement alone was rejected: it confirms pure noise about half the time.

*Titles.* A test whose within-run q is at most 0.05 is titled from the tested feature, the \
departure window: 'more (or fewer) storm days than its neighbours from Mar 20 to Apr 18'. Every \
other test is titled 'calendar matches its neighbours'. Baseline wording names the rule: 'its \
neighbours within 200 km' (or 300 km), or 'the rest of <states>' on fallback.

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


def permutation_test(
    county: np.ndarray,
    baseline: np.ndarray,
    kernel: np.ndarray,
    *,
    n_perm: int,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    """(TV, D, p) with p from a label permutation on TV.

    The pooled sample is relabelled n_perm times keeping both sizes; p carries
    the +1 correction so it is never 0. TV and D depend on the samples only
    through their per-grid-day counts, and under a uniform relabelling the
    county's count vector is exactly multivariate hypergeometric (colours =
    pooled counts per day, draw = county_n). Drawing that directly is the same
    null as shuffling the pooled labels but costs O(N) in C per relabelling
    with no (n_perm x N) array, so a 20,000-day baseline runs in tens of
    milliseconds. The n_perm draws then need one (n_perm x 365) @ (365 x 365)
    product.
    """
    n_c, n_b = int(county.size), int(baseline.size)
    n = kernel.shape[0]
    total = np.bincount(np.concatenate([county, baseline]).astype(np.int64) - 1, minlength=n)
    diff_obs = density(county, kernel) - density(baseline, kernel)
    tv_obs = 0.5 * float(np.abs(diff_obs).sum())
    d_obs = float(np.abs(diff_obs).max())
    cc = rng.multivariate_hypergeometric(total, n_c, size=n_perm, method="count").astype(float)
    diff = (cc / n_c - (total - cc) / n_b) @ kernel
    tv = 0.5 * np.abs(diff).sum(axis=1)
    exceed = int((tv >= tv_obs - 1e-12).sum())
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
    tv2, _d2, p2 = permutation_test(c_doys[~cm], b_doys[~bm], kernel, n_perm=n2, rng=rng)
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
) -> dict[str, Any]:
    """Everything the finding reports about one (county, type) pair, as plain
    Python values ready for the evidence JSON. Dates are distinct storm days
    (county) and distinct county-days (baseline)."""
    c_doys, b_doys = doy365(county_dates), doy365(baseline_dates)
    c_years, b_years = years_of(county_dates), years_of(baseline_dates)
    f_c, f_b = density(c_doys, kernel), density(b_doys, kernel)
    tv_obs, d_obs, p = permutation_test(c_doys, b_doys, kernel, n_perm=n_perm, rng=rng)
    peak_c, peak_b = int(f_c.argmax()) + 1, int(f_b.argmax()) + 1
    window = departure_window(f_c - f_b)
    split = TORNADO_SPLIT_YEAR if event_type == "Tornado" else int(np.median(c_years))
    holdout = holdout_check(
        c_doys, c_years, b_doys, b_years, kernel, split_year=split, n_perm=n_perm, rng=rng
    )
    return {
        "county_n": int(c_doys.size),
        "baseline_n": int(b_doys.size),
        # TV in percent: the share of the county's storm days that would have
        # to move to another date to match the neighbours. The report reads
        # this key, 'baseline_label' and the per-type 'months' by name.
        "tv_percent": round(100 * tv_obs, 2),
        "D": round(d_obs, 6),
        "p_value": round(float(p), 6),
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
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{type: (km of each pair's county from the target, pair dates)} over every
    other county of the loaded states; the ring rule masks by km afterwards."""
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
        out[t] = (km_all[m][order], cols["d"][m][order])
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
    return f"{etype} in {info['short']}, {info['state']}: calendar matches {label}"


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
    n_perm: int,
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
    detail = (
        f"{res['county_n']} {event_type} days in {info['full']}, {info['state']} "
        f"({res['years_county'][0]}-{res['years_county'][1]}) against {res['baseline_n']} "
        f"county-days in {meta['n_counties']} counties ({label}, "
        f"{res['years_baseline'][0]}-{res['years_baseline'][1]}); era {era_label(event_type)}. "
        f"TV {res['tv_percent']:.1f}% of days displaced (D {res['D']:.4f}), "
        f"p {res['p_value']:.4f} from {n_perm} "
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
        "n_perm": int(n_perm),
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


def run(
    con: duckdb.DuckDBPyConnection,
    sel: Any,
    *,
    min_events: int = 30,
    min_baseline: int = 200,
    n_perm: int = 2000,
    bandwidth_days: float = 15,
    seed: int = 0,
) -> list[Finding]:
    """One calendar finding per county plus one tested finding per (county,
    type) with enough storm days on both sides. p_values are raw; the scan
    applies FDR (the within-run BH here decides wording only). sel is
    duck-typed: .counties, .states, .area.label."""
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
            km, dates = base.get(t, (np.zeros(0), np.zeros(0, dtype="datetime64[D]")))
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
            )
            my_tests.append(len(tests))
            tests.append(
                {
                    "info": info,
                    "event_type": t,
                    "res": res,
                    "meta": meta,
                    "zone_share": cal[t]["n_zone"] / cal[t]["n_rows"],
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
                    n_perm=n_perm,
                    seed=seed,
                    bandwidth_days=bandwidth_days,
                )
            )
    return out
