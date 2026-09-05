"""Day-of-year anomaly detector with empirical return periods.

Descriptive only: nothing here carries a p-value, so nothing enters the FDR
pass. METHOD states the definitions once; each finding's detail is one line
with its lead event, and the evidence holds the ranked events, the absolute
extremes, whatever the neighbour screen removed, and the station's breaks.
"""

from __future__ import annotations

import bisect
import datetime as dt
from typing import Any

import duckdb
import numpy as np
import polars as pl

from wxledger import homogeneity
from wxledger.findings import Finding
from wxledger.series import load_series, station_meta, with_doy

DETECTOR = "anomaly"
ELEMENTS = ("TMAX", "TMIN", "PRCP")
TEMPERATURES = ("TMAX", "TMIN")
WINDOWS = (1, 7, 30)
DOYS = 365
COMPLETE_YEAR_DAYS = 360
UNITS = {"TMAX": "degC", "TMIN": "degC", "PRCP": "mm/day"}
GAP_C = 5.0  # degC between a station and every neighbour before a value is a keying error
MIN_NEIGHBOURS = 3  # fewer reporting and the screen abstains
CANDIDATE_FACTOR = 3  # candidates taken per slot before the screen
MAX_CANDIDATE_FACTOR = 12  # widen to this before giving up on filling top_n
EPOCH = dt.date(1970, 1, 1)

METHOD = f"""\
**Pool.** For each station and element (TMAX, TMIN, PRCP) the daily value and its trailing
7- and 30-day means (a window counts only when all its days were observed) are compared with
a calendar-day climatology. The pool for a day is every value of the same kind that fell
within `window_days` (default 15) either side of that day of the year, in every year of the
record, the day's own value included. Day of year runs on a 365-day index with Feb 29 folded
onto Feb 28, so a calendar day always has the same index, and the pool is circular across
New Year. Anomaly is value minus pool mean; z is anomaly over the pool standard deviation
(temperatures only: precipitation is skewed and zero-heavy, so it reports the ratio to the
pool mean instead). Only TMAX, TMIN and PRCP are read; SNOW and the flag elements are not.

**Return period.** Empirical, not fitted. With Y distinct years in the pool, the return
period of a high event is Y divided by the number of distinct years that hold a pool value at
least as large (for a low event, at least as small). Counting years rather than rows means
an episode's own overlapping 7- or 30-day windows do not count against it: a spell that is the
pool extreme scores Y, and a second spell in another year scores Y/2 however many of its
windows qualify. Nothing can exceed Y, the record itself scores exactly Y, and the number
says nothing about how rare a beyond-record value is. One spell that straddles New Year falls
in two calendar years and counts as two.

**Ranking.** Events are ordered by `years_reaching`, the distinct-year count that the return
period divides Y by (fewest years reaching the value first). That is the return period itself
whenever the pools being compared hold the same Y, and it treats two records as the tie they
are when one pool happens to hold a year the other lacks -- which is why `events` is ordered
by `years_reaching` and not by the `return_period_years` printed beside it: ranking on the
quotient put a 143 mm day with Y = 82 above the station's 173 mm record with Y = 81. Ties are
broken by the absolute anomaly in natural units (temperatures) or by the value (precipitation;
the driest 30-day windows rank by the smallest value). z stays in each row but does not rank:
ranking by z made "coldest days" a list of rainy July afternoons, when the pool spread is
smallest. After an event is taken every day within k days of it is set aside, so one episode
fills one slot. The k = 1 findings also carry `absolute`, the five largest raw values (hottest
TMAX, coldest TMIN, coldest daily high, warmest daily low, wettest day) under the same
one-per-episode rule, so the record cold days sit beside the largest standardized anomalies.

**Neighbour screen** (temperatures only). Every candidate event is compared with the other
stations of the selection over the same window; a neighbour counts only when it has all k
days. When at least {MIN_NEIGHBOURS} report, gap = value - max(neighbours) for a high event
and min(neighbours) - value for a low event, and `neighbour_anomaly` is how far that same
neighbour extreme sits beyond the station's own climatology in the event's direction. An event
is screened out as a keying or instrument error only when the gap reaches {GAP_C:g} C **and**
exceeds `neighbour_anomaly`: a bad key is a station standing alone on an ordinary day, while
on a regional outbreak the neighbours are far beyond normal themselves and the coldest site in
the network is legitimately colder still. Without that second test the screen deleted Drake
Field's -27.8 C of 2011-02-10, the second coldest reading of a 70-year record, on a morning
when every neighbour was also between -13 and -21 C. Screened events move to
`screened_out` with the gap, the neighbour range and `neighbour_anomaly` instead of taking a
slot; kept rows carry the same numbers (`neighbour_gap` null when fewer than {MIN_NEIGHBOURS}
neighbours reported). Candidates are taken {CANDIDATE_FACTOR} x top_n by rank and the pool is
doubled, up to {MAX_CANDIDATE_FACTOR} x top_n, while fewer than top_n survive, so a run of bad
keys cannot empty a list. Precipitation is local and is not screened.

**Breaks and coverage.** `breaks` lists the suspected station breaks from homogeneity.py
for the element. When an event falls in a different regime from the bulk of the pool's years
it is tagged `regime: before | after` with the break year, and nothing is dropped. Days whose
pool holds fewer than `min_years` years are not evaluated, and an element whose loaded series
has fewer than `min_years` distinct years gets no extreme findings at all; the coverage finding
(first and last date, years with data, complete years of at least {COMPLETE_YEAR_DAYS} observed
days, and the station's breaks) says so. Everything here is descriptive: no p-value, no q,
no holdout.
"""


# ------------------------------------------------------------- climatology


def _finite(df: pl.DataFrame) -> pl.DataFrame:
    """Drop rows whose value is NaN or +/-Inf.

    series.load_series drops NaN because daily_obs.value is NOT NULL and a NaN
    is one way a bad row gets in, but `NOT isnan(value)` lets +/-Inf straight
    through, and an infinite value is worse: the pool mean becomes inf for a
    month of the year, the anomaly becomes NaN, and json.dumps writes a literal
    `NaN` into findings.evidence, which is not JSON. One filter here costs
    nothing on a clean store and cannot be forgotten downstream.
    """
    return df.filter(pl.col("value").is_finite())


def rolling_series(df: pl.DataFrame, k: int) -> pl.DataFrame:
    """Trailing k-day mean, kept only where all k days were observed.

    The series is first laid onto a complete daily calendar so gaps show up
    as nulls; polars' rolling_mean with min_samples=k then returns null for
    any window that contains one. Nothing is filled: a 7-day mean over five
    observed days is not a 7-day mean. k == 1 is the series itself. Rows
    keep the window's END date.

    The frame is sorted after the join rather than trusting the join to keep
    the calendar's order: polars documents left-join row order as unspecified
    and the streaming engine does reorder, which would silently turn the
    rolling mean into a mean over the wrong days.
    """
    if df.height == 0 or k == 1:
        return df.select("date", "value")
    calendar = pl.DataFrame(
        {"date": pl.date_range(df["date"].min(), df["date"].max(), "1d", eager=True)}
    )
    full = calendar.join(df.select("date", "value"), on="date", how="left").sort("date")
    return full.with_columns(
        pl.col("value").rolling_mean(window_size=k, min_samples=k)
    ).drop_nulls()


def climatology(df: pl.DataFrame, *, window_days: int, min_years: int) -> pl.DataFrame:
    """Per-row anomaly statistics against a pooled day-of-year climatology.

    For doy d the pool is every value in df whose doy lies within window_days
    of d, circular over the 365-day index, all years pooled. With Y distinct
    years in the pool and P values it adds: clim_mean, clim_std (sample),
    years_in_pool, pool_size, anomaly = value - clim_mean, z = anomaly /
    clim_std (null when clim_std is 0), ratio = value / clim_mean (null when
    clim_mean is 0), rp_high = Y / #(years with a pool value >= value) and
    rp_low = Y / #(years with a pool value <= value). The pool max therefore
    has rp_high == Y, and so does every other value from the same year that
    no other year reaches. Rows whose doy pool has fewer than min_years years
    are dropped.

    Years are counted through each year's max and min within the pool: a year
    holds a value >= v exactly when its max does, so the sorted per-year
    extremes placed with searchsorted give the distinct-year counts in one
    pass per doy. The row's own value is in its pool, which keeps both counts
    at least 1 and makes the record itself the cap.
    """
    if df.height == 0:
        return _empty_clim()
    doy = df["doy"].to_numpy().astype(np.int64)
    year = df["year"].to_numpy().astype(np.int64)
    val = df["value"].to_numpy().astype(np.float64)
    n = val.size
    order = np.argsort(doy, kind="stable")
    bounds = np.searchsorted(doy[order], np.arange(1, DOYS + 2))
    by_doy = [order[bounds[d - 1] : bounds[d]] for d in range(1, DOYS + 1)]

    clim_mean = np.full(n, np.nan)
    clim_std = np.full(n, np.nan)
    years_in_pool = np.zeros(n, dtype=np.int64)
    pool_size = np.zeros(n, dtype=np.int64)
    n_ge = np.ones(n, dtype=np.int64)
    n_le = np.ones(n, dtype=np.int64)
    # Clamped: past half a year the offsets wrap onto doys already in the pool,
    # so every value would be counted twice and clim_mean would be a weighted
    # mean over a window the caller never asked for. The distinct-year counts
    # survive duplication but the mean and std do not.
    half = min(window_days, (DOYS - 1) // 2)
    offsets = range(-half, half + 1)
    for d in range(1, DOYS + 1):
        own = by_doy[d - 1]
        if own.size == 0:
            continue
        idx = np.concatenate([by_doy[(d - 1 + off) % DOYS] for off in offsets])
        pool = val[idx]
        by_year = np.argsort(year[idx], kind="stable")
        ys = year[idx][by_year]
        vs = pool[by_year]
        starts = np.flatnonzero(np.r_[True, ys[1:] != ys[:-1]])
        y = starts.size
        if y < min_years:
            continue
        year_max = np.sort(np.maximum.reduceat(vs, starts))
        year_min = np.sort(np.minimum.reduceat(vs, starts))
        p = pool.size
        v = val[own]
        clim_mean[own] = pool.mean()
        clim_std[own] = pool.std(ddof=1) if p > 1 else np.nan
        years_in_pool[own] = y
        pool_size[own] = p
        n_ge[own] = y - np.searchsorted(year_max, v, side="left")
        n_le[own] = np.searchsorted(year_min, v, side="right")

    out = df.with_columns(
        clim_mean=pl.Series(clim_mean),
        clim_std=pl.Series(clim_std),
        years_in_pool=pl.Series(years_in_pool),
        pool_size=pl.Series(pool_size),
        years_ge=pl.Series(n_ge),
        years_le=pl.Series(n_le),
    ).filter(pl.col("years_in_pool") >= max(min_years, 1))
    return out.with_columns(
        anomaly=pl.col("value") - pl.col("clim_mean"),
        # is_finite: a NaN std (single-value pool) compares > 0 as True in polars.
        z=pl.when(pl.col("clim_std").is_finite() & (pl.col("clim_std") > 0))
        .then((pl.col("value") - pl.col("clim_mean")) / pl.col("clim_std"))
        .otherwise(None),
        ratio=pl.when(pl.col("clim_mean") != 0)
        .then(pl.col("value") / pl.col("clim_mean"))
        .otherwise(None),
        rp_high=pl.col("years_in_pool") / pl.col("years_ge"),
        rp_low=pl.col("years_in_pool") / pl.col("years_le"),
    )


def _empty_clim() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "date": pl.Date,
            "value": pl.Float64,
            "year": pl.Int32,
            "doy": pl.Int16,
            "clim_mean": pl.Float64,
            "clim_std": pl.Float64,
            "years_in_pool": pl.Int64,
            "pool_size": pl.Int64,
            "years_ge": pl.Int64,
            "years_le": pl.Int64,
            "anomaly": pl.Float64,
            "z": pl.Float64,
            "ratio": pl.Float64,
            "rp_high": pl.Float64,
            "rp_low": pl.Float64,
        }
    )


# ----------------------------------------------------------------- ranking


def _rank_spec(element: str, direction: str) -> tuple[list[str], list[bool]]:
    """The distinct-year exceedance count first (fewest years first), which is
    the return period's numerator, not the quotient. Identical to rp descending
    when every pool has the same Y; where a year is missing from one doy's pool
    and not the next, rp itself would put a 143 mm day with Y = 82 above a
    173 mm record with Y = 81, and the count treats two records as the tie they
    are. Ties go to the absolute anomaly in natural units for temperatures and
    to the value for precipitation. z is deliberately not a key: it rewards the
    season with the smallest spread, not the extreme.

    Because the key is the count and not the quotient, `events` is NOT sorted
    by the `return_period_years` printed in each row; each row carries its own
    `years_reaching` so the order can be read off the evidence."""
    years = "years_ge" if direction == "high" else "years_le"
    if element == "PRCP":
        return [years, "value"], [False, direction == "high"]
    return [years, "abs_anomaly"], [False, True]


def _suppress(ranked: pl.DataFrame, *, k: int, top_n: int) -> pl.DataFrame:
    """Walk a ranked frame taking rows whose date is more than k days from
    every row already taken, until top_n are held."""
    if ranked.height == 0:
        return ranked
    days = ranked["date"].cast(pl.Int32).to_numpy()
    chosen: list[int] = []
    chosen_days: list[int] = []
    for i in range(days.size):
        if all(abs(int(days[i]) - c) > k for c in chosen_days):
            chosen.append(i)
            chosen_days.append(int(days[i]))
            if len(chosen) >= top_n:
                break
    return ranked[chosen]


def top_events(
    df: pl.DataFrame, *, element: str, direction: str, k: int, top_n: int
) -> pl.DataFrame:
    """The top_n distinct events by _rank_spec: take the best-ranked day, drop
    every day within k days of it, repeat. Without the suppression a single
    hot week fills all five slots with consecutive dates."""
    cols, desc = _rank_spec(element, direction)
    ranked = (
        df.with_columns(abs_anomaly=pl.col("anomaly").abs())
        .drop_nulls(subset=cols)
        .sort(cols, descending=desc, nulls_last=True)
    )
    return _suppress(ranked, k=k, top_n=top_n)


def top_by_value(df: pl.DataFrame, *, direction: str, top_n: int) -> pl.DataFrame:
    """The top_n distinct days by raw value (largest for 'high', smallest for
    'low'), one per episode: days within a day of a taken one are skipped."""
    ranked = df.sort(["value", "date"], descending=[direction == "high", False])
    return _suppress(ranked, k=1, top_n=top_n)


def _directions(element: str, k: int) -> tuple[str, ...]:
    """Cold days and dry 7-day spells are not tracked: a dry week is common
    everywhere and a 1-day PRCP low is zero for a third of the record. Only
    a dry month means something."""
    if element != "PRCP":
        return ("high", "low")
    return ("high", "low") if k == 30 else ("high",)


def _title(element: str, k: int, direction: str) -> str:
    if element == "PRCP":
        adjective = "Wettest" if direction == "high" else "Driest"
        span = "days" if k == 1 else f"{k}-day windows"
        return f"{adjective} {span} (PRCP)"
    adjective = "warm" if direction == "high" else "cold"
    span = "" if k == 1 else f", {k}-day means"
    return f"Largest {adjective} anomalies{span} ({element})"


# ---------------------------------------------------------- neighbour grid


class NeighbourGrid:
    """One element's daily values for every station of a selection as a dense
    (day x station) float32 matrix, NaN where nothing was observed.

    Built once per element and run, not per station: a per-(station, element)
    range join against daily_obs costs about a second on the Van Buren store
    (78 of them would double the scan), while one scan per element for the
    whole selection is a fifth of a second and every window mean after that is
    a numpy slice. Memory is days x stations x 4 bytes: 14 MB for 39 stations
    over 126 years, a few hundred MB for a large state. Nationwide would need
    a different shape, and so would the rest of this detector.
    """

    def __init__(self, con: duckdb.DuckDBPyConnection, stations: list[str], element: str):
        self.columns: dict[str, int] = {s: i for i, s in enumerate(stations)}
        self.d0 = 0
        self.m = np.empty((0, len(stations)), dtype=np.float32)
        if not stations:
            return
        values = ", ".join("(?, ?)" for _ in stations)
        params: list[Any] = [p for i, s in enumerate(stations) for p in (s, i)]
        res = con.execute(
            f"WITH s(station_id, col) AS (VALUES {values}) "
            "SELECT s.col, o.date, o.value FROM daily_obs o JOIN s USING (station_id) "
            "WHERE o.element = ? AND isfinite(o.value)",
            [*params, element],
        ).fetchnumpy()
        if res["col"].size == 0:
            return
        days = res["date"].astype("datetime64[D]").astype(np.int64)
        self.d0 = int(days.min())
        self.m = np.full((int(days.max()) - self.d0 + 1, len(stations)), np.nan, dtype=np.float32)
        self.m[days - self.d0, res["col"].astype(np.int64)] = res["value"]

    def window_stats(
        self, station_id: str, begin: dt.date, k: int
    ) -> tuple[int, float | None, float | None]:
        """(n, min, max) of the k-day means of every OTHER station that observed
        all k days from begin; n is 0 and the bounds None when none did."""
        r0 = (begin - EPOCH).days - self.d0
        r1 = r0 + k
        if self.m.size == 0 or r0 < 0 or r1 > self.m.shape[0]:
            return 0, None, None
        block = self.m[r0:r1]
        ok = ~np.isnan(block).any(axis=0)
        col = self.columns.get(station_id)
        if col is not None:
            ok[col] = False
        n = int(ok.sum())
        if n == 0:
            return 0, None, None
        means = block[:, ok].mean(axis=0, dtype=np.float64)
        return n, float(means.min()), float(means.max())


def _screen(
    rows: list[dict[str, Any]],
    *,
    grid: NeighbourGrid | None,
    station_id: str,
    k: int,
    direction: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split candidate rows into (kept, screened) by the neighbour gap. Each
    row gains 'neighbours', 'neighbour_gap' and 'neighbour_anomaly'; screened
    rows also the neighbour min and max. No grid means no screen.

    Two tests, not one. The gap alone says the station stands apart from the
    network; it does not say whether the network was having an ordinary day.
    On a regional outbreak the coldest site in the network legitimately runs
    several degrees below the rest, so the gap is also required to exceed
    `neighbour_anomaly`, the neighbour extreme's own departure from normal in
    the same direction. Ozark's 33.9 C July "low" of 1921 stood 8.3 C above
    neighbours who were 4.5 C above normal (screened); Drake Field's -27.8 C of
    2011-02-10 stood 7.2 C below neighbours who were 18 C below normal (kept).
    The station's own climatology stands in for the neighbours': where a
    neighbour is systematically colder the substitution overstates
    neighbour_anomaly, which errs toward keeping a suspect value that the
    reader can still see the gap on, not toward deleting a record."""
    kept: list[dict[str, Any]] = []
    screened: list[dict[str, Any]] = []
    for r in rows:
        if grid is None:
            kept.append(r)
            continue
        begin = r["date"] - dt.timedelta(days=k - 1)
        n, lo, hi = grid.window_stats(station_id, begin, k)
        r["neighbours"] = n
        r["neighbour_gap"] = None
        if n >= MIN_NEIGHBOURS:
            extreme = hi if direction == "high" else lo
            sign = 1.0 if direction == "high" else -1.0
            gap = sign * (r["value"] - extreme)
            regional = sign * (extreme - r["clim_mean"])
            r["neighbour_gap"] = gap
            r["neighbour_anomaly"] = regional
            if gap >= GAP_C and gap > regional:
                r["neighbour_min"] = lo
                r["neighbour_max"] = hi
                screened.append(r)
                continue
        kept.append(r)
    return kept, screened


def _sift(
    candidates: Any,
    *,
    grid: NeighbourGrid | None,
    station_id: str,
    k: int,
    direction: str,
    top_n: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Screen ranked candidates, widening the pool until top_n survive.

    `candidates(n)` returns the top n rows in rank order. A pool fixed at three
    candidates per slot used to run dry: at USC00037488 a whole 1939 season of
    bad TMIN keys filled the first fifteen candidates by value, so the absolute
    extremes came back with four entries, and a station with twenty such days
    came back with none at all.
    """
    factor = CANDIDATE_FACTOR
    kept: list[dict[str, Any]] = []
    screened: list[dict[str, Any]] = []
    while True:
        want = factor * top_n
        rows = candidates(want)
        kept, screened = _screen(rows, grid=grid, station_id=station_id, k=k, direction=direction)
        if len(kept) >= top_n or len(rows) < want or factor >= MAX_CANDIDATE_FACTOR:
            return kept[:top_n], screened
        factor *= 2


# ----------------------------------------------------------------- regimes


def _regime_split(breaks: list[dict[str, Any]], years: np.ndarray) -> tuple[list[int], int]:
    """Break years (sorted) and the index of the regime holding most of the
    series' distinct years; regime i is the span after the i-th break."""
    break_years = sorted({int(b["break_year"]) for b in breaks})
    if not break_years or years.size == 0:
        return break_years, 0
    regime = np.searchsorted(np.asarray(break_years), years, side="right")
    return break_years, int(np.bincount(regime).argmax())


def _regime_tag(year: int, break_years: list[int], bulk: int) -> dict[str, Any]:
    """Empty when the year sits in the bulk regime; else which side of the
    break that separates it from the bulk it lies on."""
    if not break_years:
        return {}
    r = bisect.bisect_right(break_years, year)
    if r == bulk:
        return {}
    if r < bulk:
        return {"regime": "before", "break_year": break_years[r]}
    return {"regime": "after", "break_year": break_years[r - 1]}


# ---------------------------------------------------------------- findings


def _round(x: Any, nd: int = 2) -> float | None:
    return None if x is None else round(float(x), nd)


def _event_row(
    r: dict[str, Any], *, element: str, direction: str, k: int, regimes: tuple[list[int], int]
) -> dict[str, Any]:
    end: dt.date = r["date"]
    ev: dict[str, Any] = {
        "begin_date": (end - dt.timedelta(days=k - 1)).isoformat(),
        "end_date": end.isoformat(),
        "value": _round(r["value"]),
        "climatology_mean": _round(r["clim_mean"]),
        "anomaly": _round(r["anomaly"]),
        "return_period_years": _round(r["rp_high" if direction == "high" else "rp_low"]),
        # The ranking key, so the reader can see why a row with a smaller
        # return period sits above one with a larger: the pools differ in Y.
        "years_reaching": int(r["years_ge" if direction == "high" else "years_le"]),
        "years_in_pool": int(r["years_in_pool"]),
    }
    if element == "PRCP":
        # z is not meaningful for a skewed, zero-heavy pool; report the ratio instead.
        ev["ratio"] = _round(r["ratio"])
        ev["window_total_mm"] = _round(r["value"] * k)
    else:
        ev["z"] = _round(r["z"])
        if "neighbours" in r:
            ev["neighbours"] = r["neighbours"]
            ev["neighbour_gap"] = _round(r["neighbour_gap"])
        if "neighbour_anomaly" in r:
            ev["neighbour_anomaly"] = _round(r["neighbour_anomaly"])
        if "neighbour_min" in r:
            ev["neighbour_min"] = _round(r["neighbour_min"])
            ev["neighbour_max"] = _round(r["neighbour_max"])
    ev.update(_regime_tag(end.year, *regimes))
    return ev


def _absolute_row(r: dict[str, Any], *, direction: str, regimes: tuple[list[int], int]) -> dict:
    ev = {
        "date": r["date"].isoformat(),
        "value": _round(r["value"]),
        "anomaly": _round(r["anomaly"]),
        "return_period_years": _round(r["rp_high" if direction == "high" else "rp_low"]),
    }
    ev.update(_regime_tag(r["date"].year, *regimes))
    return ev


def _breaks_evidence(breaks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "element": b["element"],
            "break_year": int(b["break_year"]),
            "shift": _round(b["shift"]),
            "score": _round(b["score"], 1),
            "kind": b.get("kind", "step"),
            "ref_stations": list(b.get("ref_stations") or []),
        }
        for b in breaks
    ]


def _fmt(x: float) -> str:
    return f"{x:g}" if float(x).is_integer() else f"{x:.1f}"


def _detail(
    lead: dict[str, Any], *, element: str, k: int, n_screened: int, screen_ran: bool
) -> str:
    when = (
        lead["end_date"] if k == 1 else f"{lead['begin_date']}..{lead['end_date']} ({k}-day mean)"
    )
    if element == "PRCP":
        ratio = "" if lead["ratio"] is None else f" ({_fmt(lead['ratio'])}x)"
        against = f"{lead['climatology_mean']:.1f}{ratio}"
    else:
        against = f"{lead['climatology_mean']:.1f} ({lead['anomaly']:+.1f})"
    line = (
        f"Lead event {when}: {lead['value']:.1f} {UNITS[element]} against a climatology of "
        f"{against}, return period {_fmt(lead['return_period_years'])} of Y = "
        f"{lead['years_in_pool']} years."
    )
    if element in TEMPERATURES and screen_ran:
        line += f" {n_screened} candidate(s) screened out by the neighbour gap."
    elif element in TEMPERATURES:
        # Saying "0 screened out" would claim a screen that never ran.
        line += f" Neighbour screen not run: fewer than {MIN_NEIGHBOURS + 1} stations selected."
    return line


def _combo_finding(
    clim: pl.DataFrame,
    *,
    area: str,
    station_id: str,
    name: str | None,
    element: str,
    k: int,
    direction: str,
    window_days: int,
    top_n: int,
    grid: NeighbourGrid | None,
    breaks: list[dict[str, Any]],
    regimes: tuple[list[int], int],
) -> Finding | None:
    kept, screened = _sift(
        lambda n: top_events(clim, element=element, direction=direction, k=k, top_n=n).to_dicts(),
        grid=grid,
        station_id=station_id,
        k=k,
        direction=direction,
        top_n=top_n,
    )
    if not kept:
        return None
    absolute: list[dict[str, Any]] = []
    if k == 1:
        abs_kept, abs_screened = _sift(
            lambda n: top_by_value(clim, direction=direction, top_n=n).to_dicts(),
            grid=grid,
            station_id=station_id,
            k=1,
            direction=direction,
            top_n=top_n,
        )
        absolute = [_absolute_row(r, direction=direction, regimes=regimes) for r in abs_kept]
        seen = {r["date"] for r in screened}
        screened += [r for r in abs_screened if r["date"] not in seen]
    rows = [_event_row(r, element=element, direction=direction, k=k, regimes=regimes) for r in kept]
    out = [
        _event_row(r, element=element, direction=direction, k=k, regimes=regimes)
        for r in sorted(screened, key=lambda r: r["date"])
    ]
    lead = rows[0]
    rank_cols, _ = _rank_spec(element, direction)
    evidence: dict[str, Any] = {
        "element": element,
        "k_days": k,
        "direction": direction,
        "window_days": window_days,
        "name": name,
        # years_reaching, not return_period: the key is the quotient's
        # numerator, so events is not ordered by the rp printed in each row.
        "ranked_by": ["years_reaching", "|anomaly|" if rank_cols[1] == "abs_anomaly" else "value"],
        "years_in_pool": lead["years_in_pool"],
        "pool_size": int(kept[0]["pool_size"]),
        "events": rows,
        "breaks": _breaks_evidence(breaks),
    }
    if element in TEMPERATURES:
        evidence["screened_out"] = out
    if k == 1:
        evidence["absolute_by"] = "highest value" if direction == "high" else "lowest value"
        evidence["absolute"] = absolute
    return Finding(
        detector=DETECTOR,
        area=area,
        subject=station_id,
        title=_title(element, k, direction),
        detail=_detail(
            lead, element=element, k=k, n_screened=len(out), screen_ran=grid is not None
        ),
        return_period_years=lead["return_period_years"],
        begin_date=dt.date.fromisoformat(lead["begin_date"]),
        end_date=dt.date.fromisoformat(lead["end_date"]),
        holdout="n/a",
        evidence=evidence,
    )


def _coverage_finding(
    area: str,
    station_id: str,
    series: dict[str, pl.DataFrame],
    *,
    name: str | None,
    breaks: list[dict[str, Any]],
) -> Finding:
    per_element: dict[str, Any] = {}
    parts: list[str] = []
    firsts: list[dt.date] = []
    lasts: list[dt.date] = []
    for element, df in series.items():
        if df.height == 0:
            per_element[element] = {
                "first_date": None,
                "last_date": None,
                "years_with_data": 0,
                "complete_years": 0,
            }
            parts.append(f"{element} none")
            continue
        per_year = df.group_by("year").len()
        first, last = df["date"].min(), df["date"].max()
        firsts.append(first)
        lasts.append(last)
        complete = per_year.filter(pl.col("len") >= COMPLETE_YEAR_DAYS).height
        per_element[element] = {
            "first_date": first.isoformat(),
            "last_date": last.isoformat(),
            "years_with_data": per_year.height,
            "complete_years": complete,
        }
        parts.append(
            f"{element} {first.isoformat()}..{last.isoformat()} ({complete} complete years)"
        )
    if breaks:
        steps = ", ".join(f"{b['element']} {b['break_year']} ({b['shift']:+.1f})" for b in breaks)
        parts.append(f"suspected breaks: {steps}")
    else:
        parts.append("no suspected breaks")
    return Finding(
        detector=DETECTOR,
        area=area,
        subject=station_id,
        title="Data coverage",
        detail="; ".join(parts) + ".",
        begin_date=min(firsts) if firsts else None,
        end_date=max(lasts) if lasts else None,
        holdout="n/a",
        evidence={
            "name": name,
            "elements": per_element,
            "complete_year_rule": f">= {COMPLETE_YEAR_DAYS} observed days",
            "breaks": _breaks_evidence(breaks),
        },
    )


def run(
    con: duckdb.DuckDBPyConnection,
    sel: Any,
    *,
    window_days: int = 15,
    top_n: int = 5,
    min_years: int = 30,
) -> list[Finding]:
    """One 'Data coverage' finding per station, then one finding per
    (element, k, direction) that has at least one evaluable day. Elements
    with fewer than min_years distinct years in the loaded series produce no
    extreme findings; the coverage finding still says so."""
    area = sel.area.label
    # dict.fromkeys: a station listed twice would yield two findings with the
    # same finding_id and write_findings would fail on the primary key.
    stations = list(dict.fromkeys(sel.stations))
    grids: dict[str, NeighbourGrid] = {}
    findings: list[Finding] = []
    for station_id in stations:
        name = station_meta(con, station_id)["name"]
        series = {el: with_doy(_finite(load_series(con, station_id, el))) for el in ELEMENTS}
        all_breaks = homogeneity.breaks_for(con, station_id)
        findings.append(_coverage_finding(area, station_id, series, name=name, breaks=all_breaks))
        for element in ELEMENTS:
            base = series[element]
            if base.height == 0 or base["year"].n_unique() < min_years:
                continue
            grid = None
            # The screen needs MIN_NEIGHBOURS others; with fewer stations than
            # that in the selection it can never fire, so skip the fetch.
            if element in TEMPERATURES and len(stations) > MIN_NEIGHBOURS:
                if element not in grids:
                    grids[element] = NeighbourGrid(con, stations, element)
                grid = grids[element]
            breaks = [b for b in all_breaks if b["element"] == element]
            regimes = _regime_split(breaks, base["year"].unique().to_numpy())
            for k in WINDOWS:
                rolled = with_doy(rolling_series(base, k))
                clim = climatology(rolled, window_days=window_days, min_years=min_years)
                if clim.height == 0:
                    continue
                for direction in _directions(element, k):
                    f = _combo_finding(
                        clim,
                        area=area,
                        station_id=station_id,
                        name=name,
                        element=element,
                        k=k,
                        direction=direction,
                        window_days=window_days,
                        top_n=top_n,
                        grid=grid,
                        breaks=breaks,
                        regimes=regimes,
                    )
                    if f is not None:
                        findings.append(f)
    return findings
