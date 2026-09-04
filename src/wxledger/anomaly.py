"""Day-of-year anomaly detector with empirical return periods.

Every day (and 7- and 30-day mean) is compared with the pool of values that
fell within a window of the same calendar day in every year of the record.
Pooling neighbouring days is what makes a per-day climatology stable: one
day alone gives Y values, the pool gives ~31 Y, enough for a standard
deviation and an empirical tail. Return periods are counted, not fitted,
so they can never exceed the record length; the detail says so.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import duckdb
import numpy as np
import polars as pl

from wxledger.findings import Finding
from wxledger.series import load_series, station_meta, with_doy

DETECTOR = "anomaly"
ELEMENTS = ("TMAX", "TMIN", "PRCP")
WINDOWS = (1, 7, 30)
DOYS = 365
COMPLETE_YEAR_DAYS = 360
UNITS = {"TMAX": "degC", "TMIN": "degC", "PRCP": "mm/day"}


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
    clim_mean is 0), rp_high = Y / #(pool >= value) and rp_low = Y / #(pool
    <= value). The pool max therefore has rp_high == Y. Rows whose doy pool
    has fewer than min_years years are dropped.

    Each doy's pool is sorted once and every day on that doy is placed with
    searchsorted; the row's own value is in its pool, which is what keeps
    rp_high >= 1 and makes the record itself the cap.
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
    offsets = range(-window_days, window_days + 1)
    for d in range(1, DOYS + 1):
        own = by_doy[d - 1]
        if own.size == 0:
            continue
        idx = np.concatenate([by_doy[(d - 1 + off) % DOYS] for off in offsets])
        pool = val[idx]
        y = np.unique(year[idx]).size
        if y < min_years:
            continue
        pool_sorted = np.sort(pool)
        p = pool_sorted.size
        v = val[own]
        clim_mean[own] = pool.mean()
        clim_std[own] = pool.std(ddof=1) if p > 1 else np.nan
        years_in_pool[own] = y
        pool_size[own] = p
        n_ge[own] = p - np.searchsorted(pool_sorted, v, side="left")
        n_le[own] = np.searchsorted(pool_sorted, v, side="right")

    out = df.with_columns(
        clim_mean=pl.Series(clim_mean),
        clim_std=pl.Series(clim_std),
        years_in_pool=pl.Series(years_in_pool),
        pool_size=pl.Series(pool_size),
        n_ge=pl.Series(n_ge),
        n_le=pl.Series(n_le),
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
        rp_high=pl.col("years_in_pool") / pl.col("n_ge"),
        rp_low=pl.col("years_in_pool") / pl.col("n_le"),
    ).drop("n_ge", "n_le")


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
            "anomaly": pl.Float64,
            "z": pl.Float64,
            "ratio": pl.Float64,
            "rp_high": pl.Float64,
            "rp_low": pl.Float64,
        }
    )


def _rank_spec(element: str, direction: str) -> tuple[list[str], list[bool]]:
    """How 'most extreme' is decided. Temperatures rank by z, which is
    meaningful for a near-Gaussian pool and removes the seasonal change in
    spread. Precipitation is skewed and zero-heavy, so z is not meaningful;
    it ranks by empirical return period with the raw value breaking ties."""
    if element == "PRCP":
        if direction == "high":
            return ["rp_high", "value"], [True, True]
        return ["rp_low", "value"], [True, False]
    return ["z"], [direction == "high"]


def top_events(
    df: pl.DataFrame, *, element: str, direction: str, k: int, top_n: int
) -> pl.DataFrame:
    """The top_n distinct events: take the best-ranked day, drop every day
    within k days of it, repeat. Without the suppression a single hot week
    fills all five slots with consecutive dates."""
    cols, desc = _rank_spec(element, direction)
    ranked = df.drop_nulls(subset=cols).sort(cols, descending=desc, nulls_last=True)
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
    span = "days" if k == 1 else f"{k}-day spells"
    return f"Most extreme {adjective} {span} ({element})"


def _event_row(r: dict[str, Any], *, element: str, direction: str, k: int) -> dict[str, Any]:
    end: dt.date = r["date"]
    ev = {
        "begin_date": (end - dt.timedelta(days=k - 1)).isoformat(),
        "end_date": end.isoformat(),
        "value": round(r["value"], 3),
        "climatology_mean": round(r["clim_mean"], 3),
        "anomaly": round(r["anomaly"], 3),
        "return_period_years": round(r["rp_high" if direction == "high" else "rp_low"], 3),
        "years_in_pool": int(r["years_in_pool"]),
    }
    if element == "PRCP":
        # z is not meaningful for a skewed, zero-heavy pool; report the ratio instead.
        ev["ratio"] = None if r["ratio"] is None else round(r["ratio"], 3)
        ev["window_total_mm"] = round(r["value"] * k, 3)
    else:
        ev["z"] = None if r["z"] is None else round(r["z"], 3)
    return ev


def _combo_finding(
    clim: pl.DataFrame,
    *,
    area: str,
    station_id: str,
    element: str,
    k: int,
    direction: str,
    window_days: int,
    top_n: int,
    station: dict[str, Any],
) -> Finding | None:
    top = top_events(clim, element=element, direction=direction, k=k, top_n=top_n)
    if top.height == 0:
        return None
    rows = [
        _event_row(r, element=element, direction=direction, k=k) for r in top.iter_rows(named=True)
    ]
    lead = top.row(0, named=True)
    y = int(lead["years_in_pool"])
    p = int(lead["pool_size"])
    unit = UNITS[element]
    what = "daily value" if k == 1 else f"trailing {k}-day mean"
    rank_cols, _ = _rank_spec(element, direction)
    ranking = (
        "z, the anomaly in pool standard deviations"
        if rank_cols[0] == "z"
        else f"empirical return period ({rank_cols[0]}), ties broken by the value"
    )
    tail = "at least as large" if direction == "high" else "at least as small"
    detail = (
        f"{element} {what} in {unit}, compared with its calendar-day climatology. Pool for a "
        f"day: every {element} {what} within {window_days} days either side of that day of "
        f"the year (circular over a 365-day index with Feb 29 folded onto Feb 28), across "
        f"all years of the record; for the top event that is Y = {y} years and {p} values, "
        f"and the day's own value is in its pool. Anomaly = value - pool mean"
        + ("; z = anomaly / pool standard deviation. " if element != "PRCP" else ". ")
        + f"Return period = Y / (number of pool values {tail} as the observed one), so it "
        f"is empirical, not fitted: it is capped at Y = {y} years, which is what the record "
        f"itself scores, and it cannot say how rare a beyond-record value is. Events are "
        f"ranked by {ranking}; after each event every day within {k} days of it is set "
        f"aside so one episode fills one slot. Only windows with all {k} days observed and "
        f"days whose pool holds at least the minimum number of years are evaluated."
    )
    return Finding(
        detector=DETECTOR,
        area=area,
        subject=station_id,
        title=_title(element, k, direction),
        detail=detail,
        return_period_years=rows[0]["return_period_years"],
        begin_date=lead["date"] - dt.timedelta(days=k - 1),
        end_date=lead["date"],
        holdout="n/a",
        evidence={
            "element": element,
            "k_days": k,
            "direction": direction,
            "window_days": window_days,
            "ranked_by": rank_cols[0],
            "years_in_pool": y,
            "pool_size": p,
            "events": rows,
            "station": station,
        },
    )


def _coverage_finding(
    area: str, station_id: str, series: dict[str, pl.DataFrame], station: dict[str, Any]
) -> Finding:
    per_element: dict[str, Any] = {}
    firsts: list[dt.date] = []
    lasts: list[dt.date] = []
    for element, df in series.items():
        if df.height == 0:
            per_element[element] = {
                "first_date": None,
                "last_date": None,
                "days": 0,
                "years_with_data": 0,
                "complete_years": 0,
            }
            continue
        per_year = df.group_by("year").len()
        first, last = df["date"].min(), df["date"].max()
        firsts.append(first)
        lasts.append(last)
        per_element[element] = {
            "first_date": first.isoformat(),
            "last_date": last.isoformat(),
            "days": df.height,
            "years_with_data": per_year.height,
            "complete_years": per_year.filter(pl.col("len") >= COMPLETE_YEAR_DAYS).height,
        }
    return Finding(
        detector=DETECTOR,
        area=area,
        subject=station_id,
        title="Data coverage",
        detail=(
            "First and last observed date, number of observed days, years with any data and "
            f"complete years (at least {COMPLETE_YEAR_DAYS} observed days in the calendar "
            "year) for TMAX, TMIN and PRCP, after quality-flagged values were dropped at "
            "ingest. Read every other finding for this station against this: a return "
            "period is capped at the number of years in the pool, and a gap makes every "
            "7- and 30-day window that touches it disappear."
        ),
        begin_date=min(firsts) if firsts else None,
        end_date=max(lasts) if lasts else None,
        holdout="n/a",
        evidence={
            "elements": per_element,
            "complete_year_rule": f">= {COMPLETE_YEAR_DAYS} observed days",
            "station": station,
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
    with fewer than min_years years produce no anomaly findings; the
    coverage finding still says so."""
    area = sel.area.label
    findings: list[Finding] = []
    # dict.fromkeys: a station listed twice would yield two findings with the
    # same finding_id and write_findings would fail on the primary key.
    for station_id in dict.fromkeys(sel.stations):
        station = station_meta(con, station_id)
        series = {el: with_doy(load_series(con, station_id, el)) for el in ELEMENTS}
        findings.append(_coverage_finding(area, station_id, series, station))
        for element in ELEMENTS:
            base = series[element]
            if base.height == 0 or base["year"].n_unique() < min_years:
                continue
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
                        element=element,
                        k=k,
                        direction=direction,
                        window_days=window_days,
                        top_n=top_n,
                        station=station,
                    )
                    if f is not None:
                        findings.append(f)
    return findings
