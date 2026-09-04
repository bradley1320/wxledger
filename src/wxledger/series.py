"""Per-station series helpers shared by the station detectors (records, anomaly).

Everything here is one station and one element at a time. A century of daily
values is under 40k rows, so pulling it into a polars frame is fine; the rule
in CLAUDE.md about never materialising a table is about nationwide tables.
"""

from __future__ import annotations

from typing import Any

import duckdb
import polars as pl

SERIES_SCHEMA: dict[str, pl.DataType] = {"date": pl.Date, "value": pl.Float64}
META_ELEMENTS = ("TMAX", "TMIN", "PRCP")


def load_series(con: duckdb.DuckDBPyConnection, station_id: str, element: str) -> pl.DataFrame:
    """One station's daily series for one element.

    Columns date (Date) and value (Float64), sorted by date, no nulls, one row
    per date. Empty frame with the same schema when the store has nothing.

    Goes through fetchnumpy rather than DuckDB's .pl(): the polars bridge needs
    pyarrow, which is not a dependency. daily_obs has no primary key (see
    store.py), so if a date ever carries two rows they are averaged rather than
    letting a duplicate masquerade as two observations. NaN values are dropped
    here, not downstream: value is NOT NULL so a NaN is the one way a bad row
    can get in, and one NaN poisons a whole climatology pool (its mean, std and
    every comparison become NaN, and polars sorts NaN as the largest value, so
    it would come out as the top event).
    """
    res = con.execute(
        "SELECT date, avg(value) AS value FROM daily_obs "
        "WHERE station_id = ? AND element = ? AND NOT isnan(value) "
        "GROUP BY date ORDER BY date",
        [station_id, element],
    ).fetchnumpy()
    df = pl.DataFrame({"date": res["date"], "value": res["value"]})
    return (
        df.select(pl.col("date").cast(pl.Date), pl.col("value").cast(pl.Float64))
        .drop_nulls()
        .sort("date")
    )


def with_doy(df: pl.DataFrame) -> pl.DataFrame:
    """Add year (Int32) and doy (Int16), a 365-day day-of-year index.

    Why not the plain ordinal day: in a leap year every date from Mar 1 onward
    has an ordinal one higher than in other years, so a climatology window
    keyed on ordinal day would drift by a day every fourth year, and Dec 31
    would carry a doy (366) that exists one year in four. Instead Feb 29 is
    folded onto Feb 28 (doy 59) and every later day shifts back by one, so a
    given calendar day always shares one doy: Mar 1 is 60 and Dec 31 is 365
    in every year. Feb 28 and Feb 29 of a leap year both land on 59; callers
    that need one value per (year, doy) pick the more extreme.
    """
    ordinal = pl.col("date").dt.ordinal_day()
    leap_after_feb28 = pl.col("date").dt.is_leap_year() & (ordinal > 59)
    return df.with_columns(
        pl.col("date").dt.year().cast(pl.Int32).alias("year"),
        pl.when(leap_after_feb28).then(ordinal - 1).otherwise(ordinal).cast(pl.Int16).alias("doy"),
    )


def station_meta(con: duckdb.DuckDBPyConnection, station_id: str) -> dict[str, Any]:
    """name, lat, lon, state from stations plus first_year / last_year from
    station_inventory (min first / max last across TMAX, TMIN, PRCP). Any
    field the store does not have is None; never raises for an unknown id."""
    row = con.execute(
        "SELECT name, lat, lon, state FROM stations WHERE station_id = ?", [station_id]
    ).fetchone()
    name, lat, lon, state = row if row else (None, None, None, None)
    inv = con.execute(
        "SELECT min(first_year), max(last_year) FROM station_inventory "
        "WHERE station_id = ? AND element IN (?, ?, ?)",
        [station_id, *META_ELEMENTS],
    ).fetchone()
    first_year, last_year = inv if inv else (None, None)
    return {
        "name": name,
        "lat": lat,
        "lon": lon,
        "state": state,
        "first_year": first_year,
        "last_year": last_year,
    }
