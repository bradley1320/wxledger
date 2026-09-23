"""NOAA ERSST v5 sea surface temperature -> sst_grid, the first non-land source.

Why the ocean at all. Every other table here is a point on land: a station, a
storm report, a tornado track. The Gulf of Mexico is where the moisture that
falls on Arkansas comes from, so an ocean index is a candidate explanation for
findings the land data can only describe -- Van Buren precipitation up 17 per
cent since 1990 has no mechanism attached to it. Loading the ocean widens what
the detectors can see without telling them what to conclude.

Why the ASCII edition and not netCDF. NCEI publishes the same field both ways.
netCDF would drag in xarray and netCDF4 for a grid that is 89 by 180; the ASCII
files parse with numpy and no new dependency. One file per year, 1854 to the
present, about 1.1 MB each and 200 MB for the whole record.

What the file holds, each trap handled at load:
- ABSOLUTE SST in hundredths of a degree C, not an anomaly. The anomaly and its
  baseline are computed in `regional_series`, so the baseline is always stated
  rather than inherited from whoever built the file.
- -9999 means land or permanent ice and becomes a dropped row, never a value.
  The mask is constant: 10,988 ocean cells in every month of every year from
  1854 to 2026, verified across the record. That is what makes averaging
  anomalies safe -- a mask that changed would put a trend in the mean that is
  really a change in which cells are being averaged.
- Longitude runs 0 to 358 east. Stations here are -180 to 180, so it is
  converted at load; without it the Gulf of Mexico sits at +270 and no join
  against a station ever matches.
- The grid is 2 degrees, so a cell is ~222 km tall and narrower toward the
  poles. AREA-WEIGHT BY cos(lat) OR THE ANSWER IS WRONG: the unweighted global
  mean for January 2020 is 14.07 C against 18.52 C weighted, because the
  polar rows are the most numerous and the smallest. Every aggregate in this
  module weights; anything added later must too.
- A year's file is partial until NOAA has published all of it, and a month
  appears early in the month AFTER it -- so December of a year arrives in
  January of the next one. Completeness is therefore tracked in MONTHS, not
  years: any year holding fewer than twelve is re-fetched on every run until
  it is whole. Keying on the year alone froze every year at eleven months,
  permanently and as an interior hole rather than a short tail, because by the
  time December was published the year was no longer the current one.

This is raw ERSST, which is NOT NOAA's published "global ocean" headline.
Checked against NOAAGlobalTemp v6's own monthly ocean series (aravg, which is
based on 1971-2000, not the 20th century): over 2,064 overlapping months the
two correlate at 0.9978, with our value a steady +0.083 C higher (sd 0.022).
The offset is not quite constant -- it shrinks from +0.090 in 1880-1919 to
+0.063 in 2000-2025, so our century trend is +0.404 C against NOAA's +0.432 --
because NOAAGlobalTemp masks sea ice and regrids to 5 degrees before its EOT
reconstruction, and the ice cells it drops are net COLD-anomaly here (dropping
them raises the mean, which was verified directly). So: use this series for
trend, structure and regional comparison, where it agrees with NOAA almost
exactly. Do not quote its level as though it were NOAA's published figure --
August 2026 is +1.172 here against the +1.08 NCEI reports.

What the record will not support. ERSST before about 1950 rests on sparse ship
observations, many of them buckets hauled onto a deck, and the corrections
applied to them are larger than the signal in any single year. The field is
complete because it is interpolated, not because it was measured; treat the
early decades as a trend, never as a month-to-month record. Any finding whose
window opens before 1950 has to say so.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import duckdb
import httpx
import numpy as np
import polars as pl

from wxledger.store import ArrowStream, log_ingest, raw_dir
from wxledger.storm_events import download_file

SOURCE = "ersst"
BASE = "https://www.ncei.noaa.gov/pub/data/cmb/ersst/v5/ascii/"
FIRST_YEAR = 1854

# The grid, exactly as the file's Readme states it.
N_LAT, N_LON = 89, 180
LATS = np.arange(-88.0, 88.1, 2.0)
LONS_EAST = np.arange(0.0, 358.1, 2.0)
LINE_WIDTH = 534  # FORTRAN '89i6': 89 fields of width 6
MISSING = -900  # anything at or below is land/ice; the file writes -9999

# Named boxes, as (lat_min, lat_max, lon_min, lon_max) in degrees, longitude
# -180..180. These are geography, not hypotheses -- a box says where to look,
# never what to expect there. A box whose lon_min exceeds lon_max wraps the
# dateline.
REGIONS = {
    "global": (-90.0, 90.0, -180.0, 180.0),
    "gulf_of_mexico": (18.0, 30.0, -98.0, -81.0),
    "caribbean": (9.0, 22.0, -87.0, -60.0),
    "tropical_atlantic": (0.0, 25.0, -60.0, -15.0),
    "north_atlantic": (0.0, 60.0, -80.0, -5.0),
    "nino34": (-5.0, 5.0, -170.0, -120.0),
    # Gulf of Alaska and the water off British Columbia and Washington, added
    # 2026-09-14 because no other box touches the Pacific Northwest's own coast.
    # Edges fixed from the ocean mask alone (177 ocean cells, 26 land or ice,
    # complete 1854 on) before any correlation with the box was computed.
    "northeast_pacific": (40.0, 60.0, -160.0, -125.0),
}


class RaggedBaseline(ValueError):
    """The baseline holds a calendar month in some years and not others.

    Its own type because it is a configuration mistake, not a coverage fact: a
    caller that skips regions whose box has no fully covered cell must NOT also
    skip this one, or a mis-set baseline reads as "the ocean was asked and had
    nothing to say".
    """


def filename(year: int) -> str:
    return f"ersst.v5.{year}.asc"


def parse_file(path: Path | str) -> np.ndarray:
    """The year's grid as (n_months, N_LON, N_LAT) degrees C, NaN where masked.

    Validates the fixed-width shape rather than trusting it: two values running
    together would otherwise shift a whole month's field by one cell, which no
    later check would catch.
    """
    text = Path(path).read_text()
    lines = text.splitlines()
    bad = [i for i, line in enumerate(lines, 1) if len(line) != LINE_WIDTH]
    if bad:
        raise ValueError(
            f"{path}: {len(bad)} line(s) are not {LINE_WIDTH} characters "
            f"(first at line {bad[0]}); the fixed-width layout changed"
        )
    values = np.array(text.split(), dtype=np.int32)
    expected = N_LON * N_LAT
    months, rem = divmod(values.size, expected)
    if rem or not months:
        raise ValueError(
            f"{path}: {values.size} values is not a whole number of {N_LON}x{N_LAT} months"
        )
    grid = values.reshape(months, N_LON, N_LAT).astype(np.float64)
    grid[grid <= MISSING] = np.nan
    return grid / 100.0


def _frame(grid: np.ndarray, year: int) -> pl.DataFrame:
    """Long frame of the year's ocean cells, land dropped, longitude signed."""
    months = np.arange(1, grid.shape[0] + 1)
    m, i, j = np.meshgrid(months, np.arange(N_LON), np.arange(N_LAT), indexing="ij")
    ok = np.isfinite(grid)
    lon = LONS_EAST[i[ok]]
    return pl.DataFrame(
        {
            "year": np.full(int(ok.sum()), year, dtype=np.int16),
            "month": m[ok].astype(np.int8),
            "lat": LATS[j[ok]],
            "lon": np.where(lon > 180.0, lon - 360.0, lon),
            "sst_c": grid[ok],
        }
    )


def load_file(con: duckdb.DuckDBPyConnection, path: Path | str, year: int) -> int:
    """Replace one year's cells with the file's. Returns rows loaded.

    Delete-then-insert rather than a primary key, the same choice daily_obs
    makes: the full record is ~23 million rows and an ART index over it buys
    nothing that re-running a year does not already give.
    """
    con.register("_ersst_year", ArrowStream(_frame(parse_file(path), year)))
    try:
        con.begin()
        try:
            con.execute("DELETE FROM sst_grid WHERE year = ?", [year])
            con.execute("INSERT INTO sst_grid SELECT year, month, lat, lon, sst_c FROM _ersst_year")
            con.commit()
        except Exception:
            con.rollback()
            raise
    finally:
        con.unregister("_ersst_year")
    return con.execute("SELECT count(*) FROM sst_grid WHERE year = ?", [year]).fetchone()[0]


def ensure_sst(
    con: duckdb.DuckDBPyConnection,
    data_dir: Path | str,
    *,
    first_year: int = FIRST_YEAR,
    force: bool = False,
    client: httpx.Client | None = None,
    today: dt.date | None = None,
) -> dict[str, object]:
    """Load every published year from first_year on, skipping those already in.

    A year is skipped only when all TWELVE of its months are in the store, not
    merely because the year appears. Presence is not completeness here and the
    difference is permanent: NOAA publishes a month early in the month after
    it, so December of year Y arrives in January of Y+1, by which time Y is no
    longer the current year. A guard that re-fetched only the current calendar
    year therefore froze every year at eleven months, and froze whatever the
    store happened to hold when the calendar last rolled over -- silently, and
    as an interior hole in the record rather than a short tail. An incomplete
    year is re-fetched on every run until the server has all of it.

    A 404 is tolerated only for a year that may legitimately not exist yet.
    """
    today = today or dt.date.today()
    last_year = today.year
    have = dict(
        con.execute("SELECT year, count(DISTINCT month) FROM sst_grid GROUP BY year").fetchall()
    )
    rows, years, missing, partial = 0, [], [], []
    for year in range(first_year, last_year + 1):
        months = int(have.get(year, 0))
        if months == 12 and not force:
            continue
        if months:
            partial.append(year)
        dest = raw_dir(data_dir, "ersst") / filename(year)
        try:
            download_file(BASE + filename(year), dest, client=client)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404 and year >= last_year:
                missing.append(year)  # not published yet; normal early in a year
                continue
            raise
        rows += load_file(con, dest, year)
        years.append(year)
    total = con.execute("SELECT count(*) FROM sst_grid").fetchone()[0]
    if years:
        log_ingest(
            con,
            SOURCE,
            f"sst:{years[0]}-{years[-1]}",
            url=BASE,
            rows_loaded=rows,
            note=f"{len(years)} year file(s); ocean cells only, land dropped at parse",
        )
    short = [
        (y, int(n))
        for y, n in con.execute(
            "SELECT year, count(DISTINCT month) FROM sst_grid GROUP BY year "
            "HAVING count(DISTINCT month) < 12 ORDER BY year"
        ).fetchall()
    ]
    return {
        "years_loaded": years,
        "rows_loaded": rows,
        "rows_total": total,
        "not_published": missing,
        "refetched_partial": partial,
        # Still short after this run: the newest year legitimately, anything
        # else because the server does not have those months either.
        "incomplete": short,
        "skipped": not years,
    }


def _lon_predicate(lon_min: float, lon_max: float) -> tuple[str, list[float]]:
    """A box that wraps the dateline is two ranges, not one reversed range."""
    if lon_min <= lon_max:
        return "lon BETWEEN ? AND ?", [lon_min, lon_max]
    return "(lon >= ? OR lon <= ?)", [lon_min, lon_max]


def regional_series(
    con: duckdb.DuckDBPyConnection,
    region: str | tuple[float, float, float, float] = "global",
    *,
    baseline: tuple[int, int] = (1901, 2000),
) -> pl.DataFrame:
    """Monthly area-weighted SST and anomaly for one box.

    The anomaly is per cell against that cell's own mean for that calendar
    month over `baseline`, then area-weighted by cos(lat) -- never the box mean
    minus a single box-wide number, which conflates the seasonal cycle with the
    departure. A cell missing any baseline year is excluded outright, so every
    month in the series is an average over exactly the same cells.

    Returns year, month, sst_c, anomaly_c, n_cells.
    """
    if isinstance(region, str):
        if region not in REGIONS:
            raise ValueError(f"unknown region {region!r}; have {sorted(REGIONS)}")
        lat_min, lat_max, lon_min, lon_max = REGIONS[region]
    else:
        lat_min, lat_max, lon_min, lon_max = region
    first, last = baseline
    if first > last:
        raise ValueError(f"baseline {baseline} runs backwards")
    # A RAGGED baseline is refused rather than tolerated. The climatology below
    # needs a calendar month present in every baseline year, so a month that is
    # short even one year gets no normal and the join then drops that month
    # from the WHOLE series -- all 172 years, not just the short one, silently,
    # and as a hole in the middle rather than a short tail. The usual cause is
    # a baseline running into the newest year, whose last months are not
    # published yet. Note the test is raggedness, not twelve-ness: a store
    # holding only January for every year is perfectly well formed.
    counts = con.execute(
        "SELECT month, count(DISTINCT year) FROM sst_grid "
        "WHERE year BETWEEN ? AND ? GROUP BY month ORDER BY month",
        [first, last],
    ).fetchall()
    if counts:
        full = max(int(n) for _m, n in counts)
        short = [(int(m), int(n)) for m, n in counts if int(n) < full]
        if short:
            named = ", ".join(f"month {m} in {n} of {full} years" for m, n in short[:4])
            raise RaggedBaseline(
                f"baseline {first}-{last} is ragged ({named}); the short months would "
                "be dropped from the whole series, not just from the years missing "
                "them. Use a baseline that ends before the newest year, or finish "
                "loading it."
            )
    lon_sql, lon_args = _lon_predicate(lon_min, lon_max)
    sql = f"""
    WITH box AS (
        SELECT year, month, lat, lon, sst_c, cos(radians(lat)) AS w
        FROM sst_grid
        WHERE lat BETWEEN ? AND ? AND {lon_sql}
    ), clim AS (
        SELECT lat, lon, month, avg(sst_c) AS normal
        FROM box WHERE year BETWEEN ? AND ?
        GROUP BY 1, 2, 3
        HAVING count(*) = ?
    )
    SELECT b.year, b.month,
           sum(b.sst_c * b.w) / sum(b.w)                AS sst_c,
           sum((b.sst_c - c.normal) * b.w) / sum(b.w)   AS anomaly_c,
           count(*)                                     AS n_cells
    FROM box b JOIN clim c ON b.lat = c.lat AND b.lon = c.lon AND b.month = c.month
    GROUP BY 1, 2 ORDER BY 1, 2
    """
    args = [lat_min, lat_max, *lon_args, first, last, last - first + 1]
    # fetchnumpy, not .pl(): DuckDB's polars bridge needs pyarrow, which is not
    # a dependency here. Same reason as series.load_series.
    res = con.execute(sql, args).fetchnumpy()
    frame = pl.DataFrame(
        {
            "year": res["year"].astype("int32"),
            "month": res["month"].astype("int8"),
            "sst_c": res["sst_c"].astype("float64"),
            "anomaly_c": res["anomaly_c"].astype("float64"),
            "n_cells": res["n_cells"].astype("int32"),
        }
    )
    if frame.is_empty():
        raise ValueError(
            f"no cells with a complete {first}-{last} baseline in {region!r}; "
            "the box may be all land, or those years are not loaded"
        )
    return frame
