"""Census populations -> tract_population and county_population, for the tornado
detector's exposure correction.

A tornado is rated by the damage it does, and F1 needs something to damage,
so the rated-tornado record follows structures as well as weather: the first
real scan's review found that within one storm, cells with few reports carry
about 1.8 times their share of F1+ tornadoes and busy town cells about 0.4.
Any "this place gets more tornadoes" claim has to say how much of the excess
people explain. Census publishes every tract's population at its
population-weighted centroid, which is fine enough to tell a town from the
country around it at the scale the detector works (a few km).

The national file is about 85,000 tracts and 3.6 MB, so it is loaded whole.
Its first column name carries a UTF-8 byte-order mark, so the header is
skipped and the columns are named explicitly rather than trusted.

A 1955 tornado was rated against the houses of 1955, and tracts do not reach
back that far, so county_population holds every county's census count from
1900 to 2020 and the detector scales the tract map county by county. The
1900-1990 counts are Forstall's national table, which census.gov removed
around 2020 without a replacement; the copy fetched is the Internet Archive's
2009 capture of the published file.
"""

from __future__ import annotations

import csv
import io
import re
from pathlib import Path

import duckdb
import httpx
import polars as pl

from wxledger.store import ArrowStream, log_ingest, raw_dir
from wxledger.storm_events import download_file

SOURCE = "census_pop"
VINTAGES = {
    2020: "https://www2.census.gov/geo/docs/reference/cenpop2020/tract/CenPop2020_Mean_TR.txt",
    2010: "https://www2.census.gov/geo/docs/reference/cenpop2010/tract/CenPop2010_Mean_TR.txt",
}

COUNTY_SOURCE = "census_county_pop"
COUNTY_YEARS = tuple(range(1900, 2021, 10))
# "Population of Counties by Decennial Census: 1900 to 1990", compiled by Richard
# Forstall (Census Bureau, 1995). The id_ flag makes the archive return the file's
# original bytes rather than its page wrapper.
FORSTALL_ORIGINAL = "https://www.census.gov/population/www/censusdata/cencounts/files/1900-90.txt"
FORSTALL_URL = (
    "https://web.archive.org/web/20090615010808id_/"
    "http://www.census.gov:80/population/www/censusdata/cencounts/files/1900-90.txt"
)
# The centers-of-population county files, which carry each county's count. 2000 is
# published one state per file.
COUNTY_2000 = "https://www2.census.gov/geo/docs/reference/cenpop2000/county/cou_{st}_{usps}.txt"
COUNTY_FILES = {
    2010: "https://www2.census.gov/geo/docs/reference/cenpop2010/county/CenPop2010_Mean_CO.txt",
    2020: "https://www2.census.gov/geo/docs/reference/cenpop2020/county/CenPop2020_Mean_CO.txt",
}
# Renamed without a boundary change, so one key serves the whole record: Dade became
# Miami-Dade in 1997, Shannon became Oglala Lakota in 2015, Wade Hampton became
# Kusilvak in 2015. Any other change of code is a change of area, and the detector
# falls back to the state's ratio for it rather than guess a crosswalk.
RENAMED = {"12025": "12086", "46113": "46102", "02270": "02158"}

_LOAD = """
INSERT OR REPLACE INTO tract_population
SELECT ?, statefp || countyfp || tractce, population, latitude, longitude
FROM read_csv(?, header = false, skip = 1, columns = {
    'statefp': 'VARCHAR', 'countyfp': 'VARCHAR', 'tractce': 'VARCHAR',
    'population': 'INTEGER', 'latitude': 'DOUBLE', 'longitude': 'DOUBLE'})
WHERE latitude IS NOT NULL AND longitude IS NOT NULL
"""


def load_file(con: duckdb.DuckDBPyConnection, path: Path | str, vintage: int) -> int:
    """Replace one vintage's tracts with the file's rows; returns rows loaded."""
    con.begin()
    try:
        con.execute("DELETE FROM tract_population WHERE vintage = ?", [vintage])
        con.execute(_LOAD, [vintage, Path(path).as_posix()])
        con.commit()
    except Exception:
        con.rollback()
        raise
    return con.execute(
        "SELECT count(*) FROM tract_population WHERE vintage = ?", [vintage]
    ).fetchone()[0]


def ensure_population(
    con: duckdb.DuckDBPyConnection,
    data_dir: Path | str,
    *,
    vintage: int = 2020,
    force: bool = False,
    client: httpx.Client | None = None,
) -> dict[str, object]:
    """Load one census vintage, skipping when it is already loaded."""
    if vintage not in VINTAGES:
        raise ValueError(f"no tract population file known for {vintage}; have {sorted(VINTAGES)}")
    have = con.execute(
        "SELECT count(*) FROM tract_population WHERE vintage = ?", [vintage]
    ).fetchone()[0]
    if have and not force:
        return {"vintage": vintage, "rows_loaded": have, "skipped": True}
    url = VINTAGES[vintage]
    dest = raw_dir(data_dir, "census") / url.rsplit("/", 1)[-1]
    if force or not dest.exists():
        download_file(url, dest, client=client)
    n = load_file(con, dest, vintage)
    log_ingest(con, SOURCE, f"tracts:{vintage}", url=url, rows_loaded=n)
    return {"vintage": vintage, "rows_loaded": n, "skipped": False}


# ------------------------------------------------------------------ counties


def parse_forstall(text: str) -> tuple[list[tuple[int, str, int]], dict[str, str]]:
    """(year, county, population) rows and {state FIPS: postal code} from the
    1900-1990 table. The header names the census years in column order, and '---'
    is a census taken before the county existed."""
    years: list[int] = []
    rows: list[tuple[int, str, int]] = []
    states: dict[str, str] = {}
    for line in text.splitlines():
        tok = line.split()
        if not years:
            if tok[:1] == ["FIPS"]:
                years = [int(t) for t in tok[1:]]
            continue
        if len(tok) < len(years) + 2 or not re.fullmatch(r"\d{5}", tok[0]):
            continue
        fips, values, usps = tok[0], tok[1 : 1 + len(years)], tok[1 + len(years)]
        if fips.endswith("000"):
            if fips != "00000":
                states[fips[:2]] = usps
            continue
        key = RENAMED.get(fips, fips)
        rows += [(y, key, int(v)) for y, v in zip(years, values, strict=True) if v != "---"]
    return rows, states


def parse_county_file(text: str, year: int) -> list[tuple[int, str, int]]:
    """(year, county, population) rows from a centers-of-population county file.

    2010 and 2020 open with a header row and 2000 has none, but every row ends in
    population, latitude, longitude after the state and county codes, so population
    is read third from the end and a county name holding a comma cannot shift it.
    """
    rows = []
    for rec in csv.reader(io.StringIO(text.lstrip("﻿"))):
        if len(rec) < 5 or rec[0].strip() == "STATEFP":
            continue
        fips = rec[0].strip().zfill(2) + rec[1].strip().zfill(3)
        rows.append((year, RENAMED.get(fips, fips), int(rec[-3])))
    return rows


def load_counties(con: duckdb.DuckDBPyConnection, rows: list[tuple[int, str, int]]) -> int:
    """Replace county_population with `rows`. Plain INSERT after the DELETE, so a
    parse that produced one county twice fails loudly instead of keeping either."""
    df = pl.DataFrame(
        rows,
        schema={"year": pl.Int32, "county_fips": pl.Utf8, "population": pl.Int64},
        orient="row",
    )
    view = "_wx_county_population"
    con.register(view, ArrowStream(df))
    try:
        con.begin()
        con.execute("DELETE FROM county_population")
        con.execute(
            f"INSERT INTO county_population SELECT year, county_fips, population FROM {view}"
        )
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.unregister(view)
    return len(rows)


def ensure_county_population(
    con: duckdb.DuckDBPyConnection,
    data_dir: Path | str,
    *,
    force: bool = False,
    client: httpx.Client | None = None,
) -> dict[str, object]:
    """Every county's census count, 1900 to 2020, skipping when all thirteen
    censuses are loaded. Raw files are kept in raw/census, so a reload is offline."""
    have = con.execute("SELECT count(DISTINCT year) FROM county_population").fetchone()[0]
    if have == len(COUNTY_YEARS) and not force:
        n = con.execute("SELECT count(*) FROM county_population").fetchone()[0]
        return {"rows_loaded": n, "skipped": True}
    dest = raw_dir(data_dir, "census")

    def fetch(url: str) -> str:
        path = dest / url.rsplit("/", 1)[-1]
        if force or not path.exists():
            download_file(url, path, client=client)
        # Only codes and counts are read; a county name in Latin-1 must not stop the load.
        return path.read_bytes().decode("utf-8", errors="replace")

    rows, states = parse_forstall(fetch(FORSTALL_URL))
    logs = [("counties:1900-1990", FORSTALL_URL, len(rows))]
    n_2000 = 0
    for st, usps in sorted(states.items()):
        got = parse_county_file(fetch(COUNTY_2000.format(st=st, usps=usps.lower())), 2000)
        rows += got
        n_2000 += len(got)
    logs.append(("counties:2000", COUNTY_2000, n_2000))
    for year, url in COUNTY_FILES.items():
        got = parse_county_file(fetch(url), year)
        rows += got
        logs.append((f"counties:{year}", url, len(got)))
    n = load_counties(con, rows)
    for key, url, k in logs:
        log_ingest(con, COUNTY_SOURCE, key, url=url, rows_loaded=k)
    return {"rows_loaded": n, "skipped": False}
