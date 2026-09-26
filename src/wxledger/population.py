"""Census populations -> tract_population, county_population and tract_housing,
for the tornado detector's exposure correction.

A tornado is rated by the damage it does, and F1 needs something to damage,
so the rated-tornado record follows structures as well as weather: the first
real scan's review found that within one storm, cells with few reports carry
about 1.8 times their share of F1+ tornadoes and busy town cells about 0.4.
Any "this place gets more tornadoes" claim has to say how much of the excess
people explain. Census publishes every tract's population at a point, which
is fine enough to tell a town from the country around it at the scale the
detector works (a few km).

A 1955 tornado was rated against the houses of 1955, so the detector needs a
map per census, and census_maps builds one. From 1990, the first census to
cover the whole country with tracts, the map is that census's own tracts. The
2000-2020 files are national and small; 1990's come inside each state's STF1A
summary file (830 MB in all, of which only the tract records are kept).
Before 1990 no tract map exists, so the 1990 map is carried back: each
county is scaled to its own count that year (county_population), and inside
the county people are moved by the age of the housing still standing in each
2020 tract (tract_housing), since a tract whose houses all went up after 1970
held few people in 1960. The 1900-1990 county counts are Forstall's national
table, which census.gov removed around 2020 without a replacement; the copy
fetched is the Internet Archive's 2009 capture of the published file.
"""

from __future__ import annotations

import csv
import io
import math
import re
import zipfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import duckdb
import httpx
import numpy as np
import polars as pl

from wxledger.store import ArrowStream, log_ingest, raw_dir
from wxledger.storm_events import download_file

SOURCE = "census_pop"
# 2000's file has no header and gives an empty tract "+." for a point.
VINTAGES = {
    2020: "https://www2.census.gov/geo/docs/reference/cenpop2020/tract/CenPop2020_Mean_TR.txt",
    2010: "https://www2.census.gov/geo/docs/reference/cenpop2010/tract/CenPop2010_Mean_TR.txt",
    2000: "https://www2.census.gov/geo/docs/reference/cenpop2000/tract/tract_pop.txt",
    1990: "https://www2.census.gov/census_1990/STF1A_ASCII/90STF1A-{usps}.ZIP",
}

HOUSING_SOURCE = "acs_housing_age"
# The last ACS 5-year sample keyed on the 2020 tract codes everywhere: from 2022,
# Connecticut's tracts are keyed by planning region and stop matching the 2020 map.
HOUSING_YEAR = 2021
HOUSING_URL = (
    "https://www2.census.gov/programs-surveys/acs/summary_file/2021/table-based-SF/data/"
    "5YRData/acsdt5y2021-b25034.dat"
)
# B25034 (year structure built) in the 2021 sample, by the last year of each band.
HOUSING_BANDS = {
    "B25034_E002": 2021,  # 2020 or later
    "B25034_E003": 2019,
    "B25034_E004": 2009,
    "B25034_E005": 1999,
    "B25034_E006": 1989,
    "B25034_E007": 1979,
    "B25034_E008": 1969,
    "B25034_E009": 1959,
    "B25034_E010": 1949,
    "B25034_E011": 1939,  # 1939 or earlier
}
HOUSING_KM = 2.5  # kernel over 2020 tracts that gives an older map's point its housing age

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

# Everything read as text: a header row (with a byte-order mark in 2020's) fails the
# state-code test, and an empty tract with no point fails the cast, so neither needs
# a per-file rule.
_LOAD = """
INSERT OR REPLACE INTO tract_population
SELECT ?, statefp || countyfp || tractce, CAST(population AS INTEGER),
       CAST(latitude AS DOUBLE), CAST(longitude AS DOUBLE)
FROM read_csv(?, header = false, all_varchar = true, columns = {
    'statefp': 'VARCHAR', 'countyfp': 'VARCHAR', 'tractce': 'VARCHAR',
    'population': 'VARCHAR', 'latitude': 'VARCHAR', 'longitude': 'VARCHAR'})
WHERE regexp_matches(statefp, '^[0-9]{2}$')
  AND TRY_CAST(latitude AS DOUBLE) IS NOT NULL
  AND TRY_CAST(longitude AS DOUBLE) IS NOT NULL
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


def parse_stf1a_tracts(lines: Iterable[bytes]) -> list[tuple[str, int, float, float]]:
    """(geoid, population, lat, lon) for every tract in a 1990 STF1A state file.

    Records are fixed width (the STF1A data dictionary, 1-based columns): SUMLEV
    11-13, GEOCOMP 14-15, LOGRECPN 25-28, TRACTBNA 52-57 (a four-digit base and a
    two-digit suffix, blank for a whole tract), CNTY 72-74, STATEFP 133-134,
    INTPTLAT 269-277 and INTPTLNG 278-287 with six implied decimals, POP100 291-299.
    Summary level 140 is state-county-tract, whether the tract is a census tract or
    a block numbering area. A logical record is split into parts that repeat the
    geography, so only part 1 is read, and a tract can sit in either of a state's
    files, so every file is read.
    """
    out = []
    for line in lines:
        if line[10:13] != b"140" or line[13:15] != b"00" or line[24:28] != b"0001":
            continue
        tract = line[51:57].decode("ascii")
        base, suffix = tract[:4].strip().zfill(4), tract[4:].strip() or "00"
        geoid = line[132:134].decode("ascii") + line[71:74].decode("ascii") + base + suffix
        out.append((geoid, int(line[290:299]), int(line[268:277]) / 1e6, int(line[277:287]) / 1e6))
    return out


def _load_rows(con: duckdb.DuckDBPyConnection, vintage: int, rows: list[tuple]) -> int:
    df = pl.DataFrame(
        [(vintage, *r) for r in rows],
        schema={
            "vintage": pl.Int32,
            "geoid": pl.Utf8,
            "population": pl.Int64,
            "lat": pl.Float64,
            "lon": pl.Float64,
        },
        orient="row",
    )
    view = "_wx_tracts"
    con.register(view, ArrowStream(df))
    try:
        con.begin()
        con.execute("DELETE FROM tract_population WHERE vintage = ?", [vintage])
        con.execute(f"INSERT INTO tract_population SELECT * FROM {view}")
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.unregister(view)
    return len(rows)


def ensure_population(
    con: duckdb.DuckDBPyConnection,
    data_dir: Path | str,
    *,
    vintage: int = 2020,
    force: bool = False,
    client: httpx.Client | None = None,
) -> dict[str, object]:
    """Load one census vintage, skipping when it is already loaded. 1990 is one
    STF1A archive per state in the gazetteer, so the gazetteer must be loaded."""
    if vintage not in VINTAGES:
        raise ValueError(f"no tract population file known for {vintage}; have {sorted(VINTAGES)}")
    have = con.execute(
        "SELECT count(*) FROM tract_population WHERE vintage = ?", [vintage]
    ).fetchone()[0]
    if have and not force:
        return {"vintage": vintage, "rows_loaded": have, "skipped": True}
    url = VINTAGES[vintage]
    if "{usps}" not in url:
        dest = raw_dir(data_dir, "census") / url.rsplit("/", 1)[-1]
        if force or not dest.exists():
            download_file(url, dest, client=client)
        n = load_file(con, dest, vintage)
        log_ingest(con, SOURCE, f"tracts:{vintage}", url=url, rows_loaded=n)
        return {"vintage": vintage, "rows_loaded": n, "skipped": False}
    states = [
        r[0] for r in con.execute("SELECT DISTINCT state FROM counties ORDER BY 1").fetchall()
    ]
    if not states:
        raise ValueError(f"the {vintage} tracts come one state at a time: load the gazetteer first")
    rows: list[tuple] = []
    for usps in states:
        state_url = url.format(usps=usps)
        dest = raw_dir(data_dir, "census", str(vintage)) / state_url.rsplit("/", 1)[-1]
        if force or not dest.exists():
            download_file(state_url, dest, client=client)
        with zipfile.ZipFile(dest) as z:
            for name in z.namelist():
                with z.open(name) as f:
                    rows += parse_stf1a_tracts(f)
    n = _load_rows(con, vintage, rows)
    log_ingest(con, SOURCE, f"tracts:{vintage}", url=url, rows_loaded=n)
    return {"vintage": vintage, "rows_loaded": n, "skipped": False}


def load_housing(con: duckdb.DuckDBPyConnection, path: Path | str, acs_year: int) -> int:
    """Replace one sample's tract housing with the table-based summary file's tract
    rows (GEO_ID 1400000US + the 11-digit tract), one row per band built."""
    con.begin()
    try:
        con.execute("DELETE FROM tract_housing WHERE acs_year = ?", [acs_year])
        con.execute(
            "CREATE OR REPLACE TEMP TABLE _wx_b25034 AS SELECT * FROM read_csv(?, delim = '|', "
            "header = true, all_varchar = true) WHERE GEO_ID LIKE '1400000US%'",
            [Path(path).as_posix()],
        )
        for col, built_to in HOUSING_BANDS.items():
            con.execute(
                f"INSERT INTO tract_housing SELECT ?, substr(GEO_ID, 10), ?, "
                f"CAST({col} AS INTEGER) FROM _wx_b25034 "
                f"WHERE TRY_CAST({col} AS INTEGER) IS NOT NULL",
                [acs_year, built_to],
            )
        con.execute("DROP TABLE _wx_b25034")
        con.commit()
    except Exception:
        con.rollback()
        raise
    return con.execute(
        "SELECT count(DISTINCT geoid) FROM tract_housing WHERE acs_year = ?", [acs_year]
    ).fetchone()[0]


def ensure_housing(
    con: duckdb.DuckDBPyConnection,
    data_dir: Path | str,
    *,
    force: bool = False,
    client: httpx.Client | None = None,
) -> dict[str, object]:
    """Housing units by year built per 2020 tract, skipping when already loaded."""
    have = con.execute(
        "SELECT count(DISTINCT geoid) FROM tract_housing WHERE acs_year = ?", [HOUSING_YEAR]
    ).fetchone()[0]
    if have and not force:
        return {"acs_year": HOUSING_YEAR, "tracts": have, "skipped": True}
    dest = raw_dir(data_dir, "census") / HOUSING_URL.rsplit("/", 1)[-1]
    if force or not dest.exists():
        download_file(HOUSING_URL, dest, client=client)
    n = load_housing(con, dest, HOUSING_YEAR)
    log_ingest(con, HOUSING_SOURCE, f"b25034:{HOUSING_YEAR}", url=HOUSING_URL, rows_loaded=n)
    return {"acs_year": HOUSING_YEAR, "tracts": n, "skipped": False}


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


# ---------------------------------------------------------------- census maps

_BOX_POINTS = """
SELECT geoid, population, lat, lon FROM tract_population
WHERE vintage = $v AND substr(geoid, 1, 5) IN (
    SELECT DISTINCT substr(geoid, 1, 5) FROM tract_population
    WHERE vintage = $v AND lat BETWEEN $la AND $lb AND lon BETWEEN $lo_a AND $lo_b)
ORDER BY geoid
"""

_STATE_RATIO = """
SELECT st, past.p / now.p
FROM (SELECT substr(county_fips, 1, 2) AS st, sum(population) AS p
      FROM county_population WHERE year = $y GROUP BY 1) AS past
JOIN (SELECT substr(geoid, 1, 2) AS st, sum(population) AS p
      FROM tract_population WHERE vintage = $b GROUP BY 1) AS now USING (st)
WHERE now.p > 0
"""

_HOUSING = """
SELECT p.lat, p.lon,
       coalesce(sum(h.units) FILTER (WHERE h.built_to < $y), 0),
       coalesce(sum(h.units) FILTER (WHERE h.built_to < $b), 0)
FROM tract_housing AS h JOIN tract_population AS p ON p.vintage = $geo AND p.geoid = h.geoid
WHERE h.acs_year = $acs AND p.lat BETWEEN $la AND $lb AND p.lon BETWEEN $lo_a AND $lo_b
GROUP BY p.geoid, p.lat, p.lon
"""


def county_key(geoid: str) -> str:
    """The county_population key of a tract of any vintage."""
    return RENAMED.get(geoid[:5], geoid[:5])


def _box_points(
    con: duckdb.DuckDBPyConnection, vintage: int, box: tuple[float, float, float, float]
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Every tract of `vintage` in every county with a tract in the box: a county's
    people are shared out over all of it, not just the part inside the box."""
    la, lb, lo_a, lo_b = box
    rows = con.execute(
        _BOX_POINTS, {"v": vintage, "la": la, "lb": lb, "lo_a": lo_a, "lo_b": lo_b}
    ).fetchall()
    arr = np.array([r[1:] for r in rows], dtype=np.float64).reshape(-1, 3)
    return [r[0] for r in rows], arr[:, 0], arr[:, 1], arr[:, 2]


def _housing_ratio(
    con: duckdb.DuckDBPyConnection,
    lat: np.ndarray,
    lon: np.ndarray,
    year: int,
    base: int,
    km: float,
) -> np.ndarray | None:
    """Per point, the housing standing in `year` over that standing in `base`, both
    counted over the housing sample's own tracts near the point (Gaussian of `km`
    over the eight nearest; the nearest alone where all eight are far). NaN where
    nothing near the point was standing in `base`; None with no housing loaded."""
    from scipy.spatial import cKDTree

    try:
        acs = con.execute("SELECT max(acs_year) FROM tract_housing").fetchone()[0]
    except duckdb.Error:
        return None
    if acs is None or not lat.size:
        return None
    pad = 1.0
    rows = con.execute(
        _HOUSING,
        {
            "y": year,
            "b": base,
            "geo": 2020,  # the ACS tract codes are the 2020 map's
            "acs": acs,
            "la": float(lat.min()) - pad,
            "lb": float(lat.max()) + pad,
            "lo_a": float(lon.min()) - pad,
            "lo_b": float(lon.max()) + pad,
        },
    ).fetchall()
    if not rows:
        return None
    h = np.array(rows, dtype=np.float64)
    kx = 111.32 * math.cos(math.radians(float(lat.mean())))
    tree = cKDTree(np.column_stack([h[:, 1] * kx, h[:, 0] * 110.574]))
    k = min(8, len(rows))
    d, idx = tree.query(np.column_stack([lon * kx, lat * 110.574]), k=k)
    d, idx = d.reshape(lat.size, k), idx.reshape(lat.size, k)
    w = np.exp(-0.5 * (d / km) ** 2)
    far = w.sum(axis=1) < 1e-12
    w[far] = 0.0
    w[far, 0] = 1.0
    num = (w * h[idx, 2]).sum(axis=1)
    den = (w * h[idx, 3]).sum(axis=1)
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def census_maps(
    con: duckdb.DuckDBPyConnection,
    box: tuple[float, float, float, float],
    years: Iterable[int],
    *,
    base: int | None = None,
    housing: bool = True,
    km: float = HOUSING_KM,
) -> dict[int, dict[str, Any]]:
    """One population map per census year, {year: {lat, lon, pop, method,
    own_share}}, covering every county with a tract in `box` (lat_lo, lat_hi,
    lon_lo, lon_hi).

    A census whose own tracts are loaded is its own map. Any other is built from the
    nearest later census with tracts (the latest when none is later): each county is
    scaled to its own count that year, else to its state's ratio (a county created
    or re-coded since), else left at the base's total; and inside the county each
    tract takes a share in proportion to its base population times the share of the
    housing near it that was already standing (tract_housing), when that is loaded.
    `own_share` is the share of the people scaled by their own county's count.
    `base` forces the map every year is built from, even a year with tracts of its
    own, and `housing=False` turns the housing age off: the two switches the
    backcast check needs to test the method on a census it did not see.
    """
    try:
        vintages = [
            r[0]
            for r in con.execute(
                "SELECT DISTINCT vintage FROM tract_population ORDER BY 1"
            ).fetchall()
        ]
    except duckdb.Error:
        return {}
    out: dict[int, dict[str, Any]] = {}
    for year in years:
        if not vintages:
            break
        if base is None and year in vintages:
            _, pop, lat, lon = _box_points(con, year, box)
            if pop.size:
                out[year] = {
                    "lat": lat,
                    "lon": lon,
                    "pop": pop,
                    "method": f"{year} tracts",
                    "own_share": 1.0,
                }
            continue
        b = (
            base
            if base is not None
            else min((v for v in vintages if v > year), default=vintages[-1])
        )
        geo, pop, lat, lon = _box_points(con, b, box)
        if not pop.size:
            continue
        county = np.array([county_key(g) for g in geo])
        ratio = _housing_ratio(con, lat, lon, year, b, km) if housing and year != b else None
        try:
            own = dict(
                con.execute(
                    "SELECT county_fips, population FROM county_population "
                    "WHERE year = ? AND list_contains(?, county_fips)",
                    [year, sorted(set(county))],
                ).fetchall()
            )
            state = dict(con.execute(_STATE_RATIO, {"y": year, "b": b}).fetchall())
        except duckdb.Error:  # an older store, opened read-only, has no county counts
            own, state = {}, {}
        new = np.zeros_like(pop)
        own_people = 0.0
        for c in np.unique(county):
            m = county == c
            total = float(pop[m].sum())
            if c in own:
                target = float(own[c])
                own_people += total
            elif c[:2] in state:
                target = float(state[c[:2]]) * total
            else:
                target = total
            w = pop[m].copy()
            if ratio is not None:
                r = ratio[m]
                fill = float(np.median(r[np.isfinite(r)])) if np.isfinite(r).any() else 1.0
                w = w * np.where(np.isfinite(r), r, fill)
            if w.sum() <= 0:
                w = pop[m]
            new[m] = target * w / w.sum() if w.sum() > 0 else 0.0
        steps = [f"{b} tracts"]
        if own or state:
            steps.append("scaled to county counts")
        if ratio is not None:
            steps.append("moved by housing age")
        out[year] = {
            "lat": lat,
            "lon": lon,
            "pop": new,
            "method": ", ".join(steps),
            "own_share": own_people / max(float(pop.sum()), 1.0),
        }
    return out
