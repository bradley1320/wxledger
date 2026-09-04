"""Turn a user's area into a station list and a county list.

The CLI accepts three kinds of area: a place with a radius ("Van Buren, AR"
at 50 mi), a county ("05033" or "Crawford, AR"), or a state ("AR"). Resolving
one needs two reference sets kept in the store: the Census gazetteer (county
and place centroids, so no geocoder is needed) and the GHCN station index
(ghcnd-stations.txt plus ghcnd-inventory.txt, so records can be judged by
length before anything is downloaded). This module fetches both and does the
resolution. Nothing here knows about Van Buren: location is a parameter.

US only, for now. Only GHCN stations whose id starts with 'US' are indexed:
Storm Events, the gazetteer and the NWS zone file are all US-only, so a
Canadian station could be indexed but never joined to anything, and the
filter keeps the index near 70k stations instead of 130k.
"""

from __future__ import annotations

import contextlib
import math
import os
import re
import sys
import time
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path

import duckdb
import httpx
import polars as pl

from wxledger.store import log_ingest, raw_dir

KM_PER_MILE = 1.609344
EARTH_RADIUS_KM = 6371.0088
DEFAULT_RADIUS_KM = 50 * KM_PER_MILE

GHCN_BASE = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/"
GAZETTEER_BASE = "https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2024_Gazetteer/"
GAZETTEER_FILES = {
    "counties": "2024_Gaz_counties_national.zip",
    "places": "2024_Gaz_place_national.zip",
}

# Gazetteer place names carry their legal/statistical suffix ('Van Buren city',
# 'Van Buren CDP'). A bare user name matches these suffixes in this order before
# falling back to any name that starts with '<name> '.
PLACE_SUFFIX_PRIORITY = ("city", "town", "village", "cdp")


# --------------------------------------------------------------------------- #
# Area
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Area:
    """What the user asked for.

    `display` is filled by resolve() for the county kind with the gazetteer's
    own 'Crawford County, AR', so a resolved Area labels itself the same
    whether the user typed the FIPS or the name. The dataclass is frozen, so
    resolve() returns the resolved copy in Selection.area rather than mutating.
    """

    kind: str  # 'place' | 'county' | 'state'
    value: str  # 'Van Buren, AR' | '05033' or 'Crawford, AR' | 'AR'
    radius_km: float | None = None
    display: str | None = None

    @property
    def label(self) -> str:
        """Stable human string; findings.area is keyed on it."""
        if self.kind == "place":
            name, state = _split_name_state(self.value, what="place")
            return f"{name}, {state} ({_miles(self.radius_km)} mi)"
        if self.kind == "county":
            return self.display or self.value
        return self.value.strip().upper()

    @property
    def slug(self) -> str:
        """Filesystem-safe lowercase name for report directories."""
        if self.kind == "place":
            name, state = _split_name_state(self.value, what="place")
            return _slugify(f"{name} {state} {_miles(self.radius_km)}mi")
        if self.kind == "county":
            return f"county-{_slugify(self.value)}"
        return f"state-{self.value.strip().lower()}"


@dataclass
class Selection:
    area: Area
    center: tuple[float, float] | None
    stations: list[str]
    counties: list[str]
    states: list[str]
    notes: list[str]


def _miles(radius_km: float | None) -> int:
    km = DEFAULT_RADIUS_KM if radius_km is None else radius_km
    return round(km / KM_PER_MILE)


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _split_name_state(value: str, *, what: str) -> tuple[str, str]:
    """'Van Buren, AR' or 'Van Buren AR' -> ('Van Buren', 'AR'). Raises ValueError."""
    text = " ".join(str(value).split())
    if "," in text:
        name, _, state = text.rpartition(",")
    else:
        name, _, state = text.rpartition(" ")
    name, state = name.strip(), state.strip()
    if not name or not re.fullmatch(r"[A-Za-z]{2}", state):
        raise ValueError(f"{what} must look like 'Name, ST', got {value!r}")
    return name, state.upper()


_RADIUS_RE = re.compile(
    r"^\s*(\d+(?:\.\d*)?|\.\d+)\s*(mi|miles?|km|kilomet(?:er|re)s?)?\s*$", re.IGNORECASE
)


def parse_radius(text: str) -> float:
    """'50mi', '50 mi', '80km' or bare '50' (miles) -> kilometres. ValueError otherwise."""
    m = _RADIUS_RE.match(str(text))
    if not m:
        raise ValueError(f"radius must look like '50mi', '80km' or '50' (miles), got {text!r}")
    value = float(m.group(1))
    if value <= 0:
        raise ValueError(f"radius must be positive, got {text!r}")
    unit = (m.group(2) or "mi").lower()
    return value * KM_PER_MILE if unit.startswith("mi") else value


def _fail(message: str) -> None:
    print(message, file=sys.stderr)
    raise SystemExit(2)


def parse_area(ns) -> Area:
    """Build an Area from an argparse Namespace with .place/.radius/.county/.state.

    Exactly one of place, county, state must be set; anything else exits 2
    with a one-line message, the CLI convention for a usage error.
    """
    given = {k: getattr(ns, k, None) for k in ("place", "county", "state") if getattr(ns, k, None)}
    if len(given) != 1:
        _fail("exactly one of --place, --county, --state is required")
    if "place" in given:
        try:
            radius_km = parse_radius(getattr(ns, "radius", None) or "50mi")
            name, state = _split_name_state(given["place"], what="--place")
        except ValueError as e:
            _fail(str(e))
        # Only fix casing when the user clearly did not care ('van buren' or
        # 'VAN BUREN'); a mixed-case 'McAlester' is left alone because
        # str.title() would mangle it.
        if name in (name.lower(), name.upper()):
            name = name.title()
        return Area("place", f"{name}, {state}", radius_km)
    if "county" in given:
        text = " ".join(str(given["county"]).split())
        if not re.fullmatch(r"\d{5}", text):
            try:
                cname, cstate = _split_name_state(text, what="--county")
            except ValueError as e:
                _fail(f"{e} (or a 5-digit FIPS)")
            text = f"{cname}, {cstate}"
        return Area("county", text)
    state = str(given["state"]).strip()
    if not re.fullmatch(r"[A-Za-z]{2}", state):
        _fail(f"--state must be a 2-letter code, got {state!r}")
    return Area("state", state.upper())


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km on a spherical Earth (good to ~0.3%)."""
    p1, l1, p2, l2 = map(math.radians, (lat1, lon1, lat2, lon2))
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin((l2 - l1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(h)))


# --------------------------------------------------------------------------- #
# Downloads and bulk loads
# --------------------------------------------------------------------------- #


def _download(url: str, dest: Path, *, client: httpx.Client | None = None) -> None:
    """Stream url into dest via a .part file, so a killed run never leaves a
    truncated file that a later run would mistake for a good cache."""
    own = client is None
    if own:
        client = httpx.Client(timeout=60.0, follow_redirects=True)
    part = dest.with_name(dest.name + ".part")
    try:
        with client.stream("GET", url) as resp:
            resp.raise_for_status()
            with open(part, "wb") as fh:
                for chunk in resp.iter_bytes():
                    fh.write(chunk)
        os.replace(part, dest)
    finally:
        if own:
            client.close()
        part.unlink(missing_ok=True)


@dataclass(frozen=True)
class _ArrowStream:
    """Lets DuckDB scan a polars frame without pyarrow.

    con.register(name, polars_df) calls polars' to_arrow(), which needs
    pyarrow, and pyarrow is not a dependency here. DuckDB also accepts any
    object exposing the Arrow PyCapsule interface, which polars implements
    natively, so this adapter hides the frame's type and forwards the stream.
    DuckDB calls the method afresh for every scan, so re-use is safe.
    """

    frame: pl.DataFrame

    def __arrow_c_stream__(self, requested_schema=None):
        return self.frame.__arrow_c_stream__(requested_schema)


def _bulk_load(
    con: duckdb.DuckDBPyConnection,
    table: str,
    columns: str,
    df: pl.DataFrame,
    *,
    mode: str,
) -> None:
    """One transaction: mode 'replace' upserts (keyed tables like counties),
    mode 'reload' deletes everything then inserts (the station index, which
    is a snapshot: a station dropped from the file should vanish here too)."""
    view = f"_wx_src_{table}"
    con.register(view, _ArrowStream(df))
    try:
        con.begin()
        if mode == "reload":
            con.execute(f"DELETE FROM {table}")
        verb = "INSERT OR REPLACE INTO" if mode == "replace" else "INSERT INTO"
        con.execute(f"{verb} {table} ({columns}) SELECT {columns} FROM {view}")
        con.commit()
    except Exception:
        with contextlib.suppress(duckdb.Error):
            con.rollback()
        raise
    finally:
        con.unregister(view)


def _count(con: duckdb.DuckDBPyConnection, table: str) -> int:
    return con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


# --------------------------------------------------------------------------- #
# Census gazetteer
# --------------------------------------------------------------------------- #


def _read_gazetteer(path: Path) -> pl.DataFrame:
    """The one .txt inside a gazetteer zip as an all-string frame, every
    field stripped: the last column carries trailing spaces in the file."""
    with zipfile.ZipFile(path) as zf:
        member = next(n for n in zf.namelist() if n.lower().endswith(".txt"))
        data = zf.read(member)
    df = pl.read_csv(data, separator="\t", quote_char=None, infer_schema=False)
    df = df.rename({c: c.strip() for c in df.columns})
    return df.with_columns(pl.all().str.strip_chars())


def ensure_gazetteer(
    con: duckdb.DuckDBPyConnection, data_dir: Path | str, *, client: httpx.Client | None = None
) -> None:
    """Load counties and places from the Census 2024 gazetteer unless both are
    already populated. A zip already in raw/gazetteer is reused, so the tables
    can be rebuilt offline; delete the zip to force a fresh download."""
    if _count(con, "counties") and _count(con, "places"):
        return
    dest = raw_dir(data_dir, "gazetteer")
    for key, fname in GAZETTEER_FILES.items():
        path = dest / fname
        url = GAZETTEER_BASE + fname
        if not path.exists():
            _download(url, path, client=client)
        raw = _read_gazetteer(path)
        if key == "counties":
            columns = "county_fips, state, name, lat, lon, land_sqkm"
            df = raw.select(
                county_fips=pl.col("GEOID"),
                state=pl.col("USPS"),
                name=pl.col("NAME"),
                lat=pl.col("INTPTLAT").cast(pl.Float64),
                lon=pl.col("INTPTLONG").cast(pl.Float64),
                land_sqkm=pl.col("ALAND").cast(pl.Float64) / 1e6,
            )
        else:
            columns = "geoid, state, name, lat, lon"
            df = raw.select(
                geoid=pl.col("GEOID"),
                state=pl.col("USPS"),
                name=pl.col("NAME"),
                lat=pl.col("INTPTLAT").cast(pl.Float64),
                lon=pl.col("INTPTLONG").cast(pl.Float64),
            )
        _bulk_load(con, key, columns, df, mode="replace")
        log_ingest(con, "gazetteer", key, url=url, rows_loaded=len(df))


# --------------------------------------------------------------------------- #
# GHCN station index
# --------------------------------------------------------------------------- #

_STATION_COLUMNS = "station_id, lat, lon, elev_m, state, name, gsn_flag, hcn_crn_flag, wmo_id"
_INVENTORY_COLUMNS = "station_id, element, first_year, last_year"


def _read_lines(path: Path) -> pl.DataFrame:
    """A fixed-width file as one string column named 'line'. \\x01 never occurs
    in GHCN files, so the CSV reader hands back whole lines untouched and the
    column work is polars string slicing."""
    return pl.read_csv(
        path,
        has_header=False,
        separator="\x01",
        quote_char=None,
        schema={"line": pl.String},
        encoding="utf8-lossy",
    )


def _field(start: int, width: int) -> pl.Expr:
    """0-based slice of the line, stripped, blank -> NULL."""
    text = pl.col("line").str.slice(start, width).str.strip_chars()
    return pl.when(text == "").then(None).otherwise(text)


def _parse_stations(path: Path) -> tuple[pl.DataFrame, int]:
    """US rows of ghcnd-stations.txt -> frame in stations column order, plus the
    total line count so the drop can be logged. Columns per the GHCN readme
    (1-based): ID 1-11, LAT 13-20, LON 22-30, ELEV 32-37, STATE 39-40,
    NAME 42-71, GSN 73-75, HCN/CRN 77-79, WMO 81-85."""
    lines = _read_lines(path)
    df = (
        lines.filter(pl.col("line").str.starts_with("US"))
        .select(
            station_id=pl.col("line").str.slice(0, 11),
            lat=_field(12, 8).cast(pl.Float64, strict=False),
            lon=_field(21, 9).cast(pl.Float64, strict=False),
            elev_m=_field(31, 6).cast(pl.Float64, strict=False),
            state=_field(38, 2),
            name=_field(41, 30),
            gsn_flag=_field(72, 3),
            hcn_crn_flag=_field(76, 3),
            wmo_id=_field(80, 5),
        )
        .with_columns(
            # -999.9 is the file's missing-elevation sentinel.
            elev_m=pl.when(pl.col("elev_m") <= -999).then(None).otherwise(pl.col("elev_m"))
        )
        .drop_nulls(subset=["lat", "lon"])
        .unique(subset=["station_id"], keep="first", maintain_order=True)
    )
    return df, len(lines)


def _parse_inventory(path: Path) -> tuple[pl.DataFrame, int]:
    """US rows of ghcnd-inventory.txt. Columns (1-based): ID 1-11, ELEMENT 32-35,
    FIRSTYEAR 37-40, LASTYEAR 42-45; LAT/LON repeat the station file and are skipped."""
    lines = _read_lines(path)
    df = (
        lines.filter(pl.col("line").str.starts_with("US"))
        .select(
            station_id=pl.col("line").str.slice(0, 11),
            element=_field(31, 4),
            first_year=_field(36, 4).cast(pl.Int32, strict=False),
            last_year=_field(41, 4).cast(pl.Int32, strict=False),
        )
        .drop_nulls()
        .unique(subset=["station_id", "element"], keep="first", maintain_order=True)
    )
    return df, len(lines)


def _is_fresh(path: Path, max_age_days: int) -> bool:
    return path.exists() and (time.time() - path.stat().st_mtime) < max_age_days * 86400


def ensure_station_index(
    con: duckdb.DuckDBPyConnection,
    data_dir: Path | str,
    *,
    max_age_days: int = 30,
    client: httpx.Client | None = None,
) -> None:
    """Cache ghcnd-stations.txt and ghcnd-inventory.txt under raw/ghcn and load
    the US rows into stations and station_inventory.

    Files are re-downloaded when missing or older than max_age_days (NCEI
    refreshes them daily; a month is plenty for a station list). Tables are
    reloaded when empty or when the file was just re-downloaded; a fresh file
    with a populated table is left alone, so repeat runs cost nothing.
    """
    dest = raw_dir(data_dir, "ghcn")
    plan = (
        ("stations", "ghcnd-stations.txt", "stations", _STATION_COLUMNS, _parse_stations),
        (
            "inventory",
            "ghcnd-inventory.txt",
            "station_inventory",
            _INVENTORY_COLUMNS,
            _parse_inventory,
        ),
    )
    for key, fname, table, columns, parser in plan:
        path = dest / fname
        url = GHCN_BASE + fname
        downloaded = False
        if not _is_fresh(path, max_age_days):
            _download(url, path, client=client)
            downloaded = True
        if downloaded or _count(con, table) == 0:
            df, n_lines = parser(path)
            if df.is_empty():
                # A 200 response carrying an error page parses to no US rows.
                # Reloading would DELETE the index and insert nothing, and the
                # file's fresh mtime would then pin that empty result for
                # max_age_days, so drop the file and leave the table as it was.
                path.unlink(missing_ok=True)
                raise RuntimeError(
                    f"{fname} parsed to 0 US rows from {n_lines} line(s); the download looks "
                    "like an error page, so it was discarded and the table left unchanged"
                )
            _bulk_load(con, table, columns, df, mode="reload")
            log_ingest(
                con,
                "ghcn",
                key,
                url=url,
                rows_loaded=len(df),
                rows_dropped=n_lines - len(df),
                note="US stations only",
            )


# --------------------------------------------------------------------------- #
# Resolution
# --------------------------------------------------------------------------- #

# Coverage years per station: the longer of the TMAX and PRCP spans. A span is
# last_year - first_year + 1 and ignores gaps inside it; the station file has
# nothing finer, and the daily loader will show the real gaps later.
_COVERAGE_CTE = """
WITH coverage AS (
    SELECT station_id, max(last_year - first_year + 1) AS years
    FROM station_inventory
    WHERE element IN ('TMAX', 'PRCP')
    GROUP BY station_id
    HAVING max(last_year - first_year + 1) >= $min_years
)
"""


def _haversine_sql(lat_col: str, lon_col: str) -> str:
    """Haversine distance in km from ($lat, $lon) to the given columns.
    least(1.0, ...) guards asin against a rounding overshoot at zero distance."""
    return (
        f"2 * {EARTH_RADIUS_KM} * asin(least(1.0, sqrt("
        f"pow(sin(radians({lat_col} - $lat) / 2), 2)"
        f" + cos(radians($lat)) * cos(radians({lat_col}))"
        f" * pow(sin(radians({lon_col} - $lon) / 2), 2))))"
    )


_STATIONS_WITHIN_SQL = (
    _COVERAGE_CTE
    + f"""
SELECT station_id FROM (
    SELECT s.station_id, c.years, {_haversine_sql("s.lat", "s.lon")} AS dist_km
    FROM stations s JOIN coverage c USING (station_id)
)
WHERE dist_km <= $radius_km
ORDER BY years DESC, station_id
"""
)

_STATIONS_IN_STATE_SQL = (
    _COVERAGE_CTE
    + """
SELECT s.station_id
FROM stations s JOIN coverage c USING (station_id)
WHERE s.state = $state
ORDER BY c.years DESC, s.station_id
"""
)

# Counties whose centroid is within the radius, plus the single nearest one:
# the nearest centroid stands in for the county containing the center.
_COUNTIES_AROUND_SQL = f"""
SELECT county_fips, state, dist_km FROM (
    SELECT county_fips, state,
           {_haversine_sql("lat", "lon")} AS dist_km,
           row_number() OVER (ORDER BY {_haversine_sql("lat", "lon")}, county_fips) AS rn
    FROM counties
)
WHERE dist_km <= $radius_km OR rn = 1
ORDER BY county_fips
"""

_PLACE_SQL = f"""
SELECT geoid, name, lat, lon
FROM places
WHERE state = $state AND starts_with(lower(name), $name || ' ')
ORDER BY CASE lower(name)
    {" ".join(f"WHEN $name || ' {s}' THEN {i}" for i, s in enumerate(PLACE_SUFFIX_PRIORITY))}
    ELSE {len(PLACE_SUFFIX_PRIORITY)} END, name
LIMIT 1
"""

_PLACE_NEAR_SQL = """
SELECT name FROM places WHERE state = $state AND contains(lower(name), $name)
ORDER BY name LIMIT 5
"""

# 'Crawford' matches 'Crawford County' ahead of 'Crawford city' (Virginia has
# both kinds); an exact name ('Caddo Parish') wins outright.
_COUNTY_BY_NAME_SQL = """
SELECT county_fips, state, name, lat, lon, land_sqkm
FROM counties
WHERE state = $state AND (
    lower(name) IN ($name, $name || ' county') OR starts_with(lower(name), $name || ' '))
ORDER BY CASE lower(name) WHEN $name THEN 0 WHEN $name || ' county' THEN 1 ELSE 2 END, name
LIMIT 1
"""

_COUNTY_NEAR_SQL = """
SELECT name FROM counties WHERE state = $state AND contains(lower(name), $name)
ORDER BY name LIMIT 5
"""

_COUNTY_BY_FIPS_SQL = (
    "SELECT county_fips, state, name, lat, lon, land_sqkm FROM counties WHERE county_fips = $fips"
)


def _require_gazetteer(con: duckdb.DuckDBPyConnection) -> None:
    if not (_count(con, "counties") and _count(con, "places")):
        _fail("the gazetteer tables are empty: run `wxledger fetch` once to load them")


def _not_found(con, what: str, name: str, state: str, near_sql: str) -> None:
    near = [r[0] for r in con.execute(near_sql, {"state": state, "name": name.lower()}).fetchall()]
    hint = f"; near misses: {', '.join(near)}" if near else ""
    _fail(f"{what} {name!r} not found in {state}{hint}")


def _stations_within(con, lat: float, lon: float, radius_km: float, min_years: int) -> list[str]:
    params = {"min_years": min_years, "lat": lat, "lon": lon, "radius_km": radius_km}
    return [r[0] for r in con.execute(_STATIONS_WITHIN_SQL, params).fetchall()]


def resolve(con: duckdb.DuckDBPyConnection, area: Area, *, min_years: int = 30) -> Selection:
    """Area -> the stations and counties to load and scan.

    A station qualifies when its longer TMAX/PRCP span is at least min_years.
    Every heuristic used lands in Selection.notes so a report can print them.
    Exits 2 (like a usage error) when the area cannot be found.
    """
    notes = [
        f"stations qualify with >= {min_years} years of TMAX or PRCP coverage, taken as "
        "last_year - first_year + 1 from ghcnd-inventory (gaps inside the span do not count)"
    ]
    if _count(con, "stations") == 0:
        notes.append("the station index is empty (run `wxledger fetch`), so no station qualifies")
    _require_gazetteer(con)
    if area.kind == "place":
        return _resolve_place(con, area, min_years, notes)
    if area.kind == "county":
        return _resolve_county(con, area, min_years, notes)
    if area.kind == "state":
        return _resolve_state(con, area, min_years, notes)
    raise ValueError(f"unknown area kind {area.kind!r}")


def _resolve_place(con, area: Area, min_years: int, notes: list[str]) -> Selection:
    try:
        name, state = _split_name_state(area.value, what="place")
    except ValueError as e:
        _fail(str(e))
    radius_km = DEFAULT_RADIUS_KM if area.radius_km is None else area.radius_km
    row = con.execute(_PLACE_SQL, {"state": state, "name": name.lower()}).fetchone()
    if row is None:
        _not_found(con, "place", name, state, _PLACE_NEAR_SQL)
    _geoid, matched, lat, lon = row
    suffix = matched[len(name) + 1 :].lower()
    if suffix in PLACE_SUFFIX_PRIORITY:
        notes.append(f"center is the Census 2024 internal point of '{matched}'")
    else:
        notes.append(f"'{name}' matched '{matched}' by prefix; center is its Census internal point")
    stations = _stations_within(con, lat, lon, radius_km, min_years)
    notes.append(f"{len(stations)} qualifying station(s) within {radius_km:.1f} km (haversine)")

    params = {"lat": lat, "lon": lon, "radius_km": radius_km}
    rows = con.execute(_COUNTIES_AROUND_SQL, params).fetchall()
    counties = [r[0] for r in rows]
    nearest = min(rows, key=lambda r: r[2])
    notes.append(
        f"counties are those whose centroid lies within {radius_km:.1f} km plus the nearest "
        f"centroid ({nearest[0]}, {nearest[2]:.1f} km), an approximation of the county "
        "containing the place; no county polygons yet"
    )
    states = sorted({r[1] for r in rows})
    return Selection(area, (lat, lon), stations, counties, states, notes)


def _resolve_county(con, area: Area, min_years: int, notes: list[str]) -> Selection:
    text = " ".join(area.value.split())
    if re.fullmatch(r"\d{5}", text):
        row = con.execute(_COUNTY_BY_FIPS_SQL, {"fips": text}).fetchone()
        if row is None:
            _fail(f"county FIPS {text} is not in the gazetteer")
    else:
        try:
            cname, cstate = _split_name_state(text, what="county")
        except ValueError as e:
            _fail(str(e))
        key = re.sub(r"\s+county$", "", cname.lower())
        row = con.execute(_COUNTY_BY_NAME_SQL, {"state": cstate, "name": key}).fetchone()
        if row is None:
            _not_found(con, "county", cname, cstate, _COUNTY_NEAR_SQL)
        if row[2].lower() not in (key, f"{key} county"):
            notes.append(f"'{cname}' matched '{row[2]}' by prefix")
    fips, state, cname, lat, lon, land_sqkm = row
    # 1.5x the radius of a circle with the county's land area reaches the
    # corners of a squarish county from its centroid; 15 km floors tiny ones.
    radius_km = max(15.0, 1.5 * math.sqrt((land_sqkm or 0.0) / math.pi))
    notes.append(
        f"stations within {radius_km:.1f} km of the {cname} centroid, where radius = "
        "max(15, 1.5 * sqrt(land_sqkm / pi)); centroid-radius approximation, no polygons yet"
    )
    stations = _stations_within(con, lat, lon, radius_km, min_years)
    notes.append(f"{len(stations)} qualifying station(s) in that radius")
    resolved = replace(area, value=fips, display=f"{cname}, {state}")
    return Selection(resolved, (lat, lon), stations, [fips], [state], notes)


def _resolve_state(con, area: Area, min_years: int, notes: list[str]) -> Selection:
    code = area.value.strip().upper()
    if not re.fullmatch(r"[A-Z]{2}", code):
        _fail(f"state must be a 2-letter code, got {area.value!r}")
    counties = [
        r[0]
        for r in con.execute(
            "SELECT county_fips FROM counties WHERE state = ? ORDER BY county_fips", [code]
        ).fetchall()
    ]
    if not counties:
        _fail(f"no counties in the gazetteer for state {code!r}")
    params = {"min_years": min_years, "state": code}
    stations = [r[0] for r in con.execute(_STATIONS_IN_STATE_SQL, params).fetchall()]
    notes.append(
        "stations are those whose STATE column in ghcnd-stations.txt is "
        f"{code}, not a geometric test; {len(stations)} qualify"
    )
    return Selection(replace(area, value=code), None, stations, counties, [code], notes)
