"""GHCN-Daily per-station files -> daily_obs.

Why per-station files and not the yearly superghcnd tarballs: NCEI publishes
one gzipped CSV per station, current to yesterday and a few MB at most, so an
area load is a handful of small downloads and one station can be refreshed on
its own. DuckDB reads the .csv.gz straight from the cache; there is no
intermediate copy (see STATE.md).

Why DELETE then INSERT: daily_obs has no primary key on purpose (see store.py),
so idempotency is a station-scoped replace inside one transaction. The cached
file is the unit of truth; a reload reproduces exactly what is in it.

Why QFLAG rows are dropped instead of flagged: a non-blank Q_FLAG means the
value failed one of NCEI's checks (see CLAUDE.md). Keeping it would put a
known-bad number next to good ones with nothing but a column to tell them
apart, and every detector would have to remember to filter. MFLAG and SFLAG
are kept for provenance.
"""

from __future__ import annotations

import os
import time
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import httpx

from wxledger.store import log_ingest, raw_dir, utcnow

# NCEI first: it is current to yesterday. The AWS Open Data mirror lags by
# months (stale since Feb 2025 when checked), so it is a fallback for outages.
BY_STATION_URLS = (
    "https://www.ncei.noaa.gov/pub/data/ghcn/daily/by_station/{station_id}.csv.gz",
    "https://noaa-ghcn-pds.s3.amazonaws.com/csv.gz/by_station/{station_id}.csv.gz",
)
TIMEOUT_S = 60.0
SOURCE = "ghcn"
MISSING = -9999  # GHCN's sentinel; never a real value in any element
GZIP_MAGIC = b"\x1f\x8b"

# element -> (unit, factor). Factors are from the GHCN-Daily readme, section
# III "FORMAT OF DATA FILES" (https://www.ncei.noaa.gov/pub/data/ghcn/daily/readme.txt):
# temperatures are tenths of degrees C, PRCP is tenths of mm, SNOW and SNWD are
# whole mm, wind speeds are tenths of m/s, EVAP and MDPR are tenths of mm.
# Elements not listed land in daily_obs unchanged with unit 'raw', so a value is
# never rescaled by a guess; add a row here when a detector needs one. The
# factors are written as one-decimal literals on purpose: DuckDB parses them as
# DECIMAL, so value * factor is exact and 272 becomes 27.2, not 27.200000000000003.
ELEMENTS: dict[str, tuple[str, float]] = {
    "TMAX": ("degC", 0.1),
    "TMIN": ("degC", 0.1),
    "TAVG": ("degC", 0.1),
    "TOBS": ("degC", 0.1),
    "PRCP": ("mm", 0.1),
    "SNOW": ("mm", 1.0),
    "SNWD": ("mm", 1.0),
    "AWND": ("m/s", 0.1),
    "WSF1": ("m/s", 0.1),
    "WSF2": ("m/s", 0.1),
    "WSF5": ("m/s", 0.1),
    "WSFG": ("m/s", 0.1),
    "EVAP": ("mm", 0.1),
    "MDPR": ("mm", 0.1),
}
RAW: tuple[str, float] = ("raw", 1.0)

# The by_station files carry no header row; this is the column order from the
# readme. value is INTEGER because every GHCN-Daily value is a whole number of
# the element's stored unit.
_COLUMNS = {
    "id": "VARCHAR",
    "date": "VARCHAR",
    "element": "VARCHAR",
    "value": "INTEGER",
    "mflag": "VARCHAR",
    "qflag": "VARCHAR",
    "sflag": "VARCHAR",
    "obs_time": "VARCHAR",
}


def cache_path(data_dir: Path | str, station_id: str) -> Path:
    """Where a station's raw .csv.gz lives: data_dir/raw/ghcn/by_station/<id>.csv.gz."""
    return raw_dir(data_dir, "ghcn", "by_station") / f"{station_id}.csv.gz"


def is_stale(
    path: Path | str,
    station_id: str,
    con: duckdb.DuckDBPyConnection,
    *,
    max_age_days: int = 7,
) -> bool:
    """True when the cached file is missing, or is older than max_age_days AND the
    station still reports.

    A station whose inventory last_year is before the current year has stopped
    reporting (or NCEI has stopped receiving it), so its file cannot change and
    re-downloading it every week is wasted traffic: nationwide that is tens of
    thousands of closed stations. With no inventory row we cannot tell, so the
    station is assumed active; one extra small download beats silently stale data.
    """
    path = Path(path)
    if not path.exists():
        return True
    age_days = (time.time() - path.stat().st_mtime) / 86400
    if age_days <= max_age_days:
        return False
    row = con.execute(
        "SELECT max(last_year) FROM station_inventory WHERE station_id = ?", [station_id]
    ).fetchone()
    last_year = row[0] if row else None
    return last_year is None or last_year >= utcnow().year


def _looks_gzip(path: Path) -> bool:
    with open(path, "rb") as fh:
        return fh.read(2) == GZIP_MAGIC


def download_station(
    station_id: str, dest: Path | str, *, client: httpx.Client | None = None
) -> str:
    """Fetch a station's .csv.gz to dest, trying BY_STATION_URLS in order.

    Returns the URL that worked. Every non-200 status and every transport error
    means "try the next URL"; so does a 200 whose body is not gzip, because a
    misbehaving mirror can hand back an HTML page with a success status and
    DuckDB would then fail on it with a far less useful message. The stream goes
    to a .part file and is renamed only once complete, so a killed download
    never leaves a truncated file that looks like a cache hit.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(".part")
    own_client = client is None
    if own_client:
        client = httpx.Client(timeout=TIMEOUT_S, follow_redirects=True)
    tried: list[str] = []
    try:
        for template in BY_STATION_URLS:
            url = template.format(station_id=station_id)
            try:
                with client.stream("GET", url) as resp:
                    if resp.status_code != 200:
                        tried.append(f"{url} -> HTTP {resp.status_code}")
                        continue
                    with open(part, "wb") as fh:
                        for chunk in resp.iter_bytes():
                            fh.write(chunk)
            except httpx.HTTPError as exc:
                tried.append(f"{url} -> {type(exc).__name__}: {exc}")
                continue
            if not _looks_gzip(part):
                tried.append(f"{url} -> HTTP 200 but body is not gzip")
                continue
            os.replace(part, dest)
            return url
    finally:
        if own_client:
            client.close()
        part.unlink(missing_ok=True)
    raise RuntimeError(f"GHCN download failed for {station_id}: " + "; ".join(tried))


def _read_csv_sql(path: Path) -> str:
    cols = ", ".join(f"'{name}': '{typ}'" for name, typ in _COLUMNS.items())
    posix = path.as_posix().replace("'", "''")
    return f"read_csv('{posix}', header=false, compression='gzip', delim=',', columns={{{cols}}})"


def element_cases() -> tuple[str, str]:
    """SQL CASE expressions (factor, unit) keyed on the element column, generated
    from ELEMENTS so the table and the SQL cannot drift apart."""
    factor = " ".join(f"WHEN '{e}' THEN {f!r}" for e, (_, f) in ELEMENTS.items())
    unit = " ".join(f"WHEN '{e}' THEN '{u}'" for e, (u, _) in ELEMENTS.items())
    return (
        f"CASE element {factor} ELSE {RAW[1]!r} END",
        f"CASE element {unit} ELSE '{RAW[0]}' END",
    )


def load_station(
    con: duckdb.DuckDBPyConnection, path: Path | str, station_id: str
) -> tuple[int, int]:
    """Replace station_id's rows in daily_obs with the contents of path.

    Returns (rows_loaded, rows_dropped); dropped = rows in the file that carried
    a Q_FLAG or the -9999 sentinel. The id guard runs before the DELETE, inside
    the same transaction, so a file that belongs to another station (a mislabeled
    download, a stale cache copied by hand) neither erases this station's rows
    nor pollutes the other station's.
    """
    path = Path(path)
    src = _read_csv_sql(path)
    factor_case, unit_case = element_cases()
    con.begin()
    try:
        total, foreign = con.execute(
            f"SELECT count(*), count(*) FILTER (WHERE id IS DISTINCT FROM ?) FROM {src}",
            [station_id],
        ).fetchone()
        if foreign:
            ids = [
                r[0]
                for r in con.execute(f"SELECT DISTINCT id FROM {src} ORDER BY 1 LIMIT 5").fetchall()
            ]
            raise ValueError(
                f"{path.name}: {foreign} of {total} rows are not {station_id} "
                f"(ids found: {', '.join(map(str, ids))}); refusing to load"
            )
        con.execute("DELETE FROM daily_obs WHERE station_id = ?", [station_id])
        # Explicit column list: a positional INSERT ... SELECT would break, or
        # silently misassign a type-compatible column, the day daily_obs grows one.
        (inserted,) = con.execute(
            f"""
            INSERT INTO daily_obs (station_id, "date", element, value, unit, mflag, sflag)
            SELECT id,
                   strptime("date", '%Y%m%d')::DATE,
                   element,
                   value * {factor_case},
                   {unit_case},
                   NULLIF(mflag, ''),
                   NULLIF(sflag, '')
            FROM {src}
            WHERE (qflag IS NULL OR qflag = '') AND value <> {MISSING}
            """
        ).fetchone()
        con.commit()
    except BaseException:
        con.rollback()
        raise
    return int(inserted), int(total) - int(inserted)


def fetch_station(
    con: duckdb.DuckDBPyConnection,
    station_id: str,
    data_dir: Path | str,
    *,
    force: bool = False,
    client: httpx.Client | None = None,
) -> dict:
    """Download if stale (or forced), load, and log one station.

    skipped=True means the cache was fresh and ingest_log already records this
    station, so nothing was touched; rows_loaded and rows_dropped then echo the
    logged counts so a caller printing a summary still has numbers. A fresh
    cache with no log row (the DuckDB file was rebuilt, raw/ kept) is loaded
    from disk without a download and logged with url=None.
    """
    path = cache_path(data_dir, station_id)
    stale = force or is_stale(path, station_id, con)
    logged = con.execute(
        "SELECT rows_loaded, rows_dropped FROM ingest_log WHERE source = ? AND key = ?",
        [SOURCE, station_id],
    ).fetchone()
    if not stale and logged is not None:
        return {
            "station_id": station_id,
            "rows_loaded": logged[0],
            "rows_dropped": logged[1],
            "url": None,
            "skipped": True,
        }
    url = download_station(station_id, path, client=client) if stale else None
    rows_loaded, rows_dropped = load_station(con, path, station_id)
    mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC).replace(tzinfo=None)
    log_ingest(
        con,
        SOURCE,
        station_id,
        url=url,
        rows_loaded=rows_loaded,
        rows_dropped=rows_dropped,
        note=f"file mtime {mtime.isoformat(timespec='seconds')}",
    )
    return {
        "station_id": station_id,
        "rows_loaded": rows_loaded,
        "rows_dropped": rows_dropped,
        "url": url,
        "skipped": False,
    }


def fetch_stations(
    con: duckdb.DuckDBPyConnection,
    station_ids: list[str],
    data_dir: Path | str,
    *,
    force: bool = False,
    client: httpx.Client | None = None,
) -> list[dict]:
    """fetch_station over a list, sequentially, on one shared httpx.Client.

    A failing station does not stop the run: its entry carries an 'error' string
    (with zeroed counts so a summary loop still prints) and the loop moves on.
    Sequential on purpose: NCEI throttles parallel pulls, and each load is a
    station-scoped write transaction on one DuckDB file anyway.
    """
    own_client = client is None
    if own_client:
        client = httpx.Client(timeout=TIMEOUT_S, follow_redirects=True)
    results: list[dict] = []
    try:
        for station_id in station_ids:
            try:
                results.append(fetch_station(con, station_id, data_dir, force=force, client=client))
            except Exception as exc:
                results.append(
                    {
                        "station_id": station_id,
                        "error": f"{type(exc).__name__}: {exc}",
                        "rows_loaded": 0,
                        "rows_dropped": 0,
                        "url": None,
                        "skipped": False,
                    }
                )
    finally:
        if own_client:
            client.close()
    return results
