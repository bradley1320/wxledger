"""NCEI Storm Events yearly files -> events + event_counties, plus the NWS
zone-county correlation that turns CZ_TYPE = 'Z' rows into counties.

The files are nationwide, one per year, re-issued under a new c-date whenever
NCEI corrects a year (the current year changes roughly monthly). So the cache
is keyed on the exact filename, the ingest_log remembers which filename and
which states were loaded, and a fetch is skipped only when both still cover
the request. Loading is pure SQL over read_csv so a 60k-row year never has
to become Python objects; the one Python function, parse_damage, is
registered into DuckDB so SQL and tests share a single implementation.

An event reaches its counties by one of four routes, recorded in
event_counties.via: 'county' (STATE_FIPS||CZ_FIPS as given), 'county_name' (a
'C' row whose CZ_FIPS is really a sequence number, resolved by CZ_NAME),
'zone' (the NWS correlation file) and 'zone_name' (a retired zone no cached
edition knows, resolved by CZ_NAME). Whatever none of the four can place is
counted into ingest_log.rows_dropped and named in its note: an event with no
county row is invisible to every later query, so it must never be silent.
"""

from __future__ import annotations

import contextlib
import os
import re
import time
import warnings
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path

import duckdb
import httpx

from wxledger.store import log_ingest, raw_dir, utcnow

BASE_URL = "https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/"
ZONE_PAGE = "https://www.weather.gov/gis/ZoneCounty"
ZONE_BASE = "https://www.weather.gov/source/gis/Shapefiles/County/"
SOURCE = "ncei_storm_events"
ZONE_MAX_AGE = timedelta(days=90)
FALLBACK_ZONE_FILE = "bp16ap26.dbx"

DETAIL_RE = re.compile(r"StormEvents_details-ftp_v1\.0_d(\d{4})_c(\d{8})\.csv\.gz")
ZONE_FILE_RE = re.compile(r"bp(\d{2})([a-z]{2})(\d{2})\.dbx")
ZONE_MONTHS = {
    m: i + 1
    for i, m in enumerate(["ja", "fe", "mr", "ap", "my", "jn", "jl", "au", "se", "oc", "no", "de"])
}
DAMAGE_RE = re.compile(r"^(\d+\.?\d*|\.\d+)\s*([KMBH]?)$")
DAMAGE_MULT = {"": 1.0, "H": 1e2, "K": 1e3, "M": 1e6, "B": 1e9}


# --------------------------------------------------------------------------- http


def _http(client: httpx.Client | None) -> contextlib.AbstractContextManager[httpx.Client]:
    """A caller-supplied client is borrowed (not closed); otherwise one is made
    for the duration of the with-block."""
    if client is not None:
        return contextlib.nullcontext(client)
    return httpx.Client(timeout=60.0, follow_redirects=True)


def _get_text(url: str, *, client: httpx.Client | None = None) -> str:
    with _http(client) as c:
        r = c.get(url)
        r.raise_for_status()
        return r.text


def download_file(url: str, dest: Path, *, client: httpx.Client | None = None) -> None:
    """Stream url to dest via a .part file so a killed download never leaves
    a truncated file that looks cached."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    with _http(client) as c, c.stream("GET", url) as r:
        r.raise_for_status()
        with open(part, "wb") as f:
            for chunk in r.iter_bytes():
                f.write(chunk)
    os.replace(part, dest)


# ------------------------------------------------------------------ directory list


def parse_listing(html: str) -> dict[int, str]:
    """year -> newest detail filename found in a directory listing."""
    newest: dict[int, tuple[str, str]] = {}
    for m in DETAIL_RE.finditer(html):
        year, cdate = int(m.group(1)), m.group(2)
        if year not in newest or cdate > newest[year][0]:
            newest[year] = (cdate, m.group(0))
    return {y: fn for y, (_, fn) in sorted(newest.items())}


def list_detail_files(*, client: httpx.Client | None = None) -> dict[int, str]:
    """GET the csvfiles directory and keep the newest c-date per year. The
    c-date is not predictable (it changes when a year is re-issued), which
    is why the directory is listed rather than the URL constructed."""
    return parse_listing(_get_text(BASE_URL, client=client))


# --------------------------------------------------------------------- NWS zones


def zone_files(html: str) -> list[str]:
    """Every bpDDmmYY.dbx linked from the zone-county page, oldest first.

    Ordered by (yy, month, dd), not by position on the page. All editions
    matter, not only the newest: NWS renumbers zones (Arkansas went from one
    zone per county, AR019 = Crawford, to split zones AR119/AR219 in 2026)
    and Storm Events keeps the zone number that was current when the event
    happened. The newest file alone would leave every pre-renumbering winter
    storm without a county.

    Even every linked edition is not enough. The page links three, and the
    oldest (bp01my18.dbx) is a dead link that 404s as an 817-byte stub, so the
    oldest mapping obtainable is March 2025 -- already past the split that
    retired AR zones 003/012/013/021/022/023/030/037/038/040/041, whose 1,416
    Storm Events rows therefore match no zone at all. That gap is what the
    via='zone_name' fallback in MAP_TABLE exists to cover.
    """
    keyed: dict[str, tuple[int, int, int]] = {}
    for m in ZONE_FILE_RE.finditer(html):
        key = _zone_key(m.group(0))
        if key is not None:
            keyed[m.group(0)] = key
    return sorted(keyed, key=keyed.__getitem__)


def _zone_key(name: str) -> tuple[int, int, int] | None:
    """(yy, month, dd) of a bpDDmmYY.dbx name, None when it is not one."""
    m = ZONE_FILE_RE.fullmatch(name)
    if m is None or m.group(2) not in ZONE_MONTHS:
        return None
    return (int(m.group(3)), ZONE_MONTHS[m.group(2)], int(m.group(1)))


def newest_zone_file(html: str) -> str:
    """Newest bpDDmmYY.dbx on the page, or a known-good name (with a warning
    so the fallback is visible) when the page layout has changed."""
    files = zone_files(html)
    if not files:
        warnings.warn(
            f"no bpDDmmYY.dbx link found on {ZONE_PAGE}; falling back to {FALLBACK_ZONE_FILE}",
            stacklevel=2,
        )
        return FALLBACK_ZONE_FILE
    return files[-1]


def zone_page_html(*, client: httpx.Client | None = None) -> str:
    return _get_text(ZONE_PAGE, client=client)


def _newest_cached_zone_file(data_dir: Path | str) -> Path | None:
    """The cached file for the newest edition, by edition date in the name,
    not by mtime: the newest edition is re-fetched on every refresh, so its
    mtime is when the mapping was last checked, while an older edition
    downloaded later would otherwise look fresher than it is."""
    files = [p for p in raw_dir(data_dir, "nws").glob("bp*.dbx") if _zone_key(p.name)]
    return max(files, key=lambda p: _zone_key(p.name), default=None)


ZONE_COLUMNS = (
    "['state', 'zone', 'cwa', 'zone_name', 'state_zone', 'county_name', 'county_fips', "
    "'time_zone', 'fe_area', 'lat', 'lon']"
)


def _clean(col: str) -> str:
    """trim() strips spaces only; a stray CR or LF (CRLF files, or a doubled
    CR) would otherwise ride along into the key columns."""
    return f"trim({col}, ' ' || chr(9) || chr(10) || chr(13))"


def load_zone_file(con: duckdb.DuckDBPyConnection, path: Path | str) -> tuple[int, int]:
    """Upsert one pipe-delimited .dbx into zone_counties. Returns (rows
    upserted, rows rejected). DuckDB reads the file directly: a Python
    executemany of ~5k rows takes ~50 s on this stack, read_csv takes 20 ms.
    Rows are rejected when the FIPS is not exactly 5 digits or the state or
    zone is blank; an HTML stub saved under a .dbx name rejects every row."""
    posix = Path(path).as_posix().replace("'", "''")
    con.execute(
        "CREATE OR REPLACE TEMP TABLE zc_raw AS SELECT * FROM read_csv("
        f"'{posix}', delim='|', header=false, all_varchar=true, quote='', "
        f"null_padding=true, ignore_errors=true, strict_mode=false, names={ZONE_COLUMNS})"
    )
    valid = (
        f"regexp_matches({_clean('county_fips')}, '^\\d{{5}}$') "
        f"AND {_clean('state')} <> '' AND {_clean('zone')} <> ''"
    )
    try:
        total, kept = con.execute(
            f"SELECT count(*), count(*) FILTER (WHERE {valid}) FROM zc_raw"
        ).fetchone()
        n = con.execute(
            "INSERT OR REPLACE INTO zone_counties "
            f"SELECT DISTINCT upper({_clean('state')}), lpad({_clean('zone')}, 3, '0'), "
            f"{_clean('cwa')}, {_clean('zone_name')}, {_clean('county_fips')}, "
            f"{_clean('county_name')} FROM zc_raw WHERE {valid}"
        ).fetchone()[0]
    finally:
        con.execute("DROP TABLE IF EXISTS zc_raw")
    return int(n), int(total - kept)


def ensure_zone_counties(
    con: duckdb.DuckDBPyConnection,
    data_dir: Path | str,
    *,
    force: bool = False,
    client: httpx.Client | None = None,
) -> None:
    """Populate zone_counties from every NWS correlation file the zone page
    links, oldest first so the newest edition's names win on a shared key.

    Skipped when the table is populated and the newest cached file is under
    90 days old (NWS re-issues a few times a year). Older editions are
    downloaded once and then served from the cache; the newest is fetched on
    every refresh. If the refresh fails but the table already has rows, the
    stale mapping is kept with a warning rather than aborting the fetch:
    without any mapping every winter storm would silently lose its county.
    """
    have_rows = con.execute("SELECT count(*) FROM zone_counties").fetchone()[0] > 0
    cached = _newest_cached_zone_file(data_dir)
    if have_rows and cached is not None and not force:
        # time.time(), not utcnow().timestamp(): utcnow() is naive UTC and
        # .timestamp() would read it as local time, skewing the age by the
        # UTC offset.
        age = time.time() - cached.stat().st_mtime
        if age < ZONE_MAX_AGE.total_seconds():
            return
    nws = raw_dir(data_dir, "nws")
    try:
        html = zone_page_html(client=client)
        names = zone_files(html) or [newest_zone_file(html)]
        newest = names[-1]
        download_file(ZONE_BASE + newest, nws / newest, client=client)
    except Exception as exc:
        # Any transport failure lands here; only fatal when there is nothing to fall back on.
        if not have_rows:
            raise
        warnings.warn(f"zone_counties refresh failed, keeping cached table: {exc}", stacklevel=2)
        return
    loaded: list[str] = []
    n_rows = n_dropped = 0
    for name in names:
        dest = nws / name
        if name != newest and (force or not dest.exists()):
            try:
                download_file(ZONE_BASE + name, dest, client=client)
            except Exception as exc:
                # The oldest link on the page is a dead stub; skip it, the rest still load.
                warnings.warn(f"skipping zone file {name}: {exc}", stacklevel=2)
                continue
        n, dropped = load_zone_file(con, dest)
        loaded.append(name)
        n_rows += n
        n_dropped += dropped
    log_ingest(
        con,
        "nws",
        "zone_counties",
        url=ZONE_BASE + newest,
        rows_loaded=n_rows,
        rows_dropped=n_dropped,
        note="files=" + ",".join(loaded),
    )


# ------------------------------------------------------------------------ damage


def parse_damage(text: str | None) -> float | None:
    """'25K' -> 25000.0, '1.5M' -> 1.5e6, '2B' -> 2e9, '0' -> 0.0, blank or
    garbage -> None. 'H' (hundreds) appears in 1990s rows and is honoured.
    A bare suffix ('K') is garbage: there is no amount to scale."""
    if text is None:
        return None
    s = text.strip().upper().replace(",", "").lstrip("$").strip()
    if not s:
        return None
    m = DAMAGE_RE.match(s)
    if not m:
        return None
    return float(m.group(1)) * DAMAGE_MULT[m.group(2)]


def register_parse_damage(con: duckdb.DuckDBPyConnection) -> None:
    """Make parse_damage callable from SQL on this connection. DuckDB raises
    on a duplicate name, so check the catalog first (a second connection or
    a cursor of the same one may already have it)."""
    n = con.execute(
        "SELECT count(*) FROM duckdb_functions() WHERE function_name = 'parse_damage'"
    ).fetchone()[0]
    if n:
        return
    # fetchone() above leaves the count's result open, and DuckDB 2.0 refuses
    # create_function() until it is finished (see store.register_frame).
    con.complete()
    try:
        con.create_function(
            "parse_damage", parse_damage, ["VARCHAR"], "DOUBLE", null_handling="special"
        )
    except duckdb.NotImplementedException:
        pass  # registered concurrently by another cursor of this connection


# ------------------------------------------------------------------------ states


def state_code_map(con: duckdb.DuckDBPyConnection) -> dict[str, str]:
    """state_fips (2 digits) -> 2-letter code, from the counties table. Storm
    Events carries the numeric FIPS and the full state name; the gazetteer is
    the only place the 2-letter code lives."""
    rows = con.execute(
        "SELECT DISTINCT substr(county_fips, 1, 2), state FROM counties ORDER BY 1"
    ).fetchall()
    if not rows:
        raise RuntimeError("counties table is empty: run area.ensure_gazetteer first")
    return {fips: code for fips, code in rows}


# ------------------------------------------------------------------------- cache


def cache_path(data_dir: Path | str, filename: str) -> Path:
    return raw_dir(data_dir, "storm_events") / filename


def _drop_older_cached(data_dir: Path | str, year: int, keep: str) -> None:
    for p in raw_dir(data_dir, "storm_events").glob(f"StormEvents_details-ftp_v1.0_d{year}_c*"):
        if p.name != keep and p.name != keep + ".part":
            with contextlib.suppress(OSError):
                p.unlink()


# -------------------------------------------------------------------------- load


def _ts_sql(prefix: str) -> str:
    """SQL for a local timestamp from {prefix}_YEARMONTH (yyyymm), _DAY and
    _TIME (hhmm, sometimes fewer digits). BEGIN_DATE_TIME is not used: legacy
    rows carry two-digit years there. Old data has 2400 and minute 75: those
    fall back to midnight of the (valid) date, because every detector so far
    needs the day, not the hour, and dropping the row would thin the 1950s
    tornado sample. An invalid date (Feb 30) still becomes NULL. The explicit
    hour/minute range check is needed because make_timestamp accepts hour 24
    and rolls it into the next day."""
    t = f"lpad({prefix}_TIME, 4, '0')"
    hh = f"TRY_CAST(substr({t}, 1, 2) AS BIGINT)"
    mi = f"TRY_CAST(substr({t}, 3, 2) AS BIGINT)"
    ymd = (
        f"TRY_CAST(substr({prefix}_YEARMONTH, 1, 4) AS BIGINT), "
        f"TRY_CAST(substr({prefix}_YEARMONTH, 5, 2) AS BIGINT), "
        f"TRY_CAST({prefix}_DAY AS BIGINT)"
    )
    return (
        f"coalesce(CASE WHEN {hh} BETWEEN 0 AND 23 AND {mi} BETWEEN 0 AND 59 "
        f"THEN TRY(make_timestamp({ymd}, {hh}, {mi}, 0)) END, "
        f"TRY(make_timestamp({ymd}, 0, 0, 0)))"
    )


EVENTS_INSERT = f"""
INSERT OR REPLACE INTO events
SELECT
    '{SOURCE}',
    r.EVENT_ID,
    coalesce(nullif(trim(r.EVENT_TYPE), ''), 'Unknown'),
    {_ts_sql("r.BEGIN")},
    {_ts_sql("r.END")},
    nullif(r.CZ_TIMEZONE, ''),
    s.state,
    lpad(r.STATE_FIPS, 2, '0'),
    nullif(r.CZ_TYPE, ''),
    lpad(r.CZ_FIPS, 3, '0'),
    nullif(r.CZ_NAME, ''),
    nullif(r.WFO, ''),
    TRY_CAST(r.BEGIN_LAT AS DOUBLE),
    TRY_CAST(r.BEGIN_LON AS DOUBLE),
    TRY_CAST(r.END_LAT AS DOUBLE),
    TRY_CAST(r.END_LON AS DOUBLE),
    TRY_CAST(r.MAGNITUDE AS DOUBLE),
    nullif(r.MAGNITUDE_TYPE, ''),
    nullif(r.TOR_F_SCALE, ''),
    TRY_CAST(r.TOR_LENGTH AS DOUBLE),
    TRY_CAST(r.TOR_WIDTH AS DOUBLE),
    TRY_CAST(r.INJURIES_DIRECT AS INTEGER),
    TRY_CAST(r.INJURIES_INDIRECT AS INTEGER),
    TRY_CAST(r.DEATHS_DIRECT AS INTEGER),
    TRY_CAST(r.DEATHS_INDIRECT AS INTEGER),
    dp.usd,
    dc.usd,
    nullif(r.EPISODE_ID, ''),
    r.EVENT_NARRATIVE,
    r.EPISODE_NARRATIVE,
    nullif(r.DATA_SOURCE, ''),
    ?::TIMESTAMP
FROM se_raw r
LEFT JOIN se_states s ON s.state_fips = lpad(r.STATE_FIPS, 2, '0')
LEFT JOIN se_damage dp ON dp.text = r.DAMAGE_PROPERTY
LEFT JOIN se_damage dc ON dc.text = r.DAMAGE_CROPS
WHERE r.EVENT_ID IS NOT NULL AND trim(r.EVENT_ID) <> ''
QUALIFY row_number() OVER (PARTITION BY r.EVENT_ID ORDER BY r.BEGIN_YEARMONTH) = 1
"""

# parse_damage is a row-wise Python UDF and costs ~1.5 ms per call on this
# stack: two calls per row made a nationwide year take 3-4 minutes. A year
# has only a few hundred distinct damage strings, so the UDF runs once per
# distinct string here and EVENTS_INSERT joins the result back. A NULL string
# matches nothing and stays NULL, which is what parse_damage(NULL) returns.
DAMAGE_LOOKUP = """
CREATE OR REPLACE TEMP TABLE se_damage AS
SELECT text, parse_damage(text) AS usd
FROM (SELECT DAMAGE_PROPERTY AS text FROM se_raw UNION SELECT DAMAGE_CROPS FROM se_raw)
WHERE text IS NOT NULL
"""

# --------------------------------------------------------------- event_counties

# The county-name key both CZ_NAME fallbacks match on: 'Crawford County' ->
# CRAWFORD. Names that are not unique within their state after stripping are
# excluded outright (HAVING count(*) = 1), so a fallback can never pick between
# two counties -- Virginia's 'Richmond County' and 'Richmond city' would both
# key RICHMOND if ' city' were stripped, and the key would then be dropped
# rather than merged. ' city' is left on for a different reason: an independent
# city is its own county equivalent with its own FIPS, and a key that made bare
# city names matchable would let a city name override a county FIPS. Measured
# over the 77 cached national years, stripping it would change 74 rows (VA zone
# 094 'NEWPORT NEWS' would gain a zone_name mapping to 51700) and lose none, so
# this is a deliberately conservative choice and not a load-bearing one.
COUNTY_NAME_KEY = (
    "upper(regexp_replace(name, ' (County|Parish|Borough|Census Area|"
    "City and Borough|Municipality|Municipio)$', ''))"
)

CNAME_TABLE = f"""
CREATE OR REPLACE TEMP TABLE se_cname AS
SELECT state, key, min(county_fips) AS county_fips
FROM (SELECT state, {COUNTY_NAME_KEY} AS key, county_fips FROM counties)
GROUP BY state, key HAVING count(*) = 1
"""

# One row per (event, location) with everything the mapping needs. Marine ('M')
# rows are excluded here rather than filtered per branch: they map to no county
# on purpose and must not be counted as a loss.
LOCATIONS_TABLE = """
CREATE OR REPLACE TEMP TABLE se_loc AS
SELECT DISTINCT
    r.EVENT_ID AS event_id,
    r.CZ_TYPE AS cz_type,
    s.state AS state,
    lpad(r.CZ_FIPS, 3, '0') AS zone,
    lpad(r.STATE_FIPS, 2, '0') || lpad(r.CZ_FIPS, 3, '0') AS county_fips,
    trim(r.CZ_FIPS) AS cz_fips,
    upper(trim(r.CZ_NAME)) AS cz_name,
    regexp_matches(r.STATE_FIPS, '^\\d{1,2}$')
        AND regexp_matches(r.CZ_FIPS, '^\\d{1,3}$') AS fips_ok
FROM se_raw r
LEFT JOIN se_states s ON s.state_fips = lpad(r.STATE_FIPS, 2, '0')
WHERE r.EVENT_ID IS NOT NULL AND trim(r.EVENT_ID) <> '' AND r.CZ_TYPE IN ('C', 'Z')
"""

# How every event reaches its county, and by which route (`via`).
#
# 'C' rows are the STATE_FIPS||CZ_FIPS concatenation, but the source does not
# always put a county FIPS there: legacy and some recent rows carry a sequence
# number, which lands the event on a real but WRONG county (OK 1996 CZ_FIPS
# '027' CZ_NAME 'GRADY' -> 40027 Cleveland) or on a code that exists nowhere.
# So a CZ_NAME naming exactly one county in the state overrides a FIPS that
# disagrees with it, recorded as via='county_name' (305 rows in the 77 cached
# national years, 0.02%): 137 come off a FIPS that exists nowhere, 85 off a
# number that is really an NWS zone, and the rest off an adjacent code ('41'
# CLAYTON is Clay County's code, Clayton's is 43).
#
# The match must be EXACT on the stripped name, never a prefix. A prefix match
# would move 7,991 rows onto the wrong county nationally -- GRAYSON onto Gray,
# HARRISON onto Harris, CLAYTON onto Clay -- and would strip every 'RICHMOND
# (C)' / 'ST. LOUIS (C)' independent-city row off its own FIPS. Exactness is
# also what leaves the decorated legacy names alone ('GRADY AND MCCLAIN',
# 'CRAIGHEAD SE'): they match nothing and keep their FIPS.
#
# Residual, measured and accepted: the override trusts CZ_NAME, and CZ_NAME is
# sometimes the corrupt field instead. Of the 305 moves, 47 carry usable
# BEGIN_LAT/BEGIN_LON and 6 of those have a centroid for both candidates; on 3
# of the 6 the ORIGINAL county is the nearer one, so the override relocates
# them: a 1971 Las Vegas tornado (CZ_FIPS 3 = Clark) to White Pine, 366 km; a
# 1997 Stafford wind report (179) to Washington, 439 km; a 2002 Randolph hail
# report (157) to Perry, 39 km. Three rows in 2,041,816, none in a loaded
# state, against 305 repaired -- worth taking, but it is a trade, not a proof.
#
# The FIPS is otherwise kept untouched even when the gazetteer does not know
# it: that table is the 2024 vintage and treats every retired code as invalid,
# so validating against it would delete 12,903 rows nationally, including all
# 4,392 Connecticut rows. Only '0'/'00'/'000' with no name to fall back on is
# dropped, and counted.
#
# 'Z' rows fan out through zone_counties (keyed on the 2-letter state, which is
# why se_states is joined). NWS retires zone numbers and Storm Events keeps the
# number that was current, so an edition that no longer exists on the server
# leaves those rows with no county at all -- 117,275 rows nationally, 1,416 of
# them Arkansas. Where NO edition knows the zone, and only there, CZ_NAME is
# matched the same way, recorded as via='zone_name': it recovers all 1,416 AR
# rows and 19,788 nationally. It stays a last resort because roughly half of
# all zones are sub-county or descriptive ('Northern Blue Ridge') and match
# nothing, and because on zones that DO map it would disagree with the real
# fan-out on 1,108 of 415,640 rows. What it cannot recover is counted, never
# silently discarded.
MAP_TABLE = """
CREATE OR REPLACE TEMP TABLE se_map AS
SELECT event_id, county_fips, min(via) AS via FROM (
    SELECT l.event_id,
           CASE WHEN n.county_fips IS NOT NULL THEN n.county_fips
                WHEN l.fips_ok AND l.cz_fips NOT IN ('0', '00', '000') THEN l.county_fips
           END AS county_fips,
           CASE WHEN n.county_fips IS NOT NULL AND n.county_fips <> l.county_fips
                THEN 'county_name' ELSE 'county' END AS via
    FROM se_loc l LEFT JOIN se_cname n ON n.state = l.state AND n.key = l.cz_name
    WHERE l.cz_type = 'C'
    UNION ALL
    SELECT l.event_id, z.county_fips, 'zone'
    FROM se_loc l JOIN zone_counties z ON z.state = l.state AND z.zone = l.zone
    WHERE l.cz_type = 'Z'
    UNION ALL
    SELECT l.event_id, n.county_fips, 'zone_name'
    FROM se_loc l JOIN se_cname n ON n.state = l.state AND n.key = l.cz_name
    WHERE l.cz_type = 'Z' AND NOT EXISTS (
        SELECT 1 FROM zone_counties z WHERE z.state = l.state AND z.zone = l.zone)
)
WHERE county_fips IS NOT NULL
GROUP BY event_id, county_fips
"""

COUNTIES_INSERT = f"""
INSERT OR REPLACE INTO event_counties
SELECT '{SOURCE}', event_id, county_fips, via FROM se_map
"""

# Keys are the ingest_log note's own words; every one is a count of rows the
# plain 'C'/'Z' joins would have got wrong or lost without saying so.
MAP_STATS_SQL = """
SELECT
    (SELECT count(DISTINCT l.event_id) FROM se_loc l WHERE l.cz_type = 'Z'
       AND NOT EXISTS (SELECT 1 FROM se_map m WHERE m.event_id = l.event_id)),
    (SELECT count(DISTINCT l.event_id) FROM se_loc l WHERE l.cz_type = 'C'
       AND NOT EXISTS (SELECT 1 FROM se_map m WHERE m.event_id = l.event_id)),
    (SELECT count(*) FROM se_map WHERE via = 'zone_name'),
    (SELECT count(*) FROM se_map WHERE via = 'county_name'),
    (SELECT count(*) FROM se_map m WHERE NOT EXISTS
       (SELECT 1 FROM counties c WHERE c.county_fips = m.county_fips))
"""
_MAP_STAT_KEYS = (
    "rows_unmapped_zone",
    "rows_dropped_county",
    "rows_zone_name",
    "rows_county_name",
    "rows_unknown_fips",
)
# The two that mean "this event reached no county at all".
LOST_KEYS = ("rows_unmapped_zone", "rows_dropped_county")


def map_stats(con: duckdb.DuckDBPyConnection) -> dict[str, int]:
    """Counts describing what the se_loc -> se_map mapping did. Valid only
    while both temp tables exist, i.e. inside load_file."""
    row = con.execute(MAP_STATS_SQL).fetchone()
    return dict(zip(_MAP_STAT_KEYS, (int(v) for v in row), strict=True))


def stats_note(stats: dict) -> str:
    """The non-zero mapping counts as a note suffix, '' when there is nothing
    to say. Appended after 'states=...' so _parse_note_states still reads."""
    parts = [f"{k.removeprefix('rows_')}={stats[k]}" for k in _MAP_STAT_KEYS if stats.get(k)]
    return "; " + ", ".join(parts) if parts else ""


def load_file(
    con: duckdb.DuckDBPyConnection,
    path: Path | str,
    *,
    state_fips: list[str] | None,
    stats: dict | None = None,
) -> tuple[int, int]:
    """Upsert one yearly file into events and event_counties. Returns
    (events rows, event_counties rows) written.

    event_counties rows for the file's events are deleted before re-insert:
    a re-issued year can move an event to another county or zone, and
    INSERT OR REPLACE alone would leave the old county row behind.

    `stats` (when given) receives rows_rejected plus the mapping counts from
    map_stats(): how many events reached no county and how many were rescued
    by a CZ_NAME match. Nothing about the county mapping is allowed to be
    silent, because a lost 'Z' row is invisible in every table afterwards.
    """
    register_parse_damage(con)
    codes = state_code_map(con)
    posix = Path(path).as_posix().replace("'", "''")
    where = ""
    params: list[object] = []
    if state_fips is not None:
        wanted = sorted({str(s).zfill(2) for s in state_fips})
        if not wanted:
            return 0, 0
        where = f" WHERE lpad(STATE_FIPS, 2, '0') IN ({', '.join('?' for _ in wanted)})"
        params = list(wanted)
    con.execute(
        "CREATE OR REPLACE TEMP TABLE se_raw AS SELECT * FROM read_csv("
        f"'{posix}', header=true, all_varchar=true, compression='gzip', "
        "delim=',', quote='\"', escape='\"', null_padding=true, "
        # Narratives hold quoted line breaks, which DuckDB 2.0's parallel reader
        # refuses alongside null_padding.
        "parallel=false, "
        # 1997 has one row with an unterminated quote; strict mode aborted the
        # whole year for it. Tolerate, skip what still fails, count the skips.
        "strict_mode=false, ignore_errors=true, store_rejects=true)" + where,
        params,
    )
    rejected = 0
    try:
        rejected = con.execute("SELECT count(*) FROM reject_errors").fetchone()[0]
        con.execute("DELETE FROM reject_errors")
        con.execute("DELETE FROM reject_scans")
    except duckdb.Error:  # no rejects table when nothing was rejected
        rejected = 0
    if stats is not None:
        stats["rows_rejected"] = rejected
    # One multi-row VALUES, not executemany: DuckDB pays ~10 ms per executemany row.
    con.execute(
        "CREATE OR REPLACE TEMP TABLE se_states AS SELECT * FROM (VALUES "
        + ", ".join("(?, ?)" for _ in codes)
        + ") v(state_fips, state)",
        [x for item in codes.items() for x in item],
    )
    con.execute(DAMAGE_LOOKUP)
    con.execute(CNAME_TABLE)
    con.execute(LOCATIONS_TABLE)
    con.execute(MAP_TABLE)
    if stats is not None:
        stats.update(map_stats(con))
    try:
        con.begin()
        n_events = con.execute(EVENTS_INSERT, [utcnow()]).fetchone()[0]
        con.execute(
            "DELETE FROM event_counties WHERE source = ? "
            "AND source_id IN (SELECT EVENT_ID FROM se_raw WHERE EVENT_ID IS NOT NULL)",
            [SOURCE],
        )
        n_counties = con.execute(COUNTIES_INSERT).fetchone()[0]
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        for temp in ("se_raw", "se_states", "se_damage", "se_cname", "se_loc", "se_map"):
            con.execute(f"DROP TABLE IF EXISTS {temp}")
    return int(n_events), int(n_counties)


# ------------------------------------------------------------------------- fetch


def _parse_note_states(note: str | None) -> set[str] | None | bool:
    """'states=ALL' -> None, 'states=05,40' -> {'05','40'}, anything else -> False."""
    if not note:
        return False
    m = re.search(r"states=([A-Z0-9,]+)", note)
    if not m:
        return False
    if m.group(1) == "ALL":
        return None
    return {s.zfill(2) for s in m.group(1).split(",") if s}


def _covers(have: set[str] | None, want: set[str] | None) -> bool:
    if have is None:
        return True
    if want is None:
        return False
    return want <= have


def fetch_year(
    con: duckdb.DuckDBPyConnection,
    year: int,
    filename: str,
    data_dir: Path | str,
    *,
    state_fips: list[str] | None,
    force: bool = False,
    client: httpx.Client | None = None,
) -> dict:
    """Download (if needed) and load one year. Skipped when ingest_log shows
    this exact filename already loaded for a superset of the requested
    states; a new c-date or a new state forces a reload of the union of
    states, so the note always describes what the events table holds."""
    if state_fips is not None and not state_fips:
        # An empty list would download the nationwide file, load nothing and
        # write an unparseable 'states=' note that never skips again.
        raise ValueError("state_fips must be None (all states) or a non-empty list")
    key = f"storm_events:{year}"
    url = BASE_URL + filename
    want: set[str] | None = None if state_fips is None else {str(s).zfill(2) for s in state_fips}
    prev = con.execute(
        "SELECT url, rows_loaded, note FROM ingest_log WHERE source = 'storm_events' AND key = ?",
        [key],
    ).fetchone()
    have: set[str] | None | bool = False
    if prev is not None:
        have = _parse_note_states(prev[2])
        same_file = (prev[0] or "").endswith(filename)
        if not force and same_file and have is not False and _covers(have, want):
            return {
                "year": year,
                "filename": filename,
                "rows_loaded": int(prev[1]),
                "rows_counties": 0,
                "skipped": True,
            }
    union: set[str] | None
    if have is False:
        union = want
    elif have is None or want is None:
        union = None
    else:
        union = have | want

    dest = cache_path(data_dir, filename)
    if force or not dest.exists():
        download_file(url, dest, client=client)
        _drop_older_cached(data_dir, year, keep=filename)
    stats: dict = {}
    fips = None if union is None else sorted(union)
    n_events, n_counties = load_file(con, dest, state_fips=fips, stats=stats)
    note = "states=ALL" if union is None else "states=" + ",".join(sorted(union))
    rejected = stats.get("rows_rejected", 0)
    # rows_dropped is every row this file did not deliver: CSV rejects plus the
    # events that reached no county. The second kind used to log as zero.
    dropped = rejected + sum(stats.get(k, 0) for k in LOST_KEYS)
    log_ingest(
        con,
        "storm_events",
        key,
        url=url,
        rows_loaded=n_events,
        rows_dropped=dropped,
        note=note + stats_note(stats),
    )
    return {
        "year": year,
        "filename": filename,
        "rows_loaded": n_events,
        "rows_counties": n_counties,
        "rows_rejected": rejected,
        "rows_dropped": dropped,
        "skipped": False,
        **{k: stats.get(k, 0) for k in _MAP_STAT_KEYS},
    }


def _years_in(listing: dict[int, str], years: list[int] | None) -> Iterator[int]:
    if years is None:
        yield from sorted(listing)
    else:
        yield from years


def fetch_events(
    con: duckdb.DuckDBPyConnection,
    states: list[str] | None,
    data_dir: Path | str,
    *,
    years: list[int] | None = None,
    force: bool = False,
    client: httpx.Client | None = None,
) -> list[dict]:
    """Fetch every listed year (or `years`) for the given 2-letter states
    (None = all). Sequential on purpose: NCEI throttles parallel pulls. A
    failing year is reported as {'year', 'error', ...} and the run continues;
    the error dict still carries rows_loaded=0 so callers that print counts
    do not trip over it."""
    state_fips: list[str] | None = None
    if states is not None:
        if not states:
            raise ValueError("states must be None (all states) or a non-empty list of codes")
        inverse = {code: fips for fips, code in state_code_map(con).items()}
        missing = sorted({s.upper() for s in states} - set(inverse))
        if missing:
            raise ValueError(f"unknown state code(s): {', '.join(missing)}")
        state_fips = sorted({inverse[s.upper()] for s in states})
    results: list[dict] = []
    with _http(client) as c:
        listing = list_detail_files(client=c)
        for year in _years_in(listing, years):
            filename = listing.get(year)
            if filename is None:
                results.append(
                    {
                        "year": year,
                        "error": "not in listing",
                        "rows_loaded": 0,
                        "rows_counties": 0,
                        "skipped": False,
                    }
                )
                continue
            try:
                results.append(
                    fetch_year(
                        con,
                        year,
                        filename,
                        data_dir,
                        state_fips=state_fips,
                        force=force,
                        client=c,
                    )
                )
            except Exception as exc:  # one bad year must not stop the rest
                results.append(
                    {
                        "year": year,
                        "filename": filename,
                        "error": str(exc),
                        "rows_loaded": 0,
                        "rows_counties": 0,
                        "skipped": False,
                    }
                )
    return results
