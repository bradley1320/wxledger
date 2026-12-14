"""DuckDB store: one local file, schema applied on connect, idempotent by design.

Why DuckDB and not pandas: the eventual load is every US station (~2 billion
daily rows) on a 32 GB machine. DuckDB works out of core; aggregate in SQL and
pull results, never whole tables (see CLAUDE.md).

Idempotency rules, so any fetch can be re-run:
- daily_obs has no primary key on purpose. An ART index on billions of rows
  is the one thing that would not fit in RAM. Loaders DELETE a station's rows
  and re-INSERT inside one transaction instead.
- events is keyed on (source, source_id) and loaded with INSERT OR REPLACE;
  the same physical event may arrive from several sources and stays as
  several rows, one per source. Reconciling them is the review layer's job.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import polars as pl

HAVE_SYSCONF = hasattr(os, "sysconf") and "SC_PHYS_PAGES" in getattr(os, "sysconf_names", {})

DEFAULT_DATA_DIR = Path("data")
DB_NAME = "wxledger.duckdb"

SCHEMA = """
-- GHCN-Daily station list (ghcnd-stations.txt) and per-element coverage
-- (ghcnd-inventory.txt). Both are small and refreshed monthly.
CREATE TABLE IF NOT EXISTS stations (
    station_id   VARCHAR PRIMARY KEY,
    lat          DOUBLE NOT NULL,
    lon          DOUBLE NOT NULL,
    elev_m       DOUBLE,            -- NULL where the file says -999.9
    state        VARCHAR,           -- US state / CA province code, else NULL
    name         VARCHAR,
    gsn_flag     VARCHAR,
    hcn_crn_flag VARCHAR,
    wmo_id       VARCHAR
);
CREATE TABLE IF NOT EXISTS station_inventory (
    station_id VARCHAR NOT NULL,
    element    VARCHAR NOT NULL,
    first_year INTEGER NOT NULL,
    last_year  INTEGER NOT NULL,
    PRIMARY KEY (station_id, element)
);

-- Long format, one row per (station, day, element). Values are in REAL units
-- (degC, mm, m/s): the tenths conversion happens at ingest. Rows carrying a
-- non-blank Q_FLAG are dropped at ingest and counted in ingest_log.
CREATE TABLE IF NOT EXISTS daily_obs (
    station_id VARCHAR NOT NULL,
    date       DATE    NOT NULL,
    element    VARCHAR NOT NULL,
    value      DOUBLE  NOT NULL,
    unit       VARCHAR NOT NULL,    -- 'degC' | 'mm' | 'm/s' | 'raw'
    mflag      VARCHAR,
    sflag      VARCHAR
);

-- Census Gazetteer: county centroids and place (city) centroids, for turning
-- "Van Buren, AR" or "Crawford, AR" into coordinates without a geocoder.
CREATE TABLE IF NOT EXISTS counties (
    county_fips VARCHAR PRIMARY KEY,  -- 5 digits, state + county
    state       VARCHAR NOT NULL,
    name        VARCHAR NOT NULL,
    lat         DOUBLE NOT NULL,
    lon         DOUBLE NOT NULL,
    land_sqkm   DOUBLE
);
CREATE TABLE IF NOT EXISTS places (
    geoid VARCHAR PRIMARY KEY,
    state VARCHAR NOT NULL,
    name  VARCHAR NOT NULL,          -- as in the gazetteer, e.g. 'Van Buren city'
    lat   DOUBLE NOT NULL,
    lon   DOUBLE NOT NULL
);

-- NWS zone -> county correlation. Storm Events rows with CZ_TYPE = 'Z' carry
-- a forecast zone, not a county; this is how they reach event_counties.
CREATE TABLE IF NOT EXISTS zone_counties (
    state       VARCHAR NOT NULL,   -- 2-letter
    zone        VARCHAR NOT NULL,   -- 3-digit zone number within the state
    cwa         VARCHAR,            -- forecast office
    zone_name   VARCHAR,
    county_fips VARCHAR NOT NULL,
    county_name VARCHAR,
    PRIMARY KEY (state, zone, county_fips)
);

-- The unified event log. Every source maps into this shape; source-specific
-- fields that do not fit stay in the source's raw file.
CREATE TABLE IF NOT EXISTS events (
    source            VARCHAR NOT NULL,   -- 'ncei_storm_events' | 'spc' | 'iem_lsr' | 'wxledger'
    source_id         VARCHAR NOT NULL,   -- EVENT_ID for Storm Events
    event_type        VARCHAR NOT NULL,   -- source's own label, e.g. 'Thunderstorm Wind'
    begin_ts          TIMESTAMP,          -- local time in `timezone`
    end_ts            TIMESTAMP,
    timezone          VARCHAR,            -- CZ_TIMEZONE, e.g. 'CST-6'
    state             VARCHAR,            -- 2-letter where known
    state_fips        VARCHAR,
    cz_type           VARCHAR,            -- 'C' county | 'Z' zone | 'M' marine
    cz_fips           VARCHAR,            -- county or zone number within state
    cz_name           VARCHAR,
    wfo               VARCHAR,            -- reporting office, for the spatial-coherence check
    begin_lat         DOUBLE,
    begin_lon         DOUBLE,
    end_lat           DOUBLE,
    end_lon           DOUBLE,
    magnitude         DOUBLE,
    magnitude_type    VARCHAR,            -- 'EG' estimated gust, 'MS' measured sustained, ...
    tor_f_scale       VARCHAR,
    tor_length_mi     DOUBLE,
    tor_width_yd      DOUBLE,
    injuries_direct   INTEGER,
    injuries_indirect INTEGER,
    deaths_direct     INTEGER,
    deaths_indirect   INTEGER,
    damage_property   DOUBLE,             -- USD, parsed from '25K' / '1.5M'
    damage_crops      DOUBLE,
    episode_id        VARCHAR,
    narrative         VARCHAR,
    episode_narrative VARCHAR,
    data_source       VARCHAR,
    ingested_at       TIMESTAMP NOT NULL,
    PRIMARY KEY (source, source_id)
);

-- Which counties an event touches. County rows map 1:1; zone rows fan out to
-- every county in the zone via zone_counties. Query events by county through
-- this table, never by events.cz_fips alone.
CREATE TABLE IF NOT EXISTS event_counties (
    source      VARCHAR NOT NULL,
    source_id   VARCHAR NOT NULL,
    county_fips VARCHAR NOT NULL,
    via         VARCHAR NOT NULL,        -- 'county' | 'zone'
    PRIMARY KEY (source, source_id, county_fips)
);

-- Suspected station breaks (moves, instrument changes, observer changes)
-- found by comparing a station with its nearest long-record neighbours. The
-- first review showed three of the top four records findings were breaks,
-- not weather; detectors consult this before trusting a step in one series.
CREATE TABLE IF NOT EXISTS station_breaks (
    station_id   VARCHAR NOT NULL,
    element      VARCHAR NOT NULL,
    break_year   INTEGER NOT NULL,   -- first year of the new regime
    shift        DOUBLE  NOT NULL,   -- mean(after) - mean(before) of station minus references
    score        DOUBLE,             -- shift / residual sd of the annual differences
    ref_stations VARCHAR,            -- comma list of reference station ids
    computed_at  TIMESTAMP NOT NULL,
    PRIMARY KEY (station_id, element, break_year)
);
-- 'step' is a sharp change the detectors treat as a break; 'drift' is a slow
-- relative change (urban warming, or the reference network's own instrument
-- transitions) recorded for the report but not used to tag findings.
ALTER TABLE station_breaks ADD COLUMN IF NOT EXISTS kind VARCHAR DEFAULT 'step';

-- SPC's "actual tornadoes" file: ONE ROW PER TORNADO, whole track, no county
-- or state pieces. Storm Events files a tornado once per county it crosses and
-- starts each piece on the county line, so a three-county corner collects
-- double rows; the first real scan read that as a hotspot. Count tracks here,
-- never Storm Events rows. National, about 73,000 rows, so it is loaded whole.
CREATE TABLE IF NOT EXISTS tornado_tracks (
    track_id  VARCHAR PRIMARY KEY,  -- hash of the row: (yr, om) repeats 3 times
    om        VARCHAR NOT NULL,     -- SPC tornado number, as SPC writes it
    yr        INTEGER NOT NULL,
    date      DATE    NOT NULL,
    time      VARCHAR,
    tz        INTEGER,              -- 3 = CST for almost every row
    state     VARCHAR NOT NULL,     -- 2-letter, the state the track begins in
    mag       INTEGER,              -- F/EF rating; NULL where SPC writes -9
    inj       INTEGER,
    fat       INTEGER,
    loss      DOUBLE,
    slat      DOUBLE  NOT NULL,
    slon      DOUBLE  NOT NULL,
    elat      DOUBLE,               -- NULL where SPC writes 0: no end recorded
    elon      DOUBLE,
    len_mi    DOUBLE,
    wid_yd    DOUBLE,
    ns        INTEGER,              -- states the track crossed
    fips      VARCHAR[],            -- 5-digit county FIPS the track touched
    fc        INTEGER               -- 1 where a -9 rating was later estimated
);

-- Census tract populations, one map per census from 1990, the first to cover
-- the whole country with tracts. The tornado detector needs population because
-- a tornado has to damage something to be rated F1 or above, so rated tracks
-- follow structures as well as weather. 2000 on are population-weighted
-- centroids; 1990's points are the tracts' internal points, which in a large
-- rural tract can sit well away from where its people live. Each vintage keeps
-- the geoid its census used.
CREATE TABLE IF NOT EXISTS tract_population (
    vintage    INTEGER NOT NULL,    -- census year
    geoid      VARCHAR NOT NULL,    -- state + county + tract, 11 digits
    population INTEGER NOT NULL,
    lat        DOUBLE  NOT NULL,
    lon        DOUBLE  NOT NULL,
    PRIMARY KEY (vintage, geoid)
);

-- Every county's decennial census count, 1900 to 2020, for the decades before
-- tracts: a 1955 tornado is set against the 1990 tract map with each county
-- scaled to its own 1950 count, and tract_housing below moves people inside
-- the county. Keyed by the code the census used that year, except that a
-- county renamed without a boundary change (Dade to Miami-Dade, Shannon to
-- Oglala Lakota, Wade Hampton to Kusilvak) takes its 2020 code throughout.
CREATE TABLE IF NOT EXISTS county_population (
    year        INTEGER NOT NULL,   -- census year
    county_fips VARCHAR NOT NULL,
    population  INTEGER NOT NULL,
    PRIMARY KEY (year, county_fips)
);

-- Housing units standing in the ACS 5-year sample by the band of years they
-- were built, per 2020 tract. A tract whose houses all went up after 1970 held
-- few people in 1960; this is what moves a decade's people inside a county
-- before tracts existed. Survivors only: a house pulled down before the survey
-- is in no band, so old stock is undercounted where demolition was heavy.
CREATE TABLE IF NOT EXISTS tract_housing (
    acs_year   INTEGER NOT NULL,    -- last year of the 5-year sample
    geoid      VARCHAR NOT NULL,    -- 2020 tract, 11 digits
    built_to   INTEGER NOT NULL,    -- last year of the band; 1939 is '1939 or earlier'
    units      INTEGER NOT NULL,
    PRIMARY KEY (acs_year, geoid, built_to)
);

-- NOAA ERSST v5 monthly sea surface temperature, 2-degree grid, 1854 on. The
-- first source here that is not a point on land. Values are ABSOLUTE degrees C,
-- not anomalies: the baseline belongs to the question being asked, so it is
-- applied in ersst.regional_series and always stated. Land and permanent ice
-- cells are dropped at parse, and the mask is constant over the whole record
-- (10,988 ocean cells every month), so an average over cells is comparable
-- across time. Cells are 2 degrees, so any aggregate MUST weight by cos(lat) --
-- unweighted, the global mean comes out 4.5 C too cold because the smallest
-- cells are the most numerous. No primary key, for the reason daily_obs has
-- none; ersst.load_file replaces a year at a time.
CREATE TABLE IF NOT EXISTS sst_grid (
    year  SMALLINT NOT NULL,
    month TINYINT  NOT NULL,       -- 1-12; the current year's file is partial
    lat   DOUBLE   NOT NULL,       -- cell centre, -88 to 88 by 2
    lon   DOUBLE   NOT NULL,       -- cell centre, -178 to 180 by 2 (file is 0..358E).
                                   -- 180 stays 180: the conversion is lon > 180,
                                   -- so the dateline cell is +180 and -180 never occurs.
    sst_c DOUBLE   NOT NULL
);

-- The candidate ledger. Detectors write here; the review layer changes status.
CREATE TABLE IF NOT EXISTS findings (
    finding_id          VARCHAR PRIMARY KEY,   -- stable hash of detector|area|subject|title
    detector            VARCHAR NOT NULL,
    area                VARCHAR NOT NULL,      -- Area.label of the scan that produced it
    subject             VARCHAR NOT NULL,      -- station id or county fips
    title               VARCHAR NOT NULL,
    detail              VARCHAR,               -- markdown
    effect_size         DOUBLE,
    p_value             DOUBLE,
    q_value             DOUBLE,                -- Benjamini-Hochberg within the detector run
    return_period_years DOUBLE,
    begin_date          DATE,
    end_date            DATE,
    n_tests             INTEGER,               -- tests the detector ran in this scan
    holdout             VARCHAR NOT NULL,      -- 'confirmed' | 'unconfirmed' | 'n/a'
    status              VARCHAR NOT NULL,      -- candidate | reviewed | rejected | confirmed
    evidence            JSON,
    created_at          TIMESTAMP NOT NULL
);

-- What was fetched, from where, when, and how many rows it produced.
CREATE TABLE IF NOT EXISTS ingest_log (
    source       VARCHAR NOT NULL,
    key          VARCHAR NOT NULL,    -- station id, 'storm_events:1997', 'gazetteer:counties', ...
    url          VARCHAR,
    fetched_at   TIMESTAMP NOT NULL,
    rows_loaded  BIGINT NOT NULL,
    rows_dropped BIGINT NOT NULL,
    note         VARCHAR,
    PRIMARY KEY (source, key)
);
"""


@dataclass(frozen=True)
class ArrowStream:
    """Lets DuckDB scan a polars frame without pyarrow.

    con.register(name, polars_df) calls polars' to_arrow(), which needs
    pyarrow, and pyarrow is not a dependency here. DuckDB also accepts any
    object exposing the Arrow PyCapsule interface, which polars implements
    natively, so this adapter hides the frame's type and forwards the stream.
    DuckDB calls the method afresh for every scan, so re-use is safe.

    The other direction is `fetchnumpy`, not DuckDB's `.pl()`, for the same
    reason: see series.load_series.
    """

    frame: pl.DataFrame

    def __arrow_c_stream__(self, requested_schema=None):
        return self.frame.__arrow_c_stream__(requested_schema)


def register_frame(con: duckdb.DuckDBPyConnection, name: str, frame: pl.DataFrame) -> None:
    """Expose a polars frame to SQL as `name`, through ArrowStream.

    DuckDB 2.0 keeps an execute() result open until a fetch comes back empty,
    so fetchone() on a one-row query (every count(*) here) leaves it open, and
    register() then raises ResourceInUseException. complete() finishes that
    result first and is a no-op when nothing is open. Nothing in the package
    reads a result row by row, so no caller loses rows to it.
    """
    con.complete()
    con.register(name, ArrowStream(frame))


def utcnow() -> datetime:
    """Naive UTC timestamp, the convention for every *_at column."""
    return datetime.now(UTC).replace(tzinfo=None)


def memory_limit() -> str:
    """How much RAM DuckDB may hold before it spills to disk.

    DuckDB's own default is 80 percent of physical memory, which assumes it is
    the only thing running. It is not: a scan of Arkansas was killed by the OS
    while a game held 7.8 GB and only 4.5 GB was free. Spilling is not a
    failure mode here, it is the reason DuckDB was chosen, so the cap is
    deliberately well under what the machine has. WXLEDGER_MEMORY_LIMIT
    overrides it with any DuckDB size string ('2GB', '512MB').
    """
    override = os.environ.get("WXLEDGER_MEMORY_LIMIT")
    if override:
        return override
    total_gb = (
        (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9) if HAVE_SYSCONF else 0
    )
    if not total_gb:  # Windows and anything else without sysconf
        try:
            import ctypes

            class _Status(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            st = _Status()
            st.dwLength = ctypes.sizeof(_Status)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
            total_gb = st.ullTotalPhys / 1e9
        except Exception:  # unknown platform: pick a floor that works anywhere
            total_gb = 8.0
    return f"{max(1, int(total_gb * 0.25))}GB"


def connect(
    data_dir: Path | str = DEFAULT_DATA_DIR, *, read_only: bool = False
) -> duckdb.DuckDBPyConnection:
    """Open (creating if needed) the store under data_dir and apply the schema.

    read_only opens without the write lock, so `status` and `report` can run
    beside a scan; the schema is not applied on such a handle.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    if read_only:
        con = duckdb.connect(str(data_dir / DB_NAME), read_only=True)
        con.execute(f"SET memory_limit = '{memory_limit()}'")
        return con
    con = duckdb.connect(str(data_dir / DB_NAME))
    con.execute(f"SET memory_limit = '{memory_limit()}'")
    # Spill beside the store rather than into the system temp dir, which on
    # Windows is often on a smaller drive than the data.
    con.execute(f"SET temp_directory = '{(data_dir / 'tmp').as_posix()}'")
    # Strip the -- comments before splitting: a semicolon inside a comment
    # would otherwise split a statement in half.
    bare = re.sub(r"--[^\n]*", "", SCHEMA)
    for statement in bare.split(";"):
        if statement.strip():
            con.execute(statement)
    return con


def raw_dir(data_dir: Path | str, *parts: str) -> Path:
    """data_dir/raw/<parts...>, created. Raw downloads live here so any table
    can be rebuilt without touching the network."""
    p = Path(data_dir) / "raw"
    for part in parts:
        p = p / part
    p.mkdir(parents=True, exist_ok=True)
    return p


def log_ingest(
    con: duckdb.DuckDBPyConnection,
    source: str,
    key: str,
    *,
    url: str | None,
    rows_loaded: int,
    rows_dropped: int = 0,
    note: str | None = None,
) -> None:
    con.execute(
        "INSERT OR REPLACE INTO ingest_log VALUES (?, ?, ?, ?, ?, ?, ?)",
        [source, key, url, utcnow(), rows_loaded, rows_dropped, note],
    )


def table_counts(con: duckdb.DuckDBPyConnection) -> dict[str, int]:
    names = [
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'main' ORDER BY table_name"
        ).fetchall()
    ]
    return {n: con.execute(f'SELECT count(*) FROM "{n}"').fetchone()[0] for n in names}
