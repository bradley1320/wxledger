"""SPC's tornado database -> tornado_tracks, one row per tornado.

Why this source and not Storm Events. Storm Events files a tornado once per
county it crosses, each piece beginning on the county line. The first real
scan of Van Buren counted those pieces, and a three-county corner came out as
an eleven-fold tornado hotspot that was really five tornadoes each logged two
or three times. SPC's "actual tornadoes" file holds ONE row per tornado with
the whole track's start and end points, so a count over it is a count of
tornadoes. It reproduces the review's hand count of F1+ tracks within 9 km of
Van Buren (17 over 1950 to 2025) exactly.

The file is national, about 73,000 rows and 9 MB, so it is loaded whole and
filtered by the detector. SPC publishes the previous year's edition some
months into the next, and names the file by its last year, so the loader
probes backwards from last year for the newest edition that exists.

Traps in the file itself, each handled in SQL at load:
- `(yr, om)` is not unique (three repeats), so a row is keyed on a hash of
  its own fields.
- A missing end point is written as 0.0, 0.0 -- a third of the Arkansas and
  Oklahoma rows -- and is stored as NULL, meaning "treat as a point".
- An unknown rating is -9 and is stored as NULL.
- The county fields f1..f4 hold 3-digit county codes within the starting
  state, 0 meaning none. On a track that crosses a state line the counties in
  the other state are not listed.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import duckdb
import httpx

from wxledger.store import log_ingest, raw_dir
from wxledger.storm_events import download_file

SOURCE = "spc"
BASE = "https://www.spc.noaa.gov/wcm/data/"
FIRST_YEAR = 1950


def filename(last_year: int) -> str:
    return f"{FIRST_YEAR}-{last_year}_actual_tornadoes.csv"


def newest_edition(*, client: httpx.Client | None = None, today: dt.date | None = None) -> str:
    """The newest `1950-YYYY_actual_tornadoes.csv` SPC serves. Probes last
    year first, then the one before; raises if neither answers, because a
    silently older edition would read as the whole record."""
    today = today or dt.date.today()
    own = client is None
    c = client or httpx.Client(timeout=60, follow_redirects=True)
    try:
        tried = []
        for year in (today.year - 1, today.year - 2):
            name = filename(year)
            r = c.head(BASE + name)
            tried.append(f"{name}: HTTP {r.status_code}")
            if r.status_code == 200:
                return name
    finally:
        if own:
            c.close()
    raise RuntimeError("no SPC actual-tornadoes edition found; tried " + "; ".join(tried))


# One statement, so the whole transform is visible in one place and a 73,000-row
# load never becomes Python objects. track_id hashes every field SPC gives, so
# two rows differ in key exactly when they differ in content.
_LOAD = """
INSERT OR REPLACE INTO tornado_tracks
SELECT
    md5(concat_ws('|', om, yr, mo, dy, date, time, tz, st, stf, stn, mag, inj, fat,
                  loss, closs, slat, slon, elat, elon, len, wid, ns, sn, sg,
                  f1, f2, f3, f4, fc)) AS track_id,
    om,
    TRY_CAST(yr AS INTEGER),
    TRY_CAST(date AS DATE),
    nullif(time, ''),
    TRY_CAST(tz AS INTEGER),
    st,
    CASE WHEN TRY_CAST(mag AS INTEGER) = -9 THEN NULL ELSE TRY_CAST(mag AS INTEGER) END,
    TRY_CAST(inj AS INTEGER),
    TRY_CAST(fat AS INTEGER),
    TRY_CAST(loss AS DOUBLE),
    TRY_CAST(slat AS DOUBLE),
    TRY_CAST(slon AS DOUBLE),
    CASE WHEN TRY_CAST(elat AS DOUBLE) = 0 THEN NULL ELSE TRY_CAST(elat AS DOUBLE) END,
    CASE WHEN TRY_CAST(elon AS DOUBLE) = 0 THEN NULL ELSE TRY_CAST(elon AS DOUBLE) END,
    TRY_CAST(len AS DOUBLE),
    TRY_CAST(wid AS DOUBLE),
    TRY_CAST(ns AS INTEGER),
    -- SPC sometimes repeats a county across f1..f4 (05035, 05035, 05093), so
    -- each county is kept once, at its first appearance, in f1..f4 order.
    -- Not list_distinct: it promises no order, and on Linux it reversed a list
    -- that it kept in order on Windows, so the same file loaded differently.
    list_filter(counties, lambda x, i: list_position(counties, x) = i),
    TRY_CAST(fc AS INTEGER)
FROM (
    SELECT *,
        list_filter(
            [lpad(stf, 2, '0') || lpad(f1, 3, '0'), lpad(stf, 2, '0') || lpad(f2, 3, '0'),
             lpad(stf, 2, '0') || lpad(f3, 3, '0'), lpad(stf, 2, '0') || lpad(f4, 3, '0')],
            lambda x: right(x, 3) <> '000') AS counties
    FROM read_csv(?, header = true, all_varchar = true)
)
WHERE TRY_CAST(slat AS DOUBLE) IS NOT NULL
  AND TRY_CAST(slat AS DOUBLE) <> 0
  AND TRY_CAST(date AS DATE) IS NOT NULL
"""


def load_file(con: duckdb.DuckDBPyConnection, path: Path | str) -> tuple[int, int]:
    """Replace tornado_tracks with the file's rows. Returns (loaded, dropped),
    where dropped is rows with no usable start point or date."""
    path = Path(path).as_posix()
    total = con.execute(
        "SELECT count(*) FROM read_csv(?, header = true, all_varchar = true)", [path]
    ).fetchone()[0]
    con.begin()
    try:
        con.execute("DELETE FROM tornado_tracks")
        con.execute(_LOAD, [path])
        con.commit()
    except Exception:
        con.rollback()
        raise
    loaded = con.execute("SELECT count(*) FROM tornado_tracks").fetchone()[0]
    return loaded, total - loaded


def ensure_tracks(
    con: duckdb.DuckDBPyConnection,
    data_dir: Path | str,
    *,
    force: bool = False,
    client: httpx.Client | None = None,
) -> dict[str, object]:
    """Load the newest SPC edition, skipping when that exact file is already
    loaded. Returns what happened, for the CLI to print."""
    name = newest_edition(client=client)
    done = con.execute(
        "SELECT rows_loaded FROM ingest_log WHERE source = ? AND key = 'tracks' AND url LIKE ?",
        [SOURCE, "%" + name],
    ).fetchone()
    if done and not force:
        return {"file": name, "rows_loaded": done[0], "skipped": True}
    dest = raw_dir(data_dir, "spc") / name
    if force or not dest.exists():
        download_file(BASE + name, dest, client=client)
    loaded, dropped = load_file(con, dest)
    log_ingest(
        con,
        SOURCE,
        "tracks",
        url=BASE + name,
        rows_loaded=loaded,
        rows_dropped=dropped,
        note=f"{dropped} row(s) with no usable start point or date",
    )
    return {"file": name, "rows_loaded": loaded, "rows_dropped": dropped, "skipped": False}
