"""Station homogeneity: steps in one station's series that its neighbours lack.

A thermometer move, a new instrument or a new observer shows up as a step in
the difference between a station and nearby stations, while real weather
moves them together. The first review of the Van Buren ledger found that the
strongest "records" findings were exactly such steps (Ozark 1984, about -2 C
in TMIN after a nine-month gap; Drake Field 2020, about +1 C in TMAX), so
every detector that reads a single station now asks this module first.

Method: for each station and temperature element, take the two or three
nearest stations in the same selection with enough overlapping years, form the
annual mean of (station minus median of references) over days all have, and
scan that annual series for the largest two-segment mean shift (binary
segmentation, up to three breaks). A break needs a shift of at least
MIN_SHIFT and a t statistic of at least MIN_T, with at least MIN_SEGMENT years
on each side. Results are cached in station_breaks and ingest_log so a re-scan
does not recompute them.

Only TMAX and TMIN are screened. Precipitation differences between stations
are too noisy for a step test on annual means; wet-day counts would be the
right series and are future work.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import duckdb
import numpy as np

from wxledger.store import log_ingest, utcnow

ELEMENTS = ("TMAX", "TMIN")
MIN_SHIFT = 0.8  # degC; smaller steps exist but drown in observer noise
MIN_T = 4.0  # annual differences are mildly autocorrelated; 4 is deliberately strict
MIN_SEGMENT = 5  # years on each side of a candidate break
MIN_DAYS_PER_YEAR = 200  # fewer and the annual mean difference is seasonally biased
MAX_BREAKS = 3
# Jump at the boundary must be at least this fraction of the segment-mean
# shift to count as a step. Fort Smith airport's TMAX rises 1.5 C against the
# coop median between 1996 and 2010 with no year-to-year jump anywhere: that
# is the reference network converting to MMTS at different times (or slow
# airport warming), not an event at the airport, and it is recorded as drift.
MIN_SHARPNESS = 0.5
SOURCE = "homogeneity"
# Bump whenever a constant or the algorithm above changes. The cache key
# carries it, so old results are recomputed instead of silently surviving a
# change: after the reference pool went from 3 to 12 and the step/drift test
# arrived, every cached row was still the old answer, and the Fort Smith
# airport's slow drift stayed on file as a step that tagged a real finding.
VERSION = 2


@dataclass
class Break:
    station_id: str
    element: str
    break_year: int  # first year of the new regime
    shift: float  # after minus before, in the element's unit
    score: float  # t statistic of the shift
    ref_stations: list[str]
    kind: str = "step"  # 'step' | 'drift'

    def as_dict(self) -> dict[str, Any]:
        return {
            "station_id": self.station_id,
            "element": self.element,
            "break_year": self.break_year,
            "shift": round(self.shift, 2),
            "score": round(self.score, 1),
            "ref_stations": list(self.ref_stations),
            "kind": self.kind,
        }


# ------------------------------------------------------------------ the scan


def best_split(
    values: np.ndarray, *, min_segment: int = MIN_SEGMENT, min_shift: float = 0.0
) -> tuple[int, float, float] | None:
    """Index, shift and t statistic of the most significant two-segment mean
    shift in values among splits whose shift is at least min_shift, or None.
    The split index is the first element of the second segment.

    The size filter is applied before choosing, not after: a century-long
    series often has a tiny but highly significant split somewhere, and
    choosing by t alone then rejecting on size would hide a sharper, larger
    step elsewhere (Subiaco 2001 went unseen that way)."""
    n = values.size
    if n < 2 * min_segment:
        return None
    best: tuple[int, float, float] | None = None
    for i in range(min_segment, n - min_segment + 1):
        a, b = values[:i], values[i:]
        shift = float(b.mean() - a.mean())
        if abs(shift) < min_shift:
            continue
        resid = np.concatenate([a - a.mean(), b - b.mean()])
        sd = float(resid.std(ddof=2)) if n > 2 else 0.0
        if sd <= 0:
            t = float("inf") if shift != 0 else 0.0
        else:
            t = shift / (sd * np.sqrt(1.0 / a.size + 1.0 / b.size))
        if best is None or abs(t) > abs(best[2]):
            best = (i, shift, float(t))
    return best


def sharpness(values: np.ndarray, i: int, *, edge: int = 3) -> float:
    """Jump across the split, mean of the first `edge` values after over the
    mean of the last `edge` before, as a fraction of the segment-mean shift.
    Near 1 for a true step; small for a drift, where the segment means differ
    because the series slopes, not because it jumps."""
    a, b = values[:i], values[i:]
    shift = b.mean() - a.mean()
    if shift == 0:
        return 0.0
    jump = b[:edge].mean() - a[-edge:].mean()
    return float(jump / shift)


def scan_breaks(
    years: np.ndarray,
    values: np.ndarray,
    *,
    min_shift: float = MIN_SHIFT,
    min_t: float = MIN_T,
    min_segment: int = MIN_SEGMENT,
    max_breaks: int = MAX_BREAKS,
    min_sharpness: float = MIN_SHARPNESS,
) -> list[tuple[int, float, float, str]]:
    """Binary segmentation: (break_year, shift, t, kind) for every accepted
    change, sorted by year, kind 'step' or 'drift'. Years may have gaps; the
    test runs on the values present."""
    found: list[tuple[int, float, float, str]] = []

    def recurse(lo: int, hi: int, depth: int) -> None:
        if depth >= max_breaks:
            return
        split = best_split(values[lo:hi], min_segment=min_segment, min_shift=min_shift)
        if split is None:
            return
        i, shift, t = split
        if abs(t) < min_t:
            return
        kind = "step" if sharpness(values[lo:hi], i) >= min_sharpness else "drift"
        found.append((int(years[lo + i]), shift, t, kind))
        recurse(lo, lo + i, depth + 1)
        recurse(lo + i, hi, depth + 1)

    recurse(0, values.size, 0)
    return sorted(found)


# ------------------------------------------------------------ the references


def reference_stations(
    con: duckdb.DuckDBPyConnection,
    station_id: str,
    candidates: list[str],
    element: str,
    *,
    k: int = 12,
    min_overlap_years: int = 10,
) -> list[str]:
    """The k nearest candidates that share at least min_overlap_years of the
    element with the station. Distance is haversine on the stations table.

    Twelve, not three: references open and close at different times, and the
    per-day median needs at least three present, preferably many more, to stay
    blind to one reference's own step. With the three nearest, Ozark's
    post-1985 years had a single reference left and its 1984 break went unseen;
    with six, Fort Smith airport's post-2001 references were three stations of
    which two were themselves stepping down, so the airport appeared to step
    up. The low overlap bar lets stations that opened late or closed early
    serve for the years they do cover."""
    others = [c for c in candidates if c != station_id]
    if not others:
        return []
    ph = ", ".join("?" for _ in others)
    rows = con.execute(
        f"""
        WITH target AS (SELECT lat, lon FROM stations WHERE station_id = ?),
        s_years AS (
            SELECT DISTINCT year(date) AS y FROM daily_obs
            WHERE station_id = ? AND element = ?
        ),
        overlap AS (
            SELECT o.station_id, count(DISTINCT year(o.date)) AS years
            FROM daily_obs o
            WHERE o.station_id IN ({ph}) AND o.element = ?
              AND year(o.date) IN (SELECT y FROM s_years)
            GROUP BY o.station_id
        )
        SELECT ov.station_id,
               2 * 6371.0088 * asin(sqrt(
                   pow(sin(radians(st.lat - t.lat) / 2), 2)
                   + cos(radians(t.lat)) * cos(radians(st.lat))
                   * pow(sin(radians(st.lon - t.lon) / 2), 2))) AS km
        FROM overlap ov
        JOIN stations st USING (station_id), target t
        WHERE ov.years >= ?
        ORDER BY km
        LIMIT ?
        """,
        [station_id, station_id, element, *others, element, min_overlap_years, k],
    ).fetchall()
    return [r[0] for r in rows]


def annual_differences(
    con: duckdb.DuckDBPyConnection,
    station_id: str,
    refs: list[str],
    element: str,
    *,
    min_days: int = MIN_DAYS_PER_YEAR,
) -> tuple[np.ndarray, np.ndarray]:
    """Years and annual mean of (station minus median of references) over the
    days on which the station and at least three references (or all, if fewer)
    reported. The median of three or more keeps one reference's own step from
    leaking in; a median of two is a mean and does not."""
    if not refs:
        return np.array([], dtype=int), np.array([], dtype=float)
    need = min(3, len(refs))
    ph = ", ".join("?" for _ in refs)
    rows = con.execute(
        f"""
        WITH s AS (SELECT date, value FROM daily_obs WHERE station_id = ? AND element = ?),
        r AS (
            SELECT date, median(value) AS ref, count(*) AS n_ref
            FROM daily_obs WHERE station_id IN ({ph}) AND element = ?
            GROUP BY date
        )
        SELECT year(s.date) AS y, avg(s.value - r.ref) AS d
        FROM s JOIN r USING (date)
        WHERE r.n_ref >= ?
        GROUP BY 1 HAVING count(*) >= ?
        ORDER BY 1
        """,
        [station_id, element, *refs, element, need, min_days],
    ).fetchall()
    years = np.array([r[0] for r in rows], dtype=int)
    diffs = np.array([r[1] for r in rows], dtype=float)
    return years, diffs


# ------------------------------------------------------------------ the API


def screen_station(
    con: duckdb.DuckDBPyConnection, station_id: str, candidates: list[str], element: str
) -> tuple[list[Break], list[str]]:
    """Breaks for one station and element, plus the references used."""
    refs = reference_stations(con, station_id, candidates, element)
    years, diffs = annual_differences(con, station_id, refs, element)
    if years.size < 2 * MIN_SEGMENT:
        return [], refs
    return [
        Break(station_id, element, year, shift, t, refs, kind)
        for year, shift, t, kind in scan_breaks(years, diffs)
    ], refs


def ensure_breaks(
    con: duckdb.DuckDBPyConnection, sel: Any, *, min_years: int = 30, force: bool = False
) -> int:
    """Screen every station in sel.stations for TMAX and TMIN, cache the result,
    and return the number of suspected breaks on file for the selection.
    min_years is accepted for signature parity with the detectors; the screen
    itself needs 2 * MIN_SEGMENT years of overlap, not min_years."""
    stations = list(dict.fromkeys(sel.stations))
    for sid in stations:
        for element in ELEMENTS:
            key = f"v{VERSION}:{sid}:{element}"
            done = con.execute(
                "SELECT 1 FROM ingest_log WHERE source = ? AND key = ?", [SOURCE, key]
            ).fetchone()
            if done and not force:
                continue
            breaks, refs = screen_station(con, sid, stations, element)
            con.execute(
                "DELETE FROM station_breaks WHERE station_id = ? AND element = ?", [sid, element]
            )
            con.execute(
                "DELETE FROM ingest_log WHERE source = ? AND key LIKE ?",
                [SOURCE, f"%:{sid}:{element}"],
            )
            now = utcnow()
            for b in breaks:
                con.execute(
                    "INSERT OR REPLACE INTO station_breaks VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    [sid, element, b.break_year, b.shift, b.score, ",".join(refs), now, b.kind],
                )
            log_ingest(
                con,
                SOURCE,
                key,
                url=None,
                rows_loaded=len(breaks),
                note="refs=" + (",".join(refs) if refs else "none"),
            )
    if not stations:
        return 0
    ph = ", ".join("?" for _ in stations)
    return con.execute(
        f"SELECT count(*) FROM station_breaks WHERE kind = 'step' AND station_id IN ({ph})",
        stations,
    ).fetchone()[0]


def breaks_for(
    con: duckdb.DuckDBPyConnection,
    station_id: str,
    element: str | None = None,
    *,
    kinds: tuple[str, ...] = ("step",),
) -> list[dict[str, Any]]:
    """Cached breaks for a station, oldest first. Steps only by default: a
    drift is ambiguous (the station, or its references) and detectors must not
    tag findings on it. Detectors call this; they do not run the screen."""
    sql = (
        "SELECT station_id, element, break_year, shift, score, ref_stations, kind "
        "FROM station_breaks WHERE station_id = ?"
    )
    params: list[Any] = [station_id]
    if element is not None:
        sql += " AND element = ?"
        params.append(element)
    sql += " AND kind IN (" + ", ".join("?" for _ in kinds) + ")"
    params.extend(kinds)
    rows = con.execute(sql + " ORDER BY break_year", params).fetchall()
    return [
        {
            "station_id": r[0],
            "element": r[1],
            "break_year": r[2],
            "shift": r[3],
            "score": r[4],
            "ref_stations": r[5].split(",") if r[5] else [],
            "kind": r[6],
        }
        for r in rows
    ]


def straddled(breaks: list[dict[str, Any]], start_year: int, end_year: int) -> list[dict[str, Any]]:
    """Breaks whose new regime begins inside (start_year, end_year]: a window
    compared against years before such a break is comparing two instruments."""
    return [b for b in breaks if start_year < b["break_year"] <= end_year]
