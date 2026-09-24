"""Snow: snowfall, snowy days and snow on the ground, per snow year.

GHCN-Daily carries SNOW (new snowfall, whole millimetres) and SNWD (depth on the
ground, whole millimetres) at most co-op stations -- tens of millions of rows in
the store -- and until this module no detector read them, so a snowstorm was
invisible here: Storm Events files winter storms by forecast zone, with no
location, and the station series were never asked. This module builds three
series per station and snow year, and tests each area composite for trend with
trend.py's own machinery, under its own name and its own family, so that adding
snow moves no q that trend has already published.

The traps it exists to get past are in METHOD. A quarter of the snow rows are
"missing, presumed zero", concentrated in three decades; a day with NO snow row
is a different thing, and is far likelier than a reported zero to have been
snowy; and those blank days have grown common since 2010, which is exactly what
could manufacture a decline.
"""

from __future__ import annotations

import calendar
import datetime as dt
from typing import Any

import duckdb
import numpy as np

from wxledger import fdr, homogeneity, trend
from wxledger.findings import Finding

DETECTOR = "snow"
# Three series that rise and fall together -- more snow, more snowy days, more
# days with snow lying -- which is positive dependence, where Benjamini-Hochberg
# holds. trend uses BH for the same reason.
FDR = "bh"

# The months a snow year has to be covered in. October and April hold 16-18
# percent of the Dakotas' snowfall, and a station that reports November-March
# nearly always reports them too: the wider window cost 1-2 percent of
# station-years when it was measured.
CORE_MONTHS = (10, 11, 12, 1, 2, 3, 4)
# Share of those days that must carry a report. Snowfall accumulates like
# precipitation, so a missing day biases a total or a count down, and it gets
# trend's precipitation bar (355 of 365). Depth is a state, like temperature:
# a missed day inside a snowy spell was almost surely still covered, so it gets
# trend's temperature bar (330 of 365).
COVERAGE = {"SNOW": 355 / 365, "SNWD": 330 / 365}
# The check every series is repeated under: no missing day at all.
COMPLETE = {"SNOW": 1.0, "SNWD": 1.0}
ONE_INCH_MM = 25.4

SERIES: dict[str, dict[str, Any]] = {
    "snowfall_total": {
        "element": "SNOW",
        "stat": "sum",
        "unit": "mm",
        "label": "annual snowfall (July to June)",
        # "prcp" makes trend publish a ratio composite and a percent change,
        # which is how a snow total reads naturally.
        "kind": "prcp",
    },
    "snow_days_ge_25.4": {
        "element": "SNOW",
        "stat": "count",
        "threshold": ONE_INCH_MM,
        "unit": "days",
        "label": "days with an inch of new snow",
        "kind": "days",
    },
    "snow_cover_days": {
        "element": "SNWD",
        "stat": "count",
        "threshold": ONE_INCH_MM,
        "unit": "days",
        "label": "days with an inch of snow on the ground",
        "kind": "days",
    },
}
ELEMENTS = ("SNOW", "SNWD")

METHOD = """\
**What this asks.** Whether snow is changing where the area's stations stand:
total snowfall per snow year, days with an inch or more of new snow, and days
with an inch or more lying on the ground. Each is a series per station, and the
area's stations are combined into one composite per series exactly as the trend
detector combines its own -- balanced panel, standardized anomalies, block
permutation p, station coherence, window sensitivity, two spatial halves -- so
the two detectors read alike. The three snow series are one family, corrected
with Benjamini-Hochberg; trend's family is untouched.

**The snow year.** July through June, named for the year it ends, as a DJF winter
is named for its January: the winter of 2020-21 is snow year 2021. A calendar
year would split every winter in two. A snow year still in progress is never
read as finished.

**Presumed zero is a zero.** A quarter of GHCN's snow rows carry the measurement
flag P, "missing, presumed zero": the digitised co-op archive (DSI-3200) wrote
zero for a blank. They are not spread evenly -- P is 60 to 77 percent of all
December-February snowfall rows in the 1980s, 1990s and 2000s and almost absent
before and after -- so a rule for them is a rule for three decades. Measured on
the store (2026-09-24) over every winter day 1950-2025 with rainfall and a high
recorded: cold precipitation (at least 2.5 mm with a high at or below 0 C) fell
on 0.09 to 0.12 percent of P days, no more than on days reported as zero snow
(0.15 to 0.27 percent) and about 250 times less than on days reported with snow
(27 to 29 percent), in every era and every one of the six states loaded. The
archive presumed zero where the day really was snow-free. P counts as zero.

**A blank is not a zero.** A day with NO snow row is another matter: the same
test gives 4.4 percent in 1950-79, 12.1 in 1980-2009 and 5.9 in 2010-25, 25 to
45 times the rate on reported zeros. Observers skip the snow column on snowy
days, so a blank is treated as missing and never guessed at. And blanks have
grown: since 2010 about a third of winter station-days with a rain report carry
no snow row, against 7 percent in 1950-79. That is why many areas cannot build a
panel that reaches the present, and why every series here is checked twice.

**Coverage.** A station's snow year counts only when the element is reported on
at least 355 of every 365 days October through April for snowfall, and 330 of
365 for depth. Snowfall accumulates like precipitation, so a missing day biases a
total or a count down, and it gets trend's precipitation bar; depth is a state,
like temperature, and gets trend's temperature bar. October and April are in the
window because they hold 16 to 18 percent of the Dakotas' snowfall.

**The complete-records check.** Even at 355 of 365, a year may miss up to six
days, and missing days are likelier than reported ones to have been snowy; as
blanks grew after 2010 that could make a decline out of nothing. So every series
is built again allowing no missing day at all, and its composite is published
beside the finding. A title names a direction only if that check, when it can be
built, points the same way. On Kansas snowfall, the first case: -22 percent since
1990 at the standard bar, -17 percent with no missing day, and 138 of the 193
stations with complete records falling -- smaller, the same way.

**Where no composite can be built** the finding says so and why, rather than
leaving the series silently absent.

**The biggest storms.** Beside the trends, the area's ten biggest snowstorms,
ranked. A storm day is one on which at least a fifth of the area's reporting
stations, and at least three, measured an inch or more of new snow; consecutive
storm days are one storm. A station's storm total counts only if it reported
every day of the storm -- a blank is not a zero -- and storms rank by the median
total over those stations, so a storm that covered the area outranks one gauge's
heavy day. Each is matched to Storm Events' winter reports in the area's
counties, a day either side. Storm Events records winter weather only from 1996,
so an older storm has nothing to match and says so rather than implying no one
reported it. Descriptive: ranked, never tested. The oldest storms rest on few
stations, and every title carries the count.

**What this cannot see.** How snow was measured. Snowfall measured every six
hours reads larger than one daily measurement of the same storm, and first-order
stations changed practice over the record; no homogeneity screen exists for snow,
so a step in a single station's series is a question for its history before it
is a finding. And in the South most snow years are zero: a composite there is a
composite of a few snowy winters, and a percent change in a rare thing moves a
long way on one storm. SNOW and SNWD are whole millimetres, so their totals are
exact sums and do not share the floating-point ties that make trend's
precipitation statistics move between runs.
"""


def _core_days(snow_year: int) -> int:
    """Days October through April of one snow year: its February is in the
    year it is named for."""
    return 212 + (1 if calendar.isleap(snow_year) else 0)


def last_complete_snow_year(today: dt.date) -> int:
    """The latest snow year that has ended: July to June, named for the June."""
    return today.year if today.month >= 7 else today.year - 1


def _table(
    con: duckdb.DuckDBPyConnection, station_id: str, element: str
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """(snow years, days reported October-April, series name -> values) for
    every snow year with any row. One query per station and element; a date
    carrying two rows is averaged first, as trend does, so it counts once."""
    names = [n for n, s in SERIES.items() if s["element"] == element]
    cols: list[str] = []
    params: dict[str, Any] = {"sid": station_id, "el": element}
    for k, name in enumerate(names):
        s = SERIES[name]
        if s["stat"] == "sum":
            expr = "sum(value)"
        else:
            params[f"t{k}"] = float(s["threshold"])
            expr = f"count(*) FILTER (WHERE value >= $t{k})"
        cols.append(f"CAST({expr} AS DOUBLE) AS c{k}")
    months = ", ".join(str(m) for m in CORE_MONTHS)
    res = con.execute(
        f"""
        SELECT CASE WHEN month(date) >= 7 THEN year(date) + 1 ELSE year(date) END AS sy,
               count(*) FILTER (WHERE month(date) IN ({months})) AS n_core,
               {", ".join(cols)}
        FROM (
            SELECT date, avg(value) AS value FROM daily_obs
            WHERE station_id = $sid AND element = $el AND NOT isnan(value)
            GROUP BY date
        )
        GROUP BY 1 ORDER BY 1
        """,
        params,
    ).fetchnumpy()
    return (
        np.asarray(res["sy"], dtype=int),
        np.asarray(res["n_core"], dtype=int),
        {name: np.asarray(res[f"c{k}"], dtype=float) for k, name in enumerate(names)},
    )


def _covered(years: np.ndarray, n_core: np.ndarray, share: float) -> np.ndarray:
    need = np.array([int(share * _core_days(int(y))) for y in years], dtype=int)
    return n_core >= need


def snow_years(
    con: duckdb.DuckDBPyConnection,
    station_id: str,
    element: str,
    *,
    last_year: int,
    coverage: float | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Every series of one snow element for one station: name -> (snow years,
    values), covered snow years only, none after `last_year`."""
    years, n_core, values = _table(con, station_id, element)
    share = COVERAGE[element] if coverage is None else coverage
    keep = _covered(years, n_core, share) & (years <= last_year)
    return {name: (years[keep], v[keep]) for name, v in values.items()}


def _members(
    tables: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]],
    coverage: dict[str, float],
    *,
    names: dict[str, str | None],
    breaks: dict[str, list[dict[str, Any]]],
    last_year: int,
    min_years: int,
) -> dict[str, list[dict[str, Any]]]:
    """series name -> trend-shaped members at one coverage bar."""
    out: dict[str, list[dict[str, Any]]] = {name: [] for name in SERIES}
    for (sid, element), (years, n_core, values) in tables.items():
        keep = _covered(years, n_core, coverage[element]) & (years <= last_year)
        for name, v in values.items():
            ys, vs = years[keep], v[keep]
            if ys.size < min_years:
                continue
            # Breaks in any element date a station event; a snow step that
            # lands on one is flagged by trend._stats, as a temperature step is.
            stats = trend._stats(ys, vs, kind=SERIES[name]["kind"], breaks=breaks[sid])
            out[name].append(
                {
                    "station_id": sid,
                    "name": names.get(sid),
                    "years": ys,
                    "values": vs,
                    "stats": stats,
                    "info": {"segment": None},
                }
            )
    return out


def _label(name: str) -> str:
    label = SERIES[name]["label"]
    return label[0].upper() + label[1:]


def _not_built(
    area: str, name: str, members: list[dict[str, Any]], *, last_year: int, min_years: int
) -> Finding:
    """An untested finding that says why no composite exists, so a series the
    area cannot answer is reported rather than silently absent."""
    lasts = sorted(int(m["years"].max()) for m in members)
    reaching = sum(1 for y in lasts if y >= last_year - 1)
    if len(members) < trend.MIN_STATIONS:
        reason = (
            f"only {len(members)} station(s) here carry {min_years} or more covered snow "
            f"years, and a composite needs {trend.MIN_STATIONS}"
        )
    else:
        reason = (
            f"{len(members)} stations carry {min_years} or more covered snow years and "
            f"{reaching} of them reach {last_year - 1}-{last_year}, but no {trend.MIN_STATIONS} "
            f"cover 90 percent of any {min_years}-year span ending in the latest year"
        )
    return Finding(
        detector=DETECTOR,
        area=area,
        subject=area,
        title=f"{_label(name)}: no area composite could be built",
        detail=(
            f"{reason[0].upper()}{reason[1:]}. Since 2010 many observers leave snow-free days "
            "blank rather than writing zero, and a blank snow day is not a zero -- it is far "
            "likelier than a reported zero to have been a snowy one (see METHOD) -- so those "
            "years fail coverage rather than being guessed at."
        ),
        evidence={
            "series": name,
            "label": SERIES[name]["label"],
            "built": False,
            "reason": reason,
            "stations_with_enough_years": len(members),
            "reaching_latest": reaching,
            "last_covered_years": lasts,
        },
    )


def _check(f: Finding | None) -> dict[str, Any]:
    """The complete-records composite, reduced to what the finding publishes."""
    if f is None:
        return {"built": False}
    ev = f.evidence
    pct = ev["pct_change"]
    return {
        "built": True,
        "n_stations": ev["n_stations"],
        "n_composite_stations": ev["n_composite_stations"],
        "composite_window": ev["composite_window"],
        "composite_sign": ev["composite_sign"],
        "slope_per_decade": ev["slope_per_decade"],
        "pct": pct["pct"] if pct else None,
        "agree": ev["agree"],
        "p_value": f.p_value,
    }


def _finish(f: Finding) -> None:
    """After the family's q: gate the title on the complete-records check, and
    add the sentences a trend detail does not carry."""
    ev = f.evidence
    element = SERIES[ev["series"]]["element"]
    chk = ev["complete_records"]
    sign = ev["composite_sign"]
    ev["survives_complete_records"] = bool(
        not chk["built"] or sign == 0 or chk["composite_sign"] == sign
    )
    if ev["names_direction"] and not ev["survives_complete_records"]:
        # The direction is made by missing days, which are likelier than
        # reported ones to have been snowy, not by the snow.
        ev["names_direction"] = False
        unit = trend._UNIT_WORD[ev["unit"]]
        f.title = (
            f"{_label(ev['series'])}: the direction does not survive complete records, "
            f"composite {ev['slope_per_decade']:+.1f} {unit} per decade across "
            f"{ev['n_stations']} stations, {ev['agree']} agree"
        )
    bar = round(COVERAGE[element] * 365)
    what = "snowfall" if element == "SNOW" else "snow depth"
    f.detail += (
        f" Snow years run July to June and are named for the year they end; a station's year "
        f"counts only with {what} reported on at least {bar} of every 365 days October through "
        "April, and days GHCN marks 'missing, presumed zero' count as zero (see METHOD)."
    )
    if not chk["built"]:
        f.detail += (
            " No composite survives requiring every day reported, so whether missing days -- "
            "likelier than reported ones to have been snowy -- shaped this series cannot be "
            "checked here."
        )
        return
    if ev["kind"] == "prcp" and chk["pct"] is not None:
        move = f"moves {chk['pct']:+.0f} percent"
    else:
        move = f"moves {chk['slope_per_decade']:+.2f} {trend._UNIT_WORD[ev['unit']]} per decade"
    verdict = (
        "the same way, so missing days do not make this direction"
        if ev["survives_complete_records"]
        else "the other way, so this direction is made by missing days and is not named"
    )
    f.detail += (
        f" With no missing day allowed ({chk['n_stations']} stations, a composite of "
        f"{chk['n_composite_stations']}, {chk['composite_window'][0]}-"
        f"{chk['composite_window'][1]}), the series {move}, {chk['agree']} of "
        f"{chk['n_stations']} stations agreeing: {verdict}."
    )


# ------------------------------------------------------------------ storms

# A storm day: at least this share of the area's reporting stations measured an
# inch or more of new snow, with at least STORM_MIN_REPORTING of them reporting.
# Consecutive storm days are one storm.
STORM_SHARE = 0.2
STORM_MIN_REPORTING = 3
N_STORMS = 10
# Storm Events' winter types. It records them from 1996 only: before that its
# schema held tornado, hail and wind alone (CLAUDE.md), so an older storm has no
# report to match and the finding says why rather than that none was filed.
WINTER_EVENTS = ("Winter Storm", "Heavy Snow", "Blizzard", "Winter Weather", "Ice Storm", "Sleet")
WINTER_EVENTS_FROM = 1996


def _daily_counts(
    con: duckdb.DuckDBPyConnection, stations: list[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(dates, stations reporting snowfall, stations with an inch or more), one
    row per date any of them reported."""
    ph = ", ".join("?" for _ in stations)
    res = con.execute(
        f"""
        SELECT date, count(*) AS n_rep,
               count(*) FILTER (WHERE value >= {ONE_INCH_MM}) AS n_inch
        FROM (
            SELECT station_id, date, avg(value) AS value FROM daily_obs
            WHERE element = 'SNOW' AND NOT isnan(value) AND station_id IN ({ph})
            GROUP BY 1, 2
        )
        GROUP BY 1 ORDER BY 1
        """,
        stations,
    ).fetchnumpy()
    return (
        np.asarray(res["date"]).astype("datetime64[D]"),
        np.asarray(res["n_rep"], dtype=int),
        np.asarray(res["n_inch"], dtype=int),
    )


def _storm_runs(
    dates: np.ndarray, n_rep: np.ndarray, n_inch: np.ndarray
) -> list[tuple[dt.date, dt.date]]:
    """Maximal runs of consecutive storm days, as (first, last) dates."""
    storm = (n_rep >= STORM_MIN_REPORTING) & (n_inch >= 1) & (n_inch >= STORM_SHARE * n_rep)
    runs: list[list[dt.date]] = []
    for d in dates[storm].tolist():
        if runs and (d - runs[-1][1]).days == 1:
            runs[-1][1] = d
        else:
            runs.append([d, d])
    return [(a, b) for a, b in runs]


def _storm_days(start: dt.date, end: dt.date) -> list[dt.date]:
    return [start + dt.timedelta(days=k) for k in range((end - start).days + 1)]


def _storm_values(
    con: duckdb.DuckDBPyConnection, stations: list[str], days: list[dt.date]
) -> dict[tuple[str, dt.date], float]:
    """(station, date) -> snowfall on every storm day. A station-day with no
    row is absent from the result, and that absence is the point."""
    if not days:
        return {}
    ph = ", ".join("?" for _ in stations)
    rows = con.execute(
        f"""
        SELECT station_id, date, avg(value) FROM daily_obs
        WHERE element = 'SNOW' AND NOT isnan(value) AND station_id IN ({ph})
          AND list_contains(?::DATE[], date)
        GROUP BY 1, 2
        """,
        [*stations, days],
    ).fetchall()
    return {(sid, d): float(v) for sid, d, v in rows}


def _winter_events(
    con: duckdb.DuckDBPyConnection, counties: list[str], start: dt.date, end: dt.date
) -> dict[str, int] | None:
    """Storm Events' winter reports in the area's counties over the storm, a
    day either side, by type; None before 1996, when none were recorded."""
    if start.year < WINTER_EVENTS_FROM or not counties:
        return None
    cph = ", ".join("?" for _ in counties)
    tph = ", ".join("?" for _ in WINTER_EVENTS)
    rows = con.execute(
        f"""
        SELECT e.event_type, count(DISTINCT e.source_id) AS n
        FROM events e JOIN event_counties c USING (source, source_id)
        WHERE c.county_fips IN ({cph}) AND e.event_type IN ({tph})
          AND CAST(e.begin_ts AS DATE) <= ?
          AND CAST(coalesce(e.end_ts, e.begin_ts) AS DATE) >= ?
        GROUP BY 1 ORDER BY n DESC, 1
        """,
        [*counties, *WINTER_EVENTS, end + dt.timedelta(days=1), start - dt.timedelta(days=1)],
    ).fetchall()
    return {str(t): int(n) for t, n in rows}


def _mm_in(mm: float) -> str:
    return f"{mm:.0f} mm ({mm / ONE_INCH_MM:.1f} in)"


def _when(start: dt.date, end: dt.date) -> str:
    """'14 Feb 2021', '14-17 Feb 2021', '31 Jan-2 Feb 2011', '30 Dec 1968-1 Jan 1969'."""
    if start == end:
        return f"{start.day} {start:%b %Y}"
    if (start.year, start.month) == (end.year, end.month):
        return f"{start.day}-{end.day} {end:%b %Y}"
    if start.year == end.year:
        return f"{start.day} {start:%b}-{end.day} {end:%b %Y}"
    return f"{start.day} {start:%b %Y}-{end.day} {end:%b %Y}"


def storms(con: duckdb.DuckDBPyConnection, sel: Any, *, n: int = N_STORMS) -> list[Finding]:
    """The area's biggest snowstorms, ranked by the median storm total over the
    stations that reported every day of the storm. Descriptive: no p-value."""
    area = sel.area.label
    stations = list(dict.fromkeys(sel.stations))
    if not stations:
        return []
    dates, n_rep, n_inch = _daily_counts(con, stations)
    if dates.size == 0:
        return []
    runs = _storm_runs(dates, n_rep, n_inch)
    values = _storm_values(con, stations, [d for s, e in runs for d in _storm_days(s, e)])
    scored = []
    for start, end in runs:
        days = _storm_days(start, end)
        totals = {
            sid: sum(values[(sid, d)] for d in days)
            for sid in stations
            if all((sid, d) in values for d in days)
        }
        if len(totals) >= STORM_MIN_REPORTING:
            scored.append((float(np.median(list(totals.values()))), start, end, totals))
    if not scored:
        return []
    scored.sort(key=lambda s: (-s[0], s[1]))
    covered = dates[n_rep >= STORM_MIN_REPORTING].tolist()
    since = covered[0].year if covered else scored[0][1].year
    names = trend._names(con, stations)
    counties = [str(c) for c in (getattr(sel, "counties", None) or [])]
    out: list[Finding] = []
    for rank, (median, start, end, totals) in enumerate(scored[:n], 1):
        ranked = sorted(totals.items(), key=lambda kv: -kv[1])
        top_sid, top = ranked[0]
        top_name = names.get(top_sid) or top_sid
        events = _winter_events(con, counties, start, end)
        if events is None:
            reported = (
                "Storm Events holds no winter reports before 1996, so there is none to match."
            )
        elif events:
            listed = ", ".join(f"{t} ({k})" for t, k in events.items())
            reported = f"Storm Events winter reports in the area's counties: {listed}."
        else:
            reported = "Storm Events holds no winter report in the area's counties for these dates."
        days = len(_storm_days(start, end))
        out.append(
            Finding(
                detector=DETECTOR,
                area=area,
                subject=f"storm {rank:02d}, {start.isoformat()}",
                title=(
                    f"Snowstorm {rank} of {len(scored)} since {since}: {_when(start, end)}, "
                    f"typically {_mm_in(median)} across {len(totals)} stations, up to "
                    f"{_mm_in(top)} at {top_name}"
                ),
                detail=(
                    f"Snowfall summed over the storm's {days} day(s) at every station that "
                    f"reported every one of them ({len(totals)} stations); a station with a "
                    "blank day in the storm is left out, because a blank snow day is not a "
                    f"zero. Median {_mm_in(median)}, mean "
                    f"{_mm_in(float(np.mean(list(totals.values()))))}, most {_mm_in(top)} at "
                    f"{top_name} ({top_sid}). A storm day is one on which at least a fifth "
                    "of the area's reporting stations measured an inch or more of new snow, "
                    "and consecutive storm days are one storm. Ranked by the median, so a "
                    f"storm that covered the area outranks one gauge's heavy day. {reported} "
                    "Descriptive: ranked, not tested."
                ),
                begin_date=start,
                end_date=end,
                evidence={
                    "rank": rank,
                    "of": len(scored),
                    "since": since,
                    "first_day": start.isoformat(),
                    "last_day": end.isoformat(),
                    "days": days,
                    "n_stations": len(totals),
                    "median_mm": round(median, 1),
                    "mean_mm": round(float(np.mean(list(totals.values()))), 1),
                    "max_mm": round(top, 1),
                    "max_station": top_sid,
                    "max_station_name": top_name,
                    "station_totals": [
                        {"station_id": sid, "name": names.get(sid), "total_mm": round(v, 1)}
                        for sid, v in ranked[:25]
                    ],
                    "storm_events": events,
                },
            )
        )
    return out


def run(con: duckdb.DuckDBPyConnection, sel: Any, *, min_years: int = 30) -> list[Finding]:
    """One area finding per series in SERIES, subject the area label: tested
    where a composite can be built, and saying why where it cannot. Then the
    area's biggest snowstorms, descriptive. sel is duck-typed (stations,
    area.label, counties); see METHOD."""
    area = sel.area.label
    stations = list(dict.fromkeys(sel.stations))
    if not stations:
        return []
    names = trend._names(con, stations)
    last_year = last_complete_snow_year(dt.date.today())
    tables = {(sid, el): _table(con, sid, el) for sid in stations for el in ELEMENTS}
    breaks = {sid: homogeneity.breaks_for(con, sid) for sid in stations}
    common = {"names": names, "breaks": breaks, "last_year": last_year, "min_years": min_years}
    members = _members(tables, COVERAGE, **common)
    complete = _members(tables, COMPLETE, **common)
    found: list[Finding] = []
    for name, spec in SERIES.items():
        f = trend._regional_finding(
            area, name, members[name], [], min_years=min_years, spec=spec, detector=DETECTOR
        )
        if f is None:
            found.append(
                _not_built(area, name, members[name], last_year=last_year, min_years=min_years)
            )
            continue
        check = trend._regional_finding(
            area, name, complete[name], [], min_years=min_years, spec=spec, detector=DETECTOR
        )
        f.evidence["complete_records"] = _check(check)
        years = sorted(f.evidence["stations_per_year"])
        # A snow year is July to June, not the calendar year trend assumes.
        f.begin_date = dt.date(years[0] - 1, 7, 1)
        f.end_date = dt.date(years[-1], 6, 30)
        found.append(f)
    tested = [f for f in found if f.p_value is not None]
    qs = fdr.adjust([f.p_value for f in tested], FDR) if tested else []
    for f, q in zip(tested, qs, strict=True):
        trend._apply_within_run_q(f, q, len(tested))
        _finish(f)
    return found + storms(con, sel)
