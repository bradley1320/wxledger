"""Trend detector: slow change in annual station series and in the area's composite.

The first ledger had nothing that looked at a whole year at a time, so it
could not say the plainest thing in the data: annual precipitation at the
Fort Smith airport and at three neighbours runs about a fifth higher since
1990 than in 1950 to 1989. This module builds annual series per station
(totals, means, threshold-day counts), fits a robust slope and a
distribution-free trend test to each, looks for a single step, and then
combines the stations into one regional composite per series that carries
the only p-value the FDR step sees.

Station histories are not climate (CLAUDE.md): temperature series are cut at
the last suspected step from homogeneity.station_breaks before anything is
fitted, and a station left with too few years after that cut is excluded and
named, not silently dropped.
"""

from __future__ import annotations

import datetime as dt
import math
from typing import Any

import duckdb
import numpy as np

from wxledger import homogeneity
from wxledger.findings import Finding

DETECTOR = "trend"
ELEMENTS = ("PRCP", "TMAX", "TMIN")
SCREENED = ("TMAX", "TMIN")  # elements with a homogeneity screen on file
MIN_STATIONS = 3  # stations a composite year needs, and a series needs to be reported
CHANGEPOINT_MIN_SEGMENT = 10  # years on each side of a candidate step
CHANGEPOINT_MIN_T = 4.0  # same bar as the homogeneity screen: annual series are autocorrelated
CHANGEPOINT_BREAK_WINDOW = 2  # years between a step and a known break for them to be the same event
SPLIT_YEAR = 1990
MIN_SIDE_YEARS = 10  # composite years each side of SPLIT_YEAR, else the span is halved
HALF_P = 0.1  # each spatial half must reach this MK p for 'confirmed'
WINDOW_AGREEMENT = 2 / 3  # share of balanced windows that must share the sign
WINDOW = 30  # first / last window for the descriptive means

# name -> how the annual value is formed. 'min_days' is the day count a year
# needs to be complete; 'kind' picks the title and effect-size wording.
SERIES: dict[str, dict[str, Any]] = {
    "prcp_total": {
        "element": "PRCP",
        "stat": "sum",
        "unit": "mm",
        "min_days": 355,
        "label": "annual precipitation",
        "kind": "prcp",
    },
    "tmax_mean": {
        "element": "TMAX",
        "stat": "mean",
        "unit": "degC",
        "min_days": 330,
        "label": "annual mean daily high",
        "kind": "temp",
    },
    "tmin_mean": {
        "element": "TMIN",
        "stat": "mean",
        "unit": "degC",
        "min_days": 330,
        "label": "annual mean daily low",
        "kind": "temp",
    },
    "days_tmax_ge_37.8": {
        "element": "TMAX",
        "stat": "count",
        "op": ">=",
        "threshold": 37.8,
        "unit": "days",
        "min_days": 330,
        "label": "100 F days",
        "kind": "days",
    },
    "frost_days": {
        "element": "TMIN",
        "stat": "count",
        "op": "<",
        "threshold": 0.0,
        "unit": "days",
        "min_days": 330,
        "label": "frost days",
        "kind": "days",
    },
    "days_prcp_ge_25.4": {
        "element": "PRCP",
        "stat": "count",
        "op": ">=",
        "threshold": 25.4,
        "unit": "days",
        "min_days": 355,
        "label": "1-inch rain days",
        "kind": "days",
    },
}

_UNIT_WORD = {"mm": "mm", "degC": "C", "days": "days"}
_UNIT_DECIMALS = {"mm": 1, "degC": 2, "days": 1}

METHOD = """\
**Annual series.** For each station and calendar year the detector forms annual
precipitation (PRCP total, mm), the annual mean daily high and low (TMAX and TMIN
means, degC), 100 F days (TMAX >= 37.8 C), frost days (TMIN < 0 C) and 1-inch rain
days (PRCP >= 25.4 mm). A year is complete with at least 355 days of PRCP or 330
days of TMAX or TMIN; incomplete years and the current calendar year are dropped.
A station enters a series with at least `min_years` complete years (30 by default).

**Station breaks.** Before a TMAX or TMIN series is fitted, the station's suspected
breaks from the homogeneity screen (`station_breaks`) are read. If any step exists,
only the segment from the last step onward is used; when that segment is shorter
than `min_years` the station is excluded from that series. Either way the choice is
recorded in the evidence (`segment`, `breaks`, `note`). The screen's slow drifts (a
station warming against its neighbours over decades) are not used here: a drift is
ambiguous between the station and its references, and it stays in `station_breaks`
for the reviewer. Precipitation is not screened: differences between stations are
too noisy for the step test the screen uses.

**Per station.** The Theil-Sen slope is the median of the slopes between every pair
of years, reported per decade; a few outlying years move it far less than a
least-squares line. The Mann-Kendall p-value is the two-sided p of Kendall's tau
between year and value, a test for monotonic change that assumes nothing about the
distribution. A single changepoint is the split with the largest two-sample t
statistic between the segment means, at least ten years on each side, reported when
|t| >= 4 (year, means before and after, percent change for precipitation). A step
within two years of any break the screen found at that station -- in either
temperature element, and whatever series the step is in, precipitation included --
is flagged in the row's note and the station's finding is tagged `station-break`:
a step at the year the station moved is the station, not the weather. Means
over the first and last 30 complete years are given when the series has at least
60, so the two windows do not overlap. Station-level p-values are for orientation
only: the stations share the same weather, so their tests are far from independent,
and none of them enters the FDR step or carries a q-value.

**Regional composite, on a balanced panel.** The composite is not built over every
station's whole record. First a window is chosen: for each candidate start year the
detector counts the stations present for at least 90 percent of that window, and
keeps the window with the most stations times years. The window is never chosen by
the p-value it produces, which is how a scan manufactures findings. Only stations
covering that window join the composite; the rest still contribute their own trend
to the coherence count (`in_composite` marks which is which, `composite_window`
gives the window, `n_composite_stations` the smaller count).

This matters more than it sounds. Over all 214 Arkansas stations the old
whole-record composite ran 1888 to 2025 with the roster swinging between 4 and 138
stations, so its year-to-year variance came from who was reporting rather than from
the weather: Mann-Kendall returned p = 0.22 while 136 of 170 stations were
individually rising. On the balanced panel the same data give p = 0.002.

**Window sensitivity.** Every balanced window is a defensible choice and they do not
agree, because multidecadal wet and dry regimes and the mid-century cool period are
longer than a short window. On Arkansas nightly lows the composite slope runs from
+0.03 C per decade starting in 1900 to +0.24 starting in 1960, with p from 0.10 to
3e-7 on the same stations; Oklahoma precipitation changes sign between a 1950 and a
1990 start. So the detector evaluates every window, publishes the spread
(`window_sensitivity`: the per-window rows, the share agreeing in sign with the
primary, and the slope and p range), and requires two thirds of the windows to share
the primary's sign before the title will name a direction. Arkansas frost days pass
the station coherence test and fail this one (27 of 50 windows), and the title says
so. A single window's p is still what enters the FDR step; the spread is what tells
a reader how much to trust it.

Within the window each station's values are standardized against its own mean and
standard deviation (for PRCP the ratio value / station mean as well), and the
values are averaged across stations year by year, using only years with at least
three stations. The p-value is a circular block bootstrap: blocks of five
consecutive years are resampled to build a null with the same short-range memory
but no trend, because Mann-Kendall assumes independent years and wet regimes run
for several. It is the more conservative of the two (0.007 against MK's 0.002 on
the Arkansas precipitation composite) and it is the one p-value per series that
enters the FDR step. The effect size is the composite's Theil-Sen slope per decade in natural
units: for precipitation the median station mean times the slope of the ratio
composite (mm per decade); for temperatures and day counts the mean station
standard deviation times the slope of the standardized composite (degC or days per
decade). For PRCP series a percent change is also given: the mean ratio from 1990
onward against the mean before it when both sides have at least ten composite
years, otherwise the two halves of the composite's span.

**Coherence, and what the composite cannot say.** `agree` counts stations whose own
trend has the composite's sign and `disagree` those against it, by the Theil-Sen
slope, or by Kendall's tau where that slope is exactly zero (on a series of small
integers the median pairwise slope is often a tie, and a tie is not a
disagreement). `significant` counts stations with their own MK p below 0.05 in
either direction, and `significant_agree` those of them going the composite's way.
The composite is an unbalanced panel: stations open and close, every station is
standardized against its own years only, and the number present per year is in the
evidence (`stations_per_year`). Two consequences. Its slope is attenuated against a
long station's own trend, so the median station slope is reported beside it. And
when fewer than half the stations trend its way the direction is a property of the
station roster, not of the weather: the title then reports the number with no verb
and says "no coherent trend".

**Holdout.** The holdout is spatial, not temporal: stations are sorted by id and
split into odd and even ranks, the composite is rebuilt on each half (with no floor
on stations per year, since the halves are small), and the finding is `confirmed`
when both halves give a Mann-Kendall p below 0.1 with the same slope sign as the
full composite, otherwise `unconfirmed`. A trend that only one half of the network
shows is more likely a few station histories than the weather.

**Not here on purpose.** Storm report counts (hail, wind, tornado, flood) are not
trended: they rose severalfold after about 1990 from radar, spotter networks and
population, not from more storms.
"""


# ------------------------------------------------------------- small helpers


def _num(x: Any, nd: int = 3) -> float | None:
    """JSON-native rounded float, None for missing or non-finite. The `+ 0.0`
    turns -0.0 into 0.0: a tied Theil-Sen slope on a count series rounds to
    -0.0 and prints as '-0.0 days per decade', which reads as a bug."""
    if x is None:
        return None
    x = float(x)
    if not math.isfinite(x):
        return None
    return round(x, nd) + 0.0


def _pv(x: Any) -> float | None:
    """p-values keep three significant figures so 1e-7 does not round to 0."""
    if x is None:
        return None
    x = float(x)
    if not math.isfinite(x):
        return None
    return float(f"{x:.3g}")


def _slope_per_decade(years: np.ndarray, values: np.ndarray) -> float:
    from scipy.stats import theilslopes

    return float(theilslopes(values, years).slope) * 10.0


def _mk(years: np.ndarray, values: np.ndarray) -> tuple[float, float]:
    """Kendall's tau and its two-sided p (the Mann-Kendall test). A constant
    series has no tau (scipy returns NaN); it also has no trend, so tau is 0
    and p is 1."""
    from scipy.stats import kendalltau

    res = kendalltau(years, values)
    tau = 0.0 if not np.isfinite(res.statistic) else float(res.statistic)
    p = 1.0 if not np.isfinite(res.pvalue) else float(res.pvalue)
    return tau, p


def _mk_p(years: np.ndarray, values: np.ndarray) -> float:
    return _mk(years, values)[1]


def _sign(x: float | None) -> int:
    if x is None:
        return 0
    return (x > 0) - (x < 0)


def _trend_sign(stats: dict[str, Any]) -> int:
    """Which way one station's own series goes. The Theil-Sen slope is the
    median of the pairwise slopes, and on a series of small integers (100 F
    days, 1-inch rain days, frost days at a mild station) that median is often
    exactly zero: on the real Van Buren data 8 of 28 stations tie on 1-inch
    rain days and 4 of 14 on 100 F days. A tie is not a disagreement, so
    Kendall's tau -- the statistic the station's own p-value comes from --
    breaks it. Counting ties as disagreement made the coherence line in the
    title read '0 agree' for four stations that were merely flat."""
    s = _sign(stats.get("slope_per_decade"))
    return s if s else _sign(stats.get("mk_tau"))


def _names(con: duckdb.DuckDBPyConnection, stations: list[str]) -> dict[str, str | None]:
    ph = ", ".join("?" for _ in stations)
    rows = con.execute(
        f"SELECT station_id, name FROM stations WHERE station_id IN ({ph})", stations
    ).fetchall()
    return {r[0]: r[1] for r in rows}


# ------------------------------------------------------------ annual series


def _annual(
    con: duckdb.DuckDBPyConnection, station_id: str, element: str, *, current_year: int
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Every series of one element for one station: name -> (years, values),
    complete years only, the current calendar year dropped. One SQL per
    station and element; the day-count filter is applied per series after."""
    names = [n for n, s in SERIES.items() if s["element"] == element]
    cols: list[str] = []
    params: dict[str, Any] = {"sid": station_id, "el": element}
    for k, name in enumerate(names):
        s = SERIES[name]
        if s["stat"] == "sum":
            expr = "sum(value)"
        elif s["stat"] == "mean":
            expr = "avg(value)"
        else:
            params[f"t{k}"] = float(s["threshold"])
            expr = f"count(*) FILTER (WHERE value {s['op']} $t{k})"
        cols.append(f"CAST({expr} AS DOUBLE) AS c{k}")
    # daily_obs has no primary key: a date that carries two rows is averaged
    # first so it counts as one day, as series.load_series does.
    res = con.execute(
        f"""
        SELECT year(date) AS y, count(*) AS n, {", ".join(cols)}
        FROM (
            SELECT date, avg(value) AS value FROM daily_obs
            WHERE station_id = $sid AND element = $el AND NOT isnan(value)
            GROUP BY date
        )
        GROUP BY 1 ORDER BY 1
        """,
        params,
    ).fetchnumpy()
    years = np.asarray(res["y"], dtype=int)
    n_days = np.asarray(res["n"], dtype=int)
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for k, name in enumerate(names):
        keep = (n_days >= SERIES[name]["min_days"]) & (years < current_year)
        out[name] = (years[keep], np.asarray(res[f"c{k}"], dtype=float)[keep])
    return out


def _apply_breaks(
    years: np.ndarray,
    values: np.ndarray,
    breaks: list[dict[str, Any]],
    *,
    element: str,
    min_years: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Keep the segment from the last suspected step onward (breaks_for returns
    steps only). Returns the (possibly shortened) arrays and what was decided,
    for the evidence."""
    info: dict[str, Any] = {
        "breaks": [
            {
                "break_year": int(b["break_year"]),
                "shift": _num(b["shift"], 2),
                "score": _num(b.get("score"), 1),
            }
            for b in breaks
        ],
        "segment": None,
        "note": None,
        "excluded": False,
    }
    if not breaks or years.size == 0:
        return years, values, info
    last = max(info["breaks"], key=lambda b: b["break_year"])
    year = last["break_year"]
    keep = years >= year
    ys, vs = years[keep], values[keep]
    # None, not [year, year]: a break after the last complete year leaves no
    # segment at all, and printing one implies data that is not there.
    seg = [int(ys[0]), int(ys[-1])] if ys.size else None
    info["segment"] = seg
    shift = last["shift"]
    how = f"{shift:+.1f} C" if shift is not None else "shift unknown"
    head = f"{element}: suspected break in {year} ({how} against neighbours)"
    if ys.size < min_years:
        info["excluded"] = True
        info["note"] = (
            f"{head}; {ys.size} complete years after it, fewer than {min_years}: excluded"
        )
    else:
        info["note"] = f"{head}; fitted on {seg[0]}-{seg[1]} only"
    return ys, vs, info


# ------------------------------------------------------------- per station


def _stats(
    years: np.ndarray,
    values: np.ndarray,
    *,
    kind: str,
    breaks: list[dict[str, Any]] | tuple[()] = (),
) -> dict[str, Any]:
    """Slope, MK p, one changepoint and the first/last window means for one
    station series with at least min_years complete years.

    `breaks` is every suspected break on file for the station, in ANY element.
    A step in one series at the year the screen flagged in another is the
    station, not the weather (CLAUDE.md: check the station history before
    believing a changepoint, anywhere), and the coincidence is recorded."""
    n = int(years.size)
    tau, p = _mk(years, values)
    out: dict[str, Any] = {
        "years": n,
        "span": [int(years[0]), int(years[-1])],
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)) if n > 1 else 0.0,
        "slope_per_decade": _slope_per_decade(years, values),
        "mk_tau": tau,
        "mk_p": p,
        "changepoint_year": None,
        "changepoint_shift": None,
        "changepoint_pct": None,
        "changepoint_near_break": None,
        "before_mean": None,
        "after_mean": None,
        "first30_mean": None,
        "last30_mean": None,
    }
    split = homogeneity.best_split(values, min_segment=CHANGEPOINT_MIN_SEGMENT)
    if split is not None and abs(split[2]) >= CHANGEPOINT_MIN_T:
        i, shift, t = split
        before, after = float(values[:i].mean()), float(values[i:].mean())
        year = int(years[i])
        near = sorted(
            {
                int(b["break_year"])
                for b in breaks
                if abs(int(b["break_year"]) - year) <= CHANGEPOINT_BREAK_WINDOW
            }
        )
        out.update(
            changepoint_year=year,
            changepoint_shift=float(shift),
            changepoint_t=float(t) if math.isfinite(t) else None,
            changepoint_near_break=near or None,
            before_mean=before,
            after_mean=after,
        )
        if kind == "prcp" and before > 0:
            out["changepoint_pct"] = shift / before * 100.0
    if n >= 2 * WINDOW:
        out["first30_mean"] = float(values[:WINDOW].mean())
        out["last30_mean"] = float(values[-WINDOW:].mean())
        out["first30"] = [int(years[0]), int(years[WINDOW - 1])]
        out["last30"] = [int(years[-WINDOW]), int(years[-1])]
    return out


def _row(
    name: str,
    years: np.ndarray,
    stats: dict[str, Any] | None,
    info: dict[str, Any],
    note: str | None,
) -> dict[str, Any]:
    """One evidence row of the per-station 'Annual trends' finding."""
    spec = SERIES[name]
    nd = _UNIT_DECIMALS[spec["unit"]]
    s = stats or {}
    near = s.get("changepoint_near_break")
    if near:
        years_txt = ", ".join(str(y) for y in near)
        flag = (
            f"{spec['label']}: the {s['changepoint_year']} step is within "
            f"{CHANGEPOINT_BREAK_WINDOW} years of a suspected station break ({years_txt}), so it "
            "is likely the station, not the weather"
        )
        note = f"{note}; {flag}" if note else flag
    return {
        "series": name,
        "label": spec["label"],
        "unit": spec["unit"],
        "years": int(years.size),
        "span": [int(years[0]), int(years[-1])] if years.size else None,
        "first30_mean": _num(s.get("first30_mean"), nd),
        "last30_mean": _num(s.get("last30_mean"), nd),
        "slope_per_decade": _num(s.get("slope_per_decade"), 3),
        "mk_tau": _num(s.get("mk_tau"), 3),
        "mk_p": _pv(s.get("mk_p")),
        "changepoint_year": s.get("changepoint_year"),
        "changepoint_shift": _num(s.get("changepoint_shift"), nd),
        "changepoint_pct": _num(s.get("changepoint_pct"), 1),
        "changepoint_near_break": near,
        "segment": info.get("segment"),
        "note": note,
    }


def _station_finding(
    area: str,
    station_id: str,
    name: str | None,
    rows: list[dict[str, Any]],
    span: tuple[int, int] | None,
    *,
    min_years: int,
) -> Finding | None:
    qualifying = [r for r in rows if r["slope_per_decade"] is not None]
    if not qualifying or span is None:
        return None
    # Two series of one element (tmax_mean, 100 F days) share one break note.
    notes = list(dict.fromkeys(r["note"] for r in rows if r["note"]))
    detail = f"{len(qualifying)} of {len(SERIES)} series have at least {min_years} complete years."
    if notes:
        detail += " " + " ".join(n + "." for n in notes)
    # 'station-break' is the ledger's word for "the number is right, the cause
    # is probably the instrument": here, a published step that lands on a year
    # the homogeneity screen flagged in this station's other element.
    on_a_break = any(r["changepoint_near_break"] for r in qualifying)
    return Finding(
        detector=DETECTOR,
        area=area,
        subject=station_id,
        title="Annual trends",
        detail=detail,
        begin_date=dt.date(span[0], 1, 1),
        end_date=dt.date(span[1], 12, 31),
        holdout="station-break" if on_a_break else "n/a",
        evidence={"name": name, "min_years": min_years, "rows": rows},
    )


# --------------------------------------------------------------- composite


def _composite(
    members: list[tuple[np.ndarray, np.ndarray]], *, min_stations: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Year-by-year mean across stations of already-normalized series, keeping
    years with at least min_stations present. Returns years, values, counts."""
    acc: dict[int, list[float]] = {}
    for years, vals in members:
        for y, v in zip(years.tolist(), vals.tolist(), strict=True):
            acc.setdefault(int(y), []).append(float(v))
    ys = sorted(y for y, vs in acc.items() if len(vs) >= min_stations)
    return (
        np.array(ys, dtype=int),
        np.array([sum(acc[y]) / len(acc[y]) for y in ys], dtype=float),
        np.array([len(acc[y]) for y in ys], dtype=int),
    )


def _balanced_window(
    members: list[dict[str, Any]], *, min_coverage: float = 0.9, min_stations: int, min_years: int
) -> tuple[int, int] | None:
    """The window [lo, hi] carrying the most information, counting only
    stations present for at least min_coverage of it.

    Why this exists: the composite used to run over every station's whole
    span. Across Arkansas that is 1888 to 2025 with the roster swinging from 4
    stations to 138, so the composite's year-to-year variance came from who
    was reporting rather than from the weather, and Mann-Kendall returned
    p = 0.22 while 136 of 170 stations were individually rising. On a balanced
    panel the same data give p = 0.002.

    The window is chosen by stations times years, never by the p-value it
    produces: picking the window that looks most significant is how a scan
    manufactures findings. On Arkansas precipitation this rule lands on
    1950-2025, and every window from 1920 to 1960 agrees anyway.
    """
    if not members:
        return None
    hi = max(int(m["years"].max()) for m in members)
    best: tuple[int, int, int] | None = None  # (score, lo, hi)
    for lo in sorted({int(m["years"].min()) for m in members}):
        span = hi - lo + 1
        if span < min_years:
            continue
        n = sum(
            1
            for m in members
            if int(((m["years"] >= lo) & (m["years"] <= hi)).sum()) >= min_coverage * span
        )
        if n < min_stations:
            continue
        score = n * span
        if best is None or score > best[0]:
            best = (score, lo, hi)
    return (best[1], best[2]) if best else None


def _window_sensitivity(
    members: list[dict[str, Any]],
    *,
    min_stations: int,
    min_years: int,
    min_coverage: float = 0.9,
) -> dict[str, Any]:
    """How much the answer depends on where the window starts.

    Every balanced window is a defensible choice, and they do not agree. On
    Arkansas nightly lows the composite slope runs from +0.03 C per decade
    starting in 1900 to +0.24 starting in 1960, with Mann-Kendall p from 0.10
    to 3e-7 on the same stations; Oklahoma precipitation even changes sign
    between a 1950 and a 1990 start, because multidecadal wet and dry regimes
    are longer than a short window. Reporting one window's p alone is
    overconfident, so every window is evaluated and the spread is published.

    Returns the per-window rows, the share agreeing in sign with the
    largest-panel window, and the slope and p range.
    """
    if not members:
        return {}
    hi = max(int(m["years"].max()) for m in members)
    starts = sorted({int(m["years"].min()) for m in members})
    rows: list[dict[str, Any]] = []
    for lo in starts:
        span = hi - lo + 1
        if span < min_years:
            continue
        kept = _restrict(members, lo, hi, min_coverage=min_coverage)
        if len(kept) < min_stations:
            continue
        z = [(m["years"], (m["values"] - m["stats"]["mean"]) / m["stats"]["sd"]) for m in kept]
        cy, cz, _ = _composite(z, min_stations=min_stations)
        if cy.size < min_years:
            continue
        rows.append(
            {
                "window": [lo, hi],
                "stations": len(kept),
                "years": int(cy.size),
                "slope_per_decade": _num(_slope_per_decade(cy, cz), 4),
                "mk_p": _pv(_mk_p(cy, cz)),
            }
        )
    if not rows:
        return {}
    primary = max(rows, key=lambda r: r["stations"] * (r["window"][1] - r["window"][0] + 1))
    ref = _sign(primary["slope_per_decade"] or 0.0)
    same = sum(1 for r in rows if _sign(r["slope_per_decade"] or 0.0) == ref and ref != 0)
    slopes = [r["slope_per_decade"] for r in rows if r["slope_per_decade"] is not None]
    ps = [r["mk_p"] for r in rows if r["mk_p"] is not None]
    return {
        "n_windows": len(rows),
        "same_sign": same,
        "share_same_sign": round(same / len(rows), 2),
        "slope_min": min(slopes) if slopes else None,
        "slope_max": max(slopes) if slopes else None,
        "p_min": min(ps) if ps else None,
        "p_max": max(ps) if ps else None,
        "windows": rows,
    }


def _restrict(
    members: list[dict[str, Any]], lo: int, hi: int, *, min_coverage: float = 0.9
) -> list[dict[str, Any]]:
    """Members present for at least min_coverage of [lo, hi], clipped to it and
    re-standardized on the window so a station's mean is its window mean."""
    span = hi - lo + 1
    out = []
    for m in members:
        keep = (m["years"] >= lo) & (m["years"] <= hi)
        if int(keep.sum()) < min_coverage * span:
            continue
        vals = m["values"][keep]
        sd = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
        if sd <= 0:
            continue
        clipped = dict(m)
        clipped["years"] = m["years"][keep]
        clipped["values"] = vals
        clipped["stats"] = dict(m["stats"], mean=float(vals.mean()), sd=sd)
        out.append(clipped)
    return out


def _block_bootstrap_p(
    years: np.ndarray, values: np.ndarray, *, block: int = 5, n_perm: int = 2000, seed: int = 0
) -> float:
    """Two-sided p for a non-zero Theil-Sen slope, from a circular block
    resample of the series.

    Mann-Kendall assumes independent years. Annual weather is not independent
    (wet regimes run for years), so MK is anti-conservative here. Resampling
    blocks of consecutive years keeps that short-range memory while destroying
    the trend, which is the null we actually want to reject. On the Arkansas
    precipitation composite MK says 0.002 and this says 0.007.
    """
    if years.size < 3 * block:
        return float("nan")
    obs = _slope_per_decade(years, values)
    rng = np.random.default_rng(seed)
    n = values.size
    n_blocks = int(np.ceil(n / block))
    hits = 0
    for _ in range(n_perm):
        starts = rng.integers(0, n, n_blocks)
        idx = np.concatenate([(np.arange(s, s + block) % n) for s in starts])[:n]
        if abs(_slope_per_decade(years, values[idx])) >= abs(obs):
            hits += 1
    return (1 + hits) / (n_perm + 1)


def _pct_change(years: np.ndarray, ratio: np.ndarray) -> dict[str, Any] | None:
    """Mean ratio from SPLIT_YEAR onward against before, or the two halves of
    the span when the composite does not straddle SPLIT_YEAR by enough."""
    if years.size < 2 * MIN_SIDE_YEARS:
        return None
    before, after = years < SPLIT_YEAR, years >= SPLIT_YEAR
    if before.sum() >= MIN_SIDE_YEARS and after.sum() >= MIN_SIDE_YEARS:
        split = SPLIT_YEAR
    else:
        split = int(years[years.size // 2])
        before, after = years < split, years >= split
    m0, m1 = float(ratio[before].mean()), float(ratio[after].mean())
    if m0 <= 0:
        return None
    return {
        "split_year": split,
        "is_1990": split == SPLIT_YEAR,
        "pct": (m1 / m0 - 1.0) * 100.0,
        "before": [int(years[before][0]), int(years[before][-1])],
        "after": [int(years[after][0]), int(years[after][-1])],
        "mean_ratio_before": m0,
        "mean_ratio_after": m1,
    }


def _half(members: list[tuple[np.ndarray, np.ndarray]], *, min_years: int) -> dict[str, Any]:
    """Composite of one spatial half, with no floor on stations per year.

    A half of one station is not a spatial check: it asks whether that station
    agrees with itself. Such a half reports no p, so the holdout cannot be
    'confirmed' on it.
    """
    y, v, _ = _composite(members, min_stations=1)
    out: dict[str, Any] = {"stations": len(members), "years": int(y.size), "p": None, "slope": None}
    if y.size >= min_years and len(members) >= 2:
        out["p"] = _mk_p(y, v)
        out["slope"] = _slope_per_decade(y, v)
    return out


def _title(
    spec: dict[str, Any],
    n: int,
    agree: int,
    effect: float,
    pct: dict[str, Any] | None,
    *,
    coherent: bool = True,
) -> str:
    label = spec["label"][0].upper() + spec["label"][1:]
    # n is every qualifying station in the area, which is also what `agree`
    # counts. The composite is built on a balanced subset of them, and that
    # smaller number belongs in the evidence, not in a sentence where it would
    # read as the denominator of `agree`.
    tail = f"across {n} stations, {agree} agree"
    unit_word = _UNIT_WORD[spec["unit"]]
    if not coherent:
        # The composite is an unbalanced panel: stations open and close, and
        # each is standardized against its own years, so its slope can point
        # the way a minority of its stations do. Say the number, not a verb.
        return f"{label}: no coherent trend, composite {effect:+.1f} {unit_word} per decade {tail}"
    if spec["kind"] == "prcp" and pct is not None:
        how = f"{pct['split_year']} onward vs before"
        v = pct["pct"]
        if abs(v) < 0.5:
            return f"{label} changed under 1% ({how}) {tail}"
        verb = "rose" if v > 0 else "fell"
        return f"{label} {verb} about {abs(v):.0f}% ({how}) {tail}"
    if abs(effect) < 0.05:
        return f"{label} changed under 0.1 {unit_word} per decade {tail}"
    verb = "rose" if effect > 0 else "fell"
    return f"{label} {verb} {abs(effect):.1f} {unit_word} per decade {tail}"


def _regional_finding(
    area: str,
    name: str,
    members: list[dict[str, Any]],
    excluded: list[dict[str, Any]],
    *,
    min_years: int,
) -> Finding | None:
    spec = SERIES[name]
    nd = _UNIT_DECIMALS[spec["unit"]]
    # A station whose series never varies (no 100 F day in 40 years) has no
    # standardized anomaly; it says nothing about change and is left out.
    members = [m for m in members if m["stats"]["sd"] > 0]
    if len(members) < MIN_STATIONS:
        return None
    # Balance the panel before compositing, and keep the full roster for the
    # station-level coherence count: a station that is only half present still
    # has an opinion about its own trend, it just cannot join the composite.
    all_members = members
    window = _balanced_window(members, min_stations=MIN_STATIONS, min_years=min_years)
    if window is None:
        return None
    members = _restrict(members, *window)
    if len(members) < MIN_STATIONS:
        return None
    z_members = [
        (m["years"], (m["values"] - m["stats"]["mean"]) / m["stats"]["sd"]) for m in members
    ]
    cy, cz, cn = _composite(z_members, min_stations=MIN_STATIONS)
    if cy.size < min_years:
        return None
    p = _block_bootstrap_p(cy, cz)
    if not np.isfinite(p):
        p = _mk_p(cy, cz)
    z_slope = _slope_per_decade(cy, cz)
    pct = None
    if spec["element"] == "PRCP":
        r_members = [(m["years"], m["values"] / m["stats"]["mean"]) for m in members]
        ry, rv, _ = _composite(r_members, min_stations=MIN_STATIONS)
        scale = float(np.median([m["stats"]["mean"] for m in members]))
        effect = scale * _slope_per_decade(ry, rv)
        pct = _pct_change(ry, rv)
        comp_years, comp_vals, comp_kind = ry, rv, "ratio to station mean"
    else:
        effect = float(np.mean([m["stats"]["sd"] for m in members])) * z_slope
        comp_years, comp_vals, comp_kind = cy, cz, "standardized anomaly"

    # Everything that qualifies the direction -- agree, the coherence rule, the
    # holdout -- is tested against the direction the finding publishes, which
    # for a PRCP series is the ratio composite's, not the standardized one's.
    # Coherence counts every qualifying station in the area, not only the
    # balanced-panel members: a short-record station still has its own trend,
    # and excluding it would make a real signal look narrower than it is.
    sign = _sign(effect) or _sign(z_slope)
    signs = [_trend_sign(m["stats"]) for m in all_members]
    agree = sum(1 for s in signs if sign != 0 and s == sign)
    disagree = sum(1 for s in signs if sign != 0 and s == -sign)
    significant = sum(1 for m in all_members if m["stats"]["mk_p"] < 0.05)
    significant_agree = sum(
        1
        for m, s in zip(all_members, signs, strict=True)
        if m["stats"]["mk_p"] < 0.05 and s == sign
    )
    median_slope = float(np.median([m["stats"]["slope_per_decade"] for m in all_members]))
    # Coherence, not significance: a composite whose own stations mostly point
    # the other way is a property of which stations were open when, not of the
    # weather (frost days in the first Van Buren run: composite +0.5 days per
    # decade, 8 of 12 stations falling, median station -1.2).
    # Denominator is every qualifying station, the same set `agree` counts.
    # Dividing by the balanced-panel members instead let 5 of 16 stations pass
    # a majority test against a denominator of 3, and the title then claimed a
    # rise that most of the area's stations did not show.
    station_coherent = sign != 0 and agree * 2 > len(all_members)
    # A direction that only holds for some start years is not a direction. Two
    # thirds is the bar; Oklahoma precipitation, which is positive from a 1950
    # start and negative from a 1990 one, is what this is for.
    sens = _window_sensitivity(all_members, min_stations=MIN_STATIONS, min_years=min_years)
    window_coherent = sens.get("share_same_sign", 1.0) >= WINDOW_AGREEMENT
    coherent = station_coherent and window_coherent

    ordered = sorted(range(len(members)), key=lambda i: members[i]["station_id"])
    half_a = _half([z_members[i] for i in ordered[0::2]], min_years=min_years)
    half_b = _half([z_members[i] for i in ordered[1::2]], min_years=min_years)
    confirmed = sign != 0 and all(
        h["p"] is not None and h["p"] < HALF_P and _sign(h["slope"]) == sign
        for h in (half_a, half_b)
    )

    y0, y1 = int(cy[0]), int(cy[-1])
    unit_word = _UNIT_WORD[spec["unit"]]
    detail = (
        f"Composite of {len(members)} stations, {y0}-{y1} ({cy.size} years with at least "
        f"{MIN_STATIONS} stations, {int(cn.min())} to {int(cn.max())} present). Station trends: "
        f"{agree} of {len(all_members)} with the composite's sign, {disagree} against; "
        f"median station "
        f"slope {median_slope:+.{nd}f} {unit_word} per decade. Individually significant "
        f"(MK p < 0.05): {significant}, of which {significant_agree} in the composite's "
        f"direction. Spatial halves: "
        f"p = {_pv(half_a['p'])} ({half_a['stations']} stations) and "
        f"p = {_pv(half_b['p'])} ({half_b['stations']} stations)."
    )
    if not coherent:
        detail += (
            " Fewer than half the stations trend the composite's way, so the direction is not a "
            "network signal: the composite averages standardized anomalies over a station set "
            "that changes from year to year, and the title reports no direction."
        )
    if pct is not None:
        detail += (
            f" Mean ratio to station normal {pct['mean_ratio_before']:.2f} in "
            f"{pct['before'][0]}-{pct['before'][1]} and {pct['mean_ratio_after']:.2f} in "
            f"{pct['after'][0]}-{pct['after'][1]}."
        )
    if excluded:
        ids = ", ".join(e["station_id"] for e in excluded)
        detail += f" Excluded after a suspected break: {ids}."
    composite_ids = {m["station_id"] for m in members}
    station_rows = [
        {
            "station_id": m["station_id"],
            "name": m["name"],
            "years": m["stats"]["years"],
            "span": m["stats"]["span"],
            "mean": _num(m["stats"]["mean"], nd),
            "sd": _num(m["stats"]["sd"], nd),
            "slope_per_decade": _num(m["stats"]["slope_per_decade"], 3),
            "mk_tau": _num(m["stats"]["mk_tau"], 3),
            "mk_p": _pv(m["stats"]["mk_p"]),
            "changepoint_year": m["stats"]["changepoint_year"],
            "changepoint_shift": _num(m["stats"]["changepoint_shift"], nd),
            "changepoint_near_break": m["stats"].get("changepoint_near_break"),
            "segment": m["info"]["segment"],
            # Whether this station is in the balanced panel the composite is
            # built on, or only contributes its own trend to the agree count.
            "in_composite": m["station_id"] in composite_ids,
        }
        for m in all_members
    ]
    composite = {
        int(y): _num(v, 3) for y, v in zip(comp_years.tolist(), comp_vals.tolist(), strict=True)
    }
    evidence: dict[str, Any] = {
        "series": name,
        "label": spec["label"],
        "unit": spec["unit"],
        "n_stations": len(all_members),
        "n_composite_stations": len(members),
        "composite_window": [int(window[0]), int(window[1])],
        "window_sensitivity": sens,
        "agree": int(agree),
        "disagree": int(disagree),
        "coherent": bool(coherent),
        "significant": int(significant),
        "significant_agree": int(significant_agree),
        "median_station_slope_per_decade": _num(median_slope, 3),
        "slope_per_decade": _num(effect, 3),
        "composite_slope_per_decade": _num(z_slope, 4),
        "composite_kind": comp_kind,
        "composite": composite,
        "stations_per_year": {
            int(y): int(c) for y, c in zip(cy.tolist(), cn.tolist(), strict=True)
        },
        "pct_change_1990": _num(pct["pct"], 1) if pct and pct["is_1990"] else None,
        "pct_change": (
            {
                "split_year": pct["split_year"],
                "pct": _num(pct["pct"], 1),
                "before": pct["before"],
                "after": pct["after"],
            }
            if pct
            else None
        ),
        "halves": {
            "a": {
                "stations": half_a["stations"],
                "years": half_a["years"],
                "p": _pv(half_a["p"]),
                "slope": _num(half_a["slope"], 4),
            },
            "b": {
                "stations": half_b["stations"],
                "years": half_b["years"],
                "p": _pv(half_b["p"]),
                "slope": _num(half_b["slope"], 4),
            },
        },
        "stations": station_rows,
        "excluded": excluded,
    }
    return Finding(
        detector=DETECTOR,
        area=area,
        subject=area,
        title=_title(spec, len(all_members), agree, effect, pct, coherent=coherent),
        detail=detail,
        effect_size=_num(effect, 4),
        p_value=p,
        begin_date=dt.date(y0, 1, 1),
        end_date=dt.date(y1, 12, 31),
        holdout="confirmed" if confirmed else "unconfirmed",
        evidence=evidence,
    )


# -------------------------------------------------------------------- run


def run(con: duckdb.DuckDBPyConnection, sel: Any, *, min_years: int = 30) -> list[Finding]:
    """One regional finding per series in SERIES (tested, subject = the area
    label) followed by one descriptive 'Annual trends' finding per station.
    See METHOD for the definitions; sel is duck-typed (stations, area.label)."""
    area = sel.area.label
    stations = list(dict.fromkeys(sel.stations))
    if not stations:
        return []
    names = _names(con, stations)
    current_year = dt.date.today().year
    members: dict[str, list[dict[str, Any]]] = {name: [] for name in SERIES}
    excluded: dict[str, list[dict[str, Any]]] = {name: [] for name in SERIES}
    station_findings: list[Finding] = []
    for sid in stations:
        rows: list[dict[str, Any]] = []
        span: tuple[int, int] | None = None
        # Every element's breaks, once: TMAX is truncated at its own steps, but
        # a step in any element dates a station event, and a changepoint that
        # lands on one is flagged wherever it turns up (PRCP included, which
        # the screen does not cover at all).
        station_breaks = homogeneity.breaks_for(con, sid)
        for element in ELEMENTS:
            annual = _annual(con, sid, element, current_year=current_year)
            breaks = (
                [b for b in station_breaks if b["element"] == element]
                if element in SCREENED
                else []
            )
            for name, (years, values) in annual.items():
                if years.size == 0:
                    continue
                years, values, info = _apply_breaks(
                    years, values, breaks, element=element, min_years=min_years
                )
                if years.size < min_years:
                    note = info["note"] or (
                        f"{SERIES[name]['label']}: {years.size} complete years, "
                        f"fewer than {min_years}"
                    )
                    rows.append(_row(name, years, None, info, note))
                    if info["excluded"]:
                        excluded[name].append(
                            {
                                "station_id": sid,
                                "name": names.get(sid),
                                "years": int(years.size),
                                "segment": info["segment"],
                                "breaks": info["breaks"],
                                "reason": note,
                            }
                        )
                    continue
                stats = _stats(years, values, kind=SERIES[name]["kind"], breaks=station_breaks)
                rows.append(_row(name, years, stats, info, info["note"]))
                members[name].append(
                    {
                        "station_id": sid,
                        "name": names.get(sid),
                        "years": years,
                        "values": values,
                        "stats": stats,
                        "info": info,
                    }
                )
                lo, hi = int(years[0]), int(years[-1])
                span = (lo, hi) if span is None else (min(span[0], lo), max(span[1], hi))
        f = _station_finding(area, sid, names.get(sid), rows, span, min_years=min_years)
        if f is not None:
            station_findings.append(f)
    findings: list[Finding] = []
    for name in SERIES:
        f = _regional_finding(area, name, members[name], excluded[name], min_years=min_years)
        if f is not None:
            findings.append(f)
    findings.extend(station_findings)
    return findings
