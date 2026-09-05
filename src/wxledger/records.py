"""Records detector: daily record highs and lows and how their balance shifts.

Under a stationary climate a calendar day's record high and record low are
equally likely to fall in any given year, so the split of recent records
between highs and lows is a clean test that needs no distributional model.
The first ledger review found the three ways that test fails on real
stations, and each has a guard here: one spell sets several records
(episodes, not days, go into the binomial), a short history mints cheap
records (the years-before rule), and a station change creates or hides
records as well as the weather does (the homogeneity tag, and closed stations
left descriptive). METHOD is the reader's copy of all of that; Finding.detail
carries only what differs per finding.
"""

from __future__ import annotations

import datetime as dt
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import duckdb
import polars as pl

from wxledger import homogeneity
from wxledger.findings import Finding
from wxledger.series import load_series, station_meta, with_doy

DETECTOR = "records"
ELEMENTS = ("TMAX", "TMIN")
# Record days at most this far apart belong to one spell. Calibrated in
# simulation at about a 6 percent false-positive rate; 1 day under-merges
# and 7 over-merges.
EPISODE_GAP_DAYS = 3
# A window ending more than this many years before the area's latest year is
# historical: closed stations reproduce the regional decade curve.
CLOSED_YEARS = 5
BALANCED_FRACTION = 0.1  # H and L within this fraction of the larger read as balanced
SEASONS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}

METHOD = """\
**Definition.** On a calendar day, the TMAX in year y is a record high if it is strictly
greater than every earlier year's TMAX on that day, and the TMIN is a record low if it is
strictly less than every earlier year's TMIN. Ties do not count. Feb 29 is folded onto
Feb 28 and the more extreme of the two stands for that year.

**Years-before rule.** A value is evaluated only when at least `min_years_per_date`
earlier years have data on that calendar day (the CLI passes `--min-years`, default 30).
The count is of years before the candidate, not of years the day has in total, so a short
or gappy series cannot set records against a handful of prior years. A station with fewer
than `min_years_per_date` distinct years in TMAX or TMIN is not evaluated at all. The rule
often leaves part of a window unevaluable -- a 33-year series with a minimum of 30 can set
a record only in its last three years -- so each finding carries `evaluable_years` and says
so when that span is narrower than the window in its title.

**Window and test.** Each station is read over its last `recent_years` calendar years in
which both TMAX and TMIN were observed (anchored on the later of the two, a discontinued
TMIN would leave TMAX records with nothing to oppose them). Record days come in runs,
because one spell sets several, so the binomial is on episodes: record days of one kind
at most 3 days apart form one episode, and the number of high episodes out of all
episodes is tested against a fair coin, two-sided. Day counts H and L stay in the title
and as the effect size H / max(L, 1). 'Balanced' means H and L differ by at most 10
percent of the larger. p-values are FDR-adjusted across the run (q).

**Station breaks.** A move, a new instrument or a change of observation time shifts the
whole distribution and creates or hides records exactly as the weather would: Fort Smith
is two GHCN ids (downtown to 1945, the airport since, itself moved in 1994), and Ozark's
1984 switch to morning readings gave the first ledger its strongest finding. Each station
is screened against its neighbours (homogeneity.py); a finding whose comparison years
contain a suspected step, break year after the series start and no later than the window
end, is tagged `station-break`. Its count is kept, since the arithmetic is right; the
cause is probably the station.

**Closed stations.** A station whose window ends more than 5 years before the area's
latest year is descriptive only (no p-value): the balance of records at a station that
closed decades ago reproduces the regional decade curve and is not station-level news.

**Regional finding.** One finding per scan pools the open, untagged stations, with a
season split (DJF, MAM, JJA, SON) and the list of stations left out and why. A real change
in the weather is coherent across stations; a step at one is not. Day counts are
station-days, so one spell over three stations counts three, but the binomial is on
distinct regional spells: the record days of one kind are pooled across the stations
*first* and then merged at the 3-day gap, because neighbouring stations share their
weather and the same December cold snap is one draw, not three.

**Decade table and largest margins.** Descriptive. In year n of a stationary series each
day has a 1/n chance of a new record, so early decades hold many records of both kinds
and the ratio, not the count, carries information. Margins are in degC over the record
being broken; a run of them in one season is one episode, not a trend.
"""


def daily_records(df: pl.DataFrame, *, kind: str, min_years_per_date: int) -> pl.DataFrame:
    """Rows of a doy-indexed series (see series.with_doy) that set a record.

    kind is 'high' (strictly greater than every earlier year on that doy) or
    'low' (strictly less). Returns date, year, doy, value, previous_record,
    previous_year (the year that held the record being broken) and margin
    (always positive: how far the old record was beaten).

    Computed as a cumulative max within each doy, shifted by one so a year is
    compared only against earlier years; lows reuse the same code on the
    negated series. A year counts only when at least min_years_per_date
    EARLIER years have data on that doy (n_before, the running count after
    the sort), so a short history cannot mint cheap records.
    """
    if kind not in ("high", "low"):
        raise ValueError(f"kind must be 'high' or 'low', got {kind!r}")
    sign = 1.0 if kind == "high" else -1.0
    s = df.with_columns((pl.col("value") * sign).alias("sv"))
    # One value per (doy, year): Feb 28 and Feb 29 share a doy in leap years,
    # and the more extreme one is the year's candidate.
    s = s.sort(["doy", "year", "sv"], descending=[False, False, True]).unique(
        subset=["doy", "year"], keep="first", maintain_order=True
    )
    s = s.with_columns(
        prev=pl.col("sv").cum_max().shift(1).over("doy"),
        n_before=pl.int_range(0, pl.len()).over("doy"),
    ).with_columns(beats=pl.col("sv") > pl.col("prev"))
    # The record holder's year, carried forward until beaten; shifted so each
    # row sees the holder it had to beat. The first year holds by default.
    holder = pl.when(pl.col("beats") | pl.col("prev").is_null()).then(pl.col("year"))
    s = s.with_columns(previous_year=holder.forward_fill().shift(1).over("doy"))
    out = s.filter(pl.col("beats").fill_null(False) & (pl.col("n_before") >= min_years_per_date))
    return out.select(
        pl.col("date"),
        pl.col("year"),
        pl.col("doy"),
        pl.col("value"),
        (pl.col("prev") * sign).alias("previous_record"),
        pl.col("previous_year").cast(pl.Int32),
        (pl.col("sv") - pl.col("prev")).alias("margin"),
    ).sort("date")


def episodes(dates: Any, *, gap_days: int = EPISODE_GAP_DAYS) -> int:
    """How many spells a set of record days makes: successive days at most
    gap_days apart share an episode. Accepts any iterable of dates."""
    days = sorted(set(dates))
    if not days:
        return 0
    return 1 + sum(1 for a, b in zip(days, days[1:], strict=False) if (b - a).days > gap_days)


def _evaluable(df: pl.DataFrame, min_years_per_date: int) -> pl.DataFrame:
    """(doy, year) pairs on which a record could be set: at least
    min_years_per_date earlier years have data on that doy."""
    if df.height == 0:
        return pl.DataFrame(schema={"doy": pl.Int16, "year": pl.Int32})
    days = df.select("doy", "year").unique().sort(["doy", "year"])
    days = days.with_columns(n_before=pl.int_range(0, pl.len()).over("doy"))
    return days.filter(pl.col("n_before") >= min_years_per_date).select("doy", "year")


def _count_by(df: pl.DataFrame, key: pl.Expr, name: str) -> dict[int, int]:
    if df.height == 0:
        return {}
    g = df.group_by(key.alias(name)).len()
    return dict(zip(g[name].to_list(), g["len"].to_list(), strict=True))


def _season_counts(df: pl.DataFrame) -> dict[str, int]:
    months = _count_by(df, pl.col("date").dt.month(), "month")
    return {name: sum(months.get(m, 0) for m in ms) for name, ms in SEASONS.items()}


def _balance(h: int, low: int) -> str:
    if abs(h - low) <= BALANCED_FRACTION * max(h, low):
        return f"record highs and lows are balanced {h} to {low}"
    if h > low:
        return f"record highs outnumber record lows {h} to {low}"
    return f"record lows outnumber record highs {low} to {h}"


def _plural(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _break_rows(breaks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "element": b["element"],
            "break_year": int(b["break_year"]),
            "shift": round(float(b["shift"]), 2),
            "score": None if b.get("score") is None else round(float(b["score"]), 1),
            "kind": b.get("kind", "step"),
            "ref_stations": list(b.get("ref_stations") or []),
        }
        for b in breaks
    ]


def _break_sentence(breaks: list[dict[str, Any]]) -> str:
    named = [
        f"{b['break_year']} ({b['element']} {float(b['shift']):+.1f} C against its neighbours)"
        for b in breaks
    ]
    head = (
        f"A suspected station change in {named[0]} lies"
        if len(named) == 1
        else f"Suspected station changes in {_join(named)} lie"
    )
    return (
        f"{head} inside the years these records are compared across, so the count is right "
        "but the cause is probably the station, not the weather."
    )


@dataclass
class _Station:
    station_id: str
    name: str | None
    first_year: int
    last_year: int
    element_years: dict[str, list[int]]
    window_start: int
    window_end: int
    end_date: dt.date
    highs: pl.DataFrame  # every record high in the series
    lows: pl.DataFrame
    win_h: pl.DataFrame  # those inside the window
    win_l: pl.DataFrame
    days_evaluated_in_window: dict[str, int]
    calendar_days_evaluated: dict[str, int]
    evaluable_years: dict[str, list[int] | None]
    closed: bool = False
    breaks: list[dict[str, Any]] = field(default_factory=list)

    @property
    def evaluable_span(self) -> list[int] | None:
        """First and last year of the window on which any record could be set.
        Narrower than the window whenever the years-before rule bites, which a
        short or gappy series does for most of its window."""
        spans = [v for v in self.evaluable_years.values() if v]
        return [min(s[0] for s in spans), max(s[1] for s in spans)] if spans else None

    @property
    def h_days(self) -> int:
        return self.win_h.height

    @property
    def l_days(self) -> int:
        return self.win_l.height

    @property
    def h_episodes(self) -> int:
        return episodes(self.win_h["date"])

    @property
    def l_episodes(self) -> int:
        return episodes(self.win_l["date"])


def _prepare(
    con: duckdb.DuckDBPyConnection,
    station_id: str,
    series: dict[str, pl.DataFrame],
    *,
    recent_years: int,
    min_years_per_date: int,
) -> _Station:
    tmax, tmin = series["TMAX"], series["TMIN"]
    element_years = {
        el: [int(df["year"].min()), int(df["year"].max())] for el, df in series.items()
    }
    # The window ends in the last year BOTH elements were observed. Anchored on
    # the later of the two, a station whose TMIN was discontinued would count
    # TMAX records over years with no TMIN at all, and the missing lows would
    # read as a warming signal with a tiny p-value.
    window_end = min(y[1] for y in element_years.values())
    window_start = window_end - recent_years + 1
    in_window = pl.col("year").is_between(window_start, window_end)
    highs = daily_records(tmax, kind="high", min_years_per_date=min_years_per_date)
    lows = daily_records(tmin, kind="low", min_years_per_date=min_years_per_date)
    evaluable = {
        el: _evaluable(df, min_years_per_date).filter(in_window) for el, df in series.items()
    }
    last_dates = [d.filter(in_window)["date"].max() for d in (tmax, tmin)]
    return _Station(
        station_id=station_id,
        name=station_meta(con, station_id)["name"],
        first_year=min(y[0] for y in element_years.values()),
        last_year=max(y[1] for y in element_years.values()),
        element_years=element_years,
        window_start=window_start,
        window_end=window_end,
        end_date=max(d for d in last_dates if d is not None),
        highs=highs,
        lows=lows,
        win_h=highs.filter(in_window),
        win_l=lows.filter(in_window),
        days_evaluated_in_window={el: ev.height for el, ev in evaluable.items()},
        calendar_days_evaluated={el: ev["doy"].n_unique() for el, ev in evaluable.items()},
        evaluable_years={
            el: ([int(ev["year"].min()), int(ev["year"].max())] if ev.height else None)
            for el, ev in evaluable.items()
        },
    )


def _station_findings(
    area: str, st: _Station, *, area_last_year: int, min_years_per_date: int
) -> list[Finding]:
    ws, we = st.window_start, st.window_end
    h, lo = st.h_days, st.l_days
    out: list[Finding] = []

    # (1) the balance of recent records, tested as a fair coin on episodes.
    if h + lo > 0:
        he, le = st.h_episodes, st.l_episodes
        parts: list[str] = []
        if st.breaks:
            parts.append(_break_sentence(st.breaks))
        if st.closed:
            parts.append(
                f"This window is historical: the station's TMAX and TMIN end in {we}, "
                f"{area_last_year - we} years before the area's latest year {area_last_year}, "
                "so the count is descriptive and untested; 'Record ratio by decade' carries "
                "the station's whole history."
            )
        span = st.evaluable_span
        if span is None or span[0] > ws or span[1] < we:
            # A 33-year series with min_years_per_date=30 can set records only
            # in its last three years, so "23 to 3 in 2017 to 2026" is really
            # 23 to 3 in 2024 to 2026 and the title cannot say so alone.
            if span is None:
                where = "no year"
            else:
                where = f"only {span[0]}" + (f"-{span[1]}" if span[1] != span[0] else "")
            parts.append(
                f"The years-before rule leaves {where} of this window evaluable: elsewhere "
                f"fewer than {min_years_per_date} earlier years have data on the calendar day "
                f"({min(st.days_evaluated_in_window.values())} station-days on "
                f"{min(st.calendar_days_evaluated.values())} of 365 calendar days)."
            )
        parts.append(
            f"{_plural(h, 'record high')} and {_plural(lo, 'record low')} in {ws}-{we} fall in "
            f"{he} and {le} episodes; the series runs {st.first_year}-{st.last_year}."
        )
        p_value: float | None = None
        if not st.closed:
            from scipy.stats import binomtest

            p_value = float(binomtest(he, he + le, 0.5).pvalue)
        by_year_h = _count_by(st.win_h, pl.col("year"), "year")
        by_year_l = _count_by(st.win_l, pl.col("year"), "year")
        evidence: dict[str, Any] = {
            "name": st.name,
            "highs": h,
            "lows": lo,
            "high_episodes": he,
            "low_episodes": le,
            "episode_gap_days": EPISODE_GAP_DAYS,
            "window_years": [ws, we],
            "series_years": [st.first_year, st.last_year],
            "element_years": st.element_years,
            "min_years_per_date": min_years_per_date,
            "by_year": [
                {"year": y, "highs": by_year_h.get(y, 0), "lows": by_year_l.get(y, 0)}
                for y in range(ws, we + 1)
            ],
            "days_evaluated_in_window": st.days_evaluated_in_window,
            "calendar_days_evaluated": st.calendar_days_evaluated,
            "evaluable_years": st.evaluable_years,
        }
        if st.breaks:
            evidence["breaks"] = _break_rows(st.breaks)
        if st.closed:
            evidence["area_last_year"] = area_last_year
        phrase = _balance(h, lo)
        out.append(
            Finding(
                detector=DETECTOR,
                area=area,
                subject=st.station_id,
                # The window years, not "the last N years": a station that
                # closed in 1994 has a window of 1985 to 1994.
                title=f"{phrase[0].upper()}{phrase[1:]} in {ws} to {we}",
                detail=" ".join(parts),
                effect_size=h / max(lo, 1),
                p_value=p_value,
                begin_date=dt.date(ws, 1, 1),
                end_date=st.end_date,
                holdout="station-break" if st.breaks else "n/a",
                evidence=evidence,
            )
        )

    # (2) the same ratio decade by decade, descriptive.
    dec_h = _count_by(st.highs, (pl.col("year") // 10) * 10, "decade")
    dec_l = _count_by(st.lows, (pl.col("year") // 10) * 10, "decade")
    by_decade = []
    for decade in range(st.first_year // 10 * 10, st.last_year // 10 * 10 + 1, 10):
        hh, ll = dec_h.get(decade, 0), dec_l.get(decade, 0)
        by_decade.append(
            {"decade": decade, "highs": hh, "lows": ll, "ratio": round(hh / ll, 3) if ll else None}
        )
    out.append(
        Finding(
            detector=DETECTOR,
            area=area,
            subject=st.station_id,
            title="Record ratio by decade",
            detail=(
                f"Record highs (TMAX) and record lows (TMIN) set in each decade of "
                f"{st.first_year}-{st.last_year}, with their ratio (null where no lows were "
                "set); decades before the years-before rule is met are empty."
            ),
            begin_date=dt.date(st.first_year, 1, 1),
            end_date=dt.date(st.last_year, 12, 31),
            holdout="n/a",
            evidence={"name": st.name, "by_decade": by_decade},
        )
    )

    # (3) the biggest margins in the window, descriptive.
    margins = pl.concat(
        [
            st.win_h.with_columns(pl.lit("TMAX").alias("element"), pl.lit("high").alias("kind")),
            st.win_l.with_columns(pl.lit("TMIN").alias("element"), pl.lit("low").alias("kind")),
        ]
    ).sort(["margin", "date"], descending=[True, False])
    top = margins.head(10)
    if top.height:
        rows = [
            {
                "date": r["date"].isoformat(),
                "element": r["element"],
                "kind": r["kind"],
                "value": round(r["value"], 2),
                "previous_record": round(r["previous_record"], 2),
                "previous_year": r["previous_year"],
                "margin": round(r["margin"], 2),
            }
            for r in top.iter_rows(named=True)
        ]
        out.append(
            Finding(
                detector=DETECTOR,
                area=area,
                subject=st.station_id,
                title=f"Largest record margins in {ws} to {we}",
                detail=(
                    f"The {top.height} records set in {ws}-{we} that beat the previous record "
                    "for their calendar day by the widest margin, in degC; previous_year held "
                    "the record being broken."
                ),
                begin_date=top["date"].min(),
                end_date=top["date"].max(),
                holdout="n/a",
                evidence={"name": st.name, "records": rows},
            )
        )
    return out


def _left_out(excluded: list[dict[str, Any]]) -> str:
    if not excluded:
        return ""
    reasons = Counter(e["reason"] for e in excluded)
    return (
        f" Left out: {_plural(len(excluded), 'station')} ({reasons.get('closed', 0)} closed, "
        f"{reasons.get('station-break', 0)} with a suspected step, "
        f"{reasons.get('too short', 0)} too short)."
    )


def _pooled_dates(pooled: list[_Station], attr: str) -> list[dt.date]:
    return [d for s in pooled for d in getattr(s, attr)["date"].to_list()]


def _nothing_pooled(
    area: str,
    pooled: list[_Station],
    excluded: list[dict[str, Any]],
    *,
    area_last_year: int | None,
    recent_years: int,
    min_years_per_date: int,
) -> Finding | None:
    """The regional row when there is nothing to test. Without it the whole
    'excluded' list -- the only place a reader learns which stations the scan
    dropped and why -- would be emitted nowhere."""
    if not excluded and not pooled:
        return None
    window = (
        f" in {min(s.window_start for s in pooled)} to {max(s.window_end for s in pooled)}"
        if pooled
        else ""
    )
    title = (
        f"No record was set across {_plural(len(pooled), 'station')}{window}"
        if pooled
        else "No station qualifies for a regional record balance"
    )
    return Finding(
        detector=DETECTOR,
        area=area,
        subject=area,
        title=title,
        detail=(
            "There is no pooled test: no station in the area is open, long enough and free of "
            "a suspected step."
            if not pooled
            else "The pooled stations set no record of either kind in their windows."
        )
        + _left_out(excluded),
        holdout="n/a",
        evidence={
            "highs": 0,
            "lows": 0,
            "recent_years": recent_years,
            "min_years_per_date": min_years_per_date,
            "area_last_year": area_last_year,
            "stations": [
                {"station_id": s.station_id, "name": s.name, "highs": 0, "lows": 0} for s in pooled
            ],
            "excluded": excluded,
        },
    )


def _regional_finding(
    area: str,
    pooled: list[_Station],
    excluded: list[dict[str, Any]],
    *,
    area_last_year: int | None,
    recent_years: int,
    min_years_per_date: int,
) -> Finding | None:
    h = sum(s.h_days for s in pooled)
    lo = sum(s.l_days for s in pooled)
    if h + lo == 0:
        return _nothing_pooled(
            area,
            pooled,
            excluded,
            area_last_year=area_last_year,
            recent_years=recent_years,
            min_years_per_date=min_years_per_date,
        )
    # Episodes are merged ACROSS the pooled stations, not summed over them.
    # Three stations 20 km apart share their weather: one December cold snap
    # sets a record low at all three and is one draw, not three. On the first
    # Van Buren ledger the sum gave 95:37 and p = 5e-7 where the merged spells
    # give 62:30 and p = 1e-3.
    he = episodes(_pooled_dates(pooled, "win_h"))
    le = episodes(_pooled_dates(pooled, "win_l"))
    ws = min(s.window_start for s in pooled)
    we = max(s.window_end for s in pooled)
    season = {name: {"highs": 0, "lows": 0} for name in SEASONS}
    for s in pooled:
        for name, n in _season_counts(s.win_h).items():
            season[name]["highs"] += n
        for name, n in _season_counts(s.win_l).items():
            season[name]["lows"] += n
    from scipy.stats import binomtest

    left_out = _left_out(excluded)
    season_text = ", ".join(f"{k} {v['highs']}:{v['lows']}" for k, v in season.items())
    distinct = {
        "highs": len(set(_pooled_dates(pooled, "win_h"))),
        "lows": len(set(_pooled_dates(pooled, "win_l"))),
    }
    return Finding(
        detector=DETECTOR,
        area=area,
        subject=area,
        title=f"Across {_plural(len(pooled), 'station')}, {_balance(h, lo)} in {ws} to {we}",
        detail=(
            f"Pooled over the {_plural(len(pooled), 'station')} whose window ends within "
            f"{CLOSED_YEARS} years of {area_last_year} and carries no suspected step: "
            f"{_plural(h, 'record high')} and {_plural(lo, 'record low')} "
            f"(station-days; {distinct['highs']} and "
            f"{distinct['lows']} distinct dates) falling in {he} and {le} spells once the "
            f"stations are merged. Days by season (highs:lows): {season_text}.{left_out}"
        ),
        effect_size=h / max(lo, 1),
        p_value=float(binomtest(he, he + le, 0.5).pvalue),
        begin_date=dt.date(ws, 1, 1),
        end_date=max(s.end_date for s in pooled),
        holdout="n/a",
        evidence={
            "highs": h,
            "lows": lo,
            # The counts the binomial ran on: record days pooled over the
            # stations first, then merged at the gap. The per-station episode
            # counts under 'stations' sum to more than this.
            "high_episodes": he,
            "low_episodes": le,
            "distinct_days": distinct,
            "station_episode_sum": {
                "highs": sum(s.h_episodes for s in pooled),
                "lows": sum(s.l_episodes for s in pooled),
            },
            "episode_gap_days": EPISODE_GAP_DAYS,
            "window_years": [ws, we],
            "recent_years": recent_years,
            "min_years_per_date": min_years_per_date,
            "area_last_year": area_last_year,
            "season": season,
            "stations": [
                {
                    "station_id": s.station_id,
                    "name": s.name,
                    "highs": s.h_days,
                    "lows": s.l_days,
                    "high_episodes": s.h_episodes,
                    "low_episodes": s.l_episodes,
                    "window_years": [s.window_start, s.window_end],
                    # A 33-year series with min 30 contributes only its last
                    # three years to a ten-year pool; the pool must show that.
                    "evaluable_years": s.evaluable_span,
                }
                for s in pooled
            ],
            "excluded": excluded,
        },
    )


def run(
    con: duckdb.DuckDBPyConnection,
    sel: Any,
    *,
    recent_years: int = 10,
    min_years_per_date: int = 50,
) -> list[Finding]:
    """One regional finding (subject sel.area.label) pooled over the open,
    untagged stations -- its binomial runs on spells merged ACROSS those
    stations, not on the sum of their episode counts -- then three per
    station: recent highs against lows (binomial on that station's episodes;
    descriptive for a station closed more than CLOSED_YEARS before the area's
    latest year; tagged 'station-break' when a suspected step lies inside its
    comparison years), the ratio by decade, and the largest margins. Stations
    left out are listed under 'excluded' in the regional finding's evidence,
    which is emitted even when nothing qualifies for the pool. See METHOD."""
    area = sel.area.label
    stations: list[_Station] = []
    excluded: list[dict[str, Any]] = []
    # dict.fromkeys: a station listed twice would yield two findings with the
    # same finding_id and write_findings would fail on the primary key.
    for station_id in dict.fromkeys(sel.stations):
        series = {el: with_doy(load_series(con, station_id, el)) for el in ELEMENTS}
        n_years = {el: (df["year"].n_unique() if df.height else 0) for el, df in series.items()}
        # max(..., 1): an element with no data at all can never set a record,
        # and _prepare would take min() of a missing year. Without the floor,
        # `scan --min-years 0` died on the first station that reports only
        # TMAX (three of the 39 in the Van Buren area).
        need = max(min_years_per_date, 1)
        short = [el for el in ELEMENTS if n_years[el] < need]
        if short:
            excluded.append(
                {
                    "station_id": station_id,
                    "name": station_meta(con, station_id)["name"],
                    "reason": "too short",
                    "element": short[0],
                    "years": n_years[short[0]],
                    "required": min_years_per_date,
                }
            )
            continue
        stations.append(
            _prepare(
                con,
                station_id,
                series,
                recent_years=recent_years,
                min_years_per_date=min_years_per_date,
            )
        )
    if not stations:
        # Still one row, so the reader learns which stations were dropped and
        # why; with nothing at all in the selection there is nothing to say.
        empty = _nothing_pooled(
            area,
            [],
            excluded,
            area_last_year=None,
            recent_years=recent_years,
            min_years_per_date=min_years_per_date,
        )
        return [empty] if empty else []
    # The latest year among the stations that are actually evaluated, NOT over
    # every id in the selection. 'Closed' is relative: it means this station
    # stopped long before its peers did. Counting a five-year station that
    # opened in 2022 would make a 90-year station ending in 2019 'historical'
    # and leave the area with no tested station at all.
    area_last_year = max(st.window_end for st in stations)
    findings: list[Finding] = []
    pooled: list[_Station] = []
    for st in stations:
        st.closed = st.window_end < area_last_year - CLOSED_YEARS
        st.breaks = homogeneity.straddled(
            homogeneity.breaks_for(con, st.station_id), st.first_year, st.window_end
        )
        if st.closed:
            excluded.append(
                {
                    "station_id": st.station_id,
                    "name": st.name,
                    "reason": "closed",
                    "window_end": st.window_end,
                    "area_last_year": area_last_year,
                }
            )
        elif st.breaks:
            excluded.append(
                {
                    "station_id": st.station_id,
                    "name": st.name,
                    "reason": "station-break",
                    "breaks": [
                        {k: b[k] for k in ("element", "break_year", "shift")}
                        for b in _break_rows(st.breaks)
                    ],
                }
            )
        else:
            pooled.append(st)
        findings.extend(
            _station_findings(
                area, st, area_last_year=area_last_year, min_years_per_date=min_years_per_date
            )
        )
    regional = _regional_finding(
        area,
        pooled,
        excluded,
        area_last_year=area_last_year,
        recent_years=recent_years,
        min_years_per_date=min_years_per_date,
    )
    return ([regional] if regional else []) + findings
