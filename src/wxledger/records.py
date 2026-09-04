"""Records detector: daily record highs and lows and how their balance shifts.

Under a stationary climate a calendar day's record high and record low are
equally likely to fall in any given year, so the split of recent records
between highs and lows is a clean test that needs no distributional model.
The catch, spelled out in every finding's detail, is that a station move or
instrument change shifts the whole distribution and creates or hides records
just as well as the weather does (CLAUDE.md, Fort Smith).
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import duckdb
import polars as pl

from wxledger.findings import Finding
from wxledger.series import load_series, station_meta, with_doy

DETECTOR = "records"
ELEMENTS = ("TMAX", "TMIN")

_CAVEAT = (
    "Record counts are only meaningful for a station with a long, stable record. "
    "A short series sets records every year simply because there is little to beat, "
    "and a station move or instrument change shifts the whole distribution, which "
    "creates or hides records exactly like a change in the weather would: Fort Smith is "
    "two GHCN ids (USC00032580 downtown to 1945, USW00013964 at the airport since, itself "
    "relocated in mid-1994), so its records must be read per id and checked against HOMR "
    "before any shift is believed."
)


def _definition(min_years_per_date: int) -> str:
    return (
        "Definition: on a given calendar day, the value in year y is a record high if it is "
        "strictly greater than every earlier year's TMAX on that day, and a record low if "
        "the TMIN is strictly less than every earlier year's TMIN. Ties do not count, the "
        "first year a day was observed is not a record, and a day is only evaluated once it "
        f"has at least {min_years_per_date} years of data. Feb 29 is folded onto Feb 28 and "
        "the more extreme of the two stands for that year."
    )


def daily_records(df: pl.DataFrame, *, kind: str, min_years_per_date: int) -> pl.DataFrame:
    """Rows of a doy-indexed series (see series.with_doy) that set a record.

    kind is 'high' (strictly greater than every earlier year on that doy) or
    'low' (strictly less). Returns date, year, doy, value, previous_record,
    previous_year (the year that held the record being broken) and margin
    (always positive: how far the old record was beaten).

    Computed as a cumulative max within each doy, shifted by one so a year is
    compared only against earlier years; lows reuse the same code on the
    negated series. A doy with fewer than min_years_per_date years is not
    evaluated at all, so a date with a short history cannot mint cheap records.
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
        n_years=pl.len().over("doy"),
    ).with_columns(beats=pl.col("sv") > pl.col("prev"))
    # The record holder's year, carried forward until beaten; shifted so each
    # row sees the holder it had to beat. The first year holds by default.
    holder = pl.when(pl.col("beats") | pl.col("prev").is_null()).then(pl.col("year"))
    s = s.with_columns(previous_year=holder.forward_fill().shift(1).over("doy"))
    out = s.filter(pl.col("beats").fill_null(False) & (pl.col("n_years") >= min_years_per_date))
    return out.select(
        pl.col("date"),
        pl.col("year"),
        pl.col("doy"),
        pl.col("value"),
        (pl.col("prev") * sign).alias("previous_record"),
        pl.col("previous_year").cast(pl.Int32),
        (pl.col("sv") - pl.col("prev")).alias("margin"),
    ).sort("date")


def _qualifying_doys(df: pl.DataFrame, min_years_per_date: int) -> int:
    """How many of the 365 calendar days carry enough years to be evaluated."""
    if df.height == 0:
        return 0
    counts = df.group_by("doy").agg(pl.col("year").n_unique().alias("n"))
    return counts.filter(pl.col("n") >= min_years_per_date).height


def _count_by(df: pl.DataFrame, key: pl.Expr, name: str) -> dict[int, int]:
    if df.height == 0:
        return {}
    g = df.group_by(key.alias(name)).len()
    return dict(zip(g[name].to_list(), g["len"].to_list(), strict=True))


def _station_findings(
    con: duckdb.DuckDBPyConnection,
    area: str,
    station_id: str,
    series: dict[str, pl.DataFrame],
    *,
    recent_years: int,
    min_years_per_date: int,
) -> list[Finding]:
    tmax, tmin = series["TMAX"], series["TMIN"]
    highs = daily_records(tmax, kind="high", min_years_per_date=min_years_per_date)
    lows = daily_records(tmin, kind="low", min_years_per_date=min_years_per_date)

    element_years = {
        el: [int(df["year"].min()), int(df["year"].max())] for el, df in series.items()
    }
    first_year = min(y[0] for y in element_years.values())
    last_year = max(y[1] for y in element_years.values())
    # The window ends in the last year BOTH elements were observed. Anchored on
    # the later of the two, a station whose TMIN was discontinued would count
    # TMAX records over years with no TMIN at all, and the missing lows would
    # read as a warming signal with a tiny p-value.
    window_end = min(y[1] for y in element_years.values())
    window_start = window_end - recent_years + 1
    in_window = pl.col("year").is_between(window_start, window_end)
    win_h = highs.filter(in_window)
    win_l = lows.filter(in_window)
    h, n_low = win_h.height, win_l.height
    meta = station_meta(con, station_id)
    station_block = {
        "station": meta,
        "series_first_year": first_year,
        "series_last_year": last_year,
        "element_years": element_years,
        "min_years_per_date": min_years_per_date,
        "dates_evaluated": {
            "TMAX": _qualifying_doys(tmax, min_years_per_date),
            "TMIN": _qualifying_doys(tmin, min_years_per_date),
        },
    }
    detail_tail = f"\n\n{_definition(min_years_per_date)}\n\n{_CAVEAT}"
    out: list[Finding] = []

    # (1) the balance of recent records, tested as a fair coin.
    if h + n_low > 0:
        from scipy.stats import binomtest

        # The window years, not "the last N years": a station that closed in
        # 1994 has a window of 1985 to 1994, and the reader must see that.
        span = f"in {window_start} to {window_end}"
        if abs(h - n_low) <= 0.1 * max(h, n_low):
            title = f"Record highs and lows are balanced {h} to {n_low} {span}"
        elif h > n_low:
            title = f"Record highs outnumber record lows {h} to {n_low} {span}"
        else:
            title = f"Record lows outnumber record highs {n_low} to {h} {span}"
        by_year_h = _count_by(win_h, pl.col("year"), "year")
        by_year_l = _count_by(win_l, pl.col("year"), "year")
        last_dates = [d.filter(in_window)["date"].max() for d in (tmax, tmin)]
        end_date = max(d for d in last_dates if d is not None)
        out.append(
            Finding(
                detector=DETECTOR,
                area=area,
                subject=station_id,
                title=title,
                detail=(
                    f"H = {h} record highs (TMAX) and L = {n_low} record lows (TMIN) were set in "
                    f"{window_start}-{window_end}, the last {recent_years} calendar years in "
                    f"which both TMAX and TMIN were observed (the series runs {first_year}-"
                    f"{last_year}). Under a stationary climate a record is as likely to be a high "
                    f"as a low, so H is Binomial(H+L, 0.5); the p-value is the two-sided binomial "
                    f"test and the effect size is H / max(L, 1). 'Balanced' means H and L differ "
                    f"by at most 10 percent of the larger." + detail_tail
                ),
                effect_size=h / max(n_low, 1),
                p_value=float(binomtest(h, h + n_low, 0.5).pvalue),
                begin_date=dt.date(window_start, 1, 1),
                end_date=end_date,
                holdout="n/a",
                evidence={
                    "highs": h,
                    "lows": n_low,
                    "window_years": [window_start, window_end],
                    "by_year": [
                        {"year": y, "highs": by_year_h.get(y, 0), "lows": by_year_l.get(y, 0)}
                        for y in range(window_start, window_end + 1)
                    ],
                    "days_evaluated_in_window": {
                        "TMAX": _days_in_window(tmax, window_start, window_end, min_years_per_date),
                        "TMIN": _days_in_window(tmin, window_start, window_end, min_years_per_date),
                    },
                    **station_block,
                },
            )
        )

    # (2) the same ratio decade by decade, descriptive.
    dec_h = _count_by(highs, (pl.col("year") // 10) * 10, "decade")
    dec_l = _count_by(lows, (pl.col("year") // 10) * 10, "decade")
    by_decade = []
    for decade in range(first_year // 10 * 10, last_year // 10 * 10 + 1, 10):
        hh, ll = dec_h.get(decade, 0), dec_l.get(decade, 0)
        by_decade.append(
            {
                "decade": decade,
                "highs": hh,
                "lows": ll,
                "ratio": round(hh / ll, 3) if ll else None,
            }
        )
    out.append(
        Finding(
            detector=DETECTOR,
            area=area,
            subject=station_id,
            title="Record ratio by decade",
            detail=(
                "Record highs (TMAX) and record lows (TMIN) set in each decade, with their "
                "ratio (null where no lows were set). Counts fall over time by construction: "
                "in year n of a stationary series each day has a 1/n chance of a new record, "
                "so early decades hold many records of both kinds and the ratio, not the "
                "count, is what carries information. Decades before a day reached "
                f"{min_years_per_date} years of data are empty by the definition below."
                + detail_tail
            ),
            begin_date=dt.date(first_year, 1, 1),
            end_date=dt.date(last_year, 12, 31),
            holdout="n/a",
            evidence={"by_decade": by_decade, **station_block},
        )
    )

    # (3) the biggest margins in the window, descriptive.
    margins = pl.concat(
        [
            win_h.with_columns(pl.lit("TMAX").alias("element"), pl.lit("high").alias("kind")),
            win_l.with_columns(pl.lit("TMIN").alias("element"), pl.lit("low").alias("kind")),
        ]
    ).sort(["margin", "date"], descending=[True, False])
    top = margins.head(10)
    if top.height:
        records = [
            {
                "date": r["date"].isoformat(),
                "element": r["element"],
                "kind": r["kind"],
                "value": r["value"],
                "previous_record": r["previous_record"],
                "previous_year": r["previous_year"],
                "margin": round(r["margin"], 3),
            }
            for r in top.iter_rows(named=True)
        ]
        out.append(
            Finding(
                detector=DETECTOR,
                area=area,
                subject=station_id,
                title=f"Largest record margins in {window_start} to {window_end}",
                detail=(
                    f"The {top.height} records (highs in TMAX, lows in TMIN) set in "
                    f"{window_start}-{window_end} that beat the previous record for their "
                    "calendar day by the widest margin, in degC. previous_year is the year "
                    "that held the record being broken. A margin of several degrees on a day "
                    "with decades of history is unusual; a run of them in one season points "
                    "at one episode, not at a trend." + detail_tail
                ),
                begin_date=top["date"].min(),
                end_date=top["date"].max(),
                holdout="n/a",
                evidence={"records": records, **station_block},
            )
        )
    return out


def _days_in_window(
    df: pl.DataFrame, window_start: int, window_end: int, min_years_per_date: int
) -> int:
    """Day-rows in the window that lie on an evaluated calendar day."""
    if df.height == 0:
        return 0
    counts = df.group_by("doy").agg(pl.col("year").n_unique().alias("n"))
    ok = counts.filter(pl.col("n") >= min_years_per_date).select("doy")
    rows = df.filter(pl.col("year").is_between(window_start, window_end))
    return rows.join(ok, on="doy", how="semi").height


def run(
    con: duckdb.DuckDBPyConnection,
    sel: Any,
    *,
    recent_years: int = 10,
    min_years_per_date: int = 50,
) -> list[Finding]:
    """Three findings per station (recent highs vs lows with a binomial p, the
    ratio by decade, the largest margins). A station with fewer than
    min_years_per_date distinct years in TMAX or TMIN is skipped and listed
    under 'skipped' in the first finding's evidence. The recent window ends in
    the last year both elements were observed, see _station_findings."""
    area = sel.area.label
    findings: list[Finding] = []
    skipped: list[dict[str, Any]] = []
    # dict.fromkeys: a station listed twice would yield two findings with the
    # same finding_id and write_findings would fail on the primary key.
    for station_id in dict.fromkeys(sel.stations):
        series: dict[str, pl.DataFrame] = {}
        for element in ELEMENTS:
            df = with_doy(load_series(con, station_id, element))
            n_years = df["year"].n_unique() if df.height else 0
            if n_years < min_years_per_date:
                skipped.append(
                    {
                        "station_id": station_id,
                        "element": element,
                        "years": n_years,
                        "required": min_years_per_date,
                    }
                )
                break
            series[element] = df
        if len(series) < len(ELEMENTS):
            continue
        findings.extend(
            _station_findings(
                con,
                area,
                station_id,
                series,
                recent_years=recent_years,
                min_years_per_date=min_years_per_date,
            )
        )
    if findings:
        findings[0].evidence["skipped"] = skipped
    return findings
