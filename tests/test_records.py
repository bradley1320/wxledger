"""records detector and the shared series helpers, offline on synthetic data."""

from __future__ import annotations

import datetime as dt
from types import SimpleNamespace

import numpy as np
import polars as pl

from wxledger import records, store
from wxledger.series import load_series, station_meta, with_doy

OBS_COLUMNS = ("station_id", "date", "element", "value", "unit")


def _make_station(
    con,
    tmp_path,
    station_id,
    first_year,
    last_year,
    *,
    trend=0.0,
    sigma=1.5,
    seed=0,
):
    """Sinusoidal annual cycle plus Gaussian noise for TMAX/TMIN, a zero-heavy
    exponential for PRCP, and an optional linear warming trend in degC/year.
    Loaded through a CSV: DuckDB's polars bridge needs pyarrow and executemany
    is far too slow for 60k rows."""
    rng = np.random.default_rng(seed)
    dates = pl.date_range(dt.date(first_year, 1, 1), dt.date(last_year, 12, 31), "1d", eager=True)
    n = dates.len()
    doy = dates.dt.ordinal_day().to_numpy().astype(float)
    year = dates.dt.year().to_numpy().astype(float)
    cycle = 12.0 * np.sin(2 * np.pi * (doy - 110) / 365.25)
    warming = (year - first_year) * trend
    tmax = 22.0 + cycle + warming + rng.normal(0, sigma, n)
    tmin = 10.0 + cycle + warming + rng.normal(0, sigma, n)
    prcp = np.where(rng.random(n) < 0.3, rng.exponential(8.0, n), 0.0)
    frames = [
        pl.DataFrame({"date": dates, "value": values}).with_columns(
            pl.lit(station_id).alias("station_id"),
            pl.lit(element).alias("element"),
            pl.lit(unit).alias("unit"),
        )
        for element, values, unit in (
            ("TMAX", tmax, "degC"),
            ("TMIN", tmin, "degC"),
            ("PRCP", prcp, "mm"),
        )
    ]
    path = tmp_path / f"{station_id}.csv"
    pl.concat(frames).select(OBS_COLUMNS).write_csv(path)
    con.execute(
        "INSERT INTO daily_obs (station_id, date, element, value, unit) "
        f"SELECT * FROM read_csv('{path.as_posix()}', header=true, columns={{"
        "'station_id': 'VARCHAR', 'date': 'DATE', 'element': 'VARCHAR', "
        "'value': 'DOUBLE', 'unit': 'VARCHAR'})"
    )
    con.execute(
        "INSERT OR REPLACE INTO stations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [station_id, 35.3333, -94.3653, 134.0, "AR", "TEST STATION", None, None, None],
    )
    con.executemany(
        "INSERT OR REPLACE INTO station_inventory VALUES (?, ?, ?, ?)",
        [[station_id, el, first_year, last_year] for el in ("TMAX", "TMIN", "PRCP")],
    )


def _sel(*stations):
    return SimpleNamespace(
        stations=list(stations), area=SimpleNamespace(label="test area"), counties=[], states=["AR"]
    )


def test_with_doy_folds_leap_years_onto_365_days():
    df = pl.DataFrame(
        {
            "date": [
                dt.date(2000, 1, 1),
                dt.date(2000, 2, 28),
                dt.date(2000, 2, 29),
                dt.date(2000, 3, 1),
                dt.date(2000, 12, 31),
                dt.date(2001, 2, 28),
                dt.date(2001, 3, 1),
                dt.date(2001, 12, 31),
            ],
            "value": [0.0] * 8,
        }
    )
    out = with_doy(df)
    assert out.schema["year"] == pl.Int32 and out.schema["doy"] == pl.Int16
    assert out["doy"].to_list() == [1, 59, 59, 60, 365, 59, 60, 365]
    assert out["year"].to_list() == [2000] * 5 + [2001] * 3


def test_load_series_empty_has_schema(tmp_path):
    con = store.connect(tmp_path)
    df = load_series(con, "NOPE", "TMAX")
    assert df.shape == (0, 2)
    assert df.schema == {"date": pl.Date, "value": pl.Float64}


def test_load_series_sorted_and_deduplicated(tmp_path):
    con = store.connect(tmp_path)
    con.executemany(
        "INSERT INTO daily_obs VALUES (?, ?, ?, ?, 'degC', NULL, NULL)",
        [
            ["S1", dt.date(2001, 1, 2), "TMAX", 5.0],
            ["S1", dt.date(2001, 1, 1), "TMAX", 1.0],
            ["S1", dt.date(2001, 1, 1), "TMAX", 3.0],
            ["S1", dt.date(2001, 1, 1), "TMIN", -9.0],
        ],
    )
    df = load_series(con, "S1", "TMAX")
    assert df["date"].to_list() == [dt.date(2001, 1, 1), dt.date(2001, 1, 2)]
    assert df["value"].to_list() == [2.0, 5.0]


def test_load_series_drops_nan_values(tmp_path):
    # value is NOT NULL, so NaN is the one malformed value that can reach the
    # store; polars sorts NaN as the largest value and it poisons every pool
    # mean, so it must never leave load_series.
    con = store.connect(tmp_path)
    con.executemany(
        "INSERT INTO daily_obs VALUES (?, ?, ?, ?, 'degC', NULL, NULL)",
        [
            ["S1", dt.date(2001, 1, 1), "TMAX", 1.0],
            ["S1", dt.date(2001, 1, 2), "TMAX", float("nan")],
            ["S1", dt.date(2001, 1, 3), "TMAX", 3.0],
        ],
    )
    df = load_series(con, "S1", "TMAX")
    assert df["date"].to_list() == [dt.date(2001, 1, 1), dt.date(2001, 1, 3)]
    assert df["value"].is_nan().sum() == 0


def test_station_meta_missing_and_present(tmp_path):
    con = store.connect(tmp_path)
    assert station_meta(con, "NOPE") == {
        "name": None,
        "lat": None,
        "lon": None,
        "state": None,
        "first_year": None,
        "last_year": None,
    }
    con.execute(
        "INSERT INTO stations VALUES ('S1', 35.0, -94.0, NULL, 'AR', 'X', NULL, NULL, NULL)"
    )
    con.executemany(
        "INSERT INTO station_inventory VALUES (?, ?, ?, ?)",
        [["S1", "TMAX", 1950, 2020], ["S1", "PRCP", 1940, 2010], ["S1", "SNOW", 1900, 2025]],
    )
    meta = station_meta(con, "S1")
    assert meta["name"] == "X" and meta["state"] == "AR"
    assert (meta["first_year"], meta["last_year"]) == (1940, 2020)


def test_daily_records_definition():
    # Apr 10 (doy 100 in leap and non-leap years alike) in four years: 10, 12, 12 (tie),
    # 13. Jul 19 (doy 200) in two years: not enough. Feb 28/29 fold onto doy 59: 2000's
    # candidate is the larger of the pair.
    rows = [
        (dt.date(1999, 4, 10), 10.0),
        (dt.date(2000, 4, 10), 12.0),
        (dt.date(2001, 4, 10), 12.0),
        (dt.date(2002, 4, 10), 13.0),
        (dt.date(1999, 7, 19), 5.0),
        (dt.date(2000, 7, 19), 9.0),
        (dt.date(1999, 2, 28), 21.0),
        (dt.date(2000, 2, 28), 20.0),
        (dt.date(2000, 2, 29), 25.0),
        (dt.date(2001, 2, 28), 24.0),
        (dt.date(2002, 2, 28), 26.0),
    ]
    df = with_doy(pl.DataFrame({"date": [r[0] for r in rows], "value": [r[1] for r in rows]}))
    assert df.filter(pl.col("date").dt.month() == 4)["doy"].to_list() == [100] * 4
    assert df.filter(pl.col("date").dt.month() == 7)["doy"].to_list() == [200] * 2
    highs = records.daily_records(df, kind="high", min_years_per_date=3)
    got = {
        r["date"]: (r["previous_record"], r["previous_year"], r["margin"])
        for r in highs.iter_rows(named=True)
    }
    assert got == {
        dt.date(2000, 4, 10): (10.0, 1999, 2.0),
        dt.date(2002, 4, 10): (12.0, 2000, 1.0),
        dt.date(2000, 2, 29): (21.0, 1999, 4.0),
        dt.date(2002, 2, 28): (25.0, 2000, 1.0),
    }
    lows = records.daily_records(df, kind="low", min_years_per_date=3)
    assert lows["date"].to_list() == [dt.date(2000, 2, 28)]
    assert lows["margin"][0] == 1.0 and lows["previous_record"][0] == 21.0


def test_warming_trend_gives_more_record_highs_than_lows(tmp_path):
    con = store.connect(tmp_path)
    _make_station(con, tmp_path, "WARM", 1960, 2019, trend=0.06, seed=1)
    found = records.run(con, _sel("WARM"))
    titles = [f.title for f in found]
    assert len(found) == 3 and all(f.subject == "WARM" for f in found)
    balance = found[0]
    assert balance.title.startswith("Record highs outnumber record lows")
    assert balance.title.endswith("in 2010 to 2019")
    ev = balance.evidence
    assert ev["highs"] > ev["lows"]
    assert balance.p_value is not None and balance.p_value < 0.05
    assert balance.effect_size == ev["highs"] / max(ev["lows"], 1)
    assert balance.begin_date == dt.date(2010, 1, 1) and balance.end_date == dt.date(2019, 12, 31)
    assert [y["year"] for y in ev["by_year"]] == list(range(2010, 2020))
    assert sum(y["highs"] for y in ev["by_year"]) == ev["highs"]
    assert ev["dates_evaluated"] == {"TMAX": 365, "TMIN": 365}
    assert ev["station"]["name"] == "TEST STATION"
    assert ev["skipped"] == []
    assert "station move" in balance.detail and "USW00013964" in balance.detail
    assert "Record ratio by decade" in titles
    decade = next(f for f in found if f.title == "Record ratio by decade")
    assert [d["decade"] for d in decade.evidence["by_decade"]] == list(range(1960, 2020, 10))
    assert decade.p_value is None
    margins = next(f for f in found if f.title.startswith("Largest record margins"))
    recs = margins.evidence["records"]
    assert 0 < len(recs) <= 10
    assert recs == sorted(recs, key=lambda r: r["margin"], reverse=True)
    assert all(r["margin"] > 0 and r["previous_year"] < int(r["date"][:4]) for r in recs)
    assert margins.begin_date == min(dt.date.fromisoformat(r["date"]) for r in recs)
    assert margins.end_date == max(dt.date.fromisoformat(r["date"]) for r in recs)


def test_short_station_is_skipped_and_reported(tmp_path):
    con = store.connect(tmp_path)
    _make_station(con, tmp_path, "LONG", 1960, 2019, seed=2)
    _make_station(con, tmp_path, "SHORT", 2000, 2019, seed=3)
    found = records.run(con, _sel("SHORT", "LONG"))
    assert found and all(f.subject == "LONG" for f in found)
    skipped = found[0].evidence["skipped"]
    assert [s["station_id"] for s in skipped] == ["SHORT"]
    assert skipped[0]["years"] == 20 and skipped[0]["required"] == 50


def test_stationary_series_is_balanced_or_not_significant(tmp_path):
    con = store.connect(tmp_path)
    _make_station(con, tmp_path, "FLAT", 1950, 2019, seed=4)
    found = records.run(con, _sel("FLAT"), recent_years=20)
    balance = found[0]
    assert "in 2000 to 2019" in balance.title
    assert balance.begin_date == dt.date(2000, 1, 1)
    assert balance.p_value is not None and balance.p_value > 0.05


def test_no_stations_returns_nothing(tmp_path):
    con = store.connect(tmp_path)
    assert records.run(con, _sel()) == []


def test_duplicate_station_ids_do_not_duplicate_findings(tmp_path):
    # write_findings keys on finding_id = hash(detector|area|subject|title); a
    # station listed twice would produce two identical ids and a PK violation.
    con = store.connect(tmp_path)
    _make_station(con, tmp_path, "WARM", 1960, 2019, trend=0.06, seed=1)
    found = records.run(con, _sel("WARM", "WARM"))
    ids = [f.finding_id for f in found]
    assert len(found) == 3 and len(set(ids)) == 3


def test_window_ends_in_last_year_both_elements_were_observed(tmp_path):
    # TMIN discontinued after 1990 while TMAX runs to 2019. Anchoring the recent
    # window on TMAX's last year would give 'H to 0' with a tiny p-value that is
    # nothing but missing TMIN, so the window must end where both elements do.
    con = store.connect(tmp_path)
    _make_station(con, tmp_path, "CUT", 1940, 2019, seed=6)
    con.execute(
        "DELETE FROM daily_obs WHERE station_id = 'CUT' AND element = 'TMIN' "
        "AND date >= DATE '1991-01-01'"
    )
    found = records.run(con, _sel("CUT"))
    balance = found[0]
    assert balance.p_value is not None
    ev = balance.evidence
    assert ev["window_years"] == [1981, 1990]
    assert ev["element_years"] == {"TMAX": [1940, 2019], "TMIN": [1940, 1990]}
    assert ev["series_first_year"] == 1940 and ev["series_last_year"] == 2019
    assert [y["year"] for y in ev["by_year"]] == list(range(1981, 1991))
    assert ev["days_evaluated_in_window"]["TMAX"] > 0
    assert ev["days_evaluated_in_window"]["TMIN"] > 0
    assert balance.begin_date == dt.date(1981, 1, 1)
    assert balance.end_date == dt.date(1990, 12, 31)
    assert "1981-1990" in balance.detail and "both TMAX and TMIN" in balance.detail
    margins = next(f for f in found if f.title.startswith("Largest record margins"))
    assert all(1981 <= int(r["date"][:4]) <= 1990 for r in margins.evidence["records"])
    # the decade table still spans the whole series
    decade = next(f for f in found if f.title == "Record ratio by decade")
    assert [d["decade"] for d in decade.evidence["by_decade"]] == list(range(1940, 2020, 10))
