"""records detector and the shared series helpers, offline on synthetic data."""

from __future__ import annotations

import datetime as dt
from types import SimpleNamespace

import numpy as np
import polars as pl
from scipy.stats import binomtest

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


def _add_break(con, station_id, element, break_year, shift, *, kind="step"):
    con.execute(
        "INSERT INTO station_breaks (station_id, element, break_year, shift, score, "
        "ref_stations, computed_at, kind) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [station_id, element, break_year, shift, 4 * shift, "R1,R2", store.utcnow(), kind],
    )


def _plant_records(con, station_id, *, highs, lows):
    """Plant an exact number of record highs and record lows in the recent
    window of a noiseless station.

    With sigma=0 every calendar day repeats its value (four years apart, so
    leap years line up too), so nothing is a strict record and the counts are
    exactly what is planted here. Dates are 5 days apart, wider than
    EPISODE_GAP_DAYS, so each is its own spell."""
    d0 = dt.date(2010, 1, 6)
    for element, n, delta in (("TMAX", highs, 20.0), ("TMIN", lows, -20.0)):
        for i in range(n):
            con.execute(
                "UPDATE daily_obs SET value = value + ? WHERE station_id = ? "
                "AND element = ? AND date = ?",
                [delta, station_id, element, d0 + dt.timedelta(days=5 * i)],
            )


def _sel(*stations):
    return SimpleNamespace(
        stations=list(stations), area=SimpleNamespace(label="test area"), counties=[], states=["AR"]
    )


def _regional(found):
    return next((f for f in found if f.subject == "test area"), None)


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
    # 13. Jul 19 (doy 200) in two years. Feb 28/29 fold onto doy 59: 2000's candidate is
    # the more extreme of the pair.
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
    # One earlier year is enough: every strict beat counts, ties do not.
    highs = records.daily_records(df, kind="high", min_years_per_date=1)
    got = {
        r["date"]: (r["previous_record"], r["previous_year"], r["margin"])
        for r in highs.iter_rows(named=True)
    }
    assert got == {
        dt.date(2000, 4, 10): (10.0, 1999, 2.0),
        dt.date(2002, 4, 10): (12.0, 2000, 1.0),
        dt.date(2000, 2, 29): (21.0, 1999, 4.0),
        dt.date(2000, 7, 19): (5.0, 1999, 4.0),
        dt.date(2002, 2, 28): (25.0, 2000, 1.0),
    }
    lows = records.daily_records(df, kind="low", min_years_per_date=1)
    assert lows["date"].to_list() == [dt.date(2000, 2, 28)]
    assert lows["margin"][0] == 1.0 and lows["previous_record"][0] == 21.0
    # Years-before rule: with three earlier years required only 2002 qualifies
    # (2000 had one earlier year, however many the day has in total).
    highs3 = records.daily_records(df, kind="high", min_years_per_date=3)
    assert highs3["date"].to_list() == [dt.date(2002, 2, 28), dt.date(2002, 4, 10)]
    assert records.daily_records(df, kind="low", min_years_per_date=3).height == 0


def test_episodes_merge_record_days_up_to_three_apart():
    d = dt.date
    assert records.episodes([]) == 0
    assert records.episodes([d(2015, 7, 10 + i) for i in range(5)]) == 1
    # a 3-day gap joins, a 4-day gap splits; duplicates and order do not matter
    assert records.episodes([d(2015, 7, 10), d(2015, 7, 13)]) == 1
    assert records.episodes([d(2015, 7, 14), d(2015, 7, 10), d(2015, 7, 10)]) == 2
    assert records.episodes([d(2015, 7, 10), d(2015, 7, 14)], gap_days=4) == 1
    assert records.episodes(pl.Series([d(2015, 1, 1), d(2015, 12, 31)])) == 2


def test_method_carries_the_shared_prose():
    assert isinstance(records.METHOD, str)
    flat = " ".join(records.METHOD.split())
    for phrase in ("strictly greater", "3 days", "min_years_per_date", "station-break", "Fort"):
        assert phrase in flat


def test_warming_trend_gives_more_record_highs_than_lows(tmp_path):
    con = store.connect(tmp_path)
    _make_station(con, tmp_path, "WARM", 1960, 2019, trend=0.06, seed=1)
    found = records.run(con, _sel("WARM"))
    assert len(found) == 4
    assert [f.subject for f in found] == ["test area", "WARM", "WARM", "WARM"]
    balance = found[1]
    assert balance.title.startswith("Record highs outnumber record lows")
    assert balance.title.endswith("in 2010 to 2019")
    ev = balance.evidence
    assert ev["highs"] > ev["lows"]
    assert ev["high_episodes"] <= ev["highs"] and ev["low_episodes"] <= ev["lows"]
    assert ev["episode_gap_days"] == 3
    n = ev["high_episodes"] + ev["low_episodes"]
    assert balance.p_value == binomtest(ev["high_episodes"], n, 0.5).pvalue
    assert balance.p_value < 0.05
    assert balance.effect_size == ev["highs"] / max(ev["lows"], 1)
    assert balance.holdout == "n/a"
    assert balance.begin_date == dt.date(2010, 1, 1) and balance.end_date == dt.date(2019, 12, 31)
    assert [y["year"] for y in ev["by_year"]] == list(range(2010, 2020))
    assert sum(y["highs"] for y in ev["by_year"]) == ev["highs"]
    assert ev["calendar_days_evaluated"] == {"TMAX": 365, "TMIN": 365}
    assert ev["days_evaluated_in_window"] == {"TMAX": 3650, "TMIN": 3650}
    assert ev["series_years"] == [1960, 2019] and ev["name"] == "TEST STATION"
    assert "station" not in ev and "skipped" not in ev and "breaks" not in ev
    # the shared prose lives in METHOD, not in every detail
    assert "USW00013964" not in balance.detail and "in 2010-2019" in balance.detail
    assert len(balance.detail) < 200
    decade = next(f for f in found if f.title == "Record ratio by decade")
    assert [d["decade"] for d in decade.evidence["by_decade"]] == list(range(1960, 2020, 10))
    assert decade.p_value is None and decade.evidence["name"] == "TEST STATION"
    margins = next(f for f in found if f.title.startswith("Largest record margins"))
    recs = margins.evidence["records"]
    assert 0 < len(recs) <= 10
    assert recs == sorted(recs, key=lambda r: r["margin"], reverse=True)
    assert all(r["margin"] > 0 and r["previous_year"] < int(r["date"][:4]) for r in recs)
    assert margins.begin_date == min(dt.date.fromisoformat(r["date"]) for r in recs)
    assert margins.end_date == max(dt.date.fromisoformat(r["date"]) for r in recs)
    assert len({f.finding_id for f in found}) == 4


def test_planted_heat_wave_counts_five_days_but_one_episode(tmp_path):
    # No noise and no trend: every calendar day repeats its value (leap years
    # included, four years apart), so nothing is a strict record until the
    # five planted days.
    con = store.connect(tmp_path)
    _make_station(con, tmp_path, "WAVE", 1950, 2019, sigma=0.0, seed=5)
    con.execute(
        "UPDATE daily_obs SET value = value + 20 WHERE station_id = 'WAVE' AND element = 'TMAX' "
        "AND date BETWEEN DATE '2015-07-10' AND DATE '2015-07-14'"
    )
    found = records.run(con, _sel("WAVE"))
    balance = next(f for f in found if f.subject == "WAVE" and "outnumber" in f.title)
    assert balance.title == "Record highs outnumber record lows 5 to 0 in 2010 to 2019"
    ev = balance.evidence
    assert (ev["highs"], ev["lows"], ev["high_episodes"], ev["low_episodes"]) == (5, 0, 1, 0)
    assert balance.effect_size == 5.0
    # one episode out of one: the coin cannot be called
    assert balance.p_value == 1.0
    assert "5 record highs and 0 record lows in 2010-2019 fall in 1 and 0 episodes" in (
        balance.detail
    )
    regional = _regional(found)
    assert regional.evidence["high_episodes"] == 1 and regional.evidence["highs"] == 5
    assert regional.evidence["season"]["JJA"] == {"highs": 5, "lows": 0}


def test_years_before_rule_needs_min_years_before_the_candidate(tmp_path):
    # 35 years with a minimum of 30: 2015 is the first year with 30 earlier
    # years on every date, so 2010 to 2014 must be empty even though every
    # date has 35 years in total.
    con = store.connect(tmp_path)
    _make_station(con, tmp_path, "YOUNG", 1985, 2019, trend=0.08, seed=7)
    found = records.run(con, _sel("YOUNG"), min_years_per_date=30)
    balance = next(f for f in found if f.subject == "YOUNG" and "in 2010 to 2019" in f.title)
    ev = balance.evidence
    by_year = {y["year"]: (y["highs"], y["lows"]) for y in ev["by_year"]}
    assert all(by_year[y] == (0, 0) for y in range(2010, 2015))
    assert sum(sum(by_year[y]) for y in range(2015, 2020)) > 0
    assert ev["days_evaluated_in_window"] == {"TMAX": 5 * 365, "TMIN": 5 * 365}
    assert ev["min_years_per_date"] == 30
    decade = next(f for f in found if f.subject == "YOUNG" and f.title == "Record ratio by decade")
    early = [d for d in decade.evidence["by_decade"] if d["decade"] < 2010]
    assert all(d["highs"] == 0 and d["lows"] == 0 for d in early)
    margins = next(f for f in found if f.subject == "YOUNG" and "margins" in f.title)
    assert all(int(r["date"][:4]) >= 2015 for r in margins.evidence["records"])


def test_station_break_inside_the_window_tags_holdout(tmp_path):
    con = store.connect(tmp_path)
    _make_station(con, tmp_path, "STEP", 1960, 2019, trend=0.06, seed=8)
    _make_station(con, tmp_path, "CLEAN", 1960, 2019, trend=0.06, seed=9)
    _add_break(con, "STEP", "TMIN", 2012, -2.04)
    # neither of these may tag: a break in the series' first year is not
    # straddled, and a drift is not a step
    _add_break(con, "CLEAN", "TMAX", 1960, 1.5)
    _add_break(con, "CLEAN", "TMAX", 2000, 1.2, kind="drift")
    found = records.run(con, _sel("STEP", "CLEAN"))
    step = next(f for f in found if f.subject == "STEP" and "in 2010 to 2019" in f.title)
    assert step.holdout == "station-break"
    assert step.p_value is not None
    assert step.detail.startswith(
        "A suspected station change in 2012 (TMIN -2.0 C against its neighbours) lies inside"
    )
    assert step.evidence["breaks"] == [
        {
            "element": "TMIN",
            "break_year": 2012,
            "shift": -2.04,
            "score": -8.2,
            "kind": "step",
            "ref_stations": ["R1", "R2"],
        }
    ]
    clean = next(f for f in found if f.subject == "CLEAN" and "in 2010 to 2019" in f.title)
    assert clean.holdout == "n/a" and "breaks" not in clean.evidence
    regional = _regional(found)
    assert [s["station_id"] for s in regional.evidence["stations"]] == ["CLEAN"]
    assert regional.evidence["excluded"] == [
        {
            "station_id": "STEP",
            "name": "TEST STATION",
            "reason": "station-break",
            "breaks": [{"element": "TMIN", "break_year": 2012, "shift": -2.04}],
        }
    ]
    assert regional.title.startswith("Across 1 station,")
    assert "1 with a suspected step" in regional.detail


def test_closed_station_is_descriptive_and_left_out_of_the_pool(tmp_path):
    con = store.connect(tmp_path)
    _make_station(con, tmp_path, "OLD", 1930, 1994, seed=10)
    _make_station(con, tmp_path, "OPEN", 1960, 2024, trend=0.05, seed=11)
    found = records.run(con, _sel("OLD", "OPEN"))
    old = next(f for f in found if f.subject == "OLD" and "in 1985 to 1994" in f.title)
    assert old.p_value is None and old.q_value is None
    assert old.effect_size is not None and old.holdout == "n/a"
    assert "historical" in old.detail and "Record ratio by decade" in old.detail
    assert "30 years before the area's latest year 2024" in old.detail
    assert old.evidence["area_last_year"] == 2024
    assert old.evidence["window_years"] == [1985, 1994]
    open_ = next(f for f in found if f.subject == "OPEN" and "in 2015 to 2024" in f.title)
    assert open_.p_value is not None and "area_last_year" not in open_.evidence
    regional = _regional(found)
    assert regional is not None and regional.subject == "test area"
    assert regional.title.startswith("Across 1 station, record highs outnumber record lows")
    assert regional.title.endswith("in 2015 to 2024")
    assert regional.holdout == "n/a" and regional.p_value is not None
    ev = regional.evidence
    assert set(ev["season"]) == {"DJF", "MAM", "JJA", "SON"}
    assert sum(s["highs"] for s in ev["season"].values()) == ev["highs"] == open_.evidence["highs"]
    assert sum(s["lows"] for s in ev["season"].values()) == ev["lows"] == open_.evidence["lows"]
    assert ev["excluded"] == [
        {
            "station_id": "OLD",
            "name": "TEST STATION",
            "reason": "closed",
            "window_end": 1994,
            "area_last_year": 2024,
        }
    ]
    assert [s["station_id"] for s in ev["stations"]] == ["OPEN"]
    assert "1 closed" in regional.detail


def test_regional_finding_pools_open_stations(tmp_path):
    con = store.connect(tmp_path)
    _make_station(con, tmp_path, "A", 1960, 2019, trend=0.06, seed=12)
    _make_station(con, tmp_path, "B", 1950, 2019, trend=0.06, seed=13)
    found = records.run(con, _sel("A", "B"))
    regional = found[0]
    assert regional.subject == "test area"
    a = next(f for f in found if f.subject == "A" and "in 2010 to 2019" in f.title)
    b = next(f for f in found if f.subject == "B" and "in 2010 to 2019" in f.title)
    h = a.evidence["highs"] + b.evidence["highs"]
    lo = a.evidence["lows"] + b.evidence["lows"]
    he = a.evidence["high_episodes"] + b.evidence["high_episodes"]
    le = a.evidence["low_episodes"] + b.evidence["low_episodes"]
    assert regional.title == (
        f"Across 2 stations, record highs outnumber record lows {h} to {lo} in 2010 to 2019"
    )
    ev = regional.evidence
    assert (ev["highs"], ev["lows"]) == (h, lo)
    # Day counts are station-days and simply add up; episodes do NOT, because
    # the pooled test merges the stations' record days before splitting them
    # into spells. Summing per-station episodes would treat one regional cold
    # snap as one draw per station.
    assert ev["station_episode_sum"] == {"highs": he, "lows": le}
    assert ev["high_episodes"] <= he and ev["low_episodes"] <= le
    assert ev["high_episodes"] < he  # these two stations do share spells
    assert ev["distinct_days"]["highs"] <= h and ev["distinct_days"]["lows"] <= lo
    assert (
        regional.p_value
        == binomtest(ev["high_episodes"], ev["high_episodes"] + ev["low_episodes"], 0.5).pvalue
    )
    assert regional.effect_size == h / max(lo, 1)
    assert regional.begin_date == dt.date(2010, 1, 1)
    assert regional.end_date == dt.date(2019, 12, 31)
    assert ev["excluded"] == [] and ev["area_last_year"] == 2019
    assert [s["station_id"] for s in ev["stations"]] == ["A", "B"]
    assert ev["stations"][0]["window_years"] == [2010, 2019]
    assert ev["stations"][0]["evaluable_years"] == [2010, 2019]
    assert "Left out" not in regional.detail
    assert len({f.finding_id for f in found}) == len(found) == 7


def test_one_regional_spell_at_two_stations_is_one_draw(tmp_path):
    # The same five-day heat wave at two neighbouring stations: 10 record days
    # and 2 per-station episodes, but one spell. Summing the stations' episodes
    # would call one weather event two independent coin flips.
    con = store.connect(tmp_path)
    for sid, seed in (("N1", 20), ("N2", 21)):
        _make_station(con, tmp_path, sid, 1950, 2019, sigma=0.0, seed=seed)
        con.execute(
            f"UPDATE daily_obs SET value = value + 20 WHERE station_id = '{sid}' "
            "AND element = 'TMAX' AND date BETWEEN DATE '2015-07-10' AND DATE '2015-07-14'"
        )
    found = records.run(con, _sel("N1", "N2"))
    ev = _regional(found).evidence
    assert (ev["highs"], ev["lows"]) == (10, 0)
    assert ev["station_episode_sum"] == {"highs": 2, "lows": 0}
    assert (ev["high_episodes"], ev["low_episodes"]) == (1, 0)
    assert ev["distinct_days"] == {"highs": 5, "lows": 0}
    assert _regional(found).p_value == binomtest(1, 1, 0.5).pvalue
    assert "5 and 0 distinct dates" in _regional(found).detail


def test_partial_window_says_which_years_could_set_records(tmp_path):
    # 33 years with a minimum of 30: only the last three years of a ten-year
    # window can hold a record, so the title's "2017 to 2026" needs saying.
    con = store.connect(tmp_path)
    _make_station(con, tmp_path, "NEWISH", 1994, 2026, trend=0.05, seed=22)
    found = records.run(con, _sel("NEWISH"), min_years_per_date=30)
    balance = next(f for f in found if f.subject == "NEWISH" and "in 2017 to 2026" in f.title)
    ev = balance.evidence
    assert ev["evaluable_years"] == {"TMAX": [2024, 2026], "TMIN": [2024, 2026]}
    assert "only 2024-2026 of this window evaluable" in balance.detail
    assert "fewer than 30 earlier years" in balance.detail
    assert _regional(found).evidence["stations"][0]["evaluable_years"] == [2024, 2026]
    full = next(f for f in found if f.subject == "NEWISH" and "Record ratio" in f.title)
    assert full.detail  # the decade table is unaffected


def test_min_years_per_date_zero_does_not_crash_on_a_one_element_station(tmp_path):
    # argparse accepts --min-years 0 and three Van Buren stations report only
    # one of TMAX/TMIN; _prepare used to take min() of a missing year.
    con = store.connect(tmp_path)
    _make_station(con, tmp_path, "TMAXONLY", 1990, 2019, seed=23)
    con.execute("DELETE FROM daily_obs WHERE station_id = 'TMAXONLY' AND element = 'TMIN'")
    _make_station(con, tmp_path, "BOTH", 1990, 2019, trend=0.05, seed=24)
    found = records.run(con, _sel("TMAXONLY", "BOTH"), min_years_per_date=0)
    assert [f.subject for f in found if "outnumber" in f.title or "balanced" in f.title] == [
        "test area",
        "BOTH",
    ]
    assert _regional(found).evidence["excluded"] == [
        {
            "station_id": "TMAXONLY",
            "name": "TEST STATION",
            "reason": "too short",
            "element": "TMIN",
            "years": 0,
            "required": 0,
        }
    ]


def test_a_short_recent_station_does_not_close_the_long_ones(tmp_path):
    # 'Closed' is relative to the stations actually evaluated. If a five-year
    # station opening in 2022 could set the area's latest year, the area's only
    # long record would go untested and the pool would be empty.
    con = store.connect(tmp_path)
    _make_station(con, tmp_path, "LONG", 1930, 2019, trend=0.05, seed=28)
    _make_station(con, tmp_path, "BRIEF", 2022, 2026, seed=29)
    found = records.run(con, _sel("LONG", "BRIEF"))
    long_ = next(f for f in found if f.subject == "LONG" and "in 2010 to 2019" in f.title)
    assert long_.p_value is not None and "historical" not in long_.detail
    regional = _regional(found)
    assert regional.evidence["area_last_year"] == 2019
    assert [s["station_id"] for s in regional.evidence["stations"]] == ["LONG"]
    assert [e["reason"] for e in regional.evidence["excluded"]] == ["too short"]


def test_excluded_list_survives_when_no_station_qualifies(tmp_path):
    # Every long station carries a step and the rest are too short: without a
    # regional row the 'excluded' list -- the only record of what the scan
    # dropped -- would be emitted nowhere.
    con = store.connect(tmp_path)
    _make_station(con, tmp_path, "B1", 1960, 2019, trend=0.06, seed=25)
    _make_station(con, tmp_path, "B2", 1960, 2019, trend=0.06, seed=26)
    _make_station(con, tmp_path, "TINY", 2010, 2019, seed=27)
    _add_break(con, "B1", "TMIN", 2012, -2.0)
    _add_break(con, "B2", "TMIN", 2012, -2.0)
    found = records.run(con, _sel("B1", "B2", "TINY"))
    regional = _regional(found)
    assert regional is not None and regional.p_value is None
    assert regional.title == "No station qualifies for a regional record balance"
    assert {e["station_id"] for e in regional.evidence["excluded"]} == {"B1", "B2", "TINY"}
    assert "2 with a suspected step" in regional.detail and "1 too short" in regional.detail
    assert regional.evidence["stations"] == []
    # and when nothing at all is long enough there are still no station rows
    only_short = records.run(con, _sel("TINY"))
    assert [f.subject for f in only_short] == ["test area"]
    assert only_short[0].evidence["excluded"][0]["station_id"] == "TINY"


def test_a_pool_that_set_no_record_still_reports_itself(tmp_path):
    # Noiseless and trendless: every calendar day repeats its value, so nothing
    # ever beats anything and there is no balance finding to pool.
    con = store.connect(tmp_path)
    _make_station(con, tmp_path, "FROZEN", 1950, 2019, sigma=0.0, seed=30)
    found = records.run(con, _sel("FROZEN"))
    regional = _regional(found)
    assert regional.title == "No record was set across 1 station in 2010 to 2019"
    assert regional.p_value is None and regional.effect_size is None
    assert regional.evidence["stations"] == [
        {"station_id": "FROZEN", "name": "TEST STATION", "highs": 0, "lows": 0}
    ]
    assert not any("outnumber" in f.title or "balanced" in f.title for f in found)


def test_short_station_is_excluded_and_reported(tmp_path):
    con = store.connect(tmp_path)
    _make_station(con, tmp_path, "LONG", 1960, 2019, seed=2)
    _make_station(con, tmp_path, "SHORT", 2000, 2019, seed=3)
    found = records.run(con, _sel("SHORT", "LONG"))
    assert found and all(f.subject in ("LONG", "test area") for f in found)
    assert not any("skipped" in f.evidence for f in found)
    excluded = _regional(found).evidence["excluded"]
    assert excluded == [
        {
            "station_id": "SHORT",
            "name": "TEST STATION",
            "reason": "too short",
            "element": "TMAX",
            "years": 20,
            "required": 50,
        }
    ]


def test_stationary_series_is_balanced_or_not_significant(tmp_path):
    con = store.connect(tmp_path)
    _make_station(con, tmp_path, "FLAT", 1950, 2019, seed=4)
    found = records.run(con, _sel("FLAT"), recent_years=20)
    balance = next(f for f in found if f.subject == "FLAT" and "in 2000 to 2019" in f.title)
    assert balance.begin_date == dt.date(2000, 1, 1)
    assert balance.p_value is not None and balance.p_value > 0.05
    assert _regional(found).p_value > 0.05
    # Which half of the name this fixture actually takes: the counts differ by
    # more than BALANCED_FRACTION of the larger, so the headline names a
    # direction, and it is the coin test that declines to call it. Asserting
    # only p > 0.05 left the word itself free to be anything.
    ev = balance.evidence
    assert "outnumber" in balance.title and "balanced" not in balance.title
    assert abs(ev["highs"] - ev["lows"]) > records.BALANCED_FRACTION * max(ev["highs"], ev["lows"])


def test_balance_word_is_pinned_at_the_boundary(tmp_path):
    # BALANCED_FRACTION alone decides whether the headline reads 'outnumber' or
    # 'balanced'; nothing else in the finding moves with it, so only the word
    # can pin it. Two noiseless stations with planted records straddle the
    # boundary from both sides: 10 to 9 is a gap of exactly 10 percent of the
    # larger (balanced, the comparison is inclusive) and 10 to 8 is 20 percent
    # (outnumber). Together they fail for any constant below 0.10 or at or
    # above 0.20.
    con = store.connect(tmp_path)
    _make_station(con, tmp_path, "EDGE", 1950, 2019, sigma=0.0, seed=40)
    _plant_records(con, "EDGE", highs=10, lows=9)
    _make_station(con, tmp_path, "OVER", 1950, 2019, sigma=0.0, seed=41)
    _plant_records(con, "OVER", highs=10, lows=8)

    edge = records.run(con, _sel("EDGE"))
    station = next(f for f in edge if f.subject == "EDGE" and "in 2010 to 2019" in f.title)
    assert (station.evidence["highs"], station.evidence["lows"]) == (10, 9)
    assert station.title == "Record highs and lows are balanced 10 to 9 in 2010 to 2019"
    assert _regional(edge).title == (
        "Across 1 station, record highs and lows are balanced 10 to 9 in 2010 to 2019"
    )

    over = records.run(con, _sel("OVER"))
    station = next(f for f in over if f.subject == "OVER" and "in 2010 to 2019" in f.title)
    assert (station.evidence["highs"], station.evidence["lows"]) == (10, 8)
    assert station.title == "Record highs outnumber record lows 10 to 8 in 2010 to 2019"
    assert _regional(over).title == (
        "Across 1 station, record highs outnumber record lows 10 to 8 in 2010 to 2019"
    )


def test_balance_boundary_is_inclusive_and_the_fraction_is_pinned_to_two_places():
    # The fixture pair above bounds the constant into [0.10, 0.20); these
    # narrow it to [0.100, 0.101) and pin the comparison as <=, not <.
    balanced, outnumber = "are balanced", "outnumber"
    assert balanced in records._balance(10, 9)  # gap is exactly 0.1 * 10
    assert outnumber in records._balance(10, 8)
    assert balanced in records._balance(100, 90)
    assert outnumber in records._balance(100, 89)
    assert balanced in records._balance(1000, 900)
    assert outnumber in records._balance(1000, 899)
    # direction, and the degenerate cases
    assert records._balance(6, 16) == "record lows outnumber record highs 16 to 6"
    assert balanced in records._balance(0, 0)
    assert outnumber in records._balance(5, 0)


def test_the_fraction_is_of_the_larger_count_from_either_side():
    # METHOD says 'at most 10 percent of the LARGER', so the rule has to be
    # symmetric: mirroring H and L must mirror the word and nothing else. The
    # cases above all have highs in the lead, which leaves the denominator free
    # to be H rather than max(H, L) -- and reading it off H alone makes the low
    # side of the rule tighter, retitling a 9-to-10 station 'record lows
    # outnumber record highs'. One of the 38 'balanced' findings on file today
    # sits inside that band.
    balanced, outnumber = "are balanced", "outnumber"
    assert balanced in records._balance(9, 10)  # gap is exactly 0.1 * 10, not of 9
    assert outnumber in records._balance(8, 10)
    assert balanced in records._balance(90, 100)
    assert outnumber in records._balance(89, 100)
    for h, low in ((10, 9), (10, 8), (100, 90), (100, 89), (7, 3), (16, 6), (0, 0)):
        assert (balanced in records._balance(h, low)) == (balanced in records._balance(low, h))


def test_method_states_the_balance_rule_the_code_uses():
    # METHOD is rendered verbatim into the report, so the published rule has to
    # follow the constant rather than repeat a number that has since moved.
    flat = " ".join(records.METHOD.split())
    percent = round(records.BALANCED_FRACTION * 100)
    assert f"differ by at most {percent} percent of the larger" in flat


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
    assert len(found) == 4 and len(set(ids)) == 4
    assert _regional(found).title.startswith("Across 1 station,")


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
    balance = next(f for f in found if f.subject == "CUT" and "in 1981 to 1990" in f.title)
    # the only station: its own window end is the area's latest year, so it is
    # tested, not historical
    assert balance.p_value is not None
    ev = balance.evidence
    assert ev["window_years"] == [1981, 1990]
    assert ev["element_years"] == {"TMAX": [1940, 2019], "TMIN": [1940, 1990]}
    assert ev["series_years"] == [1940, 2019]
    assert [y["year"] for y in ev["by_year"]] == list(range(1981, 1991))
    assert ev["days_evaluated_in_window"]["TMAX"] > 0
    assert ev["days_evaluated_in_window"]["TMIN"] > 0
    assert balance.begin_date == dt.date(1981, 1, 1)
    assert balance.end_date == dt.date(1990, 12, 31)
    assert "in 1981-1990" in balance.detail and "1940-2019" in balance.detail
    margins = next(f for f in found if f.title.startswith("Largest record margins"))
    assert all(1981 <= int(r["date"][:4]) <= 1990 for r in margins.evidence["records"])
    # the decade table still spans the whole series
    decade = next(f for f in found if f.title == "Record ratio by decade")
    assert [d["decade"] for d in decade.evidence["by_decade"]] == list(range(1940, 2020, 10))
