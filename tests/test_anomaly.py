"""anomaly detector, offline on synthetic data."""

from __future__ import annotations

import datetime as dt
import math
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from wxledger import anomaly, store
from wxledger.series import with_doy

OBS_COLUMNS = ("station_id", "date", "element", "value", "unit")


def _make_station(
    con,
    tmp_path,
    station_id,
    first_year,
    last_year,
    *,
    spike=None,
    sigma=1.5,
    seed=0,
):
    """Sinusoidal annual cycle plus Gaussian noise for TMAX/TMIN, a zero-heavy
    exponential for PRCP, and an optional +10 degC TMAX spike on one date.
    Loaded through a CSV: DuckDB's polars bridge needs pyarrow and executemany
    is far too slow for 60k rows."""
    rng = np.random.default_rng(seed)
    dates = pl.date_range(dt.date(first_year, 1, 1), dt.date(last_year, 12, 31), "1d", eager=True)
    n = dates.len()
    doy = dates.dt.ordinal_day().to_numpy().astype(float)
    cycle = 12.0 * np.sin(2 * np.pi * (doy - 110) / 365.25)
    tmax = 22.0 + cycle + rng.normal(0, sigma, n)
    tmin = 10.0 + cycle + rng.normal(0, sigma, n)
    prcp = np.where(rng.random(n) < 0.3, rng.exponential(8.0, n), 0.0)
    if spike is not None:
        tmax[(dates == spike).to_numpy()] += 10.0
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


def _by_title(found, subject):
    return {f.title: f for f in found if f.subject == subject}


def test_rolling_series_needs_a_complete_window():
    dates = pl.date_range(dt.date(2000, 1, 1), dt.date(2000, 1, 20), "1d", eager=True)
    df = pl.DataFrame({"date": dates, "value": [float(i) for i in range(1, 21)]}).filter(
        pl.col("date") != dt.date(2000, 1, 10)
    )
    out = anomaly.rolling_series(df, 7)
    ends = out["date"].to_list()
    # windows ending 7..9 are complete; any window covering Jan 10 (ends 10..16) is gone
    assert ends[:3] == [dt.date(2000, 1, 7), dt.date(2000, 1, 8), dt.date(2000, 1, 9)]
    assert all(e < dt.date(2000, 1, 10) or e > dt.date(2000, 1, 16) for e in ends)
    assert out.filter(pl.col("date") == dt.date(2000, 1, 7))["value"][0] == 4.0
    assert anomaly.rolling_series(df, 1).equals(df.select("date", "value"))
    # the result is in calendar order whatever order the input (or the join) had
    assert out["date"].is_sorted()
    shuffled = df.sample(fraction=1.0, shuffle=True, seed=1)
    assert anomaly.rolling_series(shuffled, 7).equals(out)


def test_climatology_pool_is_circular_and_counts_years():
    # 40 years of zeros except doy 365 = 100. doy 1's pool must reach across the
    # year boundary and see those values; doy 180's pool must not.
    years = range(1980, 2020)
    dates = [dt.date(y, m, d) for y in years for (m, d) in ((1, 1), (6, 29), (12, 31))]
    df = with_doy(pl.DataFrame({"date": dates, "value": [0.0] * len(dates)}))
    df = df.with_columns(
        pl.when(pl.col("doy") == 365).then(100.0).otherwise(pl.col("value")).alias("value")
    )
    clim = anomaly.climatology(df, window_days=15, min_years=30)
    # doy 1 pool: 40 zeros (doy 1) + 40 hundreds (doy 365); the value 0 is the pool
    # minimum (40 values <= 0 -> rp_low = 40/40) and every value is >= 0 (rp_high = 40/80).
    jan1 = clim.filter(pl.col("doy") == 1).row(0, named=True)
    assert jan1["years_in_pool"] == 40 and jan1["pool_size"] == 80
    assert jan1["clim_mean"] == 50.0 and jan1["anomaly"] == -50.0
    assert jan1["rp_low"] == 1.0 and jan1["rp_high"] == 0.5
    assert jan1["z"] < 0
    dec31 = clim.filter(pl.col("doy") == 365).row(0, named=True)
    assert dec31["rp_high"] == 1.0 and dec31["rp_low"] == 0.5
    mid = clim.filter(pl.col("doy") == 180).row(0, named=True)
    assert mid["pool_size"] == 40 and mid["clim_mean"] == 0.0
    assert mid["z"] is None and mid["ratio"] is None and mid["rp_high"] == 1.0
    # too few years -> dropped
    assert anomaly.climatology(df, window_days=15, min_years=41).height == 0
    # a single-value pool has no std: z is null, not NaN (NaN > 0 is True in polars)
    one = with_doy(pl.DataFrame({"date": [dt.date(2000, 1, 1)], "value": [1.0]}))
    single = anomaly.climatology(one, window_days=0, min_years=1)
    assert single.height == 1 and single["z"].to_list() == [None]


def test_spike_is_top_warm_day_with_return_period_of_record_length(tmp_path):
    con = store.connect(tmp_path)
    spike = dt.date(1995, 7, 15)
    _make_station(con, tmp_path, "SPIKE", 1960, 2019, spike=spike, seed=1)
    found = anomaly.run(con, _sel("SPIKE"))
    by_title = _by_title(found, "SPIKE")
    f = by_title["Most extreme warm days (TMAX)"]
    top = f.evidence["events"][0]
    assert top["end_date"] == spike.isoformat() and top["begin_date"] == spike.isoformat()
    assert f.begin_date == spike and f.end_date == spike
    assert f.evidence["years_in_pool"] == 60
    assert top["return_period_years"] == 60 and f.return_period_years == 60
    assert top["anomaly"] > 6 and top["z"] > 4
    assert f.p_value is None and f.holdout == "n/a"
    assert "capped at Y = 60 years" in f.detail
    # the spike leaks into the 7-day mean too, and the window ends within a week of it
    top7 = by_title["Most extreme warm 7-day spells (TMAX)"].evidence["events"][0]
    assert spike <= dt.date.fromisoformat(top7["end_date"]) <= spike + dt.timedelta(days=6)


def test_top_events_do_not_overlap(tmp_path):
    con = store.connect(tmp_path)
    _make_station(con, tmp_path, "S", 1960, 2019, seed=2)
    found = anomaly.run(con, _sel("S"), top_n=5)
    for f in found:
        if f.title == "Data coverage":
            continue
        k = f.evidence["k_days"]
        ends = [dt.date.fromisoformat(e["end_date"]) for e in f.evidence["events"]]
        assert len(ends) == 5
        for i, a in enumerate(ends):
            for b in ends[i + 1 :]:
                assert abs((a - b).days) > k
        rps = [e["return_period_years"] for e in f.evidence["events"]]
        assert f.return_period_years == rps[0] and all(1 <= r <= 60 for r in rps)
        assert f.begin_date == f.end_date - dt.timedelta(days=k - 1)


def test_titles_and_directions_per_element(tmp_path):
    con = store.connect(tmp_path)
    _make_station(con, tmp_path, "S", 1960, 2019, seed=3)
    titles = set(_by_title(anomaly.run(con, _sel("S")), "S"))
    expected = {"Data coverage"}
    for el in ("TMAX", "TMIN"):
        for adj in ("warm", "cold"):
            expected |= {
                f"Most extreme {adj} days ({el})",
                f"Most extreme {adj} 7-day spells ({el})",
                f"Most extreme {adj} 30-day spells ({el})",
            }
    expected |= {
        "Wettest days (PRCP)",
        "Wettest 7-day windows (PRCP)",
        "Wettest 30-day windows (PRCP)",
        "Driest 30-day windows (PRCP)",
    }
    assert titles == expected
    found = _by_title(anomaly.run(con, _sel("S")), "S")
    wet = found["Wettest days (PRCP)"]
    ev = wet.evidence["events"][0]
    assert "z" not in ev and ev["ratio"] > 1 and ev["window_total_mm"] == ev["value"]
    assert wet.evidence["ranked_by"] == "rp_high"
    assert "z" in found["Most extreme cold days (TMIN)"].evidence["events"][0]
    dry = found["Driest 30-day windows (PRCP)"]
    assert dry.evidence["ranked_by"] == "rp_low"
    assert dry.evidence["events"][0]["value"] < dry.evidence["events"][0]["climatology_mean"]
    top_dry = dry.evidence["events"][0]
    # value is rounded to 3 decimals before the reader sees it; the total is 30x that
    assert top_dry["window_total_mm"] == pytest.approx(top_dry["value"] * 30, abs=0.02)


def test_short_station_gets_only_coverage(tmp_path):
    con = store.connect(tmp_path)
    _make_station(con, tmp_path, "SHORT", 2000, 2019, seed=4)
    found = anomaly.run(con, _sel("SHORT"))
    assert [f.title for f in found] == ["Data coverage"]
    cov = found[0]
    assert cov.begin_date == dt.date(2000, 1, 1) and cov.end_date == dt.date(2019, 12, 31)
    tmax = cov.evidence["elements"]["TMAX"]
    assert tmax["first_date"] == "2000-01-01" and tmax["last_date"] == "2019-12-31"
    assert tmax["years_with_data"] == 20 and tmax["complete_years"] == 20
    assert tmax["days"] == (dt.date(2019, 12, 31) - dt.date(2000, 1, 1)).days + 1
    assert cov.evidence["station"]["first_year"] == 2000


def test_coverage_counts_incomplete_years(tmp_path):
    con = store.connect(tmp_path)
    _make_station(con, tmp_path, "GAPPY", 2000, 2019, seed=5)
    con.execute(
        "DELETE FROM daily_obs WHERE station_id = 'GAPPY' AND element = 'PRCP' "
        "AND date BETWEEN DATE '2005-03-01' AND DATE '2005-03-10'"
    )
    cov = anomaly.run(con, _sel("GAPPY"))[0]
    assert cov.evidence["elements"]["PRCP"]["complete_years"] == 19
    assert cov.evidence["elements"]["PRCP"]["years_with_data"] == 20
    assert cov.evidence["elements"]["TMAX"]["complete_years"] == 20


def test_unknown_station_yields_empty_coverage(tmp_path):
    con = store.connect(tmp_path)
    found = anomaly.run(con, _sel("NOPE"))
    assert [f.title for f in found] == ["Data coverage"]
    assert found[0].begin_date is None
    assert found[0].evidence["elements"]["PRCP"]["days"] == 0


def test_nan_observation_does_not_poison_the_climatology(tmp_path):
    # One NaN row in daily_obs (value is NOT NULL, so NaN is the one bad value
    # that can get in) used to make the pool mean NaN for 31 days of the year
    # and float to the top of the ranking. It must simply be absent.
    con = store.connect(tmp_path)
    spike = dt.date(1995, 7, 15)
    _make_station(con, tmp_path, "NAN", 1960, 2019, spike=spike, seed=7)
    con.execute(
        "DELETE FROM daily_obs WHERE station_id = 'NAN' AND element = 'TMAX' "
        "AND date = DATE '1990-06-01'"
    )
    con.execute(
        "INSERT INTO daily_obs VALUES ('NAN', DATE '1990-06-01', 'TMAX', 'NaN'::DOUBLE, "
        "'degC', NULL, NULL)"
    )
    found = _by_title(anomaly.run(con, _sel("NAN")), "NAN")
    cov = found["Data coverage"].evidence["elements"]["TMAX"]
    assert cov["days"] == (dt.date(2019, 12, 31) - dt.date(1960, 1, 1)).days
    for title, f in found.items():
        if title == "Data coverage":
            continue
        for e in f.evidence["events"]:
            for key in ("value", "climatology_mean", "anomaly", "return_period_years"):
                assert math.isfinite(e[key]), (title, key, e)
            if "z" in e:
                assert e["z"] is not None and math.isfinite(e["z"]), (title, e)
    top = found["Most extreme warm days (TMAX)"].evidence["events"][0]
    assert top["end_date"] == spike.isoformat()


def test_duplicate_station_ids_do_not_duplicate_findings(tmp_path):
    con = store.connect(tmp_path)
    _make_station(con, tmp_path, "S", 1960, 2019, seed=8)
    found = anomaly.run(con, _sel("S", "S"))
    ids = [f.finding_id for f in found]
    assert len(ids) == len(set(ids))
    assert sum(f.title == "Data coverage" for f in found) == 1
