"""anomaly detector, offline on synthetic data."""

from __future__ import annotations

import datetime as dt
import json
import math
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from wxledger import anomaly, store
from wxledger.series import with_doy

OBS_COLUMNS = ("station_id", "date", "element", "value", "unit")


WEATHER_EPOCH = dt.date(1900, 1, 1)
WEATHER_DAYS = (dt.date(2030, 12, 31) - WEATHER_EPOCH).days + 1


def _shared_weather(weather_seed, sigma):
    """One noise series per element keyed by date, so stations built with the
    same weather_seed move together the way real neighbours do. Independent
    noise per station would hand the neighbour screen chance gaps of 5 C."""
    rng = np.random.default_rng(weather_seed)
    return {el: rng.normal(0, sigma, WEATHER_DAYS) for el in ("TMAX", "TMIN")}


def _make_station(
    con,
    tmp_path,
    station_id,
    first_year,
    last_year,
    *,
    spike=None,
    bumps=None,
    overrides=None,
    sigma=1.5,
    seed=0,
    weather_seed=None,
    local_sigma=0.5,
):
    """Sinusoidal annual cycle plus Gaussian noise for TMAX/TMIN, a zero-heavy
    exponential for PRCP. spike adds +10 degC to TMAX on one date; bumps maps
    (element, date) to a delta added to the generated value; overrides maps
    (element, date) to an absolute value. With weather_seed the temperature
    noise is the shared series for that seed plus local_sigma of station noise.
    Loaded through a CSV: DuckDB's polars bridge needs pyarrow and executemany
    is far too slow for 60k rows."""
    rng = np.random.default_rng(seed)
    dates = pl.date_range(dt.date(first_year, 1, 1), dt.date(last_year, 12, 31), "1d", eager=True)
    n = dates.len()
    doy = dates.dt.ordinal_day().to_numpy().astype(float)
    cycle = 12.0 * np.sin(2 * np.pi * (doy - 110) / 365.25)
    if weather_seed is None:
        noise = {el: rng.normal(0, sigma, n) for el in ("TMAX", "TMIN")}
    else:
        shared = _shared_weather(weather_seed, sigma)
        offset = (dt.date(first_year, 1, 1) - WEATHER_EPOCH).days
        noise = {
            el: shared[el][offset : offset + n] + rng.normal(0, local_sigma, n)
            for el in ("TMAX", "TMIN")
        }
    values = {
        "TMAX": 22.0 + cycle + noise["TMAX"],
        "TMIN": 10.0 + cycle + noise["TMIN"],
        "PRCP": np.where(rng.random(n) < 0.3, rng.exponential(8.0, n), 0.0),
    }
    if spike is not None:
        values["TMAX"][(dates == spike).to_numpy()] += 10.0
    for (element, day), delta in (bumps or {}).items():
        values[element][(dates == day).to_numpy()] += delta
    for (element, day), value in (overrides or {}).items():
        values[element][(dates == day).to_numpy()] = value
    units = {"TMAX": "degC", "TMIN": "degC", "PRCP": "mm"}
    frames = [
        pl.DataFrame({"date": dates, "value": values[element]}).with_columns(
            pl.lit(station_id).alias("station_id"),
            pl.lit(element).alias("element"),
            pl.lit(units[element]).alias("unit"),
        )
        for element in ("TMAX", "TMIN", "PRCP")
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
        [station_id, 35.3333, -94.3653, 134.0, "AR", f"{station_id} TEST", None, None, None],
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


def _days(first, last):
    d = first
    while d <= last:
        yield d
        d += dt.timedelta(days=1)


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


def test_climatology_counts_distinct_years_not_rows():
    # 40 years of zeros on Jan 1, Jun 29, Dec 30 and Dec 31, except: 2000 has
    # 100 on BOTH Dec 30 and Dec 31 (one episode, two rows) and 2010 has 50 on
    # Dec 31. Jan 1's pool must reach across the year boundary and see them;
    # Jun 29's must not.
    years = range(1980, 2020)
    dates = [dt.date(y, m, d) for y in years for (m, d) in ((1, 1), (6, 29), (12, 30), (12, 31))]
    df = with_doy(pl.DataFrame({"date": dates, "value": [0.0] * len(dates)}))
    df = df.with_columns(
        pl.when((pl.col("year") == 2000) & (pl.col("doy") >= 364))
        .then(100.0)
        .when((pl.col("year") == 2010) & (pl.col("doy") == 365))
        .then(50.0)
        .otherwise(pl.col("value"))
        .alias("value")
    )
    clim = anomaly.climatology(df, window_days=15, min_years=30)
    top = clim.filter((pl.col("year") == 2000) & (pl.col("doy") == 365)).row(0, named=True)
    # two rows of 100 in one year: one distinct year -> the record scores Y, not Y/2
    assert top["years_in_pool"] == 40 and top["rp_high"] == 40.0 and top["rp_low"] == 1.0
    second = clim.filter((pl.col("year") == 2010) & (pl.col("doy") == 365)).row(0, named=True)
    assert second["rp_high"] == 20.0  # years with a value >= 50: 2000 and 2010
    jan1 = clim.filter((pl.col("doy") == 1) & (pl.col("year") == 1990)).row(0, named=True)
    assert jan1["pool_size"] == 120 and jan1["years_in_pool"] == 40  # circular pool
    assert jan1["clim_mean"] == pytest.approx(250 / 120)
    assert jan1["rp_low"] == 1.0 and jan1["rp_high"] == 1.0  # every year reaches 0
    assert jan1["z"] < 0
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
    f = by_title["Largest warm anomalies (TMAX)"]
    top = f.evidence["events"][0]
    assert top["end_date"] == spike.isoformat() and top["begin_date"] == spike.isoformat()
    assert f.begin_date == spike and f.end_date == spike
    assert f.evidence["years_in_pool"] == 60
    assert top["return_period_years"] == 60 and f.return_period_years == 60
    assert top["anomaly"] > 6 and top["z"] > 4
    assert f.p_value is None and f.holdout == "n/a"
    # detail is one line about the lead; the method lives in METHOD, once
    assert "Y = 60 years" in f.detail and "\n" not in f.detail
    assert "Pool" in anomaly.METHOD and "distinct years" in anomaly.METHOD
    assert f.evidence["name"] == "SPIKE TEST" and "station" not in f.evidence
    assert f.evidence["breaks"] == [] and f.evidence["screened_out"] == []
    # the hottest day by value is the spike as well
    assert f.evidence["absolute"][0]["date"] == spike.isoformat()
    # the spike leaks into the 7-day mean too, and the window ends within a week of it
    top7 = by_title["Largest warm anomalies, 7-day means (TMAX)"].evidence["events"][0]
    assert spike <= dt.date.fromisoformat(top7["end_date"]) <= spike + dt.timedelta(days=6)


def _suppressed(dates, *, k, top_n=5):
    frame = pl.DataFrame({"date": pl.Series(dates, dtype=pl.Date)})
    return anomaly._suppress(frame, k=k, top_n=top_n)["date"].to_list()


def test_suppress_drops_a_day_exactly_k_away_and_keeps_one_further():
    # The boundary the seeded fixtures never reach. `> k` means a day exactly k
    # away belongs to the event already taken; `>= k` would let the second day
    # of one spell take a second slot, which is the whole point of the rule.
    far = dt.date(2021, 1, 17)
    for k in (1, 7, 30):
        lead = dt.date(2020, 7, 1)
        assert _suppressed([lead, lead + dt.timedelta(days=k), far], k=k) == [lead, far]
        assert _suppressed([lead, lead + dt.timedelta(days=k + 1), far], k=k) == [
            lead,
            lead + dt.timedelta(days=k + 1),
            far,
        ]
        # a day before the lead is as close as one after it
        assert _suppressed([lead, lead - dt.timedelta(days=k), far], k=k) == [lead, far]


def test_suppress_at_k_one_still_thins_a_consecutive_run():
    # At k = 1 a `>=` comparison is not a nudge: every pair of distinct days is
    # at least 1 apart, so suppression would become a no-op and one heat wave
    # would fill all five slots with consecutive dates.
    run = [dt.date(2020, 7, 1) + dt.timedelta(days=i) for i in range(6)]
    assert _suppressed(run, k=1) == [run[0], run[2], run[4]]
    assert len(_suppressed(run, k=1)) < 5


def test_suppress_compares_against_every_taken_day_not_just_the_last():
    lead = dt.date(2020, 7, 1)
    dates = [lead, lead + dt.timedelta(days=10), lead + dt.timedelta(days=2)]
    assert _suppressed(dates, k=4) == dates[:2]  # +2 is near the lead, not the last taken


def test_suppress_stops_at_top_n_and_passes_an_empty_frame_through():
    dates = [dt.date(2020, 1, 1) + dt.timedelta(days=30 * i) for i in range(9)]
    assert _suppressed(dates, k=1, top_n=5) == dates[:5]
    empty = pl.DataFrame({"date": pl.Series([], dtype=pl.Date)})
    assert anomaly._suppress(empty, k=1, top_n=5).height == 0


def test_one_spell_cannot_fill_the_ranked_or_the_absolute_list(tmp_path):
    # Six consecutive days at 45 C: the six hottest days and the six largest
    # warm anomalies in the record, all one episode. Both lists must take
    # every other day of it (three slots) and fill the rest from elsewhere.
    con = store.connect(tmp_path)
    spell = [dt.date(1995, 7, 10) + dt.timedelta(days=i) for i in range(6)]
    _make_station(
        con,
        tmp_path,
        "WAVE",
        1960,
        2019,
        overrides={("TMAX", d): 45.0 for d in spell},
        seed=11,
    )
    f = _by_title(anomaly.run(con, _sel("WAVE"), top_n=5), "WAVE")["Largest warm anomalies (TMAX)"]

    ranked = [dt.date.fromisoformat(e["end_date"]) for e in f.evidence["events"]]
    absolute = [dt.date.fromisoformat(a["date"]) for a in f.evidence["absolute"]]
    for taken in (ranked, absolute):
        assert len(taken) == 5
        assert sorted(d for d in taken if d in spell) == [spell[0], spell[2], spell[4]]
        for i, a in enumerate(taken):
            for b in taken[i + 1 :]:
                assert abs((a - b).days) > 1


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
        # The order is the distinct-year count, which every row carries; on one
        # station with a full record every pool has the same Y, so the printed
        # return period happens to fall as well. On real pools it does not, and
        # years_reaching is the key a renderer must sort or label by.
        reaching = [e["years_reaching"] for e in f.evidence["events"]]
        assert reaching == sorted(reaching)
        assert all(
            e["return_period_years"]
            == pytest.approx(e["years_in_pool"] / e["years_reaching"], abs=0.01)
            for e in f.evidence["events"]
        )
        assert rps == sorted(rps, reverse=True)
        assert f.begin_date == f.end_date - dt.timedelta(days=k - 1)
        if k == 1:
            dates = [dt.date.fromisoformat(e["date"]) for e in f.evidence["absolute"]]
            assert len(dates) == 5 and len(set(dates)) == 5
            # the absolute list is suppressed at k = 1 too, so distinct is not
            # enough: consecutive days of one spell must not take two slots
            for i, a in enumerate(dates):
                for b in dates[i + 1 :]:
                    assert abs((a - b).days) > 1


def test_titles_and_directions_per_element(tmp_path):
    con = store.connect(tmp_path)
    _make_station(con, tmp_path, "S", 1960, 2019, seed=3)
    found = _by_title(anomaly.run(con, _sel("S")), "S")
    expected = {"Data coverage"}
    for el in ("TMAX", "TMIN"):
        for adj in ("warm", "cold"):
            expected |= {
                f"Largest {adj} anomalies ({el})",
                f"Largest {adj} anomalies, 7-day means ({el})",
                f"Largest {adj} anomalies, 30-day means ({el})",
            }
    expected |= {
        "Wettest days (PRCP)",
        "Wettest 7-day windows (PRCP)",
        "Wettest 30-day windows (PRCP)",
        "Driest 30-day windows (PRCP)",
    }
    assert set(found) == expected
    wet = found["Wettest days (PRCP)"]
    ev = wet.evidence["events"][0]
    assert "z" not in ev and ev["ratio"] > 1 and ev["window_total_mm"] == ev["value"]
    assert wet.evidence["ranked_by"] == ["years_reaching", "value"]
    assert "screened_out" not in wet.evidence and "neighbours" not in ev
    assert wet.evidence["absolute"][0]["value"] == ev["value"]
    cold = found["Largest cold anomalies (TMIN)"]
    assert "z" in cold.evidence["events"][0]
    assert cold.evidence["ranked_by"] == ["years_reaching", "|anomaly|"]
    assert cold.evidence["absolute_by"] == "lowest value"
    values = [a["value"] for a in cold.evidence["absolute"]]
    assert values == sorted(values)
    hot = found["Largest warm anomalies (TMAX)"]
    values = [a["value"] for a in hot.evidence["absolute"]]
    assert values == sorted(values, reverse=True)
    assert "absolute" not in found["Largest warm anomalies, 7-day means (TMAX)"].evidence
    dry = found["Driest 30-day windows (PRCP)"]
    assert dry.evidence["ranked_by"] == ["years_reaching", "value"]
    top_dry = dry.evidence["events"][0]
    assert top_dry["value"] < top_dry["climatology_mean"]
    # value is rounded to 2 decimals before the reader sees it; the total is 30x that
    assert top_dry["window_total_mm"] == pytest.approx(top_dry["value"] * 30, abs=0.2)


def test_short_station_gets_only_coverage(tmp_path):
    con = store.connect(tmp_path)
    _make_station(con, tmp_path, "SHORT", 2000, 2019, seed=4)
    found = anomaly.run(con, _sel("SHORT"))
    assert [f.title for f in found] == ["Data coverage"]
    cov = found[0]
    assert cov.begin_date == dt.date(2000, 1, 1) and cov.end_date == dt.date(2019, 12, 31)
    tmax = cov.evidence["elements"]["TMAX"]
    assert tmax == {
        "first_date": "2000-01-01",
        "last_date": "2019-12-31",
        "years_with_data": 20,
        "complete_years": 20,
    }
    assert cov.evidence["name"] == "SHORT TEST" and cov.evidence["breaks"] == []
    assert "station" not in cov.evidence
    assert "TMAX 2000-01-01..2019-12-31 (20 complete years)" in cov.detail
    assert "no suspected breaks" in cov.detail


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
    assert found[0].evidence["elements"]["PRCP"]["complete_years"] == 0
    assert found[0].evidence["elements"]["PRCP"]["first_date"] is None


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
    assert found["Data coverage"].evidence["elements"]["TMAX"]["complete_years"] == 60
    for title, f in found.items():
        if title == "Data coverage":
            continue
        for e in f.evidence["events"]:
            for key in ("value", "climatology_mean", "anomaly", "return_period_years"):
                assert math.isfinite(e[key]), (title, key, e)
            if "z" in e:
                assert e["z"] is not None and math.isfinite(e["z"]), (title, e)
    top = found["Largest warm anomalies (TMAX)"].evidence["events"][0]
    assert top["end_date"] == spike.isoformat()


def test_duplicate_station_ids_do_not_duplicate_findings(tmp_path):
    con = store.connect(tmp_path)
    _make_station(con, tmp_path, "S", 1960, 2019, seed=8)
    found = anomaly.run(con, _sel("S", "S"))
    ids = [f.finding_id for f in found]
    assert len(ids) == len(set(ids))
    assert sum(f.title == "Data coverage" for f in found) == 1


def test_keying_error_is_screened_out_and_listed(tmp_path):
    # A July TMIN of 34 C at A while three neighbours read about 22 C the same
    # day: the largest anomaly and the warmest low in A's record, and an error.
    con = store.connect(tmp_path)
    bad = dt.date(1995, 7, 15)
    _make_station(
        con, tmp_path, "A", 1960, 2019, overrides={("TMIN", bad): 34.0}, seed=10, weather_seed=1
    )
    for i, sid in enumerate(("N1", "N2", "N3")):
        _make_station(con, tmp_path, sid, 1990, 1999, seed=20 + i, weather_seed=1)
    found = anomaly.run(con, _sel("A", "N1", "N2", "N3"))
    a = _by_title(found, "A")
    f = a["Largest warm anomalies (TMIN)"]
    assert bad.isoformat() not in {e["end_date"] for e in f.evidence["events"]}
    assert bad.isoformat() not in {e["date"] for e in f.evidence["absolute"]}
    assert len(f.evidence["events"]) == 5 and len(f.evidence["absolute"]) == 5
    (gone,) = f.evidence["screened_out"]
    assert gone["end_date"] == bad.isoformat() and gone["value"] == 34.0
    assert gone["neighbours"] == 3 and gone["neighbour_gap"] >= 5
    assert 18 < gone["neighbour_min"] <= gone["neighbour_max"] < 29
    assert gone["neighbour_gap"] == pytest.approx(34.0 - gone["neighbour_max"], abs=0.01)
    assert "1 candidate(s) screened out" in f.detail
    # kept rows carry their own gap when neighbours reported, null otherwise
    kept = f.evidence["events"][0]
    assert kept["neighbours"] in (0, 3)
    assert (kept["neighbour_gap"] is None) == (kept["neighbours"] < 3)
    # the neighbours are short and yield coverage only, but they still served as neighbours
    assert [x.title for x in found if x.subject == "N1"] == ["Data coverage"]
    # a low event is screened against the neighbour minimum: nothing planted, nothing removed
    assert a["Largest cold anomalies (TMIN)"].evidence["screened_out"] == []
    assert "0 candidate(s) screened out" in a["Largest cold anomalies (TMIN)"].detail


def test_screen_abstains_below_the_neighbour_quorum(tmp_path):
    # The same bogus 34 C July TMIN as above, but only TWO neighbours observed
    # that day. Below MIN_NEIGHBOURS the screen must abstain: report the count,
    # leave neighbour_gap null and keep the value, so the reader sees a suspect
    # record rather than a record deleted on the word of one or two stations.
    # N3 exists only so the selection is larger than MIN_NEIGHBOURS and the
    # grid is built at all; its record stops long before the bad day.
    con = store.connect(tmp_path)
    bad = dt.date(1995, 7, 15)
    _make_station(
        con, tmp_path, "A", 1960, 2019, overrides={("TMIN", bad): 34.0}, seed=10, weather_seed=1
    )
    for i, sid in enumerate(("N1", "N2")):
        _make_station(con, tmp_path, sid, 1990, 1999, seed=20 + i, weather_seed=1)
    _make_station(con, tmp_path, "N3", 1960, 1969, seed=25, weather_seed=1)

    f = _by_title(anomaly.run(con, _sel("A", "N1", "N2", "N3")), "A")[
        "Largest warm anomalies (TMIN)"
    ]
    assert f.evidence["screened_out"] == []
    lead = f.evidence["events"][0]
    assert lead["end_date"] == bad.isoformat() and lead["value"] == 34.0
    # two reporting neighbours is one short: counted, not acted on
    assert lead["neighbours"] == 2 and lead["neighbour_gap"] is None
    assert "neighbour_anomaly" not in lead
    assert f.evidence["absolute"][0]["date"] == bad.isoformat()
    assert "0 candidate(s) screened out" in f.detail
    # the same value with three reporting neighbours IS screened out, so the
    # abstention above is the quorum and not something else about the fixture
    _make_station(con, tmp_path, "N4", 1990, 1999, seed=26, weather_seed=1)
    g = _by_title(anomaly.run(con, _sel("A", "N1", "N2", "N3", "N4")), "A")[
        "Largest warm anomalies (TMIN)"
    ]
    (gone,) = g.evidence["screened_out"]
    assert gone["end_date"] == bad.isoformat() and gone["neighbours"] == 3


def test_the_screen_is_skipped_only_below_a_selection_of_min_neighbours_plus_one(tmp_path):
    # The grid is built when the selection holds more than MIN_NEIGHBOURS
    # stations. At exactly MIN_NEIGHBOURS the screen can never reach quorum, so
    # it is not run and the detail must say so rather than claim a clean sweep.
    con = store.connect(tmp_path)
    for i, sid in enumerate(("A", "N1", "N2", "N3")):
        _make_station(con, tmp_path, sid, 1960, 2019, seed=40 + i, weather_seed=5)

    three = _by_title(anomaly.run(con, _sel("A", "N1", "N2")), "A")["Largest cold anomalies (TMIN)"]
    assert "Neighbour screen not run: fewer than 4 stations selected." in three.detail
    assert "screened out" not in three.detail
    assert "neighbours" not in three.evidence["events"][0]

    four = _by_title(anomaly.run(con, _sel("A", "N1", "N2", "N3")), "A")[
        "Largest cold anomalies (TMIN)"
    ]
    assert "candidate(s) screened out by the neighbour gap" in four.detail
    assert "Neighbour screen not run" not in four.detail
    assert four.evidence["events"][0]["neighbours"] == 3


def test_regional_outbreak_survives_the_screen_and_a_lone_spike_does_not(tmp_path):
    # The gap alone cannot tell a bad key from the coldest site in the network
    # on the coldest morning of the century. Two planted days at A:
    #   1995-01-15  every station 18 C below normal, A a further 7 C below.
    #   1990-07-15  A alone at 34 C while the neighbours have an ordinary night.
    # Both clear the 5 C gap; only the July one is a keying error, and the
    # January one is the record low, so it must reach `events` AND `absolute`.
    # Before the neighbour_anomaly test this deleted Drake Field's 2011-02-10.
    con = store.connect(tmp_path)
    outbreak, keyed = dt.date(1995, 1, 15), dt.date(1990, 7, 15)
    _make_station(
        con,
        tmp_path,
        "A",
        1960,
        2019,
        bumps={("TMIN", outbreak): -25.0},
        overrides={("TMIN", keyed): 34.0},
        seed=50,
        weather_seed=3,
    )
    for i, sid in enumerate(("N1", "N2", "N3")):
        _make_station(
            con,
            tmp_path,
            sid,
            1960,
            2019,
            bumps={("TMIN", outbreak): -18.0},
            seed=60 + i,
            weather_seed=3,
        )
    a = _by_title(anomaly.run(con, _sel("A", "N1", "N2", "N3")), "A")

    cold = a["Largest cold anomalies (TMIN)"]
    lead = cold.evidence["events"][0]
    assert lead["end_date"] == outbreak.isoformat()
    assert cold.evidence["screened_out"] == []
    # it cleared the gap and was kept anyway: the neighbours were further from
    # normal than the station was from the neighbours
    assert lead["neighbours"] == 3 and lead["neighbour_gap"] >= 5.0
    assert lead["neighbour_anomaly"] > lead["neighbour_gap"] > 5.0
    assert cold.evidence["absolute"][0]["date"] == outbreak.isoformat()

    warm = a["Largest warm anomalies (TMIN)"]
    (gone,) = warm.evidence["screened_out"]
    assert gone["end_date"] == keyed.isoformat() and gone["value"] == 34.0
    # the discriminator: the neighbours were near normal that night
    assert gone["neighbour_gap"] > gone["neighbour_anomaly"]
    assert keyed.isoformat() not in {e["end_date"] for e in warm.evidence["events"]}
    assert keyed.isoformat() not in {e["date"] for e in warm.evidence["absolute"]}


def test_a_run_of_bad_keys_cannot_empty_the_absolute_list(tmp_path):
    # Twenty bogus July TMIN values, more than the 3 x top_n candidates the
    # screen used to look at, so every candidate by value was an error and the
    # absolute list came back empty (four entries at the real USC00037488,
    # whose 1939 TMIN season is bad). The candidate pool must widen instead.
    con = store.connect(tmp_path)
    bad_days = [dt.date(1990 + i, 7, 10) for i in range(20)]
    _make_station(
        con,
        tmp_path,
        "A",
        1960,
        2019,
        overrides={("TMIN", d): 36.0 for d in bad_days},
        seed=70,
        weather_seed=4,
    )
    for i, sid in enumerate(("N1", "N2", "N3")):
        _make_station(con, tmp_path, sid, 1960, 2019, seed=80 + i, weather_seed=4)
    f = _by_title(anomaly.run(con, _sel("A", "N1", "N2", "N3")), "A")[
        "Largest warm anomalies (TMIN)"
    ]
    planted = {d.isoformat() for d in bad_days}
    assert len(f.evidence["absolute"]) == 5
    assert not planted & {a["date"] for a in f.evidence["absolute"]}
    assert all(a["value"] < 36.0 for a in f.evidence["absolute"])
    assert len(f.evidence["events"]) == 5
    assert not planted & {e["end_date"] for e in f.evidence["events"]}
    assert len(f.evidence["screened_out"]) >= 15


def test_infinite_observation_is_dropped(tmp_path):
    # daily_obs.value is NOT NULL, and series.load_series drops NaN but not
    # +/-Inf: one Infinity made the pool mean inf for a month of the year, the
    # anomaly NaN, and the evidence unserialisable as JSON.
    con = store.connect(tmp_path)
    spike = dt.date(1995, 7, 15)
    _make_station(con, tmp_path, "INF", 1960, 2019, spike=spike, seed=90)
    con.execute(
        "DELETE FROM daily_obs WHERE station_id = 'INF' AND element = 'TMAX' "
        "AND date = DATE '1990-06-01'"
    )
    con.execute(
        "INSERT INTO daily_obs VALUES ('INF', DATE '1990-06-01', 'TMAX', "
        "'Infinity'::DOUBLE, 'degC', NULL, NULL)"
    )
    found = anomaly.run(con, _sel("INF"))
    for f in found:
        json.dumps(f.evidence, allow_nan=False)  # raises on inf as well as NaN
    by_title = _by_title(found, "INF")
    assert (
        by_title["Largest warm anomalies (TMAX)"].evidence["events"][0]["end_date"]
        == spike.isoformat()
    )
    # the row is gone, not merely ignored: 1990 is one day short of complete
    assert by_title["Data coverage"].evidence["elements"]["TMAX"]["complete_years"] == 60


def test_wide_window_does_not_double_count_the_pool():
    # window_days beyond half a year wraps the offsets onto doys already in the
    # pool, so every value was counted twice and clim_mean became a weighted
    # mean over a window nobody asked for.
    dates = pl.date_range(dt.date(1980, 1, 1), dt.date(2019, 12, 31), "1d", eager=True)
    df = with_doy(pl.DataFrame({"date": dates, "value": [1.0] * dates.len()}))
    clim = anomaly.climatology(df, window_days=200, min_years=30)
    assert clim.height == df.height
    assert clim["pool_size"].max() <= df.height
    assert clim["clim_mean"].max() == 1.0
    assert clim["years_in_pool"].max() == 40


def test_detail_does_not_claim_a_screen_that_never_ran(tmp_path):
    # One station in the selection: the screen cannot fire, and saying
    # "0 candidate(s) screened out" would read as "checked and clean".
    con = store.connect(tmp_path)
    _make_station(con, tmp_path, "S", 1960, 2019, seed=95)
    f = _by_title(anomaly.run(con, _sel("S")), "S")["Largest cold anomalies (TMIN)"]
    assert "Neighbour screen not run" in f.detail
    assert "screened out" not in f.detail
    assert f.evidence["screened_out"] == []
    assert "neighbours" not in f.evidence["events"][0]


def test_multi_day_spell_counts_once_in_return_period(tmp_path):
    # A ten-day cold spell of -22 C in Jan 1980 and one of -12 C in Jan 2000.
    # Every complete 7-day window inside the first spell scores the pool
    # minimum; by rows the second spell would be one of a dozen windows at or
    # below its value (rp about Y/12), by distinct years it is Y/2.
    con = store.connect(tmp_path)
    overrides = {("TMIN", d): -22.0 for d in _days(dt.date(1980, 1, 10), dt.date(1980, 1, 19))}
    overrides |= {("TMIN", d): -12.0 for d in _days(dt.date(2000, 1, 10), dt.date(2000, 1, 19))}
    _make_station(con, tmp_path, "S", 1960, 2019, overrides=overrides, seed=12)
    found = _by_title(anomaly.run(con, _sel("S")), "S")
    week = found["Largest cold anomalies, 7-day means (TMIN)"]
    first, second = week.evidence["events"][:2]
    assert first["return_period_years"] == 60 and first["years_in_pool"] == 60
    assert dt.date(1980, 1, 16) <= dt.date.fromisoformat(first["end_date"]) <= dt.date(1980, 1, 19)
    assert second["return_period_years"] == 30
    assert dt.date(2000, 1, 16) <= dt.date.fromisoformat(second["end_date"]) <= dt.date(2000, 1, 19)
    assert week.return_period_years == 60
    # the daily list agrees: -22 days score Y, -12 days Y/2
    day = found["Largest cold anomalies (TMIN)"].evidence["events"]
    assert day[0]["return_period_years"] == 60 and day[0]["value"] == -22.0
    # the raw climatology says the same for every day of the second spell
    clim = anomaly.climatology(
        with_doy(anomaly.rolling_series(with_doy(_load(con, "S", "TMIN")), 7)),
        window_days=15,
        min_years=30,
    )
    in_second = clim.filter(
        (pl.col("date") >= dt.date(2000, 1, 16)) & (pl.col("date") <= dt.date(2000, 1, 19))
    )
    assert in_second["rp_low"].to_list() == [30.0] * 4
    # and by rows it would not have been: more than one 1980 window sits below them
    below = clim.filter((pl.col("year") == 1980) & (pl.col("value") <= in_second["value"].max()))
    assert below.height > 4


def _load(con, sid, element):
    from wxledger.series import load_series

    return load_series(con, sid, element)


def test_absolute_list_holds_the_coldest_value(tmp_path):
    # The largest cold ANOMALY is a July night of 4 C (18 below normal); the
    # coldest NIGHT is -13 C on 1983-12-24 (12 below normal). The ranked list
    # leads with July, the absolute list with December, and the reader who
    # opens "cold" finds both.
    con = store.connect(tmp_path)
    december, july = dt.date(1983, 12, 24), dt.date(1990, 7, 15)
    overrides = {("TMIN", december): -13.0, ("TMIN", july): 4.0}
    _make_station(con, tmp_path, "S", 1960, 2019, overrides=overrides, seed=13)
    f = _by_title(anomaly.run(con, _sel("S")), "S")["Largest cold anomalies (TMIN)"]
    events = f.evidence["events"]
    assert events[0]["end_date"] == july.isoformat() and events[0]["anomaly"] < -15
    assert events[0]["return_period_years"] == 60
    coldest = f.evidence["absolute"]
    assert coldest[0]["date"] == december.isoformat() and coldest[0]["value"] == -13.0
    assert coldest[0]["return_period_years"] == 60 and coldest[0]["anomaly"] < -10
    assert july.isoformat() not in {a["date"] for a in coldest}
    assert all(a["value"] < 0 for a in coldest)


def test_ties_in_return_period_rank_by_anomaly(tmp_path):
    # Both planted days are the pool maximum for their day of year (rp = Y);
    # the +15 C January day must lead the +10 C July day.
    con = store.connect(tmp_path)
    january, july = dt.date(1985, 1, 20), dt.date(1995, 7, 15)
    bumps = {("TMAX", january): 15.0, ("TMAX", july): 10.0}
    _make_station(con, tmp_path, "S", 1960, 2019, bumps=bumps, seed=14)
    f = _by_title(anomaly.run(con, _sel("S")), "S")["Largest warm anomalies (TMAX)"]
    first, second = f.evidence["events"][:2]
    assert first["end_date"] == january.isoformat()
    assert second["end_date"] == july.isoformat()
    assert first["return_period_years"] == second["return_period_years"] == 60
    assert first["anomaly"] > second["anomaly"] > 8
    # z is reported but did not decide the order
    assert "z" in first and f.evidence["ranked_by"][0] == "years_reaching"


def test_two_records_tie_even_when_their_pools_hold_different_years():
    # Real pools differ in Y by a year or two where a doy window catches a
    # partial year, so rp itself would order two equal records by which pool is
    # longer. The key is the distinct-year count: both records tie at one year
    # and the larger anomaly leads, though its rp (81) is the smaller number.
    df = pl.DataFrame(
        {
            "date": [dt.date(1995, 7, 15), dt.date(1985, 1, 20), dt.date(1975, 3, 3)],
            "value": [40.0, 25.0, 30.0],
            "anomaly": [5.0, 12.0, 9.0],
            "years_ge": [1, 1, 2],
            "years_in_pool": [82, 81, 82],
        }
    )
    out = anomaly.top_events(df, element="TMAX", direction="high", k=1, top_n=3)
    assert out["date"].to_list() == [
        dt.date(1985, 1, 20),
        dt.date(1995, 7, 15),
        dt.date(1975, 3, 3),
    ]


def test_events_in_minority_regime_are_tagged(tmp_path):
    con = store.connect(tmp_path)
    # Different seasons, so the two planted days do not share a pool: each is
    # its pool's minimum (rp = Y) and the larger anomaly (January) leads.
    late, early = dt.date(2005, 1, 15), dt.date(1975, 7, 15)
    overrides = {("TMIN", late): -22.0, ("TMIN", early): 4.0}
    _make_station(con, tmp_path, "S", 1960, 2019, overrides=overrides, seed=15)
    con.execute(
        "INSERT INTO station_breaks (station_id, element, break_year, shift, score, "
        "ref_stations, computed_at) VALUES ('S', 'TMIN', 2000, -2.0, 5.0, 'X,Y', now())"
    )
    found = _by_title(anomaly.run(con, _sel("S")), "S")
    f = found["Largest cold anomalies (TMIN)"]
    first, second = f.evidence["events"][:2]
    assert first["end_date"] == late.isoformat()
    assert first["regime"] == "after" and first["break_year"] == 2000
    assert second["end_date"] == early.isoformat() and "regime" not in second
    (brk,) = f.evidence["breaks"]
    assert brk["break_year"] == 2000 and brk["shift"] == -2.0 and brk["kind"] == "step"
    assert brk["ref_stations"] == ["X", "Y"] and brk["element"] == "TMIN"
    assert found["Largest warm anomalies (TMAX)"].evidence["breaks"] == []
    cov = found["Data coverage"]
    assert [b["break_year"] for b in cov.evidence["breaks"]] == [2000]
    assert "suspected breaks: TMIN 2000 (-2.0)" in cov.detail


def test_evidence_is_json_native_and_detail_is_one_line(tmp_path):
    con = store.connect(tmp_path)
    bad = {("TMIN", dt.date(1995, 7, 15)): 34.0}
    _make_station(con, tmp_path, "A", 1960, 2019, overrides=bad, weather_seed=2)
    for i, sid in enumerate(("N1", "N2", "N3")):
        _make_station(con, tmp_path, sid, 1990, 1999, seed=30 + i, weather_seed=2)
    found = anomaly.run(con, _sel("A", "N1", "N2", "N3"))
    assert len(found) == 1 + 16 + 3
    for f in found:
        json.dumps(f.evidence, allow_nan=False)  # raises on numpy scalars and NaN
        assert "\n" not in f.detail and len(f.detail) < 250
        assert "Pool for a day" not in f.detail and "circular" not in f.detail
    assert isinstance(anomaly.METHOD, str) and "Neighbour screen" in anomaly.METHOD
