"""Snow: snowfall, snowy days and snow on the ground, per snow year.

The composite and its statistics are trend's and are tested there. What is
tested here is what snow adds: the snow year, what counts as a report (a
presumed zero does, a blank does not), the complete-records gate, a series that
cannot be composited saying so, and snow staying out of trend's family.
"""

from __future__ import annotations

import datetime as dt
import json
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from wxledger import snow, store, trend
from wxledger.findings import Finding

AREA = "snow test area"


def _sel(stations, counties=()):
    return SimpleNamespace(
        stations=list(stations), counties=list(counties), area=SimpleNamespace(label=AREA)
    )


def _insert(con, rows):
    """(station_id, date, element, value, mflag) rows through the Arrow bridge."""
    frame = pl.DataFrame(
        {
            "station_id": [r[0] for r in rows],
            "date": [r[1] for r in rows],
            "element": [r[2] for r in rows],
            "value": [float(r[3]) for r in rows],
            "unit": ["mm"] * len(rows),
            "mflag": [r[4] for r in rows],
        },
        schema_overrides={"mflag": pl.Utf8},
    )
    con.register("_snow_rows", store.ArrowStream(frame))
    con.execute(
        "INSERT INTO daily_obs SELECT station_id, date, element, value, unit, mflag, NULL "
        "FROM _snow_rows"
    )
    con.unregister("_snow_rows")


def _core(snow_year):
    """Every day October through April of one snow year."""
    day = dt.date(snow_year - 1, 10, 1)
    out = []
    while day <= dt.date(snow_year, 4, 30):
        out.append(day)
        day += dt.timedelta(days=1)
    return out


def _snow_store(tmp_path, *, n_stations=4, first=1951, last=2020, decline=True, seed=0):
    """Stations sharing regional storms. Storms per winter fall from about six
    to about two when `decline`; every zero day in 1980-2009 is written the way
    the co-op archive wrote it, as a presumed zero (MFLAG P)."""
    con = store.connect(tmp_path)
    rng = np.random.default_rng(seed)
    storms = {}
    for sy in range(first, last + 1):
        days = _core(sy)
        rate = 6.0 - (4.0 * (sy - first) / (last - first) if decline else 0.0)
        k = int(rng.poisson(rate))
        picks = rng.choice(len(days), size=min(k, len(days)), replace=False)
        storms[sy] = {int(i): float(rng.uniform(20, 120)) for i in picks}
    rows = []
    for s in range(n_stations):
        sid = f"W{s + 1}"
        con.execute(
            "INSERT INTO stations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [sid, 38.5 + s * 0.05, -98.0, 500.0, "KS", f"SNOW {s}", None, None, None],
        )
        for sy in range(first, last + 1):
            depth = 0.0
            for i, day in enumerate(_core(sy)):
                fall = storms[sy].get(i, 0.0)
                if fall:
                    fall = float(round(fall * rng.uniform(0.7, 1.3)))
                depth = fall + depth * 0.5 if fall else depth * 0.5
                depth = float(round(depth)) if depth >= 1 else 0.0
                p_era = 1980 <= day.year <= 2009
                rows.append((sid, day, "SNOW", fall, "P" if p_era and fall == 0 else None))
                rows.append((sid, day, "SNWD", depth, "P" if p_era and depth == 0 else None))
    _insert(con, rows)
    return con


# ------------------------------------------------------------- the snow year


def test_a_snow_year_runs_july_to_june_and_is_named_for_its_june():
    assert snow._core_days(2021) == 212
    assert snow._core_days(2020) == 213  # its February is February 2020
    assert snow.last_complete_snow_year(dt.date(2026, 6, 30)) == 2025
    assert snow.last_complete_snow_year(dt.date(2026, 7, 1)) == 2026


def test_a_winter_is_one_snow_year_across_new_year(tmp_path):
    con = store.connect(tmp_path)
    rows = [("S", d, "SNOW", 0.0, None) for d in _core(2021)]
    rows = [r for r in rows if r[1] not in (dt.date(2020, 12, 20), dt.date(2021, 1, 10))]
    rows += [
        ("S", dt.date(2020, 12, 20), "SNOW", 100.0, None),
        ("S", dt.date(2021, 1, 10), "SNOW", 50.0, None),
    ]
    _insert(con, rows)
    years, totals = snow.snow_years(con, "S", "SNOW", last_year=2026)["snowfall_total"]
    assert years.tolist() == [2021]
    assert totals.tolist() == [150.0]
    # a snow year that has not ended is never read as finished
    assert snow.snow_years(con, "S", "SNOW", last_year=2020)["snowfall_total"][0].size == 0


# ------------------------------------------------------------ what a report is


def test_a_presumed_zero_is_a_report_but_a_blank_is_not(tmp_path):
    """P rows cover their day; a missing row does not. Ten blank days out of
    212 fail snowfall's bar (355 of 365) and pass depth's (330 of 365): a
    total is biased down by a missing day, a depth reading much less so."""
    con = store.connect(tmp_path)
    rows = []
    for d in _core(2021):
        rows.append(("S", d, "SNOW", 0.0, "P"))
        rows.append(("S", d, "SNWD", 0.0, "P"))
    _insert(con, rows)
    assert snow.snow_years(con, "S", "SNOW", last_year=2026)["snowfall_total"][0].tolist() == [2021]
    con.execute("DELETE FROM daily_obs WHERE date BETWEEN DATE '2021-01-01' AND DATE '2021-01-10'")
    assert snow.snow_years(con, "S", "SNOW", last_year=2026)["snowfall_total"][0].size == 0
    assert snow.snow_years(con, "S", "SNWD", last_year=2026)["snow_cover_days"][0].tolist() == [
        2021
    ]


# ---------------------------------------------------------------- end to end


@pytest.fixture(scope="module")
def declining(tmp_path_factory):
    return _snow_store(tmp_path_factory.mktemp("snow_decline"))


def test_a_planted_decline_is_named_and_survives_complete_records(declining):
    found = snow.run(declining, _sel(["W1", "W2", "W3", "W4"]), min_years=30)
    by = {f.evidence["series"]: f for f in found if "series" in f.evidence}
    assert set(by) == set(snow.SERIES)
    # the storms follow the trends, ranked and untested
    ranked = [f for f in found if "rank" in f.evidence]
    assert [f.evidence["rank"] for f in ranked] == list(range(1, len(ranked) + 1))
    assert ranked and all(f.p_value is None for f in ranked)
    for name in ("snowfall_total", "snow_days_ge_25.4"):
        f = by[name]
        ev = f.evidence
        assert f.detector == "snow" and f.p_value is not None
        assert ev["names_direction"], (f.title, ev["q_within_run"])
        assert " fell " in f.title, f.title
        chk = ev["complete_records"]
        assert chk["built"] and ev["survives_complete_records"]
        assert "July to June" in f.detail and "presumed zero" in f.detail
        assert "With no missing day allowed" in f.detail
        assert f.begin_date.month == 7 and f.end_date.month == 6
        json.dumps(ev, allow_nan=False)
    # the family is snow's own three series, not trend's
    assert all(f.evidence["n_within_run"] == 3 for f in by.values())


def test_a_direction_made_by_missing_days_is_not_named():
    """Missing days are likelier than reported ones to have been snowy, and
    they grew common after 2010, so they can make a decline out of nothing.
    Where the complete-records composite points the other way, the title
    names no direction."""
    ev = {
        "series": "snowfall_total",
        "label": snow.SERIES["snowfall_total"]["label"],
        "unit": "mm",
        "kind": "prcp",
        "composite_sign": -1,
        "names_direction": True,
        "slope_per_decade": -20.0,
        "n_stations": 40,
        "agree": 30,
        "complete_records": {
            "built": True,
            "n_stations": 12,
            "n_composite_stations": 4,
            "composite_window": [1950, 2020],
            "composite_sign": 1,
            "slope_per_decade": 5.0,
            "pct": 6.0,
            "agree": 7,
            "p_value": 0.4,
        },
    }
    f = Finding(detector="snow", area=AREA, subject=AREA, title="fell", detail="d.", evidence=ev)
    snow._finish(f)
    assert not ev["names_direction"] and not ev["survives_complete_records"]
    assert "does not survive complete records" in f.title
    assert "made by missing days" in f.detail


def test_an_area_that_cannot_composite_says_why(tmp_path):
    """Two stations cannot make a composite. Every series still comes back,
    untested, with the reason -- never silently absent."""
    con = _snow_store(tmp_path, n_stations=2)
    found = [f for f in snow.run(con, _sel(["W1", "W2"]), min_years=30) if "series" in f.evidence]
    assert {f.evidence["series"] for f in found} == set(snow.SERIES)
    for f in found:
        assert f.p_value is None
        assert f.title.endswith("no area composite could be built")
        assert "only 2 station(s)" in f.evidence["reason"]
        assert "a blank snow day is not a zero" in f.detail


def test_snow_never_joins_trends_family():
    """ocean builds its family from trend.SERIES; a snow series there would
    join every ocean family, and trend's own, and move every published q."""
    assert not set(snow.SERIES) & set(trend.SERIES)
    assert all(s["element"] not in snow.ELEMENTS for s in trend.SERIES.values())


# -------------------------------------------------------------------- storms


def test_consecutive_storm_days_are_one_storm():
    d = np.array(
        ["2011-02-01", "2011-02-02", "2011-02-03", "2011-02-05", "2011-02-06"],
        dtype="datetime64[D]",
    )
    n_rep = np.array([10, 10, 10, 10, 2])
    n_inch = np.array([5, 2, 1, 3, 2])
    runs = snow._storm_runs(d, n_rep, n_inch)
    # 3 Feb is under a fifth of reporters, 6 Feb has too few reporting at all
    assert runs == [
        (dt.date(2011, 2, 1), dt.date(2011, 2, 2)),
        (dt.date(2011, 2, 5), dt.date(2011, 2, 5)),
    ]


def test_a_storm_says_its_dates_the_way_a_person_would():
    assert snow._when(dt.date(2021, 2, 14), dt.date(2021, 2, 14)) == "14 Feb 2021"
    assert snow._when(dt.date(2021, 2, 14), dt.date(2021, 2, 17)) == "14-17 Feb 2021"
    assert snow._when(dt.date(2011, 1, 31), dt.date(2011, 2, 2)) == "31 Jan-2 Feb 2011"
    assert snow._when(dt.date(1968, 12, 30), dt.date(1969, 1, 1)) == "30 Dec 1968-1 Jan 1969"


def test_storms_rank_by_median_drop_a_station_with_a_blank_and_match_storm_events(tmp_path):
    """A two-day 2011 storm and a one-day 1990 one. One station has a blank on
    the storm's second day: it has no total for that storm, because a blank
    snow day is not a zero, rather than a total that is half the truth."""
    con = store.connect(tmp_path)
    for s in range(4):
        con.execute(
            "INSERT INTO stations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [f"W{s + 1}", 38.5, -98.0, 500.0, "KS", f"SNOW {s}", None, None, None],
        )
    rows = []
    for sid in ("W1", "W2", "W3", "W4"):
        rows.append((sid, dt.date(2011, 2, 1), "SNOW", 150.0, None))
        if sid != "W4":
            rows.append((sid, dt.date(2011, 2, 2), "SNOW", 150.0, None))
        rows.append((sid, dt.date(1990, 1, 10), "SNOW", 100.0, None))
        rows.append((sid, dt.date(2011, 2, 5), "SNOW", 10.0 if sid == "W1" else 0.0, "P"))
    _insert(con, rows)
    con.execute(
        "INSERT INTO events (source, source_id, event_type, begin_ts, end_ts, ingested_at) "
        "VALUES ('ncei_storm_events', 'E1', 'Winter Storm', TIMESTAMP '2011-02-01 06:00', "
        "TIMESTAMP '2011-02-02 12:00', now())"
    )
    con.execute("INSERT INTO event_counties VALUES ('ncei_storm_events', 'E1', '20001', 'zone')")
    found = snow.storms(con, _sel(["W1", "W2", "W3", "W4"], counties=["20001"]))
    assert [f.evidence["first_day"] for f in found] == ["2011-02-01", "1990-01-10"]
    big, small = found
    assert big.evidence["n_stations"] == 3  # W4's blank day keeps it out
    assert big.evidence["median_mm"] == 300.0
    assert big.title.startswith("Snowstorm 1 of 2 since 1990: 1-2 Feb 2011, typically 300 mm")
    assert big.evidence["storm_events"] == {"Winter Storm": 1}
    assert small.evidence["storm_events"] is None
    assert "no winter reports before 1996" in small.detail
    assert big.p_value is None and big.subject == "storm 01, 2011-02-01"
    json.dumps(big.evidence, allow_nan=False)
