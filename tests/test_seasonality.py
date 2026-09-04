"""Offline tests for the seasonality detector: synthetic counties in state XX."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from wxledger import seasonality, store

TARGET = "99001"
OTHER = "99002"
INGESTED = datetime(2026, 1, 1)


def _sel(counties=(TARGET,), states=("XX",)):
    return SimpleNamespace(
        counties=list(counties), states=list(states), area=SimpleNamespace(label="test area")
    )


def _connect(tmp_path):
    con = store.connect(tmp_path)
    con.executemany(
        "INSERT INTO counties VALUES (?, ?, ?, ?, ?, ?)",
        [
            [TARGET, "XX", "Alpha County", 35.0, -94.0, 1000.0],
            [OTHER, "XX", "Beta County", 36.0, -94.0, 1000.0],
        ],
    )
    return con


def _dates(rng, n, centre, sd, years=(1996, 2025)):
    """n dates whose 365-grid day of year is ~ N(centre, sd), spread over years."""
    yrs = rng.integers(years[0], years[1] + 1, size=n)
    doys = (np.rint(rng.normal(centre, sd, size=n)).astype(int) - 1) % 365 + 1
    return [date(int(y), 1, 1) + timedelta(days=int(d) - 1) for y, d in zip(yrs, doys, strict=True)]


def _insert(con, county, event_type, dates, *, prefix, f_scale=None):
    """Bulk-load synthetic rows. DuckDB's executemany costs ~20 ms per row on
    this table, so a dict of numpy arrays is registered and inserted in one
    statement instead: 1500 rows go from 40 s to 30 ms."""
    n = len(dates)
    ids = np.array([f"{prefix}{i:06d}" for i in range(n)])
    cols = {
        "source": np.array([seasonality.SOURCE] * n),
        "source_id": ids,
        "event_type": np.array([event_type] * n),
        "begin_ts": np.array(
            [datetime(d.year, d.month, d.day, 14, 30) for d in dates], dtype="datetime64[us]"
        ),
        "state": np.array(["XX"] * n),
        "ingested_at": np.array([INGESTED] * n, dtype="datetime64[us]"),
    }
    if f_scale is not None:
        cols["tor_f_scale"] = np.array([f_scale] * n)
    con.register("_ev", cols)
    con.execute(f"INSERT INTO events ({', '.join(cols)}) SELECT {', '.join(cols)} FROM _ev")
    con.unregister("_ev")
    con.register(
        "_ec",
        {
            "source": cols["source"],
            "source_id": ids,
            "county_fips": np.array([county] * n),
            "via": np.array(["county"] * n),
        },
    )
    con.execute("INSERT INTO event_counties SELECT source, source_id, county_fips, via FROM _ec")
    con.unregister("_ec")


def _by_type(findings, event_type):
    return [f for f in findings if f.p_value is not None and f.title.startswith(event_type + " ")]


def _calendar(findings, fips=TARGET):
    cals = [f for f in findings if f.subject == fips and f.title.endswith(": event calendar")]
    assert len(cals) == 1
    return cals[0]


# --- small pure functions -------------------------------------------------


def test_doy365_maps_leap_days_onto_a_365_grid():
    d = np.array(
        [
            "2000-01-01",
            "2000-02-28",
            "2000-02-29",
            "2000-03-01",
            "2000-12-31",
            "2001-03-01",
            "2001-12-31",
            "1900-03-01",
        ],
        dtype="datetime64[D]",
    )
    assert seasonality.doy365(d).tolist() == [1, 59, 59, 60, 365, 60, 365, 60]


def test_kernel_matrix_rows_sum_to_one_and_wrap():
    k = seasonality.kernel_matrix(15)
    assert k.shape == (365, 365)
    assert np.allclose(k.sum(axis=1), 1.0)
    assert k[0, 364] == pytest.approx(k[0, 1])
    assert k[0, 0] > k[0, 30] > k[0, 182]
    dens = seasonality.density(np.array([1, 365, 183]), k)
    assert dens.sum() == pytest.approx(1.0)


def test_circular_days_takes_the_short_way_round():
    assert seasonality.circular_days(120, 150) == -30
    assert seasonality.circular_days(150, 120) == 30
    assert seasonality.circular_days(5, 360) == 10
    assert seasonality.circular_days(360, 5) == -10
    assert seasonality.doy_label(125) == "May 5"
    assert seasonality.doy_label(365) == "Dec 31"


def test_departure_window_reports_sign_and_centre():
    k = seasonality.kernel_matrix(10)
    diff = seasonality.density(np.array([100] * 50), k) - seasonality.density(
        np.array([250] * 50), k
    )
    w = seasonality.departure_window(diff)
    assert w["sign"] == "excess"
    assert w["peak_doy"] == 100
    assert w["begin_doy"] < 100 < w["end_doy"]
    assert abs(w["centre_doy"] - 100) <= 1
    # A sharp deficit at 100 against an excess spread over three weeks: the
    # deficit is the larger departure and must win. (-diff would be a tie,
    # which departure_window resolves towards the excess on purpose.)
    diff2 = seasonality.density(np.arange(240, 261), k) - seasonality.density(
        np.array([100] * 50), k
    )
    w2 = seasonality.departure_window(diff2)
    assert w2["sign"] == "deficit"
    assert w2["peak_doy"] == 100


# --- the detector ------------------------------------------------------------


def test_shifted_hail_calendar_is_detected(tmp_path):
    con = _connect(tmp_path)
    rng = np.random.default_rng(1)
    _insert(con, TARGET, "Hail", _dates(rng, 300, 120, 15), prefix="tgt")
    _insert(con, OTHER, "Hail", _dates(rng, 1500, 150, 15), prefix="oth")

    found = seasonality.run(con, _sel())
    hail = _by_type(found, "Hail")
    assert len(hail) == 1
    f = hail[0]
    assert f.p_value < 0.01
    assert "earlier" in f.title
    assert f.title.startswith("Hail in Alpha, XX peaks ")
    assert f.title.endswith("than the rest of XX")
    assert f.holdout == "confirmed"
    assert f.subject == TARGET
    assert f.begin_date is None and f.end_date is None
    assert f.effect_size == pytest.approx(f.evidence["D"])
    assert f.effect_size > 0
    ev = f.evidence
    assert ev["county_n"] == 300
    assert ev["baseline_n"] == 1500
    assert -36 <= ev["peak_shift_days"] <= -24
    assert ev["window"]["sign"] == "excess"
    assert 100 <= ev["window"]["centre_doy"] <= 130
    assert ev["n_perm"] == 2000 and ev["seed"] == 0
    assert "1996" in ev["era"] and "1996" in f.detail
    assert sum(ev["monthly_counts"]["county"].values()) == 300
    assert sum(ev["monthly_counts"]["baseline"].values()) == 1500
    assert ev["monthly_counts"]["county"]["Apr"] > ev["monthly_counts"]["county"]["Aug"]
    assert len(ev["kde_county"]) == 365
    assert ev["holdout"]["first"]["county_n"] >= 10
    assert ev["holdout"]["second"]["county_n"] >= 10
    assert ev["holdout"]["first"]["sign"] == ev["holdout"]["second"]["sign"] == 1
    # one calendar finding for the county, no p, Hail in it
    cal = _calendar(found)
    assert cal.p_value is None and cal.holdout == "n/a"
    assert cal.evidence["calendar"]["Hail"]["Apr"] > 0
    assert cal.evidence["counts"]["Hail"] == 300
    assert cal.evidence["tested"] == ["Hail"]
    assert len(found) == 2


def test_identical_distributions_are_not_significant(tmp_path):
    con = _connect(tmp_path)
    rng = np.random.default_rng(7)
    _insert(con, TARGET, "Hail", _dates(rng, 300, 150, 15), prefix="tgt")
    _insert(con, OTHER, "Hail", _dates(rng, 1500, 150, 15), prefix="oth")

    found = seasonality.run(con, _sel())
    hail = _by_type(found, "Hail")
    assert len(hail) == 1
    assert hail[0].p_value > 0.05


def test_run_is_deterministic_for_a_seed(tmp_path):
    con = _connect(tmp_path)
    rng = np.random.default_rng(3)
    _insert(con, TARGET, "Hail", _dates(rng, 60, 150, 20), prefix="tgt")
    _insert(con, OTHER, "Hail", _dates(rng, 400, 160, 20), prefix="oth")
    a = seasonality.run(con, _sel(), n_perm=300)
    b = seasonality.run(con, _sel(), n_perm=300)
    assert [f.p_value for f in a] == [f.p_value for f in b]
    assert [f.title for f in a] == [f.title for f in b]


def test_tornado_f0_rows_are_excluded(tmp_path):
    con = _connect(tmp_path)
    rng = np.random.default_rng(11)
    # 40 F0 + 10 F1 in the target: only the 10 count, below min_events
    _insert(con, TARGET, "Tornado", _dates(rng, 40, 120, 15), prefix="f0", f_scale="F0")
    _insert(con, TARGET, "Tornado", _dates(rng, 10, 120, 15), prefix="f1", f_scale="F1")
    _insert(con, TARGET, "Tornado", _dates(rng, 5, 120, 15), prefix="efu", f_scale="EFU")
    _insert(con, TARGET, "Tornado", _dates(rng, 5, 120, 15), prefix="nul", f_scale=None)
    _insert(con, OTHER, "Tornado", _dates(rng, 400, 140, 15), prefix="oth", f_scale="EF1")

    found = seasonality.run(con, _sel(), min_baseline=100)
    assert _by_type(found, "Tornado") == []
    cal = _calendar(found)
    assert cal.evidence["counts"]["Tornado"] == 10
    assert cal.evidence["years"]["Tornado"][0] >= 1996


def test_rated_tornadoes_use_all_years_and_split_at_2000(tmp_path):
    con = _connect(tmp_path)
    rng = np.random.default_rng(5)
    _insert(
        con,
        TARGET,
        "Tornado",
        _dates(rng, 60, 100, 12, years=(1950, 2025)),
        prefix="tgt",
        f_scale="F2",
    )
    _insert(
        con,
        OTHER,
        "Tornado",
        _dates(rng, 400, 140, 12, years=(1950, 2025)),
        prefix="oth",
        f_scale="EF2",
    )
    found = seasonality.run(con, _sel(), min_baseline=100, n_perm=500)
    tor = _by_type(found, "Tornado")
    assert len(tor) == 1
    ev = tor[0].evidence
    assert ev["county_n"] == 60
    assert ev["years_county"][0] < 1996
    assert ev["holdout"]["split_year"] == 2000
    assert "F1/EF1" in ev["era"] and "F1/EF1" in tor[0].detail
    assert tor[0].holdout == "confirmed"


def test_pre_1996_hail_is_excluded(tmp_path):
    con = _connect(tmp_path)
    rng = np.random.default_rng(2)
    _insert(con, TARGET, "Hail", _dates(rng, 100, 120, 15, years=(1980, 1995)), prefix="old")
    _insert(con, TARGET, "Hail", _dates(rng, 12, 120, 15), prefix="new")
    found = seasonality.run(con, _sel())
    assert _by_type(found, "Hail") == []
    cal = _calendar(found)
    assert cal.evidence["counts"]["Hail"] == 12
    assert cal.evidence["years_covered"][0] >= 1996


def test_type_below_min_events_is_skipped(tmp_path):
    con = _connect(tmp_path)
    rng = np.random.default_rng(4)
    _insert(con, TARGET, "Flood", _dates(rng, 20, 200, 30), prefix="fl")
    _insert(con, OTHER, "Flood", _dates(rng, 500, 200, 30), prefix="flo")
    _insert(con, TARGET, "Lightning", _dates(rng, 3, 200, 30), prefix="lt")
    found = seasonality.run(con, _sel())
    assert _by_type(found, "Flood") == []
    cal = _calendar(found)
    assert cal.evidence["counts"]["Flood"] == 20
    assert "Lightning" not in cal.evidence["counts"]  # fewer than 5
    assert cal.evidence["tested"] == []
    assert len(found) == 1


def test_small_baseline_is_noted_not_tested(tmp_path):
    con = _connect(tmp_path)
    rng = np.random.default_rng(6)
    _insert(con, TARGET, "Hail", _dates(rng, 300, 120, 15), prefix="tgt")
    _insert(con, OTHER, "Hail", _dates(rng, 100, 150, 15), prefix="oth")
    found = seasonality.run(con, _sel())
    assert _by_type(found, "Hail") == []
    cal = _calendar(found)
    assert any(n.startswith("Hail:") and "100" in n for n in cal.evidence["notes"])
    assert "Hail:" in cal.detail


def test_baseline_excludes_events_touching_the_target(tmp_path):
    """A zone event fanned out to both counties must not sit in both samples."""
    con = _connect(tmp_path)
    rng = np.random.default_rng(8)
    _insert(con, TARGET, "Winter Storm", _dates(rng, 40, 20, 15), prefix="tgt")
    _insert(con, OTHER, "Winter Storm", _dates(rng, 300, 20, 15), prefix="oth")
    # link the target's events to the other county too, as a zone fan-out would
    con.execute(
        "INSERT INTO event_counties SELECT source, source_id, ?, 'zone' FROM event_counties "
        "WHERE county_fips = ?",
        [OTHER, TARGET],
    )
    found = seasonality.run(con, _sel(), min_baseline=100, n_perm=200)
    ws = _by_type(found, "Winter Storm")
    assert len(ws) == 1
    assert ws[0].evidence["county_n"] == 40
    assert ws[0].evidence["baseline_n"] == 300


def test_multiple_counties_each_get_a_calendar_and_region_baseline(tmp_path):
    con = _connect(tmp_path)
    con.execute("INSERT INTO counties VALUES ('98001', 'YY', 'Gamma County', 34.0, -95.0, 900.0)")
    rng = np.random.default_rng(9)
    _insert(con, TARGET, "Hail", _dates(rng, 60, 120, 15), prefix="a")
    _insert(con, OTHER, "Hail", _dates(rng, 200, 150, 15), prefix="b")
    _insert(con, "98001", "Hail", _dates(rng, 200, 150, 15), prefix="c")
    found = seasonality.run(
        con, _sel(counties=(TARGET, OTHER), states=("XX", "YY")), min_baseline=100, n_perm=300
    )
    cals = [f for f in found if f.title.endswith(": event calendar")]
    assert {c.subject for c in cals} == {TARGET, OTHER}
    hail = _by_type(found, "Hail")
    assert {f.subject for f in hail} == {TARGET, OTHER}
    by_subject = {f.subject: f for f in hail}
    assert by_subject[TARGET].evidence["baseline_n"] == 400
    assert by_subject[OTHER].evidence["baseline_n"] == 260
    assert "the rest of XX, YY" in by_subject[TARGET].title


def test_unknown_county_falls_back_to_fips(tmp_path):
    con = _connect(tmp_path)
    found = seasonality.run(con, _sel(counties=("97001",)))
    assert len(found) == 1
    assert found[0].title == "97001, XX: event calendar"
    assert found[0].detail.startswith("**97001, XX: event calendar.**")
    assert found[0].evidence["years_covered"] == [None, None]


def test_detail_uses_the_gazetteer_name_and_same_peak_gives_the_around_title(tmp_path):
    """Parishes, boroughs and independent cities are not '<name> County'; the
    detail must carry the gazetteer name, the title the shortened one. The
    fixture also peaks on the same day with a different shape, which is the
    second title form."""
    con = store.connect(tmp_path)
    con.executemany(
        "INSERT INTO counties VALUES (?, ?, ?, ?, ?, ?)",
        [
            ["22071", "LA", "Orleans Parish", 30.0, -90.0, 400.0],
            ["22051", "LA", "Jefferson Parish", 29.9, -90.1, 800.0],
        ],
    )
    rng = np.random.default_rng(13)
    _insert(con, "22071", "Hail", _dates(rng, 60, 150, 5), prefix="a")
    _insert(con, "22051", "Hail", _dates(rng, 1500, 150, 30), prefix="b")
    found = seasonality.run(con, _sel(counties=("22071",), states=("LA",)), n_perm=300)
    cal = _calendar(found, "22071")
    assert cal.title == "Orleans Parish, LA: event calendar"
    assert cal.detail.startswith("**Orleans Parish, LA: event calendar.**")
    hail = _by_type(found, "Hail")
    assert len(hail) == 1
    f = hail[0]
    assert f.detail.startswith("**Hail in Orleans Parish, LA** against")
    assert "Parish County" not in f.detail and "Parish County" not in cal.detail
    assert abs(f.evidence["peak_shift_days"]) < 7, f.evidence["peak_shift_days"]
    assert f.title.startswith(
        "Hail in Orleans Parish, LA: seasonal pattern differs from the rest of LA around "
    )
    assert f.title.endswith(f"around {f.evidence['window']['centre']}")
    assert f.evidence["window"]["sign"] == "excess"
    assert 140 <= f.evidence["window"]["centre_doy"] <= 160
    assert f.p_value < 0.05
