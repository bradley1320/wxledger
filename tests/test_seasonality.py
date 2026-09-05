"""Offline tests for the seasonality detector: synthetic counties in state XX."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import duckdb
import numpy as np
import pytest

from wxledger import seasonality, store

TARGET = "99001"
OTHER = "99002"  # ~111 km north of TARGET: inside the 200 km ring
FAR = "99003"  # ~500 km north of TARGET: outside both rings, same state
INGESTED = datetime(2026, 1, 1)


def _sel(counties=(TARGET,), states=("XX",)):
    return SimpleNamespace(
        counties=list(counties), states=list(states), area=SimpleNamespace(label="test area")
    )


def _connect(tmp_path, *, far=False):
    con = store.connect(tmp_path)
    rows = [
        [TARGET, "XX", "Alpha County", 35.0, -94.0, 1000.0],
        [OTHER, "XX", "Beta County", 36.0, -94.0, 1000.0],
    ]
    if far:
        rows.append([FAR, "XX", "Gamma County", 39.5, -94.0, 1000.0])
    con.executemany("INSERT INTO counties VALUES (?, ?, ?, ?, ?, ?)", rows)
    return con


def _dates(rng, n, centre, sd, years=(1996, 2025)):
    """n dates whose 365-grid day of year is ~ N(centre, sd), spread over years."""
    yrs = rng.integers(years[0], years[1] + 1, size=n)
    doys = (np.rint(rng.normal(centre, sd, size=n)).astype(int) - 1) % 365 + 1
    return [date(int(y), 1, 1) + timedelta(days=int(d) - 1) for y, d in zip(yrs, doys, strict=True)]


def _insert(con, county, event_type, dates, *, prefix, f_scale=None, cz_type="C"):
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
        "cz_type": np.array([cz_type] * n),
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
            "via": np.array(["zone" if cz_type == "Z" else "county"] * n),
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


def _assert_json_native(obj):
    text = json.dumps(obj)  # raises on numpy scalars and arrays
    assert "NaN" not in text and "Infinity" not in text

    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, float):
            assert math.isfinite(o)

    walk(obj)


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


def test_tv_distance_is_a_share_between_zero_and_one():
    k = seasonality.kernel_matrix(5)
    same = seasonality.density(np.array([100] * 20), k)
    far = seasonality.density(np.array([280] * 20), k)
    assert seasonality.tv_distance(same, same) == 0.0
    assert seasonality.tv_distance(same, far) == pytest.approx(1.0, abs=1e-6)
    tv, d, p = seasonality.permutation_test(
        np.array([100] * 30), np.array([280] * 300), k, n_perm=99, rng=np.random.default_rng(0)
    )
    assert 0.99 < tv <= 1.0 and 0 < d <= 1 and p == pytest.approx(1 / 100)


def test_permutation_null_is_the_label_shuffle_it_claims_to_be():
    """permutation_test draws the county's per-day counts from a multivariate
    hypergeometric instead of shuffling the pooled labels, which is the whole
    reason a 20,000-day baseline runs in milliseconds. The two are the same null
    only if the counts are the sufficient statistic; nothing else in the suite
    checks that, so a wrong draw would show up as speed, not as a failure."""
    k = seasonality.kernel_matrix(15)
    grid = np.arange(1, 366)
    dens = np.exp(-0.5 * ((grid - 130) / 40.0) ** 2) + 0.05
    dens = dens / dens.sum()

    def shuffled_p(county, baseline, n_perm, seed):
        pooled = np.concatenate([county, baseline])
        diff = seasonality.density(county, k) - seasonality.density(baseline, k)
        tv_obs = 0.5 * float(np.abs(diff).sum())
        rng, hits = np.random.default_rng(seed), 0
        for _ in range(n_perm):
            p = rng.permutation(pooled)
            d = seasonality.density(p[: county.size], k) - seasonality.density(p[county.size :], k)
            hits += 0.5 * float(np.abs(d).sum()) >= tv_obs - 1e-12
        return (1 + hits) / (n_perm + 1)

    draw = np.random.default_rng(0)
    for centre, size in ((130, 50), (150, 80)):
        doys = (np.rint(draw.normal(centre, 25, size=size)).astype(int) - 1) % 365 + 1
        baseline = draw.choice(grid, size=600, p=dens)
        _tv, _d, fast = seasonality.permutation_test(
            doys, baseline, k, n_perm=2000, rng=np.random.default_rng(1)
        )
        slow = shuffled_p(doys, baseline, 2000, 2)
        assert fast == pytest.approx(slow, abs=0.05), (fast, slow)


def test_a_county_fips_that_is_not_a_number_does_not_stop_the_scan(tmp_path):
    """county_fips is a VARCHAR and the rest of the module survives one it can
    neither parse nor name; the per-(county, type) seed used to raise on it and
    take the whole scan down. Digits must still seed exactly as they did."""
    same = np.random.default_rng(
        [
            0,
            5033,
            int.from_bytes(hashlib.sha1(b"05033|Hail").digest()[:4], "big"),
        ]
    )
    assert seasonality._rng(0, "05033", "Hail").random() == same.random()

    con = store.connect(tmp_path)
    con.executemany(
        "INSERT INTO counties VALUES (?, ?, ?, ?, ?, ?)",
        [
            ["ZZ00A", "XX", "Odd County", 35.0, -94.0, 1.0],
            [OTHER, "XX", "Beta County", 36.0, -94.0, 1000.0],
        ],
    )
    rng = np.random.default_rng(59)
    _insert(con, "ZZ00A", "Hail", _dates(rng, 60, 120, 15), prefix="odd")
    _insert(con, OTHER, "Hail", _dates(rng, 400, 150, 15), prefix="oth")
    found = seasonality.run(con, _sel(counties=("ZZ00A",)), min_baseline=100, n_perm=100)
    hail = _by_type(found, "Hail")
    assert len(hail) == 1 and hail[0].subject == "ZZ00A"
    assert hail[0].evidence["name"] == "Odd County"


def test_run_needs_no_write_access_to_the_store(tmp_path):
    """The detector only reads: a scan must work against a read-only handle and
    must not leave a row behind."""
    con = _connect(tmp_path)
    rng = np.random.default_rng(61)
    _insert(con, TARGET, "Hail", _dates(rng, 200, 120, 15), prefix="tgt")
    _insert(con, OTHER, "Hail", _dates(rng, 900, 150, 15), prefix="oth")
    before = store.table_counts(con)
    con.close()
    ro = duckdb.connect(str(tmp_path / store.DB_NAME), read_only=True)
    found = seasonality.run(ro, _sel(), n_perm=200)
    assert len(_by_type(found, "Hail")) == 1
    assert store.table_counts(ro) == before
    ro.close()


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


def test_method_is_a_module_constant_that_details_do_not_repeat(tmp_path):
    assert isinstance(seasonality.METHOD, str)
    for phrase in ("split-sample", "total variation", "200 km", "cz_type 'z'", "ceiling", "2010"):
        assert phrase in seasonality.METHOD.lower()
    con = _connect(tmp_path)
    rng = np.random.default_rng(21)
    _insert(con, TARGET, "Hail", _dates(rng, 60, 120, 15), prefix="tgt")
    _insert(con, OTHER, "Hail", _dates(rng, 400, 150, 15), prefix="oth")
    found = seasonality.run(con, _sel(), n_perm=200)
    for f in found:
        assert "kernel" not in f.detail.lower()
        assert "hypergeometric" not in f.detail.lower()
        assert f.detail.count("\n") <= 40


# --- the detector ------------------------------------------------------------


def test_shifted_hail_calendar_is_detected(tmp_path):
    con = _connect(tmp_path)
    rng = np.random.default_rng(1)
    tgt, oth = _dates(rng, 300, 120, 15), _dates(rng, 1500, 150, 15)
    _insert(con, TARGET, "Hail", tgt, prefix="tgt")
    _insert(con, OTHER, "Hail", oth, prefix="oth")
    n_c, n_b = len(set(tgt)), len(set(oth))  # distinct storm days, not rows
    assert n_c < 300 and n_b < 1500  # the fixture does repeat dates

    found = seasonality.run(con, _sel())
    hail = _by_type(found, "Hail")
    assert len(hail) == 1
    f = hail[0]
    assert f.p_value < 0.01
    assert f.title.startswith(
        "Hail in Alpha, XX: more storm days than its neighbours within 200 km from "
    )
    assert " to " in f.title
    assert "earlier" not in f.title and "peaks" not in f.title
    assert f.holdout == "confirmed"
    assert f.subject == TARGET
    assert f.begin_date is None and f.end_date is None
    # effect size is TV in percent
    assert f.effect_size == pytest.approx(f.evidence["tv_percent"])
    assert 0 <= f.effect_size <= 100
    assert 20 <= f.effect_size <= 80
    ev = f.evidence
    _assert_json_native(ev)
    assert "kde_county" not in ev and "kde_baseline" not in ev
    assert ev["name"] == "Alpha County" and ev["state"] == "XX"
    assert ev["county_n"] == n_c
    assert ev["baseline_n"] == n_b
    assert ev["baseline"] == {"rule": "ring", "km": 200, "n_counties": 1, "n_days": n_b}
    assert -36 <= ev["peak_shift_days"] <= -24
    assert ev["window"]["sign"] == "excess"
    assert 100 <= ev["window"]["centre_doy"] <= 130
    assert ev["n_perm"] == 2000 and ev["seed"] == 0
    assert ev["era"] == "1996 onward" and "1996" in f.detail
    assert 0 < ev["D"] < 1
    assert ev["q_within_run"] <= 0.05
    mc = ev["monthly_counts"]
    assert set(mc) == set(seasonality.calendar.month_abbr[1:])
    assert sum(v[0] for v in mc.values()) == n_c
    assert sum(v[1] for v in mc.values()) == n_b
    assert mc["Apr"][0] > mc["Aug"][0]
    h = ev["holdout"]
    assert h["rule"] == "split-sample"
    assert h["first"]["county_n"] >= 10 and h["second"]["county_n"] >= 10
    assert h["first"]["window"]["sign"] == "excess"
    assert h["second"]["sign"] == "excess"
    assert h["second"]["p_value"] < 0.1 and h["second"]["n_perm"] == 1000
    assert h["reason"] is None
    # one calendar finding for the county, no p, Hail in it
    cal = _calendar(found)
    assert cal.p_value is None and cal.holdout == "n/a"
    hc = cal.evidence["calendar"]["Hail"]
    assert hc["n_days"] == n_c and hc["zone_type"] is False and hc["status"] == "tested"
    assert hc["n_rows"] == 300
    assert len(hc["county_days_per_year"]) == 12 and len(hc["neighbours_median_per_year"]) == 12
    assert hc["months"][3] > hc["months"][7]
    assert sum(hc["months"]) == n_c
    assert sum(hc["county_days_per_year"]) == pytest.approx(n_c / 30, abs=0.05)
    assert sum(hc["neighbours_median_per_year"]) == pytest.approx(n_b / 30, abs=0.05)
    assert hc["years"][0] >= 1996 and hc["years"][1] <= 2025
    assert cal.evidence["tested"] == ["Hail"]
    assert cal.evidence["neighbours"] == {"rule": "ring", "km": 200, "n_counties": 1}
    _assert_json_native(cal.evidence)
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
    assert hail[0].title == "Hail in Alpha, XX: calendar matches its neighbours within 200 km"
    assert 0 <= hail[0].effect_size <= 100
    # the shift is still reported, descriptively
    assert "peak_shift_days" in hail[0].evidence
    assert "descriptive" in hail[0].detail


def test_titles_follow_the_within_run_q_not_the_raw_p(tmp_path):
    """Two null types beside one real shift: only the shift is named in a title."""
    con = _connect(tmp_path)
    rng = np.random.default_rng(17)
    _insert(con, TARGET, "Hail", _dates(rng, 300, 120, 15), prefix="a")
    _insert(con, OTHER, "Hail", _dates(rng, 1500, 150, 15), prefix="b")
    _insert(con, TARGET, "Flood", _dates(rng, 60, 200, 30), prefix="c")
    _insert(con, OTHER, "Flood", _dates(rng, 500, 200, 30), prefix="d")
    _insert(con, TARGET, "Lightning", _dates(rng, 60, 200, 30), prefix="e")
    _insert(con, OTHER, "Lightning", _dates(rng, 500, 200, 30), prefix="f")
    found = seasonality.run(con, _sel(), n_perm=500)
    tests = [f for f in found if f.p_value is not None]
    assert len(tests) == 3
    named = [f for f in tests if "storm days than" in f.title]
    matched = [
        f for f in tests if f.title.endswith("calendar matches its neighbours within 200 km")
    ]
    assert [f.evidence["event_type"] for f in named] == ["Hail"]
    assert {f.evidence["event_type"] for f in matched} == {"Flood", "Lightning"}
    for f in tests:
        assert (f.evidence["q_within_run"] <= 0.05) == ("storm days than" in f.title)


def test_run_is_deterministic_for_a_seed(tmp_path):
    con = _connect(tmp_path)
    rng = np.random.default_rng(3)
    _insert(con, TARGET, "Hail", _dates(rng, 60, 150, 20), prefix="tgt")
    _insert(con, OTHER, "Hail", _dates(rng, 400, 160, 20), prefix="oth")
    a = seasonality.run(con, _sel(), n_perm=300)
    b = seasonality.run(con, _sel(), n_perm=300)
    assert [f.p_value for f in a] == [f.p_value for f in b]
    assert [f.title for f in a] == [f.title for f in b]
    assert [f.evidence.get("holdout") for f in a] == [f.evidence.get("holdout") for f in b]


def test_eleven_rows_of_one_flood_count_as_one_storm_day(tmp_path):
    """One flood episode logged once per closed highway is one day, in the
    county sample, in the baseline and in the calendar."""
    con = _connect(tmp_path)
    rng = np.random.default_rng(23)
    distinct = _dates(rng, 40, 340, 20)
    repeated = [date(2015, 12, 27)] * 11
    _insert(con, TARGET, "Flood", distinct + repeated, prefix="tgt")
    base = _dates(rng, 300, 340, 20)
    _insert(con, OTHER, "Flood", base + [date(2015, 12, 28)] * 7, prefix="oth")
    found = seasonality.run(con, _sel(), min_baseline=100, n_perm=200)
    fl = _by_type(found, "Flood")
    assert len(fl) == 1
    n_distinct = len(set(distinct) | {date(2015, 12, 27)})
    assert fl[0].evidence["county_n"] == n_distinct
    assert fl[0].evidence["baseline_n"] == len(set(base) | {date(2015, 12, 28)})
    cal = _calendar(found)
    assert cal.evidence["calendar"]["Flood"]["n_days"] == n_distinct
    assert cal.evidence["calendar"]["Flood"]["n_rows"] == 51


def test_zone_type_events_are_not_tested_but_stay_in_the_calendar(tmp_path):
    con = _connect(tmp_path)
    rng = np.random.default_rng(29)
    first_of_month = [date(y, m, 1) for y in range(2000, 2025) for m in (5, 6, 7, 8)]
    _insert(con, TARGET, "Drought", first_of_month, prefix="tgt", cz_type="Z")
    _insert(
        con, OTHER, "Drought", first_of_month + _dates(rng, 200, 200, 40), prefix="oth", cz_type="Z"
    )
    # a mixed type with a minority of zone rows is still tested
    _insert(con, TARGET, "Flood", _dates(rng, 40, 200, 30), prefix="fc", cz_type="C")
    _insert(con, TARGET, "Flood", _dates(rng, 10, 200, 30), prefix="fz", cz_type="Z")
    _insert(con, OTHER, "Flood", _dates(rng, 400, 200, 30), prefix="fo", cz_type="C")
    found = seasonality.run(con, _sel(), min_baseline=100, n_perm=200)
    assert _by_type(found, "Drought") == []
    assert len(_by_type(found, "Flood")) == 1
    cal = _calendar(found)
    dr = cal.evidence["calendar"]["Drought"]
    assert dr["zone_type"] is True and dr["zone_share"] == 1.0
    assert dr["status"] == "zone bookkeeping rows, not onsets"
    assert dr["n_days"] == 100
    assert "zone bookkeeping rows, not onsets" in cal.detail
    assert cal.evidence["zone_types"] == ["Drought"]
    assert any(n.startswith("Drought:") and "not tested" in n for n in cal.evidence["notes"])
    assert cal.evidence["calendar"]["Flood"]["zone_type"] is False
    assert cal.evidence["tested"] == ["Flood"]


def test_calendar_notes_the_1996_schema_and_the_2010_hail_threshold(tmp_path):
    """Both notes belong to types the county actually has: a tornado-only
    calendar gets neither."""
    con = _connect(tmp_path)
    rng = np.random.default_rng(47)
    _insert(con, TARGET, "Hail", _dates(rng, 60, 120, 15, years=(2000, 2020)), prefix="h")
    _insert(
        con,
        OTHER,
        "Tornado",
        _dates(rng, 40, 120, 15, years=(1960, 1995)),
        prefix="t",
        f_scale="F2",
    )
    notes = _calendar(seasonality.run(con, _sel(), n_perm=100)).evidence["notes"]
    assert any("1996" in n and "Tornado" in n for n in notes)
    assert any("0.75 to 1 inch" in n and "2000-2009" in n for n in notes)
    # the neighbour's calendar has rated tornadoes only: neither note applies
    other = _calendar(seasonality.run(con, _sel(counties=(OTHER,)), n_perm=100), OTHER)
    assert other.evidence["calendar"]["Tornado"]["years"][0] < 1996
    assert not any("1996" in n or "0.75" in n for n in other.evidence["notes"])


def test_evidence_uses_the_names_the_report_renders(tmp_path):
    """tv_percent, baseline_label and the per-type 'months' are read by name in
    report.py; renaming one here empties a column there."""
    con = _connect(tmp_path)
    rng = np.random.default_rng(53)
    _insert(con, TARGET, "Hail", _dates(rng, 300, 120, 15), prefix="tgt")
    _insert(con, OTHER, "Hail", _dates(rng, 1500, 150, 15), prefix="oth")
    found = seasonality.run(con, _sel(), n_perm=200)
    f = _by_type(found, "Hail")[0]
    assert f.evidence["tv_percent"] == pytest.approx(f.effect_size)
    assert 0 <= f.evidence["tv_percent"] <= 100
    assert f.evidence["baseline_label"] == "its neighbours within 200 km"
    assert f.evidence["holdout"]["second"]["tv_percent"] is not None
    hc = _calendar(found).evidence["calendar"]["Hail"]
    assert len(hc["months"]) == 12 and sum(hc["months"]) == hc["n_days"]
    assert all(isinstance(m, int) for m in hc["months"])


def test_far_county_is_outside_the_200_km_ring_and_near_one_inside(tmp_path):
    con = _connect(tmp_path, far=True)
    rng = np.random.default_rng(31)
    near = _dates(rng, 300, 150, 15)
    _insert(con, TARGET, "Hail", _dates(rng, 60, 120, 15), prefix="tgt")
    _insert(con, OTHER, "Hail", near, prefix="near")
    _insert(con, FAR, "Hail", _dates(rng, 900, 250, 15), prefix="far")
    found = seasonality.run(con, _sel(), min_baseline=100, n_perm=200)
    f = _by_type(found, "Hail")[0]
    assert f.evidence["baseline"]["rule"] == "ring"
    assert f.evidence["baseline"]["km"] == 200
    assert f.evidence["baseline"]["n_counties"] == 1
    assert f.evidence["baseline_n"] == len(set(near))  # none of the far county's days
    assert f.evidence["monthly_counts"]["Sep"][1] == 0
    assert "within 200 km" in f.title
    assert _calendar(found).evidence["neighbours"]["n_counties"] == 1


def test_ring_too_small_falls_back_to_the_state_set_and_says_so(tmp_path):
    con = _connect(tmp_path, far=True)
    rng = np.random.default_rng(37)
    near, far = _dates(rng, 20, 150, 15), _dates(rng, 900, 150, 15)
    _insert(con, TARGET, "Hail", _dates(rng, 60, 120, 15), prefix="tgt")
    _insert(con, OTHER, "Hail", near, prefix="near")  # both rings hold 20 days < 100
    _insert(con, FAR, "Hail", far, prefix="far")
    found = seasonality.run(con, _sel(), min_baseline=100, n_perm=200)
    f = _by_type(found, "Hail")[0]
    n_days = len(set(near)) + len(set(far))
    assert f.evidence["baseline"] == {
        "rule": "states",
        "km": None,
        "n_counties": 2,
        "n_days": n_days,
    }
    assert f.evidence["baseline_n"] == n_days
    assert f.title.endswith("the rest of XX") or " than the rest of XX from " in f.title
    assert "the rest of XX" in f.detail


def test_holdout_confirmed_requires_the_second_half_p(tmp_path):
    """A county whose calendar differed only before 2010: the first half picks
    the window, the second half alone cannot reproduce it."""
    con = _connect(tmp_path)
    rng = np.random.default_rng(41)
    early = _dates(rng, 150, 100, 12, years=(1996, 2010))
    late = _dates(rng, 150, 150, 15, years=(2011, 2025))
    _insert(con, TARGET, "Hail", early + late, prefix="tgt")
    _insert(con, OTHER, "Hail", _dates(rng, 1500, 150, 15), prefix="oth")
    found = seasonality.run(con, _sel(), n_perm=400)
    f = _by_type(found, "Hail")[0]
    h = f.evidence["holdout"]
    assert h["rule"] == "split-sample"
    assert h["first"]["county_n"] >= 10 and h["second"]["county_n"] >= 10
    assert h["first"]["window"]["sign"] == "excess"
    assert 80 <= h["first"]["window"]["peak_doy"] <= 120
    assert h["second"]["p_value"] is not None and h["second"]["n_perm"] == 200
    assert f.holdout == "unconfirmed"
    assert h["result"] == "unconfirmed"
    assert h["reason"] in ("sign", "p")
    agrees = h["second"]["sign"] == h["first"]["sign"]
    assert not (agrees and h["second"]["p_value"] < 0.1)
    assert (h["reason"] == "sign") == (not agrees)
    assert "unconfirmed" in f.detail


def test_holdout_with_too_few_days_in_a_half_is_unconfirmed(tmp_path):
    con = _connect(tmp_path)
    rng = np.random.default_rng(43)
    _insert(con, TARGET, "Hail", _dates(rng, 14, 100, 10), prefix="tgt")
    _insert(con, OTHER, "Hail", _dates(rng, 600, 150, 15), prefix="oth")
    found = seasonality.run(con, _sel(), min_events=12, n_perm=200)
    f = _by_type(found, "Hail")[0]
    assert f.holdout == "unconfirmed"
    h = f.evidence["holdout"]
    assert h["reason"] == "too few events"
    assert h["second"]["p_value"] is None and h["first"]["window"] is None
    assert "too few storm days" in f.detail


def test_tornado_f0_rows_are_excluded(tmp_path):
    con = _connect(tmp_path)
    rng = np.random.default_rng(11)
    # 40 F0 + 10 F1 in the target: only the 10 count, below min_events
    f1 = _dates(rng, 10, 120, 15)
    _insert(con, TARGET, "Tornado", _dates(rng, 40, 120, 15), prefix="f0", f_scale="F0")
    _insert(con, TARGET, "Tornado", f1, prefix="f1", f_scale="F1")
    _insert(con, TARGET, "Tornado", _dates(rng, 5, 120, 15), prefix="efu", f_scale="EFU")
    _insert(con, TARGET, "Tornado", _dates(rng, 5, 120, 15), prefix="nul", f_scale=None)
    _insert(con, OTHER, "Tornado", _dates(rng, 400, 140, 15), prefix="oth", f_scale="EF1")

    found = seasonality.run(con, _sel(), min_baseline=100)
    assert _by_type(found, "Tornado") == []
    cal = _calendar(found)
    assert cal.evidence["calendar"]["Tornado"]["n_days"] == len(set(f1))
    assert cal.evidence["calendar"]["Tornado"]["n_rows"] == 10
    assert cal.evidence["calendar"]["Tornado"]["years"][0] >= 1996


def test_rated_tornadoes_use_all_years_and_split_at_2000(tmp_path):
    con = _connect(tmp_path)
    rng = np.random.default_rng(5)
    tgt = _dates(rng, 60, 100, 12, years=(1950, 2025))
    _insert(con, TARGET, "Tornado", tgt, prefix="tgt", f_scale="F2")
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
    assert ev["county_n"] == len(set(tgt))
    assert ev["years_county"][0] < 1996
    assert ev["holdout"]["split_year"] == 2000
    assert ev["era"] == "F1/EF1+ tornadoes, all years" and "F1/EF1+" in tor[0].detail
    assert tor[0].holdout == "confirmed"
    cal = _calendar(found)
    assert cal.evidence["calendar"]["Tornado"]["rate_years"][0] < 1996


def test_pre_1996_hail_is_excluded(tmp_path):
    con = _connect(tmp_path)
    rng = np.random.default_rng(2)
    new = _dates(rng, 12, 120, 15)
    _insert(con, TARGET, "Hail", _dates(rng, 100, 120, 15, years=(1980, 1995)), prefix="old")
    _insert(con, TARGET, "Hail", new, prefix="new")
    found = seasonality.run(con, _sel())
    assert _by_type(found, "Hail") == []
    cal = _calendar(found)
    assert cal.evidence["calendar"]["Hail"]["n_days"] == len(set(new))
    assert cal.evidence["years_covered"][0] >= 1996


def test_type_below_min_events_is_skipped(tmp_path):
    con = _connect(tmp_path)
    rng = np.random.default_rng(4)
    fl = _dates(rng, 20, 200, 30)
    _insert(con, TARGET, "Flood", fl, prefix="fl")
    _insert(con, OTHER, "Flood", _dates(rng, 500, 200, 30), prefix="flo")
    _insert(con, TARGET, "Lightning", _dates(rng, 3, 200, 30), prefix="lt")
    found = seasonality.run(con, _sel())
    assert _by_type(found, "Flood") == []
    cal = _calendar(found)
    assert cal.evidence["calendar"]["Flood"]["n_days"] == len(set(fl))
    assert cal.evidence["calendar"]["Flood"]["status"] == "fewer than 30 days"
    assert "Lightning" not in cal.evidence["calendar"]  # fewer than 5
    assert cal.evidence["tested"] == []
    assert len(found) == 1


def test_small_baseline_is_noted_not_tested(tmp_path):
    con = _connect(tmp_path)
    rng = np.random.default_rng(6)
    oth = _dates(rng, 100, 150, 15)
    _insert(con, TARGET, "Hail", _dates(rng, 300, 120, 15), prefix="tgt")
    _insert(con, OTHER, "Hail", oth, prefix="oth")
    found = seasonality.run(con, _sel())
    assert _by_type(found, "Hail") == []
    cal = _calendar(found)
    notes = cal.evidence["notes"]
    assert any(n.startswith("Hail:") and f"only {len(set(oth))} county-days" in n for n in notes)
    assert any("the rest of XX" in n and "(< 200)" in n for n in notes)
    assert cal.evidence["calendar"]["Hail"]["status"] == "baseline too small"
    assert "Hail:" in cal.detail


def test_baseline_excludes_events_touching_the_target(tmp_path):
    """A row fanned out to both counties must not sit in both samples."""
    con = _connect(tmp_path)
    rng = np.random.default_rng(8)
    tgt, oth = _dates(rng, 40, 20, 15), _dates(rng, 300, 20, 15)
    _insert(con, TARGET, "Flood", tgt, prefix="tgt")
    _insert(con, OTHER, "Flood", oth, prefix="oth")
    # link the target's events to the other county too, as a zone fan-out would
    con.execute(
        "INSERT INTO event_counties SELECT source, source_id, ?, 'zone' FROM event_counties "
        "WHERE county_fips = ?",
        [OTHER, TARGET],
    )
    found = seasonality.run(con, _sel(), min_baseline=100, n_perm=200)
    fl = _by_type(found, "Flood")
    assert len(fl) == 1
    assert fl[0].evidence["county_n"] == len(set(tgt))
    # the other county's own days only; the fanned-out target rows are dropped
    assert fl[0].evidence["baseline_n"] == len(set(oth))


def test_multiple_counties_each_get_a_calendar_and_ring_baseline(tmp_path):
    con = _connect(tmp_path)
    con.execute("INSERT INTO counties VALUES ('98001', 'YY', 'Delta County', 34.0, -95.0, 900.0)")
    rng = np.random.default_rng(9)
    a, b, c = _dates(rng, 60, 120, 15), _dates(rng, 200, 150, 15), _dates(rng, 200, 150, 15)
    _insert(con, TARGET, "Hail", a, prefix="a")
    _insert(con, OTHER, "Hail", b, prefix="b")
    _insert(con, "98001", "Hail", c, prefix="c")
    found = seasonality.run(
        con, _sel(counties=(TARGET, OTHER), states=("XX", "YY")), min_baseline=100, n_perm=300
    )
    cals = [f for f in found if f.title.endswith(": event calendar")]
    assert {c.subject for c in cals} == {TARGET, OTHER}
    hail = _by_type(found, "Hail")
    assert {f.subject for f in hail} == {TARGET, OTHER}
    by_subject = {f.subject: f for f in hail}
    # Beta (111 km) and Delta (~144 km) are both inside Alpha's 200 km ring.
    ev_t = by_subject[TARGET].evidence
    assert ev_t["baseline"]["km"] == 200 and ev_t["baseline"]["n_counties"] == 2
    assert ev_t["baseline_n"] == len(set(b)) + len(set(c))
    assert "within 200 km" in by_subject[TARGET].title
    # Beta's 200 km ring holds only Alpha (60 days < 100), so it widens to
    # 300 km, which brings in Delta at ~240 km.
    ev_o = by_subject[OTHER].evidence
    assert ev_o["baseline"]["km"] == 300 and ev_o["baseline"]["n_counties"] == 2
    assert ev_o["baseline_n"] == len(set(a)) + len(set(c))
    assert "within 300 km" in by_subject[OTHER].title
    # order: each county's calendar precedes its own tests
    order = [(f.subject, f.p_value is None) for f in found]
    assert order == [(TARGET, True), (TARGET, False), (OTHER, True), (OTHER, False)]


def test_unknown_county_falls_back_to_fips(tmp_path):
    con = _connect(tmp_path)
    found = seasonality.run(con, _sel(counties=("97001",)))
    assert len(found) == 1
    assert found[0].title == "97001, XX: event calendar"
    assert found[0].detail.startswith("**97001, XX: event calendar.**")
    assert found[0].evidence["years_covered"] == [None, None]
    assert found[0].evidence["neighbours"]["rule"] == "states"


def test_detail_uses_the_gazetteer_name(tmp_path):
    """Parishes, boroughs and independent cities are not '<name> County'; the
    detail must carry the gazetteer name, the title the shortened one."""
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
    assert f.detail.startswith(f"{f.evidence['county_n']} Hail days in Orleans Parish, LA")
    assert f.title.startswith("Hail in Orleans Parish, LA: ")
    assert "Parish County" not in f.detail and "Parish County" not in cal.detail
    assert f.evidence["name"] == "Orleans Parish"
    assert abs(f.evidence["peak_shift_days"]) < 7, f.evidence["peak_shift_days"]
    assert f.evidence["window"]["sign"] == "excess"
    assert 140 <= f.evidence["window"]["centre_doy"] <= 160
    assert f.p_value < 0.05
    assert "more storm days than its neighbours within 200 km from " in f.title
