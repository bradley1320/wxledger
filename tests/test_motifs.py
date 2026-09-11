"""motifs engine, offline.

The pure parts -- the slot rule, decimation, the dither, the AAFT surrogate,
the Gumbel fit -- are tested without stumpy, because they are where the
arithmetic lives and they are cheap. One module-scoped fixture then runs the
whole engine against a small synthetic store: three stations sharing one
weather history, one of which has a year of its seasonal cycle turned upside
down, so the sweep has something real to find and the test can say it found it.

That integration fixture pays numba's ~25 s JIT once. Everything else here
runs in milliseconds.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import sys
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from wxledger import motifs, store
from wxledger.fdr import apply_fdr
from wxledger.findings import write_findings

pytest.importorskip("stumpy", reason="motifs needs the 'motifs' extra")

IDS = ("M1", "M2", "M3")
PLANTED = "M2"
FIRST, LAST = 1980, 2019
PLANT_YEAR = 2001  # the year whose seasonal cycle is inverted at PLANTED
AREA = "test area"
OBS_COLUMNS = ("station_id", "date", "element", "value", "unit")
BREAK_SQL = (
    "INSERT INTO station_breaks "
    "(station_id, element, break_year, shift, score, ref_stations, computed_at) "
    "VALUES (?, ?, ?, ?, ?, ?, ?)"
)


def _selection(stations=IDS):
    return SimpleNamespace(
        stations=list(stations),
        counties=[],
        states=["AR"],
        notes=[],
        center=None,
        area=SimpleNamespace(label=AREA),
    )


def _load(con, tmp_path):
    """TMAX and PRCP for three stations over 40 years, written as one CSV:
    executemany costs about 10 ms a row and this is 175k of them. The weather
    is shared and each station adds its own noise, the way neighbours do."""
    dates = pl.date_range(dt.date(FIRST, 1, 1), dt.date(LAST, 12, 31), "1d", eager=True)
    n = dates.len()
    doy = dates.dt.ordinal_day().to_numpy().astype(float)
    year = dates.dt.year().to_numpy()
    shared = np.random.default_rng(7)
    cycle = 12.0 * np.sin(2 * np.pi * (doy - 110) / 365.25)
    noise = np.zeros(n)
    innov = shared.normal(0, 3.0, n)
    for i in range(1, n):
        noise[i] = 0.55 * noise[i - 1] + innov[i]
    tmax_shared = 22.0 + cycle + noise
    wet = shared.random(n) < 0.3
    prcp_shared = np.where(wet, shared.exponential(8.0, n), 0.0)
    frames = []
    for i, sid in enumerate(IDS):
        own = np.random.default_rng(i + 1)
        tmax = tmax_shared + own.normal(0, 0.7, n)
        if sid == PLANTED:
            # A whole year with the seasonal cycle inverted: winter warm,
            # summer cold. Nothing about it is extreme in value -- the marginal
            # is untouched -- so only a shape search can see it.
            flip = year == PLANT_YEAR
            tmax[flip] = tmax[flip] - 2.0 * cycle[flip]
        series = (
            ("TMAX", np.round(tmax, 1), "degC"),
            ("PRCP", np.round(prcp_shared * np.clip(own.normal(1.0, 0.15, n), 0.0, None), 1), "mm"),
        )
        for element, values, unit in series:
            frames.append(
                pl.DataFrame({"date": dates, "value": values}).with_columns(
                    pl.lit(sid).alias("station_id"),
                    pl.lit(element).alias("element"),
                    pl.lit(unit).alias("unit"),
                )
            )
        con.execute(
            "INSERT OR REPLACE INTO stations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [sid, 35.0 + i * 0.1, -94.0, 100.0, "AR", f"STATION {sid}", None, None, None],
        )
    path = tmp_path / "obs.csv"
    pl.concat(frames).select(OBS_COLUMNS).write_csv(path)
    con.execute(
        "INSERT INTO daily_obs (station_id, date, element, value, unit) "
        f"SELECT * FROM read_csv('{path.as_posix()}', header=true, columns={{"
        "'station_id': 'VARCHAR', 'date': 'DATE', 'element': 'VARCHAR', "
        "'value': 'DOUBLE', 'unit': 'VARCHAR'})"
    )


@pytest.fixture(scope="module")
def ledger(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("motifs")
    con = store.connect(tmp_path)
    _load(con, tmp_path)
    findings = motifs.run(con, _selection(), n_sim=40, min_years=30, seed=0)
    apply_fdr(findings)
    return SimpleNamespace(con=con, findings=findings, tmp_path=tmp_path)


# ------------------------------------------------------------ the slot rule


def test_slots_dedupe_and_label_the_window_they_measured():
    slots = motifs._slots(11000, (7, 30, 90, 365), max_points=6000)
    assert slots, "a 30-year daily record must support some window"
    for s in slots:
        assert s["effective_window_days"] == s["step_days"] * s["window_points"]
        assert s["window_points"] >= motifs.L_MIN
        for m in s["windows"]:
            assert s["effective_window_days"] <= motifs.MAX_EFF_FACTOR * m
    keys = [(s["step_days"], s["window_points"]) for s in slots]
    assert len(keys) == len(set(keys)), "two windows on one (step, length) must be one slot"


def test_slots_cap_the_point_count_and_drop_unrepresentable_windows():
    slots = motifs._slots(49777, (7, 30, 90, 365), max_points=6000)
    for s in slots:
        assert 49777 // s["step_days"] <= 6000 + s["window_points"]
    # A 136-year record is decimated to 9-day steps, so seven days is not a
    # shape it can hold: the slot is dropped, never relabelled.
    assert all(7 not in s["windows"] for s in slots)
    assert any(365 in s["windows"] for s in slots)


def test_slots_keep_daily_resolution_on_a_short_record():
    slots = motifs._slots(4000, (7,), max_points=6000)
    assert [(s["step_days"], s["window_points"]) for s in slots] == [(1, 7)]


# --------------------------------------------------------------- the arrays


def test_daily_grid_leaves_gaps_as_nan():
    dates = np.array(["1990-01-01", "1990-01-03", "1990-01-05"], dtype="datetime64[D]")
    start, arr = motifs._daily_grid(dates, np.array([1.0, 2.0, 3.0]))
    assert start == dt.date(1990, 1, 1)
    assert arr.size == 5
    assert np.isnan(arr[1]) and np.isnan(arr[3])
    assert arr[0] == 1.0 and arr[4] == 3.0


def test_decimate_needs_half_a_block():
    arr = np.array([1.0, 2.0, 3.0, 4.0, np.nan, np.nan, np.nan, 8.0])
    out = motifs._decimate(arr, 4)
    assert out[0] == pytest.approx(2.5)
    assert np.isnan(out[1]), "a block with one value in four is not a block mean"


def test_resolution_and_dither_stay_inside_the_recording_increment():
    daily = np.array([0.0, 0.254, 0.0, 0.508, np.nan, 1.016])
    assert motifs._resolution(daily) == pytest.approx(0.254)
    out = motifs._dither(daily, np.random.default_rng(0))
    assert np.isnan(out[4])
    moved = np.abs(out[~np.isnan(out)] - daily[~np.isnan(daily)])
    assert moved.max() <= 0.254 / 2
    assert moved.min() > 0, "every value moves, or the ties survive"


def test_dither_breaks_the_all_zero_tie_that_snow_depth_creates():
    daily = np.zeros(400)
    daily[100:120] = 25.4
    daily[300:310] = 50.8
    out = motifs._dither(daily, np.random.default_rng(0))
    assert np.unique(out[:100]).size == 100, "a run of zeros must stop being constant"


# ------------------------------------------------------------ the surrogate


def test_aaft_keeps_the_marginal_exactly_and_moves_the_order():
    rng = np.random.default_rng(0)
    x = np.sort(rng.normal(size=512)) ** 3
    rng.shuffle(x)
    y = motifs._aaft(x, rng)
    assert np.allclose(np.sort(y), np.sort(x)), "AAFT is a permutation of the values"
    assert not np.allclose(y, x)


def test_surrogate_reimposes_the_missing_day_mask():
    arr = np.arange(600, dtype=float)
    arr[100:150] = np.nan
    filled = motifs._fill(arr)
    # Built the way _slot builds it: the raw values in the filled series' rank
    # order, so the surrogate's permutation can be applied to both.
    slot = {
        "filled": filled,
        "raw_sorted": filled[np.argsort(filled, kind="stable")],
        "mask": ~np.isfinite(arr),
    }
    got = motifs._surrogate(slot, np.random.default_rng(1))
    assert got is not None
    out, raw = got
    assert np.array_equal(np.isnan(out), np.isnan(arr))
    assert int(np.isfinite(out).sum()) == int(np.isfinite(arr).sum())
    assert raw.shape == out.shape


def test_surrogate_without_raw_values_is_skipped_not_crashed():
    arr = np.arange(600, dtype=float)
    slot = {"filled": motifs._fill(arr), "mask": ~np.isfinite(arr)}
    assert motifs._surrogate(slot, np.random.default_rng(1)) is None


def test_aaft_keeps_the_annual_cycle_and_loses_its_phase():
    n = 3650
    doy = np.arange(n)
    x = 10 * np.sin(2 * np.pi * doy / 365.25) + np.random.default_rng(0).normal(0, 1, n)
    y = motifs._aaft(x, np.random.default_rng(2))
    power = lambda v: np.abs(np.fft.rfft(v - v.mean()))  # noqa: E731
    peak = int(np.argmax(power(x)))
    assert int(np.argmax(power(y))) == peak, "the surrogate keeps the cycle's period"
    assert power(y)[peak] > 0.5 * power(x)[peak], "and most of its amplitude"


# --------------------------------------------------------------- the null fit


def _draws(n=200, *, seed=0, beta=0.05, element="E"):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        n_sub = int(rng.integers(500, 5000))
        length = int(rng.choice([6, 10, 18, 20]))
        loc = 0.6 + 0.01 * math.log(n_sub) + 0.02 * math.log(length)
        g = -math.log(-math.log(float(rng.uniform(1e-9, 1 - 1e-9))))
        rows.append(
            {
                "element": element,
                "n_sub": n_sub,
                "length": length,
                "u_max": loc + beta * (g - motifs.EULER),
                "u_min": math.exp(-2.0 - beta * (g - motifs.EULER)),
            }
        )
    return rows


def test_fit_recovers_the_scale_it_was_given():
    model = motifs._fit(_draws(400, beta=0.05), "u_max", log=False)
    assert model is not None
    assert model["by_element"]["E"]["beta"] == pytest.approx(0.05, rel=0.25)


def test_fit_refuses_a_thin_ensemble():
    assert motifs._fit(_draws(motifs.MIN_DRAWS - 1), "u_max", log=False) is None
    thin = _draws(motifs.MIN_GROUP_DRAWS - 1, element="RARE") + _draws(60, element="E")
    model = motifs._fit(thin, "u_max", log=False)
    assert model is not None
    assert "RARE" not in model["by_element"], "an element with too few draws gets no location"


def test_tail_is_a_probability_and_falls_as_the_observation_grows():
    model = motifs._fit(_draws(400), "u_max", log=False)
    ps = [
        motifs._tail(model, "E", u, 2000, 12, upper=True)["p"]
        for u in (0.60, 0.68, 0.75, 0.85, 1.20)
    ]
    assert all(0.0 < p <= 1.0 for p in ps)
    assert ps == sorted(ps, reverse=True)
    assert ps[-1] < 1e-4, "the fitted tail must reach past 1/(n_sim+1) or FDR is unreachable"
    assert motifs._tail(model, "MISSING", 0.9, 2000, 12, upper=True) is None


def test_tail_for_a_motif_runs_the_other_way():
    model = motifs._fit(_draws(400), "u_min", log=True)
    ps = [motifs._tail(model, "E", u, 2000, 12, upper=False)["p"] for u in (0.2, 0.1, 0.05, 0.01)]
    assert all(0.0 < p <= 1.0 for p in ps)
    assert ps == sorted(ps, reverse=True)


# --------------------------------------------------------------- small parts


def test_pick_keeps_an_exclusion_zone():
    u = np.zeros(100)
    u[10] = 1.0
    u[11] = 0.99
    u[60] = 0.98
    chosen = motifs._pick(u, np.ones(100, dtype=bool), k=2, largest=True, exclude=20)
    assert chosen == [10, 60], "one anomaly must not be reported twice, shifted by one"


def test_pairs_report_each_pair_once():
    u = np.full(100, 0.5)
    nn = np.arange(100)
    u[5] = 0.01
    nn[5] = 70
    u[70] = 0.01
    nn[70] = 5
    pairs = motifs._pairs(u, nn, np.ones(100, dtype=bool), k=3, exclude=10)
    assert pairs[0][:2] == (5, 70)
    assert pairs[0][2] in (5, 70), "the query index says which profile entry is the distance"
    assert len([p for p in pairs if set(p[:2]) == {5, 70}]) == 1


def test_sidak_is_conservative_and_bounded():
    assert motifs._sidak([0.01]) == pytest.approx(0.01)
    assert motifs._sidak([0.01, 0.5, 0.9]) > 0.01
    assert motifs._sidak([0.5, 0.5, 0.5, 0.5]) <= 1.0
    assert motifs._sidak([]) == 1.0


def test_pv_never_rounds_a_p_value_to_zero():
    assert motifs._pv(1e-12) == motifs.P_FLOOR
    assert motifs._pv(0.5) == 0.5
    assert motifs._pv(None) is None
    assert motifs._num(float("nan")) is None


def test_wilson_brackets_the_point_estimate():
    lo, hi = motifs._wilson(25, 500)
    assert lo < 0.05 < hi
    assert motifs._wilson(0, 0) == (0.0, 1.0)


def test_allocate_gives_every_element_a_usable_floor():
    groups = {"PRCP": [0] * 111, "TMAX": [0] * 60, "RARE": [0] * 3}
    got = motifs._allocate(groups, 199)
    assert min(got.values()) >= motifs.MIN_GROUP_DRAWS
    assert got["PRCP"] > got["TMAX"]


def test_run_without_stumpy_returns_nothing_and_says_so(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "stumpy", None)
    assert motifs.run(None, _selection()) == []
    assert "stumpy" in capsys.readouterr().err


def test_run_with_no_stations_returns_nothing():
    assert motifs.run(None, _selection(stations=[])) == []


def test_method_and_detector_are_declared():
    assert motifs.DETECTOR == "motifs"
    assert isinstance(motifs.METHOD, str) and len(motifs.METHOD) > 500


# ---------------------------------------------------------- the whole engine


def test_engine_returns_two_findings_per_series(ledger):
    assert ledger.findings
    pairs = {(f.subject, f.evidence["element"]) for f in ledger.findings}
    assert pairs == {(sid, el) for sid in IDS for el in ("PRCP", "TMAX")}
    kinds = sorted(f.evidence["kind"] for f in ledger.findings)
    assert kinds.count("discord") == kinds.count("motif") == len(pairs)
    assert all(f.detector == "motifs" and f.area == AREA for f in ledger.findings)
    assert len({f.finding_id for f in ledger.findings}) == len(ledger.findings)


def test_evidence_is_json_native(ledger):
    for f in ledger.findings:
        text = json.dumps(f.evidence, allow_nan=False)  # no numpy scalars, no NaN
        assert "NaN" not in text and "Infinity" not in text


def test_every_finding_carries_a_usable_p_and_the_window_it_measured(ledger):
    for f in ledger.findings:
        assert f.p_value is not None and 0.0 < f.p_value <= 1.0
        assert f.q_value is not None, "apply_fdr fills q; the detector must not"
        assert f.n_tests == len(ledger.findings)
        best = f.evidence["best_slot"]
        assert best["effective_window_days"] == best["step_days"] * best["window_points"]
        assert best["top"], "a finding must name at least one occurrence"
        assert f.begin_date is not None and f.end_date is not None
        assert f.begin_date <= f.end_date


def test_titles_claim_nothing_the_statistics_do_not_support(ledger):
    for f in ledger.findings:
        claims = "than surrogates reach" in f.title
        assert claims == (f.q_value <= motifs.TITLE_Q), f.title
        if not claims:
            assert "inside the surrogate range" in f.title


def test_the_planted_inverted_year_is_the_strongest_tmax_discord(ledger):
    discords = [
        f
        for f in ledger.findings
        if f.evidence["kind"] == "discord" and f.evidence["element"] == "TMAX"
    ]
    best = min(discords, key=lambda f: f.p_value)
    assert best.subject == PLANTED, "the station with the inverted year must stand out"
    assert best.begin_date.year in (PLANT_YEAR - 1, PLANT_YEAR, PLANT_YEAR + 1)


def test_a_break_at_the_discord_year_tags_the_finding(ledger):
    target = min(
        (
            f
            for f in ledger.findings
            if f.subject == PLANTED
            and f.evidence["kind"] == "discord"
            and f.evidence["element"] == "TMAX"
        ),
        key=lambda f: f.p_value,
    )
    assert target.holdout == "n/a"
    ledger.con.execute(
        BREAK_SQL,
        [PLANTED, "TMAX", target.begin_date.year, 1.5, 5.0, "M1,M3", store.utcnow()],
    )
    try:
        again = motifs.run(
            ledger.con, _selection(stations=[PLANTED]), n_sim=40, min_years=30, seed=0
        )
    finally:
        ledger.con.execute("DELETE FROM station_breaks WHERE station_id = ?", [PLANTED])
    tagged = [
        f for f in again if f.evidence["kind"] == "discord" and f.evidence["element"] == "TMAX"
    ][0]
    assert tagged.holdout == "station-break"
    assert "station-break" in tagged.detail
    assert tagged.evidence["station_breaks_near"]


def test_findings_survive_a_ledger_round_trip(ledger):
    n = write_findings(ledger.con, ledger.findings, detector="motifs", area=AREA)
    assert n == len(ledger.findings)
    stored = ledger.con.execute(
        "SELECT count(*), count(p_value) FROM findings WHERE detector = 'motifs'"
    ).fetchone()
    assert stored == (len(ledger.findings), len(ledger.findings))


def test_probe_round_reports_one_p_per_series_and_kind():
    import stumpy  # noqa: PLC0415

    rows = motifs._probe_round(
        stumpy,
        np.random.default_rng(0),
        n_series=3,
        lengths=(6000,),
        windows=(30, 365),
        n_sim=motifs.MIN_DRAWS + 10,
        max_points=3000,
    )
    assert {r["kind"] for r in rows} == {"discord", "motif"}
    assert all(0.0 < r["p"] <= 1.0 for r in rows)
    assert all(r["planted"] is False for r in rows)
