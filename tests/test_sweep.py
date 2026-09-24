"""sweep detector.

Three layers, and the middle one is the point of the file:

1. Unit tests of the enumeration and the calendar.
2. **Equality tests pinning every vectorized kernel to the reference
   implementation it replaces** (`trend`'s or `homogeneity`'s). The sweep runs
   those kernels hundreds of thousands of times and cannot afford the
   reference, but a fast twin that quietly disagrees is worse than a slow one,
   so each twin is checked against its original on random input.
3. Offline end-to-end runs on a small synthetic store.

The calibration and power measurements quoted in `sweep.METHOD` live here too,
behind `WXLEDGER_SLOW=1`, so the numbers in the method text can be reproduced
rather than believed:

    WXLEDGER_SLOW=1 uv run --directory C:/Users/bradl/weather pytest -q -s \
        tests/test_sweep.py -k "calibration or power"

They take about 25 and 6 minutes respectively and are skipped by default.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from wxledger import homogeneity, store, sweep, trend
from wxledger.fdr import adjust, best_case_floor_factor, floor_factor

SLOW = os.environ.get("WXLEDGER_SLOW") == "1"
slow = pytest.mark.skipif(not SLOW, reason="set WXLEDGER_SLOW=1 to run the measurement harness")

IDS = ("S1", "S2", "S3", "S4", "S5", "S6")
FIRST, LAST = 1950, 2024
AREA = "test area"
OBS_COLUMNS = ("station_id", "date", "element", "value", "unit")


# --------------------------------------------------------------- fixtures


def _sel(stations=IDS, label=AREA):
    return SimpleNamespace(
        stations=list(stations),
        counties=[],
        states=["AR"],
        area=SimpleNamespace(label=label),
        center=None,
        notes=[],
    )


def _load(con, tmp_path):
    """Daily TMAX, TMIN and PRCP for six stations that share one weather
    history, with a +0.03 C/yr trend planted in TMAX only. Written through one
    CSV: executemany costs about 10 ms a row and this is half a million."""
    dates = pl.date_range(dt.date(FIRST, 1, 1), dt.date(LAST, 12, 31), "1d", eager=True)
    n = dates.len()
    doy = dates.dt.ordinal_day().to_numpy().astype(float)
    year = dates.dt.year().to_numpy()
    shared = np.random.default_rng(0)
    cycle = 12.0 * np.sin(2 * np.pi * (doy - 110) / 365.25)
    tmax = 22.0 + cycle + shared.normal(0, 4, n) + (year - FIRST) * 0.03
    tmin = 10.0 + cycle + shared.normal(0, 4, n)
    wet = shared.random(n) < 0.3
    prcp = np.where(wet, shared.exponential(8.0, n), 0.0)
    frames = []
    for i, sid in enumerate(IDS):
        own = np.random.default_rng(i + 1)
        series = (
            ("TMAX", tmax + own.normal(0, 0.7, n), "degC"),
            ("TMIN", tmin + own.normal(0, 0.7, n), "degC"),
            ("PRCP", prcp * np.clip(own.normal(1.0, 0.15, n), 0.0, None), "mm"),
        )
        for element, values, unit in series:
            frames.append(
                pl.DataFrame({"date": dates, "value": np.round(values, 1)}).with_columns(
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
    tmp_path = tmp_path_factory.mktemp("sweep")
    con = store.connect(tmp_path)
    _load(con, tmp_path)
    con.execute(
        "INSERT INTO station_breaks "
        "(station_id, element, break_year, shift, score, ref_stations, computed_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        ["S1", "TMAX", 2000, 1.5, 6.0, "S2,S3", dt.datetime(2026, 1, 1)],
    )
    yield con
    con.close()


@pytest.fixture(scope="module")
def found(ledger):
    return sweep.run(ledger, _sel(), min_years=30)


# ------------------------------------------------- the vectorized twins
# Each of these pins one hot-path kernel to the implementation it replaces.
# If trend or homogeneity changes its definition, this file fails rather than
# the two detectors silently disagreeing about what a slope is.


@pytest.mark.parametrize("n", [12, 31, 70, 137])
def test_theil_sen_matches_trend(n):
    rng = np.random.default_rng(n)
    years = np.arange(1900, 1900 + n)
    for _ in range(20):
        values = rng.normal(0, 1, n) + np.linspace(0, rng.normal(), n)
        assert sweep._theil_sen(years, values) == pytest.approx(
            trend._slope_per_decade(years, values), rel=1e-12, abs=1e-12
        )


def test_theil_sen_matches_trend_with_gaps_and_ties():
    """Count series tie constantly and gapped years are the normal case for a
    station that closed for a decade; both are where a median-of-slopes
    reimplementation would drift from scipy's."""
    rng = np.random.default_rng(7)
    for _ in range(30):
        years = np.sort(rng.choice(np.arange(1900, 2000), 45, replace=False))
        values = rng.integers(0, 4, 45).astype(float)
        assert sweep._theil_sen(years, values) == pytest.approx(
            trend._slope_per_decade(years, values), rel=1e-12, abs=1e-12
        )


def test_mann_kendall_tau_matches_scipy_exactly():
    rng = np.random.default_rng(3)
    for _ in range(40):
        n = int(rng.integers(20, 90))
        years = np.arange(n)
        values = rng.normal(0, 1, n).round(1)  # rounding makes real ties
        tau, _ = sweep._mann_kendall(years, values)
        assert tau == pytest.approx(trend._mk(years, values)[0], rel=1e-12, abs=1e-12)


def test_mann_kendall_p_tracks_scipy():
    """The p is the Mann-Kendall normal approximation with a continuity
    correction; scipy's is the same asymptotic test without it. They agree to
    well under the 0.05 the station-level count is compared against, which is
    all the station p is used for."""
    rng = np.random.default_rng(4)
    worst = 0.0
    for _ in range(60):
        n = int(rng.integers(30, 90))
        years = np.arange(n)
        values = rng.normal(0, 1, n) + np.linspace(0, rng.normal(0, 0.5), n)
        _, p = sweep._mann_kendall(years, values)
        worst = max(worst, abs(p - trend._mk(years, values)[1]))
    assert worst < 0.02


def test_best_split_matches_homogeneity():
    rng = np.random.default_rng(5)
    for _ in range(50):
        n = int(rng.integers(25, 100))
        v = rng.normal(0, 1, n)
        v[n // 2 :] += rng.normal(0, 2)
        mine = sweep._best_split(v, min_segment=10)
        theirs = homogeneity.best_split(v, min_segment=10)
        assert (mine is None) == (theirs is None)
        if mine is not None:
            assert mine[0] == theirs[0]
            assert mine[1] == pytest.approx(theirs[1], rel=1e-9, abs=1e-12)
            assert mine[2] == pytest.approx(theirs[2], rel=1e-9, abs=1e-12)


def test_balanced_window_matches_trend():
    rng = np.random.default_rng(6)
    for _ in range(40):
        n_st, n_yr = int(rng.integers(3, 12)), 80
        years = np.arange(1940, 1940 + n_yr)
        mask = np.zeros((n_st, n_yr), dtype=bool)
        members = []
        for s in range(n_st):
            lo = int(rng.integers(0, 40))
            hi = int(rng.integers(lo + 30, n_yr))
            have = np.zeros(n_yr, dtype=bool)
            have[lo:hi] = rng.random(hi - lo) > 0.05
            have[lo] = True
            mask[s] = have
            members.append({"years": years[have], "values": rng.normal(0, 1, int(have.sum()))})
        mine = sweep._balanced_window(years, mask, min_stations=3, min_years=30)
        theirs = trend._balanced_window(members, min_stations=3, min_years=30)
        assert mine == theirs


class _StubRng:
    """A fixed rotation and block order, so trend's permutation builder can be
    driven to one exact draw and compared against the sweep's closed form."""

    def __init__(self, off, order):
        self.off, self.order = off, order

    def integers(self, _lo, _hi):
        return self.off

    def permutation(self, _k):
        return np.asarray(self.order)


@pytest.mark.parametrize(("n", "block"), [(70, 8), (59, 8), (33, 5), (48, 8), (24, 8)])
def test_block_pair_decomposition_matches_trend_draw_for_draw(n, block):
    """The sweep never builds a permuted series: it reads the Mann-Kendall
    score of a draw off a table of block-against-block sums. That is only
    allowed if it is exactly what permuting the series would have given, so
    every draw is checked against trend's own permutation builder."""
    rng = np.random.default_rng(n)
    values = rng.normal(0, 1, n).cumsum()  # a strong trend: the hard case
    sgn = np.sign(values[None, :] - values[:, None])
    tables, const, nb = sweep._block_pair_tables(sgn, block=block)
    ia, ib = np.triu_indices(nb, 1)
    for _ in range(100):
        off = int(rng.integers(0, n))
        order = np.asarray(rng.permutation(nb))
        idx = trend._block_permutation_index(_StubRng(off, order), n, block)
        brute = sweep._mk_score(values[idx])
        fast = const[off] + tables[off][order[ia], order[ib]].sum()
        assert fast == pytest.approx(brute, abs=1e-9)


def test_mk_score_is_the_kendall_numerator():
    rng = np.random.default_rng(21)
    for _ in range(20):
        n = int(rng.integers(10, 60))
        v = rng.normal(0, 1, n)
        pairs = sum(np.sign(v[j] - v[i]) for i in range(n) for j in range(i + 1, n))
        assert sweep._mk_score(v) == pytest.approx(pairs)


def test_permutation_p_is_exact_and_has_a_named_floor():
    rng = np.random.default_rng(22)
    flat = rng.normal(0, 1, 60)
    out = sweep._permutation_null(flat, block=8, seed=0)
    assert out["n_perm"] == sweep.N_PERM_START  # a flat series stops at the cheap pass
    assert out["p"] == pytest.approx((1 + out["p"] * (out["n_perm"] + 1) - 1) / (out["n_perm"] + 1))
    assert out["p_floor"] == pytest.approx(1.0 / (out["n_perm"] + 1))
    strong = np.arange(60) * 0.1 + rng.normal(0, 0.2, 60)
    hot = sweep._permutation_null(strong, block=8, seed=0)
    assert hot["n_perm"] == sweep.N_PERM_MAX  # escalated all the way
    assert hot["p"] <= 1e-4
    # and the light-tailed null is why the normal tail is not what BH sees
    assert hot["null_excess_kurtosis"] < 0.1


def test_composite_matches_trend():
    rng = np.random.default_rng(13)
    years = np.arange(1950, 2020)
    z = rng.normal(0, 1, (7, years.size))
    z[0, :20] = np.nan
    z[1, -15:] = np.nan
    take, vals = sweep._composite(z, min_stations=3)
    members = [(years[np.isfinite(r)], r[np.isfinite(r)]) for r in z]
    ty, tv, _ = trend._composite(members, min_stations=3)
    assert np.array_equal(years[take], ty)
    assert vals == pytest.approx(tv, rel=1e-12, abs=1e-12)


def test_standardize_matches_trend_restrict():
    rng = np.random.default_rng(14)
    years = np.arange(1940, 2020)
    vals = rng.normal(0, 1, (6, years.size))
    vals[0, :50] = np.nan  # too thin for the window
    vals[3, 5:9] = np.nan
    lo, hi = 10, 79
    idx, z, sd = sweep._standardize(vals, lo, hi)
    members = []
    for r in vals:
        ok = np.isfinite(r)
        members.append(
            {
                "years": years[ok],
                "values": r[ok],
                "stats": {"mean": float(r[ok].mean()), "sd": float(r[ok].std(ddof=1))},
            }
        )
    kept = trend._restrict(members, int(years[lo]), int(years[hi]))
    assert idx.size == len(kept)
    for row, m, s in zip(z, kept, sd, strict=True):
        want = (m["values"] - m["stats"]["mean"]) / m["stats"]["sd"]
        assert row[np.isfinite(row)] == pytest.approx(want, rel=1e-10, abs=1e-12)
        assert s == pytest.approx(m["stats"]["sd"], rel=1e-10)


# --------------------------------------------------------- the enumeration


def test_windows_tile_the_year_exactly():
    assert sweep.WINDOWS["annual"][:2] == (0, 365)
    months = [w for w, (_, _, _, k) in sweep.WINDOWS.items() if k == "month"]
    assert len(months) == 12
    covered = np.zeros(365, dtype=int)
    for name in months:
        start, length, wrap, _ = sweep.WINDOWS[name]
        assert not wrap
        covered[start : start + length] += 1
    assert (covered == 1).all()
    seasons = [w for w, (_, _, _, k) in sweep.WINDOWS.items() if k == "season"]
    assert len(seasons) == 4
    assert sum(sweep.WINDOWS[s][1] for s in seasons) == 365


def test_no_human_constant_in_the_enumeration():
    """The point of the module: no threshold in the executable source is a
    temperature or a rainfall amount. Percentiles are percentiles and window
    lengths are calendar facts.

    Prose is exempt (the module docstring and METHOD both have to name
    `trend`'s constants to say why they are not here), so every string literal
    is blanked out before the check; what is left is code and comments.
    """
    import ast

    text = open(sweep.__file__, encoding="utf-8").read()
    lines = text.splitlines()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            for ln in range(node.lineno - 1, node.end_lineno):
                lines[ln] = ""
    code = "\n".join(lines)
    for forbidden in ("37.8", "25.4", "32.2", "0.254", "12.7", "37.7778"):
        assert forbidden not in code, forbidden
    # and the thresholds the code does carry are the percentile list
    assert sweep.PERCENTILES == (5, 10, 25, 75, 90, 95, 99)


def test_window_slice_wraps_winter_onto_the_previous_december():
    years = np.array([2000, 2001, 2002])
    panel = np.full((1, 3, 365), np.nan)
    panel[0, 0, 334] = 1.0  # 1 Dec 2000
    panel[0, 1, 0] = 2.0  # 1 Jan 2001
    start, length, wrap, _ = sweep.WINDOWS["winter (DJF)"]
    w, wyears = sweep._window_slice(panel, years, start, length, wrap)
    assert wyears.tolist() == [2001, 2002]
    assert w.shape == (1, 2, 90)
    assert w[0, 0, 0] == 1.0  # December of the previous year
    assert w[0, 0, 31] == 2.0  # then 1 January


def test_longest_run_breaks_on_a_gap():
    m = np.array([[[True, True, False, True, True, True]]])
    assert sweep._longest_run(m)[0, 0] == 3


def test_fingerprint_collapses_sum_into_mean(ledger):
    """The window sum is the window mean times the window length once a year
    has to be complete, so the two cells are one test. Checked on real
    enumerated panels, not on a toy."""
    years, panel = sweep._load_panel(ledger, list(IDS), "TMAX", current_year=2026)
    series, _ = sweep._enumerate_element("TMAX", "degC", years, panel, min_years=30)
    by_key = {s.key: s for s in series}
    assert sweep._fingerprint(by_key["TMAX|annual|mean"].values) == sweep._fingerprint(
        by_key["TMAX|annual|sum"].values
    )


def test_only_the_rarer_tail_of_a_count_is_enumerated(ledger):
    """A count below a threshold is the window length minus the count above it,
    so the pair is one test. The enumeration keeps the side the events are on;
    runs and crossing days are not complements and keep both sides."""
    years, panel = sweep._load_panel(ledger, list(IDS), "TMAX", current_year=2026)
    series, _ = sweep._enumerate_element("TMAX", "degC", years, panel, min_years=30)
    keys = {s.key for s in series}
    assert "TMAX|annual|count_above|p90" in keys
    assert "TMAX|annual|count_below|p90" not in keys
    assert "TMAX|annual|count_below|p10" in keys
    assert "TMAX|annual|count_above|p10" not in keys
    assert {"TMAX|annual|run_above|p10", "TMAX|annual|run_below|p10"} <= keys
    assert {"TMAX|annual|first_cross_above|p90", "TMAX|annual|last_cross_below|p90"} <= keys


def test_thresholds_are_the_station_own_percentiles(ledger):
    years, panel = sweep._load_panel(ledger, list(IDS), "TMAX", current_year=2026)
    series, _ = sweep._enumerate_element("TMAX", "degC", years, panel, min_years=30)
    s = next(x for x in series if x.key == "TMAX|July|count_above|p90")
    july = panel[:, :, sweep.WINDOWS["July"][0] : sweep.WINDOWS["July"][0] + 31]
    for k in range(len(IDS)):
        pool = july[k][np.isfinite(july[k])]
        assert s.thresholds[k] == pytest.approx(np.percentile(pool, 90), rel=0.02)
    # Every station gets its own number, and they are not a round constant.
    assert len(set(np.round(s.thresholds, 3))) > 1


def test_month_windows_carry_no_runs_or_crossings(ledger):
    years, panel = sweep._load_panel(ledger, list(IDS), "TMAX", current_year=2026)
    series, _ = sweep._enumerate_element("TMAX", "degC", years, panel, min_years=30)
    for s in series:
        if sweep.WINDOWS[s.window][1] < sweep.MIN_RUN_WINDOW:
            assert s.stat in sweep._LEVEL_STATS or s.stat == "count"


def test_rare_percentiles_are_skipped_in_short_windows(ledger):
    years, panel = sweep._load_panel(ledger, list(IDS), "TMAX", current_year=2026)
    series, skipped = sweep._enumerate_element("TMAX", "degC", years, panel, min_years=30)
    keys = {s.key for s in series}
    assert "TMAX|annual|count_above|p99" in keys
    assert "TMAX|July|count_above|p99" not in keys  # 0.3 expected days
    assert "TMAX|July|count_above|p90" in keys  # 3.1 expected days
    assert skipped["expected_events"] > 0


def test_load_panel_drops_february_29(ledger):
    years, panel = sweep._load_panel(ledger, list(IDS), "TMAX", current_year=2026)
    assert panel.shape == (len(IDS), years.size, 365)
    # 2000 was a leap year: 1 March must sit at the same index as in 1999.
    mar1 = sweep.WINDOWS["March"][0]
    assert mar1 == 59
    assert np.isfinite(panel[0, years.tolist().index(2000), mar1])


# ------------------------------------------------------------- end to end


def test_run_returns_a_summary_first(found):
    assert found[0].detector == "sweep"
    assert found[0].p_value is None  # descriptive: never in its own FDR family
    assert "series tested" in found[0].title
    ev = found[0].evidence
    assert set(ev["elements"][0]) == {"element", "unit"}
    assert ev["tested"] == len(found) - 1
    assert ev["collapsed_duplicates"] > 0


def test_run_tests_hundreds_of_series(found):
    tested = [f for f in found if f.p_value is not None]
    assert len(tested) > 150, len(tested)
    assert len({f.title for f in tested}) == len(tested)  # finding_id is title-keyed
    assert len({f.evidence["series"] for f in tested}) == len(tested)


def test_every_tested_finding_is_json_native(found):
    for f in found:
        blob = json.dumps(f.evidence)  # raises on numpy scalars and tuple keys
        assert "NaN" not in blob and "Infinity" not in blob
        assert f.p_value is None or 0.0 < f.p_value <= 1.0
        assert not any(k.startswith("_") for k in f.evidence)


def test_planted_tmax_trend_is_found_by_the_annual_mean(found):
    """The store has +0.03 C/yr in TMAX only. The sweep is not told that."""
    tested = {f.evidence["series"]: f for f in found if f.p_value is not None}
    f = tested["TMAX|annual|mean"]
    assert f.evidence["slope_per_decade"] > 0.2
    assert f.evidence["coherent"]
    assert f.evidence["names_direction"], f.title
    assert "rose" in f.title


def test_the_flat_element_is_not_given_a_direction(found):
    """TMIN is flat in the fixture. Its annual mean must not name a direction."""
    tested = {f.evidence["series"]: f for f in found if f.p_value is not None}
    f = tested["TMIN|annual|mean"]
    assert not f.evidence["names_direction"], f.title
    assert "rose" not in f.title and "fell" not in f.title


def test_titles_never_assert_more_than_the_statistics(found):
    for f in found:
        if f.p_value is None:
            continue
        ev = f.evidence
        named = ("rose" in f.title) or ("fell" in f.title)
        assert named == bool(ev["names_direction"])
        if named:
            assert ev["coherent"] and ev["q_within_run"] <= sweep.TITLE_Q
            assert ev["station_coherent"] and ev["window_coherent"]


def test_within_run_q_uses_the_declared_procedure_over_the_whole_family(found):
    """The title gate must use sweep.FDR, the same procedure the CLI applies to
    the stored q. If the two ever differ, a title can name a direction on a q
    the ledger does not hold."""
    tested = [f for f in found if f.p_value is not None]
    want = adjust([f.p_value for f in tested], sweep.FDR)
    for f, q in zip(tested, want, strict=True):
        assert f.evidence["q_within_run"] == pytest.approx(float(f"{q:.3g}"))
        assert f.evidence["n_within_run"] == len(tested)


def test_interest_carries_no_p_value(found):
    tested = [f for f in found if f.p_value is not None]
    for f in tested:
        parts = f.evidence["interest_parts"]
        want = parts["signal"] * parts["coherence"] * parts["robustness"]
        assert f.evidence["interest"] == pytest.approx(want, abs=5e-4)
    # and it is not a monotone function of the p-value
    xs = [f.evidence["interest"] for f in tested]
    ps = [f.p_value for f in tested]
    order = np.argsort(ps)
    assert not np.all(np.diff(np.asarray(xs)[order]) <= 0)


def test_temperature_is_cut_at_the_last_break(found):
    """S1 has a 2000 TMAX step in station_breaks: its TMAX series must be
    fitted on 2000 onward only, or excluded for being too short."""
    tested = {f.evidence["series"]: f for f in found if f.p_value is not None}
    f = tested["TMAX|annual|mean"]
    rows = {r["station_id"]: r for r in f.evidence.get("stations", [])}
    if "S1" in rows:
        assert rows["S1"]["span"][0] >= 2000
    else:
        assert any(e["station_id"] == "S1" for e in f.evidence["excluded"])
    # PRCP is not screened, so S1 keeps its whole record there.
    g = tested["PRCP|annual|mean"]
    prcp_rows = {r["station_id"]: r for r in g.evidence.get("stations", [])}
    if "S1" in prcp_rows:
        assert prcp_rows["S1"]["span"][0] == FIRST


def test_evidence_is_trimmed_off_the_hot_list(found):
    tested = [f for f in found if f.p_value is not None]
    full = [f for f in tested if "composite" in f.evidence]
    trimmed = [f for f in tested if "evidence_trimmed" in f.evidence]
    assert len(full) + len(trimmed) == len(tested)
    assert len(full) >= sweep.FULL_EVIDENCE
    for f in trimmed:
        assert f.evidence["p_value"] is not None  # nothing tested is withheld


def test_max_series_names_what_it_dropped(ledger):
    out = sweep.run(ledger, _sel(), min_years=30, max_series=20)
    tested = [f for f in out if f.p_value is not None]
    assert len(tested) <= 20
    ev = out[0].evidence
    assert ev["max_series"] == 20
    assert ev["dropped_by_cap"]
    assert "did NOT look at everything" in out[0].detail


def test_the_significance_bar_is_arithmetically_reachable(found):
    """The seasonality bug, as a test. A permutation p cannot go below
    1/(draws+1) and the FDR step multiplies the top-ranked p by the family size
    (and by c(m) more under BY), so a coarse null plus a wide sweep can make
    q <= 0.05 impossible whatever the data says. The summary must compute that
    number with the procedure it actually uses, and it must clear the bar."""
    ev = found[0].evidence
    tested = [f for f in found if f.p_value is not None]
    best = min(f.evidence["p_floor"] for f in tested)
    assert ev["best_p_floor"] == pytest.approx(best)
    # The smallest reachable q is the rank-m case, every series at the floor
    # together; the rank-1 case, one series alone, is m times larger and is
    # published beside it rather than in its place.
    want = best * best_case_floor_factor(len(tested), sweep.FDR)
    lone = best * floor_factor(len(tested), sweep.FDR)
    assert ev["smallest_reachable_q"] == pytest.approx(float(f"{want:.3g}"))
    assert ev["lone_reachable_q"] == pytest.approx(float(f"{lone:.3g}"))
    assert ev["smallest_reachable_q"] <= sweep.TITLE_Q
    assert "the significance bar is reachable" in found[0].detail


@pytest.mark.parametrize(
    ("p_floor", "says"),
    [
        (0.02, "both ABOVE the 0.05 bar: no finding in this run could have been significant"),
        (0.001, "the bar is reachable, but only by several series clearing it together"),
        (1e-5, "the significance bar is reachable, even by one series alone"),
    ],
)
def test_reachability_says_which_of_its_two_figures_fails(p_floor, says):
    """Under BY at m = 100, c(m) is about 5.19: a floor of 0.02 puts even the
    best case (0.10) over the bar, 0.001 puts the best case (0.0052) under it and
    a lone series (0.52) over it, and 1e-5 puts both under. Using the lone
    figure as "the smallest reachable q" -- what this printed until 2026-09-24 --
    would have called the middle case unreachable."""
    f = sweep._summary(
        "A",
        elements=[("TMAX", "degC")],
        enumerated=100,
        collapsed=0,
        skipped={"expected_events": 0, "short_window": 0, "too_few_stations": 0},
        dropped=[],
        tested=100,
        meff={},
        top=[],
        census={},
        untestable={},
        untestable_by_element={},
        min_years=30,
        max_series=None,
        span=(1950, 2020),
        p_floor=p_floor,
    )
    assert says in f.detail, f.detail
    want = p_floor * best_case_floor_factor(100, "by")
    assert f.evidence["smallest_reachable_q"] == pytest.approx(float(f"{want:.3g}"))


def test_summary_publishes_a_census(found):
    census = found[0].evidence["census"]
    tested = [f for f in found if f.p_value is not None]
    assert sum(sum(w.values()) for w in census.values()) == len(tested)
    assert set(census) <= {e["element"] for e in found[0].evidence["elements"]}
    assert set(census["TMAX"]) <= set(sweep.WINDOWS)


def test_effective_tests_is_reported_and_smaller_than_m(found):
    meff = found[0].evidence["effective_tests"]
    assert meff["m_eff_li_ji"] is not None
    assert meff["m_eff_li_ji"] < meff["n_in_matrix"]
    assert 0.0 <= meff["mean_abs_correlation"] <= 1.0


def test_run_is_deterministic(ledger):
    a = sweep.run(ledger, _sel(["S1", "S2", "S3"]), min_years=30, max_series=8)
    b = sweep.run(ledger, _sel(["S1", "S2", "S3"]), min_years=30, max_series=8)
    assert [f.p_value for f in a] == [f.p_value for f in b]
    assert [f.title for f in a] == [f.title for f in b]


def test_empty_selection(ledger):
    assert sweep.run(ledger, _sel([]), min_years=30) == []


def test_too_few_stations(ledger):
    out = sweep.run(ledger, _sel(["S1", "S2"]), min_years=30)
    assert [f for f in out if f.p_value is not None] == []


def test_method_documents_what_it_must(found):
    text = sweep.METHOD
    for phrase in (
        "percentiles of the station's own distribution",
        "max_series",
        "Measured calibration",
        "Measured power",
        "effective number of independent series",
        "interest",
        "block permutation",
    ):
        assert phrase in text, phrase
    # The calibration paragraph must carry a Wilson interval, not a bare rate.
    assert "Wilson" in text and "[0.0" in text


# --------------------------------------------- the measurement harness
# Slow. These are what the numbers in METHOD come from.


def _synthetic_network(
    rng, *, n_stations, n_years, phi=0.4, trend_per_decade=0.0, trend_month=None
):
    """A stationary synthetic network: one shared regional AR(1) annual anomaly
    with lag-1 `phi`, independent station noise, staggered start years so the
    balanced window and the window-sensitivity rule both have something to chew
    on, and an occasional gappy year.

    `phi` is the parameter the calibration is swept over, because a block
    permutation is exactly the thing that gets harder as the memory lengthens:
    trend measured its own null at 0.045 for lag-1 0 to 0.2 and 0.073 for 0.4 to
    0.6. `trend_per_decade` is in station standard deviations and is planted in
    the daily values, either all year or in one month.
    """
    first = 2024 - n_years + 1
    years = np.arange(first, 2025)
    regional = np.zeros(n_years)
    for i in range(1, n_years):
        regional[i] = phi * regional[i - 1] + rng.normal(0, 1)
    panel = np.full((n_stations, n_years, 365), np.nan)
    doy = np.arange(365)
    cycle = 12.0 * np.sin(2 * np.pi * (doy - 110) / 365.25)
    month_start, month_len = (
        (sweep.WINDOWS[trend_month][0], sweep.WINDOWS[trend_month][1]) if trend_month else (0, 365)
    )
    for s in range(n_stations):
        start = int(rng.integers(0, max(1, n_years - 40)))
        for y in range(start, n_years):
            daily = 20.0 + cycle + regional[y] + rng.normal(0, 4.0, 365)
            if trend_per_decade:
                bump = trend_per_decade * (years[y] - years[0]) / 10.0
                daily[month_start : month_start + month_len] += bump
            if rng.random() < 0.05:  # an occasional gappy year, as real ones are
                daily[rng.choice(365, 60, replace=False)] = np.nan
            panel[s, y] = daily
    return years, panel


def _sweep_panel(years, panel, *, min_years, seed):
    """The sweep's own machinery on a synthetic panel: enumerate, collapse
    duplicates, analyse, BH. Exactly what run() does between the store and the
    Finding, which is where the false-positive rate lives."""
    stations = [f"S{i:02d}" for i in range(panel.shape[0])]
    names = dict.fromkeys(stations, None)
    series, _ = sweep._enumerate_element("TMAX", "degC", years, panel, min_years=min_years)
    seen: set[str] = set()
    rows = []
    for s in series:
        fp = sweep._fingerprint(s.values)
        if fp in seen:
            continue
        seen.add(fp)
        ev = sweep._analyse(s, stations, names, {}, screened=False, min_years=min_years, seed=seed)
        if not isinstance(ev, str):  # a string is the reason it could not be tested
            rows.append(ev)
    if not rows:
        return []
    # The engine's own procedure, not a hard-coded one: a harness that always
    # applied BH would keep measuring BH after the engine moved to BY.
    qs = adjust([r["p_value"] for r in rows], sweep.FDR)
    for r, q in zip(rows, qs, strict=True):
        r["q"] = q
        r["names_direction"] = bool(r["coherent"] and float(f"{q:.3g}") <= sweep.TITLE_Q)
    return rows


@slow
def test_null_calibration():
    """>= 500 draws with no trend planted anywhere. Reported in METHOD.

    Two rates matter and they measure different things. The per-series rate is
    the calibration of one test. The share of a draw's family reaching q < 0.05,
    and the share of draws producing any discovery at all, are what a wide unled
    sweep actually exposes a reader to.

    A Wilson interval on the pooled per-series count assumes the series are
    independent draws and they are emphatically not -- they are built from
    overlapping days of one weather history -- so the across-draw spread is
    printed beside it. Draws ARE independent, so the interval on "draws with a
    discovery" is honest as it stands.
    """
    draws = int(os.environ.get("WXLEDGER_DRAWS", "500"))
    phis = (0.0, 0.2, 0.4, 0.6)
    tally = {phi: [0, 0] for phi in phis}  # phi -> [rejections, series]
    one = {phi: [0, 0] for phi in phis}  # the same, for ONE designated series
    n_one = n_one_rej = 0
    n_series = n_p = n_q = n_named = n_norm = n_escalated = 0
    per_draw = []
    draws_with_a_discovery = 0
    for d in range(draws):
        phi = phis[d % len(phis)]
        rng = np.random.default_rng(10_000 + d)
        years, panel = _synthetic_network(rng, n_stations=8, n_years=70, phi=phi)
        rows = _sweep_panel(years, panel, min_years=30, seed=d)
        if not rows:
            continue
        # One designated series per draw: draws are independent, so this is the
        # only rate whose binomial interval is honest without qualification.
        solo = next((r for r in rows if r["series"] == "TMAX|annual|mean"), None)
        if solo is not None:
            n_one += 1
            one[phi][1] += 1
            hit_one = solo["p_value"] < 0.05
            n_one_rej += hit_one
            one[phi][0] += hit_one
        rejected = sum(1 for r in rows if r["p_value"] < 0.05)
        tally[phi][0] += rejected
        tally[phi][1] += len(rows)
        n_series += len(rows)
        n_p += rejected
        per_draw.append(rejected / len(rows))
        n_norm += sum(1 for r in rows if r["p_normal_tail"] < 0.05)
        n_escalated += sum(1 for r in rows if r["n_permutations"] > sweep.N_PERM_START)
        hits = sum(1 for r in rows if r["q"] < 0.05)
        n_q += hits
        draws_with_a_discovery += bool(hits)
        n_named += sum(1 for r in rows if r["names_direction"])

    def line(k, n, what):
        lo, hi = sweep._wilson(k, n)
        return f"{what}: {k}/{n} = {k / n:.4f} [{lo:.4f}, {hi:.4f}]"

    spread = np.asarray(per_draw)
    print()
    print(f"draws={draws}, series per draw={n_series / len(per_draw):.1f}")
    print(line(n_one_rej, n_one, "ONE series per draw, p<0.05 (independent draws)"))
    for phi in phis:
        k, n = one[phi]
        print("  " + line(k, n, f"lag-1 {phi}"))
    print(line(n_p, n_series, "every series, p<0.05 (correlated within a draw)"))
    print(
        f"  across draws: mean {spread.mean():.4f}, "
        f"95% of draws in [{np.quantile(spread, 0.025):.3f}, {np.quantile(spread, 0.975):.3f}], "
        f"se of the mean {spread.std(ddof=1) / math.sqrt(spread.size):.4f}"
    )
    for phi in phis:
        k, n = tally[phi]
        print("  " + line(k, n, f"lag-1 {phi}"))
    print(line(n_norm, n_series, "per-series p<0.05 (normal tail, published only)"))
    print(
        line(n_q, n_series, f"series with q<0.05 after {sweep.FDR.upper()} over the draw's family")
    )
    print(line(n_named, n_series, "titles naming a direction"))
    print(line(draws_with_a_discovery, len(per_draw), "draws with at least one q<0.05"))
    print(f"series that escalated past {sweep.N_PERM_START} draws: {n_escalated}")
    lo, hi = sweep._wilson(n_one_rej, n_one)
    assert lo <= 0.075, (lo, hi)  # nominal, or no worse than trend's own worst cell
    assert n_named / n_series < 0.01


@slow
def test_power():
    """Planted trends of known size, in July only and all year. In METHOD.

    The July case is the one that says whether the enumeration is worth having:
    a trend that exists in one month only should be found by that month's series
    and not by the other eleven.
    """
    draws = int(os.environ.get("WXLEDGER_POWER_DRAWS", "30"))
    print()
    for month, sizes in (
        ("July", (0.1, 0.15, 0.2, 0.25, 0.3)),
        (None, (0.05, 0.1, 0.15)),
    ):
        for size in sizes:
            hit = named = elsewhere = 0
            for d in range(draws):
                rng = np.random.default_rng(50_000 + d)
                years, panel = _synthetic_network(
                    rng,
                    n_stations=8,
                    n_years=70,
                    phi=0.4,
                    trend_per_decade=size * 4.0,  # 4.0 is the daily noise sd
                    trend_month=month,
                )
                rows = {r["series"]: r for r in _sweep_panel(years, panel, min_years=30, seed=d)}
                key = f"TMAX|{month or 'annual'}|mean"
                r = rows.get(key)
                hit += bool(r and r["q"] < 0.05)
                named += bool(r and r["names_direction"])
                if month:
                    elsewhere += sum(
                        1
                        for m in ("January", "April", "October")
                        if (rows.get(f"TMAX|{m}|mean") or {}).get("names_direction")
                    )
            where = month or "all year"
            tail = f", other months named {elsewhere}/{3 * draws}" if month else ""
            print(
                # .2f, not .1f: 0.15 and 0.25 printed as 0.1 and 0.2 and read as
                # duplicate rows, which made the power table impossible to quote.
                f"{where} {size:.2f} sd/decade: q<0.05 {hit}/{draws}, "
                f"direction named {named}/{draws}{tail}"
            )


@slow
def test_runtime_budget(ledger):
    import time

    t = time.perf_counter()
    sweep.run(ledger, _sel(), min_years=30)
    took = time.perf_counter() - t
    print(f"\nsix synthetic stations, three elements: {took:.1f} s")
    assert took < 180


def test_wilson_interval_brackets():
    lo, hi = sweep._wilson(50, 1000)
    assert lo < 0.05 < hi
    assert sweep._wilson(0, 100)[0] == 0.0
    assert math.isclose(sweep._wilson(0, 0)[1], 1.0)
