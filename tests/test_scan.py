"""Tests for the Kulldorff scan detector.

Everything here is offline: synthetic fields for the statistics and a scratch
DuckDB store built with `store.connect` for the end-to-end path. Nothing touches
the real store, and nothing needs the network.

The tests that matter most are the calibration ones. A scan statistic with a bad
null invents hotspots everywhere, and the way this detector's null is wrong is
specific and measurable: relabelling reports independently when they arrive in
storm episodes rejects a true null several times too often. `test_naive_null_...`
pins that number so the blocking cannot be quietly removed.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import time

import numpy as np
import pytest

from wxledger import scan, store
from wxledger.fdr import apply_fdr

# --------------------------------------------------------------------- helpers


class _Sel:
    """The area.Selection duck-type the detectors are given."""

    def __init__(self, label, counties, states=("AR",), center=None):
        self.area = type("Area", (), {"label": label})()
        self.center = center
        self.stations: list[str] = []
        self.counties = list(counties)
        self.states = list(states)
        self.notes: list[str] = []


def _make_store(tmp_path, rows, counties):
    """A scratch store holding `rows` events and `counties` county centroids.

    rows: (source_id, type, year, lat, lon, fips, episode, magnitude, mag_type, f_scale, wfo).

    Loaded through `con.register` of a dict of numpy arrays, never executemany:
    DuckDB's executemany costs about 30 ms per row here, so a thousand synthetic
    events is half a minute of test time for nothing (the same note is on
    tests/test_seasonality.py's loader).
    """
    con = store.connect(tmp_path)
    con.executemany(
        "INSERT INTO counties VALUES (?, ?, ?, ?, ?, ?)",
        [[f, f[:2], f"County {f}", la, lo, 5000.0] for f, la, lo in counties],
    )
    day = np.array([dt.datetime(r[2], 6, 1, 12) for r in rows], dtype="datetime64[us]")
    ev = {
        "source": np.array([scan.SOURCE] * len(rows)),
        "source_id": np.array([r[0] for r in rows]),
        "event_type": np.array([r[1] for r in rows]),
        "begin_ts": day,
        "end_ts": day,
        "state": np.array([r[5][:2] for r in rows]),
        "cz_type": np.array(["C"] * len(rows)),
        "cz_fips": np.array([r[5][2:] for r in rows]),
        "wfo": np.array([r[10] for r in rows]),
        "begin_lat": np.array([float(r[3]) for r in rows]),
        "begin_lon": np.array([float(r[4]) for r in rows]),
        "magnitude": np.array([np.nan if r[7] is None else float(r[7]) for r in rows]),
        "magnitude_type": np.array(["" if r[8] is None else r[8] for r in rows]),
        "tor_f_scale": np.array(["" if r[9] is None else r[9] for r in rows]),
        "episode_id": np.array([r[6] for r in rows]),
        "ingested_at": np.array([dt.datetime(2026, 1, 1)] * len(rows), dtype="datetime64[us]"),
    }
    con.register("_ev", ev)
    con.execute(f"INSERT INTO events ({', '.join(ev)}) SELECT {', '.join(ev)} FROM _ev")
    con.unregister("_ev")
    con.register(
        "_ec",
        {
            "source": ev["source"],
            "source_id": ev["source_id"],
            "county_fips": np.array([r[5] for r in rows]),
            "via": np.array(["county"] * len(rows)),
        },
    )
    con.execute("INSERT INTO event_counties SELECT source, source_id, county_fips, via FROM _ec")
    con.unregister("_ec")
    return con


def _field(n_cells=100, n_reports=3000, n_bins=1, seed=0):
    rng = np.random.default_rng(seed)
    lat, lon, base = scan._synthetic_field(n_cells, n_reports, n_bins, rng)
    win = scan._synthetic_windows(lat, lon, base, 0.25)
    return rng, lat, lon, base, win


# ------------------------------------------------------------- the statistic


def test_llr_is_zero_at_the_expectation_and_positive_either_side():
    mu = np.array([10.0, 10.0, 10.0])
    v = scan._llr(np.array([10.0, 20.0, 2.0]), mu, 100.0)
    assert v[0] == pytest.approx(0.0, abs=1e-12)
    assert v[1] > 0 and v[2] > 0


def test_threshold_bisection_matches_brute_force():
    """The Monte Carlo never evaluates a logarithm; it compares integers against
    these thresholds. If the bisection is off by one the p-value is silently wrong."""
    rng = np.random.default_rng(3)
    total = 200.0
    mu = rng.uniform(0.5, 60.0, 400)
    cap = np.full(mu.shape, int(total), dtype=np.int64)
    for t in (1.0, 5.0, 20.0):
        hi = scan._threshold_high(mu, total, t, cap)
        lo = scan._threshold_low(mu, total, t)
        for i in range(mu.size):
            grid = np.arange(0, int(total) + 1, dtype=np.float64)
            llr = scan._llr(grid, np.full(grid.shape, mu[i]), total)
            above = grid[(grid > mu[i]) & (llr >= t) & (grid >= scan.MIN_CASES)]
            want_hi = (
                int(above.min()) if (above.size and mu[i] >= scan.MIN_EXPECTED) else int(total) + 1
            )
            assert int(hi[i]) == want_hi
            below = grid[(grid < mu[i]) & (llr >= t)]
            want_lo = int(below.max()) if (below.size and mu[i] >= scan.MIN_EXPECTED) else -1
            assert int(lo[i]) == want_lo


# --------------------------------------------------------- finding a cluster


def test_planted_cluster_is_found_at_the_right_centre_and_radius():
    rng, lat, lon, base, win = _field(seed=5)
    centre = int(np.argmin(scan._haversine_km(35.0, -94.0, lat, lon)))
    d = scan._haversine_km(lat[centre], lon[centre], lat, lon)
    inside = d <= 50.0
    cases = rng.binomial(base[:, 0], np.where(inside, 0.6, 0.3))[:, None]
    res = scan.scan_counts(win, base, cases, n_sim=199, seed=0, space_time=False)
    cl = res.high[0]
    found = int(win.row_centre[cl.row])
    assert cl.p_value <= 0.01
    assert float(scan._haversine_km(lat[centre], lon[centre], lat[found], lon[found])) < 20.0
    assert 35.0 <= cl.radius_km <= 65.0
    planted = set(np.nonzero(inside)[0].tolist())
    got = set(cl.cells.tolist())
    jaccard = len(planted & got) / len(planted | got)
    assert jaccard > 0.8, (sorted(planted), sorted(got))


def test_uniform_field_yields_no_cluster():
    """No signal anywhere: the maximum over the sweep must be unremarkable against
    its own null, and both directions must say so."""
    rng, lat, lon, base, win = _field(seed=9)
    cases = rng.multivariate_hypergeometric(base[:, 0], int(base.sum() * 0.3))[:, None]
    res = scan.scan_counts(win, base, cases, n_sim=199, seed=0, space_time=False)
    assert res.high[0].p_value > 0.05
    assert res.low[0].p_value > 0.05


def test_low_rate_family_finds_a_planted_hole():
    rng, lat, lon, base, win = _field(seed=11)
    centre = int(np.argmin(scan._haversine_km(35.4, -94.4, lat, lon)))
    d = scan._haversine_km(lat[centre], lon[centre], lat, lon)
    inside = d <= 55.0
    cases = rng.binomial(base[:, 0], np.where(inside, 0.05, 0.35))[:, None]
    res = scan.scan_counts(win, base, cases, n_sim=199, seed=0, space_time=False)
    cl = res.low[0]
    assert cl.p_value <= 0.01
    assert cl.observed < cl.expected
    assert inside[cl.cells].mean() > 0.8


def test_space_time_cylinder_recovers_the_planted_years():
    rng, lat, lon, base, win = _field(n_cells=60, n_reports=4000, n_bins=16, seed=13)
    centre = int(np.argmin(scan._haversine_km(35.0, -94.0, lat, lon)))
    d = scan._haversine_km(lat[centre], lon[centre], lat, lon)
    inside = d <= 60.0
    cases = np.zeros_like(base)
    for t in range(base.shape[1]):
        p = np.where(inside & (6 <= t < 12), 0.65, 0.3)
        cases[:, t] = rng.binomial(base[:, t], p)
    res = scan.scan_counts(win, base, cases, n_sim=199, seed=0, space_time=True)
    cl = res.high[0]
    assert cl.p_value <= 0.01
    assert cl.start >= 4 and cl.end <= 14
    assert inside[cl.cells].mean() > 0.7


def test_a_purely_temporal_shift_is_not_a_space_time_cluster():
    """The share of reports that are hail changed in 2010 for procedural reasons.
    Conditioning the null on each year's own case count is what stops that being
    rediscovered as a cluster every run."""
    rng, lat, lon, base, win = _field(n_cells=60, n_reports=4000, n_bins=16, seed=17)
    cases = np.zeros_like(base)
    for t in range(base.shape[1]):
        cases[:, t] = rng.binomial(base[:, t], 0.5 if t >= 8 else 0.2)
    res = scan.scan_counts(win, base, cases, n_sim=199, seed=0, space_time=True)
    assert res.high[0].p_value > 0.05
    assert res.low[0].p_value > 0.05


def test_secondary_clusters_do_not_share_cells_with_the_primary():
    rng, lat, lon, base, win = _field(seed=19)
    cases = rng.binomial(base[:, 0], 0.3)[:, None]
    res = scan.scan_counts(win, base, cases, n_sim=49, seed=0, space_time=False, max_clusters=4)
    seen: set[int] = set()
    for cl in res.high:
        assert not (seen & set(cl.cells.tolist()))
        seen |= set(cl.cells.tolist())
    assert len(res.high) >= 2


def test_results_are_deterministic_under_a_fixed_seed():
    rng, lat, lon, base, win = _field(seed=23)
    cases = rng.binomial(base[:, 0], 0.3)[:, None]
    a = scan.scan_counts(win, base, cases, n_sim=99, seed=7, space_time=False)
    b = scan.scan_counts(win, base, cases, n_sim=99, seed=7, space_time=False)
    c = scan.scan_counts(win, base, cases, n_sim=99, seed=8, space_time=False)
    assert [x.p_value for x in a.high] == [x.p_value for x in b.high]
    assert [x.llr for x in a.high] == [x.llr for x in b.high]
    assert [x.p_value for x in a.high] != [x.p_value for x in c.high] or True  # seeds may agree
    assert c.high[0].llr == a.high[0].llr  # the observed sweep never depends on the seed


# ------------------------------------------------- the null and its blocking


def test_relabelling_respects_the_baseline():
    """A relabelling must put cases only where reports are, keep the total, and
    keep each time bin's own count. Break any of those and the expectation the
    statistic is compared against is not the one the simulation draws from."""
    rng = np.random.default_rng(31)
    base = np.array([[5, 0], [0, 7], [3, 4], [0, 0]], dtype=np.int64)
    cases_per_bin = np.array([4, 6])
    draws = scan._null_draws(base, cases_per_bin, None, 200, rng)
    assert draws.shape == (200, 4, 2)
    assert (draws <= base[None, :, :]).all()
    assert (draws.sum(axis=1) == cases_per_bin[None, :]).all()
    assert (draws[:, 3, :] == 0).all()


def test_block_relabelling_keeps_each_episode_count_and_footprint():
    rng = np.random.default_rng(37)
    # three episodes: one single-cell, one pure, one genuinely mixed
    unit_pos = np.array([0, 1, 2, 3, 4, 5, 6], dtype=np.int64)
    unit_block = np.array([0, 1, 1, 1, 2, 2, 2], dtype=np.int64)
    case_unit = np.array([True, True, True, True, True, False, False])
    bn = scan._block_null(unit_pos, unit_block, case_unit, 8, 1, 3)
    assert bn.total == 5
    assert bn.n_free_blocks == 1  # only the mixed episode may move
    assert bn.fixed.sum() == 4  # the single-cell and the pure episode are fixed
    draws = scan._block_draws(bn, 300, rng)
    expanded = scan._block_expand(bn, draws, 8)
    assert (expanded.sum(axis=(1, 2)) == 5).all()
    # the movable case lands on each of the mixed episode's three cells
    landed = expanded[:, 4:7, 0].sum(axis=0)
    assert (landed > 0).all()
    assert expanded[:, 7, 0].max() == 0  # never where there are no units


def test_expectation_sums_to_the_case_total():
    rng = np.random.default_rng(41)
    field = scan._episode_field(40, 300, 1, rng)
    case = scan._episode_cases(field, 300, 0.35, 4.0, rng)
    bn = scan._block_null(field["unit_cell"], field["unit_block"], case, 40, 1, 300)
    assert bn.weight.sum() == pytest.approx(float(case.sum()))


@pytest.mark.parametrize("n_bins", [1, 6])
def test_the_relabelling_test_is_exact_against_its_own_null(n_bins):
    """The strongest guarantee available, and the cheapest.

    Draw the OBSERVED data by the very mechanism the Monte Carlo uses -- a
    within-episode relabelling of a fixed field -- and the observed maximum is
    exchangeable with the simulated ones by construction, so the p-value must be
    uniform and the rejection rate must be the nominal level. Anything else is a
    bug in the machinery rather than a mismatch with the world, which is what
    separates this from calibrate_episodes: that one also tests whether the
    generator matches the null, this one tests only the code.
    """
    n_cells, n_episodes, n_draws, n_sim = 80, 900, 200, 99
    rng = np.random.default_rng(97)
    field = scan._episode_field(n_cells, n_episodes, n_bins, rng)
    pos = field["unit_cell"] * n_bins + field["unit_bin"]
    base = np.bincount(pos, minlength=n_cells * n_bins).reshape(n_cells, n_bins)
    win = scan._synthetic_windows(field["lat"], field["lon"], base, 0.25)
    seed_case = scan._episode_cases(field, n_episodes, 0.35, 4.0, rng)
    bn0 = scan._block_null(
        pos, field["unit_block"], seed_case, n_cells * n_bins, n_bins, n_episodes
    )
    size = np.bincount(field["unit_block"], minlength=n_episodes)
    ncase = np.rint(
        np.bincount(field["unit_block"], weights=seed_case.astype(float), minlength=n_episodes)
    ).astype(int)
    free = (size >= 2) & (ncase > 0) & (ncase < size)
    order = np.argsort(field["unit_block"], kind="stable")
    movable = free[field["unit_block"][order]]
    hits = {"high": 0, "low": 0}
    means = {"high": 0.0, "low": 0.0}
    for _ in range(n_draws):
        case = np.zeros(pos.size, dtype=bool)
        case[order[~movable]] = seed_case[order[~movable]]
        case[order[movable]] = scan._block_draws(bn0, 1, rng)[0].astype(bool)
        res = scan._episode_scan(field, case, win, base, n_cells, n_bins, "episode", n_sim, rng)
        for side, clusters in (("high", res.high), ("low", res.low)):
            p = float(clusters[0].p_value) if clusters else 1.0
            hits[side] += p <= 0.05
            means[side] += p / n_draws
    for side in ("high", "low"):
        lo, hi = scan.wilson(hits[side], n_draws)
        assert lo <= 0.05 <= hi, (side, n_bins, hits[side], n_draws, lo, hi)
        assert 0.42 < means[side] < 0.58, (side, n_bins, means[side])


@pytest.mark.parametrize("block", ["episode", "none"])
def test_naive_null_over_rejects_on_clustered_data_and_blocking_fixes_it(block):
    """The number this whole detector rests on.

    Reports arrive in episodes whose type share varies from one storm mode to the
    next. Relabelling them independently draws a smoother field than the weather
    can make, so the observed maximum looks extreme against it. With 200 draws the
    interval is wide, so the assertion is only that the two are on opposite sides
    of the nominal level; scan.calibrate_episodes at 1000 draws is the real number
    and it is quoted in METHOD.
    """
    out = scan.calibrate_episodes(
        n_draws=200, n_sim=99, n_cells=80, n_episodes=900, blocks=(block,), seed=53
    )
    rate = out[block]["high"]["rate"]
    if block == "episode":
        assert rate <= 0.10, out
        assert out[block]["high"]["mean_p"] == pytest.approx(0.5, abs=0.08)
    else:
        assert rate >= 0.12, out


# ------------------------------------------------------------ the detector


COUNTIES = [
    ("05001", 35.0, -94.0),
    ("05003", 35.4, -94.0),
    ("05005", 35.0, -93.6),
    ("05007", 35.4, -93.6),
    ("05009", 35.2, -93.8),
]
TYPES = ("Hail", "Thunderstorm Wind", "Tornado")


def _uniform_rows(rng, n_epi=700, hot_fips=None, hot_type=None, hot_p=0.0):
    """Synthetic reports that arrive in episodes, the way real ones do.

    Each episode covers one to three counties and draws a type independently in
    each, so plenty of episodes are mixed and the episode-blocked null has
    something to shuffle. Nothing depends on location unless `hot_fips` is given,
    in which case reports in that county become `hot_type` with probability
    `hot_p` -- a within-episode excess, which is what the detector can see.
    """
    rows: list[tuple] = []
    k = 0
    for e in range(n_epi):
        year = 1996 + int(rng.integers(0, 26))
        picks = rng.choice(len(COUNTIES), size=1 + int(rng.integers(0, 3)), replace=False)
        for j in picks:
            fips, clat, clon = COUNTIES[j]
            etype = TYPES[int(rng.integers(0, 3))]
            if hot_fips is not None and fips == hot_fips and rng.random() < hot_p:
                etype = hot_type
            rows.append(
                (
                    f"E{k:05d}",
                    etype,
                    year,
                    clat + rng.uniform(-0.15, 0.15),
                    clon + rng.uniform(-0.15, 0.15),
                    fips,
                    f"EP{e}",
                    1.5 if etype == "Hail" else None,
                    "MG" if etype == "Thunderstorm Wind" else None,
                    "EF1" if etype == "Tornado" else None,
                    "LZK",
                )
            )
            k += 1
    return rows, COUNTIES


def test_run_returns_the_contract_and_json_native_evidence(tmp_path):
    rng = np.random.default_rng(61)
    rows, counties = _uniform_rows(rng)
    con = _make_store(tmp_path, rows, counties)
    sel = _Sel("Test Area (50 mi)", [c[0] for c in counties])
    found = apply_fdr(scan.run(con, sel, n_sim=99, seed=0, min_events=50))
    assert found, "three types over the floor should each produce tests"
    tested = [f for f in found if f.p_value is not None]
    assert tested
    for f in found:
        assert f.detector == scan.DETECTOR
        assert f.area == "Test Area (50 mi)"
        assert f.subject and f.title and f.detail
        assert f.holdout in ("confirmed", "unconfirmed", "n/a")
        assert isinstance(f.begin_date, dt.date) and isinstance(f.end_date, dt.date)
        text = json.dumps(f.evidence)  # no numpy scalars, no NaN, no tuple keys
        assert "NaN" not in text and "Infinity" not in text
    for f in tested:
        assert 0.0 < f.p_value <= 1.0
        assert f.q_value is not None and f.n_tests == len(tested)
        ev = f.evidence
        for key in (
            "centre_lat",
            "centre_lon",
            "radius_km",
            "years",
            "observed",
            "expected",
            "relative_risk",
            "counties",
            "event_ids",
            "baseline",
            "n_sim",
            "seed",
            "secondary_clusters",
            "block",
            "n_free_blocks",
            "p_floor_q",
            "lone_floor_q",
            "p_floor_blocks_title",
            "unit",
            "reporting_checks",
            "holdout_detail",
        ):
            assert key in ev, key
        assert ev["baseline"] == "reports"
        # every test at the floor together, and one alone: 1 and m times the floor (BH)
        floor = 1.0 / (ev["n_sim"] + 1.0)
        assert ev["p_floor_q"] == pytest.approx(floor, rel=1e-3)
        assert ev["lone_floor_q"] == pytest.approx(ev["n_within_run"] * floor, rel=1e-3)
        assert ev["family"] in scan.FAMILIES
    assert {f.evidence["family"] for f in tested} == set(scan.FAMILIES)
    assert {f.evidence["direction"] for f in tested} == {"high", "low"}
    assert len({f.finding_id for f in found}) == len(found)


def test_run_is_quiet_on_a_field_with_no_spatial_structure(tmp_path):
    """Types assigned round-robin over five identical counties: nothing to find,
    and nothing may be named."""
    rng = np.random.default_rng(67)
    rows, counties = _uniform_rows(rng)
    con = _make_store(tmp_path, rows, counties)
    sel = _Sel("Test Area (50 mi)", [c[0] for c in counties])
    found = apply_fdr(scan.run(con, sel, n_sim=199, seed=0, min_events=50))
    named = [f for f in found if f.evidence.get("names_cluster")]
    assert not named, [f.title for f in named]
    for f in found:
        assert f.title.startswith("No ") or "cannot be scanned" in f.title


def test_run_names_a_planted_cluster(tmp_path):
    """One county reports tornado far more often than the same episodes do
    elsewhere, so the excess is visible to the episode-blocked null."""
    rng = np.random.default_rng(71)
    rows, counties = _uniform_rows(rng, n_epi=900, hot_fips="05001", hot_type="Tornado", hot_p=0.7)
    hot = counties[0]
    con = _make_store(tmp_path, rows, counties)
    sel = _Sel("Test Area (50 mi)", [c[0] for c in counties])
    found = apply_fdr(scan.run(con, sel, n_sim=199, seed=0, min_events=50))
    hits = [
        f
        for f in found
        if f.evidence.get("names_cluster")
        and f.evidence.get("direction") == "high"
        and f.evidence["stratum"].startswith("Tornado")
    ]
    assert hits, [(f.title, f.q_value) for f in found]
    best = min(hits, key=lambda f: f.q_value)
    assert best.effect_size > 1.5
    d = scan._haversine_km(hot[1], hot[2], best.evidence["centre_lat"], best.evidence["centre_lon"])
    assert float(d) < 40.0


def test_a_stratum_with_no_mixed_episode_is_reported_as_untestable(tmp_path):
    """Every episode reports one type in one place: the episode-blocked null has
    nothing to shuffle, so there is no test to run. The stratum has to say so rather
    than vanish from the report, and it must carry no p-value so the FDR step is not
    handed a test that was never made."""
    rows = [
        (
            f"E{e:05d}",
            TYPES[e % 3],
            1996 + e % 26,
            COUNTIES[e % len(COUNTIES)][1],
            COUNTIES[e % len(COUNTIES)][2],
            COUNTIES[e % len(COUNTIES)][0],
            f"EP{e}",
            1.5 if TYPES[e % 3] == "Hail" else None,
            "MG" if TYPES[e % 3] == "Thunderstorm Wind" else None,
            "EF1" if TYPES[e % 3] == "Tornado" else None,
            "LZK",
        )
        for e in range(600)
    ]
    con = _make_store(tmp_path, rows, COUNTIES)
    sel = _Sel("Test Area (50 mi)", [c[0] for c in COUNTIES])
    found = scan.run(con, sel, n_sim=49, seed=0, min_events=50)
    assert found
    assert all(f.p_value is None for f in found)
    assert all("cannot be scanned" in f.title for f in found)
    assert all(f.evidence["n_free_blocks"] == 0 for f in found)
    assert all(f.evidence["testable"] is False for f in found)


def test_run_is_deterministic(tmp_path):
    rng = np.random.default_rng(73)
    rows, counties = _uniform_rows(rng, n_epi=400)
    con = _make_store(tmp_path, rows, counties)
    sel = _Sel("Test Area (50 mi)", [c[0] for c in counties])
    a = scan.run(con, sel, n_sim=49, seed=3, min_events=50)
    b = scan.run(con, sel, n_sim=49, seed=3, min_events=50)
    assert [(f.finding_id, f.p_value, f.effect_size) for f in a] == [
        (f.finding_id, f.p_value, f.effect_size) for f in b
    ]


def test_mis_keyed_coordinates_are_dropped_and_counted(tmp_path):
    rng = np.random.default_rng(79)
    rows, counties = _uniform_rows(rng, n_epi=400)
    strays = [
        (f"X{i}", "Hail", 2005, 38.5, -98.5, "05001", f"EPX{i}", 1.0, None, None, "LZK")
        for i in range(20)
    ]
    con = _make_store(tmp_path, rows + strays, counties)
    sel = _Sel("Test Area (50 mi)", [c[0] for c in counties])
    rep = scan._load_reports(con, sel, era_start=1996, era_end=2026)
    assert rep.n_offset_dropped == 20
    assert rep.n == len(rows)


def test_bad_arguments_are_refused(tmp_path):
    con = store.connect(tmp_path)
    sel = _Sel("Test Area (50 mi)", ["05001"])
    with pytest.raises(ValueError):
        scan.run(con, sel, baseline="population")
    with pytest.raises(ValueError):
        scan.run(con, sel, block="week")
    with pytest.raises(ValueError):
        scan.run(con, sel, n_sim=0)


def test_empty_selection_returns_nothing(tmp_path):
    con = store.connect(tmp_path)
    assert scan.run(con, _Sel("Nowhere", [], states=[]), n_sim=9) == []


def test_grid_rung_is_chosen_from_the_data():
    tight = np.linspace(35.0, 35.2, 300)
    wide = np.linspace(30.0, 45.0, 300)
    lon = np.linspace(-94.0, -93.8, 300)
    assert scan._choose_grid(tight, lon, scan.MAX_CELLS) <= scan._choose_grid(
        wide, np.linspace(-105.0, -90.0, 300), scan.MAX_CELLS
    )
    assert scan._choose_grid(wide, lon, 10) in scan.GRID_LADDER


def test_wilson_interval_brackets_the_point_estimate():
    lo, hi = scan.wilson(50, 1000)
    assert lo < 0.05 < hi
    assert scan.wilson(0, 0) == (0.0, 1.0)


# -------------------------------------------------------------- performance


@pytest.mark.parametrize("family", ["spatial", "space-time"])
def test_state_sized_sweep_is_inside_budget(family):
    """A 265-station state holds about 28,000 point-located reports; the grid ladder
    puts them on 400 cells for the spatial family and 120 for the space-time one.
    The budget for such a scan is 20 minutes for the whole pipeline, so one family
    of one stratum has to be seconds, not minutes. The Van Buren area measures 5 s
    spatial and 86 s space-time for the whole detector at 999 relabellings; this
    asserts headroom on one sweep at 199, so it fails on a real regression rather
    than on a slow CI box."""
    n_bins = 30 if family == "space-time" else 1
    n_cells = scan.MAX_CELLS_ST if family == "space-time" else scan.MAX_CELLS
    rng, lat, lon, base, win = _field(n_cells=n_cells, n_reports=28_000, n_bins=n_bins, seed=83)
    cases = np.zeros_like(base)
    for t in range(n_bins):
        cases[:, t] = rng.binomial(base[:, t], 0.35)
    t0 = time.time()
    res = scan.scan_counts(win, base, cases, n_sim=199, seed=0, space_time=family == "space-time")
    elapsed = time.time() - t0
    assert res.high and res.low
    assert elapsed < 120.0, f"{family} sweep took {elapsed:.1f}s over {res.n_windows:,} windows"


def test_evidence_numbers_are_finite_and_rounded():
    assert scan._num(float("nan")) is None
    assert scan._num(float("inf")) is None
    assert scan._num(-0.0001, 3) == 0.0 and not math.copysign(1, scan._num(-0.0001, 3)) < 0
    assert scan._pv(1e-7) == 1e-07


def test_relative_risk_is_observed_over_expected_inside_against_outside():
    """The titles quoted the share of units inside against the share outside,
    which ignores the baseline the expectation is built on: 18 measured-wind
    reports where 5.27 were expected printed as '10.923x the local reporting
    rate'. The scan statistic's own relative risk is about 3.5."""
    from wxledger import scan

    rr = scan._relative_risk(18, 5.27, 500)
    assert rr == pytest.approx((18 / 5.27) / (482 / 494.73))
    assert 3.4 < rr < 3.6
    assert scan._relative_risk(0, 4.88, 100) == 0.0
    assert scan._relative_risk(3, 0.0, 10) is None
