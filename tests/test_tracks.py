"""Tests for the tornado-tracks detector.

Offline throughout: every store is a scratch DuckDB built with store.connect in
tmp_path, holding synthetic counties, tracks and tract populations. Nothing touches
the real store or the network.

The fields are built out of storms, not independent tracks, because that is what
the real record is (62 percent of rated tracks near Van Buren share a storm day with
another track within 57 km) and the detector's null moves storms. A background field
here has a regional gradient and no hotspot; planted hotspots are extra storms of one
track each, which is what "hit on separate days" means.
"""

from __future__ import annotations

import datetime as dt
import json
import math

import duckdb
import numpy as np
import pytest

from wxledger import store, tracks
from wxledger.fdr import by_constant

KX = 111.32 * math.cos(math.radians(35.0))
KY = 110.574
CENTER = (35.0, -94.0)
COUNTIES = [
    ("05001", 35.2, -94.25),
    ("05003", 35.2, -93.75),
    ("05005", 34.8, -94.25),
    ("05007", 34.8, -93.75),
]
MARGIN = 100.0  # smaller than the detector's 160 km, to keep the test lattice small
N_SIM = 399  # the p floor must sit under the BY title gate for six tests (294+)


class _Sel:
    """The area.Selection duck-type the detectors are given."""

    def __init__(self, label="Testville, AR (30 mi)", center=CENTER, counties=None):
        self.area = type("Area", (), {"label": label})()
        self.center = center
        self.stations: list[str] = []
        self.counties = [c[0] for c in (counties or COUNTIES)]
        self.states = ["AR"]
        self.notes: list[str] = []


def _km_to_ll(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return CENTER[0] + y / KY, CENTER[1] + x / KX


def _background_storms(rng, n_storms=900, gradient=0.004, extent=260.0):
    """Storm centres (km from CENTER) from a smooth field rising to the east, each
    storm one to five tracks within 15 km of its centre."""
    xs, ys = [], []
    while len(xs) < n_storms:
        x = rng.uniform(-extent, extent)
        y = rng.uniform(-extent, extent)
        if rng.random() < math.exp(gradient * (x - extent)):
            xs.append(x)
            ys.append(y)
    sizes = np.minimum(rng.geometric(0.6, n_storms), 5)
    return np.array(xs), np.array(ys), sizes


def _tracks_from_storms(rng, sx, sy, sizes, *, spread=15.0):
    """Track rows: (x, y) midpoint, length km, angle, rating, year, date. A storm's
    tracks share its date and lie within `spread` km of its centre."""
    rows = []
    for cx, cy, m in zip(sx, sy, sizes, strict=True):
        year = int(rng.integers(1950, 2026))
        day = dt.date(year, 5, 1) + dt.timedelta(days=int(rng.integers(0, 120)))
        for _ in range(int(m)):
            r = spread * math.sqrt(rng.random()) if m > 1 else 0.0
            a = rng.uniform(0, 2 * math.pi)
            length = float(rng.exponential(4.0))
            point = year < 1995 and rng.random() < 0.3
            rows.append(
                {
                    "x": cx + r * math.cos(a),
                    "y": cy + r * math.sin(a),
                    "len_km": 0.0 if point else length,
                    "angle": math.radians(45 + rng.normal(0, 20)),
                    "mag": int(rng.choice([0, 1, 2, 3], p=[0.45, 0.35, 0.15, 0.05])),
                    "year": year,
                    "date": day,
                    "point": point,
                }
            )
    return rows


def _write_store(path, rows, *, tracts=None, counties=COUNTIES, land=1600.0):
    con = store.connect(path)
    con.executemany(
        "INSERT INTO counties VALUES (?, ?, ?, ?, ?, ?)",
        [[f, "AR", f"County {f}", la, lo, land] for f, la, lo in counties],
    )
    con.execute("INSERT INTO places VALUES ('0500001', 'AR', 'Testville city', ?, ?)", list(CENTER))
    if rows:
        x = np.array([r["x"] for r in rows])
        y = np.array([r["y"] for r in rows])
        half = np.array([r["len_km"] for r in rows]) / 2.0
        ang = np.array([r["angle"] for r in rows])
        slat, slon = _km_to_ll(x - half * np.cos(ang), y - half * np.sin(ang))
        elat, elon = _km_to_ll(x + half * np.cos(ang), y + half * np.sin(ang))
        point = np.array([r["point"] for r in rows])
        n = len(rows)
        cols = {
            "track_id": np.array([f"t{i}" for i in range(n)]),
            "om": np.array([str(i) for i in range(n)]),
            "yr": np.array([r["year"] for r in rows], dtype=np.int64),
            "date": np.array(
                [dt.datetime.combine(r["date"], dt.time()) for r in rows],
                dtype="datetime64[us]",
            ),
            "time": np.array(["15:00:00"] * n),
            "state": np.array(["AR"] * n),
            "mag": np.array([r["mag"] for r in rows], dtype=np.int64),
            "slat": slat,
            "slon": slon,
            "elat": np.where(point, np.nan, elat),
            "elon": np.where(point, np.nan, elon),
            "len_mi": np.array([r["len_km"] for r in rows]) / 1.609344,
            "wid_yd": np.full(n, 100.0),
        }
        con.register("_t", cols)
        con.execute(
            "INSERT INTO tornado_tracks (track_id, om, yr, date, time, state, mag, slat, slon, "
            "elat, elon, len_mi, wid_yd) SELECT track_id, om, yr, CAST(date AS DATE), time, "
            "state, mag, slat, slon, CASE WHEN isnan(elat) THEN NULL ELSE elat END, "
            "CASE WHEN isnan(elon) THEN NULL ELSE elon END, len_mi, wid_yd FROM _t"
        )
        con.unregister("_t")
    if tracts is not None:
        tx, ty, tp = tracts[:3]
        geoids = tracts[3] if len(tracts) > 3 else [f"{i:011d}" for i in range(len(tp))]
        tlat, tlon = _km_to_ll(np.asarray(tx), np.asarray(ty))
        con.register(
            "_p",
            {
                "geoid": np.array(geoids),
                "population": np.asarray(tp, dtype=np.int64),
                "lat": tlat,
                "lon": tlon,
            },
        )
        con.execute("INSERT INTO tract_population SELECT 2020, geoid, population, lat, lon FROM _p")
        con.unregister("_p")
    return con


def _planted(rng, x, y, k, radius, mag=1):
    """k single-track storms with midpoints in the disk, on k different days."""
    rows = []
    for i in range(k):
        r = radius * math.sqrt(rng.random())
        a = rng.uniform(0, 2 * math.pi)
        year = int(rng.integers(1955, 2026))
        rows.append(
            {
                "x": x + r * math.cos(a),
                "y": y + r * math.sin(a),
                "len_km": float(rng.exponential(3.0)),
                "angle": math.radians(45 + rng.normal(0, 20)),
                "mag": mag,
                "year": year,
                "date": dt.date(year, 3, 1) + dt.timedelta(days=i % 200),
                "point": False,
            }
        )
    return rows


def _rural_tracts(rng, n=400, extent=260.0):
    return (
        rng.uniform(-extent, extent, n),
        rng.uniform(-extent, extent, n),
        np.full(n, 400),
    )


def _findings(con, **kw):
    kw.setdefault("n_sim", N_SIM)
    kw.setdefault("margin_km", MARGIN)
    return tracks.run(con, _Sel(), **kw)


def _tested(found, *, model="bg", direction="high", kind="cluster"):
    for f in found:
        ev = f.evidence
        if (
            f.p_value is not None
            and ev.get("kind") == kind
            and ev.get("model") == model
            and ev.get("direction") == direction
        ):
            return f
    return None


def _xy(ev):
    return (
        (ev["centre_lon"] - CENTER[1]) * KX,
        (ev["centre_lat"] - CENTER[0]) * KY,
    )


@pytest.fixture(scope="module")
def background(tmp_path_factory):
    rng = np.random.default_rng(11)
    sx, sy, sizes = _background_storms(rng)
    return _tracks_from_storms(rng, sx, sy, sizes), _rural_tracts(rng)


# ------------------------------------------------------------------ geometry


def test_a_track_with_no_end_point_is_a_point(tmp_path):
    """SPC writes 0,0 for a missing end and the loader stores NULL; the detector must
    measure to the start, never draw a line toward the equator."""
    assert tracks.track_distance_km(35.0, -94.0, 35.0, -94.0 + 3.0 / KX, None, None) == (
        pytest.approx(3.0, abs=0.01)
    )
    # with an end, the distance is to the segment, not to either end
    d = tracks.track_distance_km(
        35.0, -94.0, 35.0 - 0.1, -94.0 + 2.0 / KX, 35.0 + 0.1, -94.0 + 2.0 / KX
    )
    assert d == pytest.approx(2.0, abs=0.01)
    rng = np.random.default_rng(0)
    rows = [
        {
            "x": 3.0,
            "y": 0.0,
            "len_km": 0.0,
            "angle": 0.0,
            "mag": 1,
            "year": 1960,
            "date": dt.date(1960, 5, 1),
            "point": True,
        }
    ]
    sx, sy, sizes = _background_storms(rng, n_storms=60)
    rows += _tracks_from_storms(rng, sx, sy, sizes)
    con = _write_store(tmp_path, rows)
    prob = tracks._build_problem(con, _Sel(), margin_km=MARGIN)
    k = prob.tr.track_id.index("t0")
    assert not prob.tr.has_end[k]
    assert prob.tr.ux[k] == 0.0 and prob.tr.uy[k] == 0.0 and prob.tr.inv_l2[k] == 0.0
    # its anchor is its start, not halfway to (0, 0)
    assert prob.tr.ax[k] == pytest.approx(3.0, abs=0.05)
    assert prob.tr.ay[k] == pytest.approx(0.0, abs=0.05)
    one = np.array(prob.tr.track_id) == "t0"
    idx = np.nonzero(one)[0]
    counts = tracks._to_strata(
        tracks._count_tracks(
            prob.frame,
            prob.tr,
            tracks._elements(prob.tr, prob.frame),
            np.where(one, prob.tr.ax, 1e6),
            np.where(one, prob.tr.ay, 1e6),
        )
    )
    c = prob.frame.center_index
    assert idx.size == 1
    assert counts[c, 0, 1] == 1  # within 5 km of the centre, 3 km away
    # a centre 6 km from the point (3 km the other side) sees it only from 7.07 km up
    far = np.nonzero(
        (np.abs(prob.cx - (-3.0)) < 0.5 * prob.frame.g) & (np.abs(prob.cy) < 0.5 * prob.frame.g)
    )[0]
    assert far.size
    assert counts[far[0], 0, 1] == 0 and counts[far[0], 1, 1] == 1


def test_a_storm_counts_once_per_window_however_many_tracks_it_laid(tmp_path):
    rng = np.random.default_rng(1)
    sx, sy, sizes = _background_storms(rng, n_storms=60)
    rows = _tracks_from_storms(rng, sx, sy, sizes)
    # three tracks from one storm, all within 2 km of the centre, on one afternoon
    for dx in (-1.0, 0.0, 1.0):
        rows.append(
            {
                "x": dx,
                "y": 0.5,
                "len_km": 2.0,
                "angle": 0.8,
                "mag": 2,
                "year": 2011,
                "date": dt.date(2011, 4, 27),
                "point": False,
            }
        )
    con = _write_store(tmp_path, rows)
    prob = tracks._build_problem(con, _Sel(), margin_km=MARGIN)
    ax, ay = tracks._snap(prob.tr, prob.storms, prob.frame, prob.tr.ax, prob.tr.ay)
    storms = tracks._count(prob, ax, ay)
    track_counts = tracks._to_strata(
        tracks._count_tracks(
            prob.frame, prob.tr, tracks._elements(prob.tr, prob.frame), prob.tr.ax, prob.tr.ay
        )
    )
    c = prob.frame.center_index
    f2_modern = tracks.STRATA.index((2, 1))
    assert track_counts[c, 0, f2_modern] - storms[c, 0, f2_modern] >= 2


# ------------------------------------------------------------------ the null


def test_the_null_preserves_year_rating_shape_and_storm_layout(tmp_path, background):
    rows, _ = background
    con = _write_store(tmp_path, rows)
    prob = tracks._build_problem(con, _Sel(), margin_km=MARGIN)
    tr = prob.tr
    ax, ay = tracks._snap(tr, prob.storms, prob.frame, tr.ax, tr.ay)
    fit = tracks._fit(prob, ax, ay, 60.0, ("bg",))
    year, mag, ux, uy = tr.year.copy(), tr.mag.copy(), tr.ux.copy(), tr.uy.copy()
    rng = np.random.default_rng(3)
    rx, ry = tracks._relocate(rng, fit.gen["bg"], tr, prob.frame.g)
    assert rx.shape == tr.ax.shape
    # the relocation only moves anchors: year, rating and the segment are the track's own
    assert np.array_equal(tr.year, year) and np.array_equal(tr.mag, mag)
    assert np.array_equal(tr.ux, ux) and np.array_equal(tr.uy, uy)
    # a storm moves rigidly: every member keeps its offset from the others
    multi = prob.storms.blocks[:50]
    for b in multi:
        m = np.nonzero(tr.block == b)[0]
        assert np.allclose(rx[m] - rx[m[0]], tr.ax[m] - tr.ax[m[0]])
        assert np.allclose(ry[m] - ry[m[0]], tr.ay[m] - tr.ay[m[0]])
    # so the number of tracks in each year and each era is exactly what was observed
    assert np.array_equal(np.bincount(tr.year - 1950), np.bincount(year - 1950))


def test_expected_counts_are_exact_under_the_generator(tmp_path, background):
    """E is computed, not simulated; the mean of the relocations has to meet it."""
    rows, _ = background
    con = _write_store(tmp_path, rows)
    prob = tracks._build_problem(con, _Sel(), margin_km=MARGIN)
    tr = prob.tr
    ax, ay = tracks._snap(tr, prob.storms, prob.frame, tr.ax, tr.ay)
    fit = tracks._fit(prob, ax, ay, 60.0, ("bg",))
    rng = np.random.default_rng(5)
    acc = np.zeros_like(fit.expect["bg"])
    n = 200
    for _ in range(n):
        acc += tracks._count(prob, *tracks._relocate(rng, fit.gen["bg"], tr, prob.frame.g))
    lat = prob.frame.n_lattice
    for s in range(6):
        for r in (0, 3, 5):
            got = acc[:lat, r, s].sum() / n
            want = fit.expect["bg"][:lat, r, s].sum()
            assert got == pytest.approx(want, rel=0.04), (s, r)


# --------------------------------------------------------- the p-value arithmetic


def test_the_monte_carlo_p_counts_the_observation_itself():
    """p = (1 + #{null >= obs}) / (n + 1), and nothing else.

    This is the one line that makes every rate in METHOD mean what it says. Dropping the
    +1 -- reporting #{null >= obs} / n -- lets a statistic that beats all 99 relocations
    report p = 0 instead of 0.01, which is not a p-value at all: under the null the
    observation is exchangeable with the relocations, so it must count itself. A copy of
    the detector with the +1 removed passed every other test in this file.
    """
    null = np.arange(99, dtype=float)  # 0 .. 98
    assert tracks._mc_p(200.0, null) == pytest.approx(1.0 / 100.0)  # beats all 99
    assert tracks._mc_p(0.0, null) == pytest.approx(1.0)  # beaten by all 99
    assert tracks._mc_p(98.0, null) == pytest.approx(2.0 / 100.0)  # ties count against
    assert tracks._mc_p(49.0, null) == pytest.approx(51.0 / 100.0)
    # never zero, and never below the floor the number of relocations can reach
    for n_sim in (9, 49, 99, 999):
        p = tracks._mc_p(1e9, np.zeros(n_sim))
        assert p == pytest.approx(1.0 / (n_sim + 1.0)) and p > 0.0
    # monotone in the observation
    ps = [tracks._mc_p(v, null) for v in (10.0, 30.0, 60.0, 90.0)]
    assert ps == sorted(ps, reverse=True)


def test_a_window_expecting_too_little_is_never_a_cluster_either_way():
    """MIN_EXPECTED is a calibration guard, not a cosmetic one: one track in a window
    that expects 0.02 is a 5-sigma Poisson excess and there are tens of thousands of
    such windows in a sweep. Both tails must be blind below the threshold."""
    n, r = 4, tracks.N_RUNGS
    expect = np.full((n, r, 9), tracks.MIN_EXPECTED * 2.0)
    expect[0] = tracks.MIN_EXPECTED / 4.0  # one centre far below the threshold
    sc = tracks._Scorer(expect)
    counts = np.zeros((n, r, 9), dtype=np.int64)
    counts[0] = 12  # a wild excess where nothing was expected
    counts[1] = 12  # the same excess where the threshold is met
    hi, lo = sc.llr(counts)
    assert hi[0].max() == 0.0 and lo[0].max() == 0.0  # blind at the thin centre
    assert hi[1].max() > 0.0  # and not blind where it is entitled to look
    empty = np.zeros((n, r, 9), dtype=np.int64)
    hi0, lo0 = sc.llr(empty)
    assert lo0[0].max() == 0.0  # a thin window is not a hole either
    assert lo0[1].max() > 0.0
    assert hi0.max() == 0.0
    assert list(sc.rungs) == [True] * tracks.N_RUNGS  # default: the whole ladder
    # and the rung mask really is driven by the declared factor, not a literal
    assert tracks._rung_mask(tracks.H_RUNG_FACTOR * tracks.LADDER_KM[1]).sum() == 2


# ------------------------------------------------------------------ the bandwidth


def _ridge_rows(rng, n_storms=900, sigma=45.0, extent=260.0):
    """A field whose only structure is a 45 km-wide band along the NE-SW diagonal.

    Nowhere on the ridge is a hotspot: every point of it has the same intensity as the
    rest of it. But 45 km is finer than twice the largest radius, so a background forced
    to 56.6 km cannot resolve it and reads its crest as a cluster.
    """
    xs, ys = [], []
    while len(xs) < n_storms:
        x, y = rng.uniform(-extent, extent), rng.uniform(-extent, extent)
        u = (x - y) / math.sqrt(2.0)
        if rng.random() < (math.exp(-0.5 * (u / sigma) ** 2) + 0.15) / 1.15:
            xs.append(x)
            ys.append(y)
    sizes = np.minimum(rng.geometric(0.6, n_storms), 5)
    return _tracks_from_storms(rng, np.array(xs), np.array(ys), sizes)


def test_structure_finer_than_the_ladder_drops_rungs_instead_of_faking_hotspots(tmp_path):
    """Cross-validation must be obeyed, and the rungs it cannot cover must be dropped.

    This is the fault the calibration review found: the bandwidth used to be floored at
    twice the largest radius, so a region whose real structure is finer than 57 km got a
    background that could not resolve it and the sweep reported the structure's own
    crests. On 300 such fields the excess test rejected at 38.3 percent [33.0, 44.0]
    against a nominal 5; obeying cross-validation and dropping the uncoverable rungs put
    it at 2.0 percent [0.8, 5.0]. One field cannot measure a rate, so this pins the
    mechanism instead: cross-validation prefers a bandwidth below the old floor, the run
    uses it, and the rungs wider than half of it are neither tested nor titled.
    """
    rng = np.random.default_rng(77)
    con = _write_store(tmp_path, _ridge_rows(rng))
    prob = tracks._build_problem(con, _Sel(), margin_km=MARGIN)
    h, cv = tracks._choose_bandwidth(prob.frame, prob.tr)
    best = max(cv, key=lambda s: s["heldout_loglik"])
    assert best["bandwidth_km"] == pytest.approx(h, rel=0.02)  # the best one wins outright
    assert h < 2.0 * tracks.R_MAX_KM  # and here it is below the old floor
    rungs = tracks._rung_mask(h)
    assert rungs.any() and not rungs.all()
    kept = [r for r, ok in zip(tracks.LADDER_KM, rungs, strict=True) if ok]
    assert all(2.0 * r <= h * (1 + 1e-9) for r in kept)
    found = _findings(con)
    tested = [f for f in found if f.p_value is not None]
    assert tested
    for f in tested:
        ev = f.evidence
        # nothing is titled, and no dropped rung appears as a tested window
        assert not ev["names_cluster"], f.title
        assert ev["radius_km"] <= h / 2.0 + 1e-6, f.title
        assert ev["rungs_dropped_km"] and ev["rungs_tested_km"]
        assert max(ev["rungs_tested_km"]) <= h / 2.0 + 1e-6


def test_every_rung_is_testable_when_the_bandwidth_covers_the_ladder(tmp_path, background):
    """The guard must not cost anything where it is not needed -- which is Van Buren and
    Arkansas, both of which cross-validate to 56.6 km and keep the whole ladder."""
    rows, _ = background
    con = _write_store(tmp_path, rows)
    h, _cv = tracks._choose_bandwidth(
        tracks._build_problem(con, _Sel(), margin_km=MARGIN).frame,
        tracks._build_problem(con, _Sel(), margin_km=MARGIN).tr,
    )
    assert h >= 2.0 * tracks.R_MAX_KM
    assert tracks._rung_mask(h).all()
    assert tracks._rung_mask(2.0 * tracks.R_MAX_KM).all()  # equality counts, no float slip
    # a bandwidth below the smallest rung still leaves one scale rather than silence
    assert tracks._rung_mask(1.0).sum() == 1


def test_a_dropped_rung_is_dropped_from_the_null_too(tmp_path, background):
    """If the mask were applied to the observed field only, the relocated maxima would
    still range over the wide rungs and every p would be inflated; if it were applied to
    the relocations only, every p would collapse. Both halves must see one mask."""
    rows, _ = background
    con = _write_store(tmp_path, rows)
    prob = tracks._build_problem(con, _Sel(), margin_km=MARGIN)
    tr = prob.tr
    ax, ay = tracks._snap(tr, prob.storms, prob.frame, tr.ax, tr.ay)
    h = 2.0 * tracks.LADDER_KM[2]  # covers rungs 0..2 only
    res = tracks._analyse(prob, ax, ay, h, 49, [0, 1], models=("bg",))
    rungs = tracks._rung_mask(h)
    assert list(rungs) == [True, True, True, False, False, False]
    hi, lo = res.llr["bg"]
    assert hi[:, ~rungs, :].max(initial=0.0) == 0.0  # observed: nothing scored up there
    assert lo[:, ~rungs, :].max(initial=0.0) == 0.0
    # and the null's maxima are reachable by the surviving rungs alone
    assert res.max_null["bg"][:, 0].max() <= hi.max(initial=0.0) + res.max_null["bg"][:, 0].max()
    best = tracks._pick_clusters(hi, prob.cx, prob.cy, k=3)
    assert all(r <= 2 for _c, r, _s, _v in best)
    assert all(hw["window"] is None or hw["window"][1] <= 2 for hw in res.hold)


# ------------------------------------------------------------------ the sweep


def test_a_field_drawn_from_the_background_alone_names_nothing(tmp_path, background):
    rows, tracts_ = background
    con = _write_store(tmp_path, rows, tracts=tracts_)
    found = _findings(con)
    tested = [f for f in found if f.p_value is not None]
    assert len(tested) == 6  # four sweep primaries and two tests at the named point
    for f in tested:
        assert not f.evidence["names_cluster"], f.title
        assert not f.title.startswith("Tornado hotspot")
        assert not f.title.startswith("Tornado hole")
        assert "not" in f.title  # it says the count is not distinguishable / not significant


def test_a_planted_hotspot_is_found_at_the_right_place_and_scale(tmp_path, background):
    rows, tracts_ = background
    rng = np.random.default_rng(21)
    px, py = 18.0, -12.0
    con = _write_store(tmp_path, rows + _planted(rng, px, py, 22, 6.0), tracts=tracts_)
    found = _findings(con)
    hot = _tested(found, model="bg", direction="high")
    ev = hot.evidence
    x, y = _xy(ev)
    assert hot.p_value <= 0.01
    assert ev["names_cluster"] and hot.title.startswith("Tornado hotspot")
    assert math.hypot(x - px, y - py) <= 8.0
    assert 5.0 <= ev["radius_km"] <= 14.2
    assert ev["observed"] >= 15 and ev["tracks_within"] >= ev["observed"]
    json.dumps(ev, allow_nan=False)


def test_a_planted_hole_is_found(tmp_path, background):
    """Every track within 42 km of a point is removed. The deficit window lands inside
    the hole but toward its rim, not on its centre: a 60 km background partly absorbs a
    hole this size, so the expectation is highest near the edge, where the count is
    still zero. That is the absorption METHOD describes, seen from the other side."""
    rows, tracts_ = background
    qx, qy, radius = 30.0, 12.0, 42.0
    hole = [r for r in rows if math.hypot(r["x"] - qx, r["y"] - qy) > radius]
    con = _write_store(tmp_path, hole, tracts=tracts_)
    found = _findings(con)
    low = _tested(found, model="bg", direction="low")
    ev = low.evidence
    x, y = _xy(ev)
    assert low.p_value <= 0.01
    assert ev["names_cluster"] and low.title.startswith("Tornado hole")
    assert math.hypot(x - qx, y - qy) <= radius
    assert ev["radius_km"] >= 10.0
    assert ev["observed"] == 0 and ev["expected_background"] >= 5.0


# ------------------------------------------------------------------ population


def _town_field(tmp_path, seed=31):
    """A background field, eight towns whose tornadoes get rated more often (twelve
    extra storms at every town, so the population effect is estimable from the
    towns together), and a plant half as large again in open country.

    Town 0's hotspot is exactly what a town that size gets: the population model
    should explain it. An earlier version planted six more storms on town 0 than on
    the other seven; once the background was estimated from population-weighted
    tracks, that extra 50 percent read as p 0.045 under population -- a real excess
    beyond what population predicts, which is the detector being right."""
    rng = np.random.default_rng(seed)
    sx, sy, sizes = _background_storms(rng)
    rows = _tracks_from_storms(rng, sx, sy, sizes)
    towns = [(-30, -25), (35, 30), (-40, 40), (40, -35), (-120, 0), (120, 10), (0, -130), (0, 120)]
    tx, ty, tp = _rural_tracts(rng)
    tx, ty, tp = list(tx), list(ty), list(tp)
    for x, y in towns:
        for _ in range(12):
            tx.append(x + rng.normal(0, 1.5))
            ty.append(y + rng.normal(0, 1.5))
            tp.append(4000)
        rows += _planted(rng, x, y, 12, 4.0)
    open_xy = (30.0, -5.0)
    rows += _planted(rng, open_xy[0], open_xy[1], 18, 4.0)
    return _write_store(tmp_path, rows, tracts=(tx, ty, tp)), towns[0], open_xy


def _window_p(prob, res, model, x, y):
    """Sweep-level p of the strongest excess window centred at (x, y)."""
    c = int(np.argmin(np.hypot(prob.cx - x, prob.cy - y)))
    v = float(res.llr[model][0][c].max())
    return tracks._mc_p(v, res.max_null[model][:, 0]) if v > 0 else 1.0


def test_the_population_term_discounts_a_town_hotspot_but_not_open_country(tmp_path):
    con, town, open_xy = _town_field(tmp_path)
    prob = tracks._build_problem(con, _Sel(), margin_km=MARGIN)
    assert prob.z is not None
    tr = prob.tr
    ax, ay = tracks._snap(tr, prob.storms, prob.frame, tr.ax, tr.ay)
    res = tracks._analyse(prob, ax, ay, 60.0, N_SIM, [0, 1])
    assert res.fit.beta is not None and max(res.fit.beta) > 0.1  # towns draw ratings
    p_town_bg = _window_p(prob, res, "bg", *town)
    p_town_pop = _window_p(prob, res, "pop", *town)
    p_open_bg = _window_p(prob, res, "bg", *open_xy)
    p_open_pop = _window_p(prob, res, "pop", *open_xy)
    assert p_town_bg <= 0.05  # against the smooth background the town stands out
    assert p_town_pop > 0.05 and p_town_pop > 3 * p_town_bg  # population explains it
    assert p_open_bg <= 0.05 and p_open_pop <= 0.05  # open country stays a hotspot


def test_every_census_belongs_to_one_era():
    """A census that straddled 1996 would put tracks of both eras in one generator
    density, and the era split of every density would be broken."""
    for year in range(1940, 2035):
        k = int(tracks._census_index(year))
        assert tracks.CENSUS_ERA[k] == int(year >= tracks.MODERN_START), year
    got = {y: tracks.CENSUS_YEARS[int(tracks._census_index(y))] for y in (1955, 1956, 1995, 1996)}
    assert got == {1955: 1950, 1956: 1960, 1995: 1990, 1996: 2000}
    assert tracks.CENSUS_YEARS[int(tracks._census_index(2026))] == 2020  # the latest stands in


def test_beta_is_fitted_against_each_tracks_own_census():
    """A track of census k was drawn from lam exp(b z_k), so the likelihood has to
    score it against z_k. Scored against one map for every track -- what the detector
    did while 2020 stood in for every year -- the same tracks give a beta a third the
    size, because two thirds of them came from people who were somewhere else."""
    rng = np.random.default_rng(5)
    n_cells, b_true = 3000, 0.8
    lam = np.full(n_cells, 1.0 / n_cells)
    zt = rng.normal(0.0, 1.0, (3, n_cells))
    n_per = np.array([1500, 1500, 1500])
    cells = []
    for k, n in enumerate(n_per):
        w = lam * np.exp(b_true * zt[k])
        cells.append(rng.choice(n_cells, size=int(n), p=w / w.sum()))
    z_own = np.concatenate([zt[k, c] for k, c in enumerate(cells)])
    assert abs(tracks._fit_beta(lam, zt, z_own, n_per) - b_true) < 0.1
    z_last = zt[2, np.concatenate(cells)]
    assert tracks._fit_beta(lam, zt, z_last, np.array([0, 0, 4500])) < 0.5


def _write_county_counts(con, ratio):
    """county_population for every census: each county's 2020 tract total times
    ratio(county, year)."""
    now = con.execute(
        "SELECT substr(geoid, 1, 5), sum(population) FROM tract_population "
        "WHERE vintage = 2020 GROUP BY 1"
    ).fetchall()
    con.executemany(
        "INSERT INTO county_population VALUES (?, ?, ?)",
        [(y, f, int(round(p * ratio(f, y)))) for f, p in now for y in tracks.CENSUS_YEARS],
    )


def test_a_suburb_is_not_expected_to_draw_tornadoes_before_it_was_built(tmp_path):
    """Each tornado is set against the people of its own decade. A suburb that was
    open country until the 1990s must not be expected to have drawn a town's extra
    ratings before 1996, which is what the 2020 map alone implied: once the county
    counts are loaded its early expectation falls, its expectation from 1996 does
    not move, and the background model, which never sees population, is identical."""
    rng = np.random.default_rng(41)
    sx, sy, sizes = _background_storms(rng)
    rows = _tracks_from_storms(rng, sx, sy, sizes)
    tx, ty, tp = (list(a) for a in _rural_tracts(rng))
    geo = [f"05003{i:06d}" for i in range(len(tp))]
    steady = [(-120, 0), (120, 10), (0, -130), (0, 120), (-40, 40), (40, -35)]
    suburb = (30.0, -5.0)
    for n, (x, y) in enumerate([*steady, suburb]):
        for j in range(12):
            tx.append(x + rng.normal(0, 1.5))
            ty.append(y + rng.normal(0, 1.5))
            tp.append(4000)
            geo.append(f"05001{j:06d}" if (x, y) == suburb else f"05005{n:03d}{j:03d}")
        if (x, y) == suburb:  # it draws a town's ratings only once it is there
            rows += _planted_in_era(rng, x, y, 6, 4.0, 1996, 2025)
        else:
            rows += _planted(rng, x, y, 12, 4.0)
    con = _write_store(tmp_path, rows, tracts=(tx, ty, tp, geo))

    def at_suburb():
        prob = tracks._build_problem(con, _Sel(), margin_km=MARGIN)
        tr = prob.tr
        ax, ay = tracks._snap(tr, prob.storms, prob.frame, tr.ax, tr.ay)
        fit = tracks._fit(prob, ax, ay, 60.0)
        c = int(np.argmin(np.hypot(prob.cx - suburb[0], prob.cy - suburb[1])))
        e = {m: fit.expect[m][c, 2] for m in fit.expect}  # within 10 km
        # F1/EF1 and up: the whole record less 1996 onward, and 1996 onward
        split = {m: (float(v[1] - v[4]), float(v[4])) for m, v in e.items()}
        return split, prob.tracts["own_share"]

    before, share_before = at_suburb()
    _write_county_counts(con, lambda f, y: 0.05 if f == "05001" and y < 1996 else 1.0)
    after, share_after = at_suburb()
    assert after["bg"] == before["bg"]
    assert after["pop"][1] == pytest.approx(before["pop"][1], rel=1e-9)
    assert after["pop"][0] < 0.8 * before["pop"][0], (before, after)
    # with no counts loaded the 2020 map stood in for every census, and said so
    assert list(share_before) == [0.0] * 7 + [1.0]
    assert list(share_after) == [1.0] * 8


# ------------------------------------------------------------------ era split


def _planted_in_era(rng, x, y, k, radius, lo, hi, mag=1):
    """`_planted`, but every storm's year is drawn from [lo, hi]."""
    rows = []
    for i in range(k):
        r = radius * math.sqrt(rng.random())
        a = rng.uniform(0, 2 * math.pi)
        year = int(rng.integers(lo, hi + 1))
        rows.append(
            {
                "x": x + r * math.cos(a),
                "y": y + r * math.sin(a),
                "len_km": float(rng.exponential(3.0)),
                "angle": math.radians(45 + rng.normal(0, 20)),
                "mag": mag,
                "year": year,
                "date": dt.date(year, 3, 1) + dt.timedelta(days=i % 200),
                "point": False,
            }
        )
    return rows


def test_a_hotspot_made_only_of_old_rows_says_so(tmp_path, background):
    """An excess built entirely from pre-1996 rows and one built from both halves get
    the same p, and before the era split they printed the same kind of line. On the real
    store that is the difference between Sallisaw (6.3 times expectation before 1996,
    2.2 after: SPC's coarse old coordinates are a live explanation) and Van Buren (4.0
    and 3.3: the same place in both halves). The split is descriptive and must not touch
    the arithmetic, so the p-value is asserted to be a real rejection either way."""
    rows, tracts_ = background
    rng = np.random.default_rng(77)
    px, py = 18.0, -12.0
    con = _write_store(
        tmp_path, rows + _planted_in_era(rng, px, py, 26, 6.0, 1955, 1995), tracts=tracts_
    )
    hot = _tested(_findings(con), model="bg", direction="high")
    assert hot is not None and hot.p_value <= 0.01
    ev = hot.evidence
    split = ev["era_split"]
    assert split["pre_1996"]["storm_days"] + split["from_1996"]["storm_days"] == ev["observed"]
    assert split["pre_1996"]["tracks"] + split["from_1996"]["tracks"] == ev["tracks_within"]
    for half in ("pre_1996", "from_1996"):
        assert split[half]["expected_background"] >= 0.0
    old = split["pre_1996"]["ratio_background"]
    new = split["from_1996"]["ratio_background"]
    assert old >= 2.0 * max(new, 1e-9)  # the plant is all in the old half
    assert "pre-1996 half of the record" in hot.detail
    assert "coarsest" in hot.detail
    json.dumps(ev, allow_nan=False)


def test_a_hotspot_spread_over_both_halves_is_not_called_an_old_one(tmp_path, background):
    rows, tracts_ = background
    rng = np.random.default_rng(78)
    px, py = 18.0, -12.0
    con = _write_store(
        tmp_path,
        rows
        + _planted_in_era(rng, px, py, 13, 6.0, 1955, 1995)
        + _planted_in_era(rng, px, py, 13, 6.0, 1996, 2025),
        tracts=tracts_,
    )
    hot = _tested(_findings(con), model="bg", direction="high")
    assert hot is not None and hot.p_value <= 0.01
    split = hot.evidence["era_split"]
    assert split["pre_1996"]["tracks"] > 0 and split["from_1996"]["tracks"] > 0
    assert "pre-1996 half of the record" not in hot.detail
    assert "By era:" in hot.detail


def test_a_1996_onward_window_carries_no_era_split_and_says_why(tmp_path, background):
    """The split only means something on a whole-record window; the holdout note has to
    give the real reason it was skipped rather than one blanket sentence."""
    rows, tracts_ = background
    rng = np.random.default_rng(79)
    con = _write_store(
        tmp_path, rows + _planted_in_era(rng, 18.0, -12.0, 26, 6.0, 1996, 2025), tracts=tracts_
    )
    found = _findings(con)
    for f in found:
        ev = f.evidence
        if ev.get("kind") not in ("cluster", "local"):
            continue
        whole = ev["years"][0] < tracks.MODERN_START
        assert ("era_split" in ev) == whole
        note = (ev.get("holdout_detail") or {}).get("note")
        if note is None or ev["kind"] != "cluster" or ev["direction"] != "high":
            continue  # the earlier guards own those, each with its own reason
        if not whole:
            assert "1996-onward stratum" in note
        elif ev["model"] == "pop":
            assert "population-model window is not held out" in note


# ------------------------------------------------------------------ contract


def _json_native(x, path="evidence"):
    if isinstance(x, dict):
        for k, v in x.items():
            assert isinstance(k, str), f"{path}: key {k!r}"
            _json_native(v, f"{path}.{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            _json_native(v, f"{path}[{i}]")
    else:
        assert x is None or type(x) in (str, int, float, bool), f"{path}: {type(x)}"
        if isinstance(x, float):
            assert math.isfinite(x), path


def test_evidence_is_json_native_and_the_store_is_only_read(tmp_path, background):
    rows, tracts_ = background
    rng = np.random.default_rng(21)
    _write_store(tmp_path, rows + _planted(rng, 18.0, -12.0, 22, 6.0), tracts=tracts_).close()
    ro = duckdb.connect(str(tmp_path / store.DB_NAME), read_only=True)
    before = store.table_counts(ro)
    found = _findings(ro)  # a read-only handle raises on any write
    assert store.table_counts(ro) == before
    ro.close()
    assert found
    ids = {f.finding_id for f in found}
    assert len(ids) == len(found)
    for f in found:
        _json_native(f.evidence)
        json.dumps(f.evidence, allow_nan=False)
        assert f.detector == tracks.DETECTOR
        assert f.p_value is None or 0.0 < f.p_value <= 1.0
    kinds = {f.evidence["kind"] for f in found}
    assert {"cluster", "local", "centroid"} <= kinds
    centroids = [f for f in found if f.evidence["kind"] == "centroid"]
    assert {f.subject for f in centroids} == {c[0] for c in COUNTIES}
    assert all(f.p_value is None for f in centroids)  # descriptive, outside the family
    local = [f for f in found if f.evidence["kind"] == "local"]
    table = local[0].evidence["counts_here"]
    assert len(table["F1/EF1+ all years"]["tracks"]) == tracks.N_RUNGS
    assert len(table["F1/EF1+ 1996+"]["storm_days"]) == tracks.N_RUNGS


def test_the_report_renders_the_windows_and_the_named_places(tmp_path, background):
    from wxledger import fdr, report

    rows, tracts_ = background
    rng = np.random.default_rng(21)
    con = _write_store(tmp_path, rows + _planted(rng, 18.0, -12.0, 22, 6.0), tracts=tracts_)
    found = fdr.apply_fdr(_findings(con, n_sim=99), method=tracks.FDR)
    ledger = [
        {
            "detector": f.detector,
            "area": f.area,
            "subject": f.subject,
            "title": f.title,
            "detail": f.detail,
            "p_value": f.p_value,
            "q_value": f.q_value,
            "holdout": f.holdout,
            "evidence": json.loads(json.dumps(f.evidence)),
        }
        for f in found
    ]
    md = report.render_markdown(ledger, label=found[0].area)
    sec = md[md.index("\n## tracks\n") :]
    assert "The tracks renderer failed" not in sec
    assert "### Tested windows" in sec and "Depends on population" in sec
    assert "### How many times a tornado passed each named place" in sec
    # every county centroid is a row of the named-place table, not a generic section
    assert sec.count("| County 0500") == len(COUNTIES)
    assert "O/E" in md[md.index("## Summary") : md.index("\n## tracks\n")]


def test_deterministic_under_a_seed(tmp_path, background):
    rows, tracts_ = background
    con = _write_store(tmp_path, rows, tracts=tracts_)
    a = _findings(con, seed=4, n_sim=49)
    b = _findings(con, seed=4, n_sim=49)
    assert [f.title for f in a] == [f.title for f in b]
    assert [f.p_value for f in a] == [f.p_value for f in b]
    assert [json.dumps(f.evidence, sort_keys=True) for f in a] == [
        json.dumps(f.evidence, sort_keys=True) for f in b
    ]


def test_no_tracks_is_no_findings_and_a_state_selection_runs(tmp_path, background):
    con = _write_store(tmp_path / "empty", [])
    assert tracks.run(con, _Sel(), n_sim=9, margin_km=MARGIN) == []
    rows, _ = background
    con = _write_store(tmp_path / "state", rows)
    found = tracks.run(con, _Sel(label="AR", center=None), n_sim=19, margin_km=MARGIN)
    tested = [f for f in found if f.p_value is not None]
    # no named point for a state: only the sweep, and the population model is absent
    # because this store has no tract populations
    assert {f.evidence["kind"] for f in tested} == {"cluster"}
    assert {f.evidence["model"] for f in tested} == {"bg"}
    assert len([f for f in found if f.evidence["kind"] == "centroid"]) == len(COUNTIES)


def test_calibration_and_power_run_end_to_end(tmp_path, background):
    rows, tracts_ = background
    con = _write_store(tmp_path, rows, tracts=tracts_)
    prob = tracks._build_problem(con, _Sel(), margin_km=MARGIN)
    cal = tracks._calibrate_problem(
        prob,
        n_draws=3,
        n_sim=19,
        truth="bg",
        bandwidth_factor=1.0,
        refit=True,
        seed=1,
        alpha=0.05,
        h_star=60.0,
    )
    assert set(cal["tests"]) == {
        "bg_high",
        "bg_low",
        "pop_high",
        "pop_low",
        "local_bg",
        "local_pop",
    }
    assert all(t["draws"] == 3 for t in cal["tests"].values())
    # a family figure the Monte Carlo cannot reach must say so rather than read as a zero
    fam = cal["family_any_named"]
    assert fam["n_tests"] == 6 and fam["title_reachable"] is False
    assert fam["lone_title_reachable"] is False and fam["lone_q_floor"] > fam["q_floor"]
    assert fam["q_floor"] > tracks.TITLE_Q and "vacuous" in fam["note"]
    assert fam["rejections"] == 0  # and it is a zero, which is exactly the trap
    # At 99 relocations a lone window cannot be titled (q 0.147) but several tests at the
    # floor together can (0.0245): the line is not vacuous, and it must not say it is.
    mid = tracks._calibrate_problem(
        prob,
        n_draws=1,
        n_sim=99,
        truth="bg",
        bandwidth_factor=1.0,
        refit=False,
        seed=1,
        alpha=0.05,
        h_star=60.0,
    )["family_any_named"]
    assert mid["title_reachable"] is True and mid["lone_title_reachable"] is False
    assert mid["q_floor"] == pytest.approx(0.01 * by_constant(6), rel=1e-3)
    assert "several tests" in mid["note"] and "vacuous" not in mid["note"]
    # with enough relocations the same harness can title, and then the figure is evidence
    deep = tracks._calibrate_problem(
        prob,
        n_draws=1,
        n_sim=399,
        truth="bg",
        bandwidth_factor=1.0,
        refit=False,
        seed=1,
        alpha=0.05,
        h_star=60.0,
    )
    assert deep["family_any_named"]["title_reachable"] is True
    assert deep["family_any_named"]["lone_title_reachable"] is True
    assert deep["family_any_named"]["note"] is None
    pw = tracks._power_problem(
        prob,
        radii_km=(tracks.LADDER_KM[2],),
        multiples=(3.0,),
        n_draws=2,
        n_sim=19,
        where="open",
        level_min=1,
        models=("bg",),
        seed=2,
        alpha=0.05,
        h_star=60.0,
    )
    assert len(pw["cells"]) == 1 and pw["cells"][0]["planted"] >= 1
    json.dumps(cal, allow_nan=False)
    json.dumps(pw, allow_nan=False)


def test_the_population_fit_has_settled_by_pop_iter(tmp_path, monkeypatch):
    """POP_ITER alternates the population coefficient with a background
    re-estimated from population-weighted tracks. A fixed number of rounds is
    only safe if the fit has stopped moving by then: otherwise beta, and every
    population-model expectation with it, would depend on an arbitrary count."""
    con, _town, _open = _town_field(tmp_path)
    prob = tracks._build_problem(con, _Sel(), margin_km=MARGIN)
    tr = prob.tr
    ax, ay = tracks._snap(tr, prob.storms, prob.frame, tr.ax, tr.ay)
    at = tracks._fit(prob, ax, ay, 60.0).beta
    monkeypatch.setattr(tracks, "POP_ITER", 10 * tracks.POP_ITER)
    far = tracks._fit(prob, ax, ay, 60.0).beta
    assert max(abs(a - b) for a, b in zip(at, far, strict=True)) < 1e-3, (at, far)
    assert max(at) > 0.1  # and there was something to fit: the towns draw ratings


def test_every_count_line_warns_that_old_ratings_ran_high():
    """The count lines set the whole record beside the years since 1996, which
    reads as a decline in strong tornadoes. Ratings before about 1975 were
    assigned years later and ran high, and the line has to say so where it
    invites the comparison."""
    row = {
        "tracks": [1, 2, 3, 4, 5, 6],
        "track_percentile": [50.0] * 6,
        "storm_days": [1, 2, 3, 4, 5, 6],
        "expected_background": [1.0] * 6,
    }
    line = tracks._f1_line({"F1/EF1+ all years": row, "F1/EF1+ 1996+": row})
    assert tracks.RATING_CAVEAT in line
    assert "before about 1975" in line and "overstates any decline" in line


def test_the_backcast_check_scores_each_method_against_a_census_it_did_not_see(tmp_path):
    """A town that doubled between 2010 and 2020 inside a county that did not grow
    elsewhere: the 2020 map as it stands overstates the town in 2010, and scaling the
    town's county to its 2010 count recovers it, so the check must rank them so."""
    rng = np.random.default_rng(3)
    tx, ty, tp = (list(a) for a in _rural_tracts(rng))
    geo = [f"05003{i:06d}" for i in range(len(tp))]
    town = [(30.0 + rng.normal(0, 1.5), -5.0 + rng.normal(0, 1.5)) for _ in range(12)]
    for j, (x, y) in enumerate(town):
        tx.append(x)
        ty.append(y)
        tp.append(4000)
        geo.append(f"05001{j:06d}")
    con = _write_store(tmp_path, [], tracts=(tx, ty, tp, geo))
    lat, lon = _km_to_ll(np.asarray(tx), np.asarray(ty))
    half = [int(p) // 2 if g.startswith("05001") else int(p) for p, g in zip(tp, geo, strict=True)]
    con.executemany(
        "INSERT INTO tract_population VALUES (2010, ?, ?, ?, ?)",
        list(zip(geo, half, lat.tolist(), lon.tolist(), strict=True)),
    )
    _write_county_counts(con, lambda f, y: 0.5 if f == "05001" and y < 2020 else 1.0)
    out = tracks.backcast_check(con, _Sel(), truths=(2010,), margin_km=MARGIN)
    rows = out["truths"]["2010"]
    assert set(rows) == {"as_is", "county", "housing"}
    assert rows["county"]["all"]["rmse"] < rows["as_is"]["all"]["rmse"]
    assert rows["county"]["changed"]["rmse"] < rows["as_is"]["changed"]["rmse"]
    assert rows["county"]["all"]["rmse"] < 1e-6  # the town's county scaled exactly back
    assert rows["housing"] == rows["county"]  # no housing loaded: the same map
    json.dumps(out, allow_nan=False)
