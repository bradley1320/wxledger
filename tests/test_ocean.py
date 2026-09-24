"""The ocean covariate engine: does a local series move with a basin?

Three layers. Unit tests on the internals with plain numpy, which is where the
statistics actually live. One offline end-to-end test against a synthetic
DuckDB store. Then the measurement harness behind WXLEDGER_SLOW=1, whose
numbers are quoted in ocean.METHOD:

    WXLEDGER_SLOW=1 uv run pytest tests/test_ocean.py -k calibration -s
    WXLEDGER_SLOW=1 uv run pytest tests/test_ocean.py -k power -s
"""

from __future__ import annotations

import json
import math
import os
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from wxledger import ersst, ocean, store
from wxledger.findings import Finding

SLOW = os.environ.get("WXLEDGER_SLOW") == "1"
slow = pytest.mark.skipif(not SLOW, reason="set WXLEDGER_SLOW=1 to run the measurement harness")

AREA = "test area"


def _sel(stations=("S1", "S2", "S3", "S4"), label=AREA):
    return SimpleNamespace(
        stations=list(stations),
        counties=[],
        states=["AR"],
        area=SimpleNamespace(label=label),
        center=None,
        notes=[],
    )


def _wilson(k: int, n: int) -> tuple[float, float]:
    if not n:
        return (0.0, 1.0)
    p, z = k / n, 1.959963984540054
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


# ----------------------------------------------------------------- the pieces


def test_detrend_removes_a_line_and_mostly_keeps_a_swing():
    n = 120
    x = np.arange(n, dtype=float)
    for period, floor in ((20, 0.99), (40, 0.96), (60, 0.92)):
        swing = np.sin(2 * np.pi * x / period)
        out = ocean._detrend(3.0 + 0.05 * x + swing)
        assert abs(float(np.polyfit(x, out, 1)[0])) < 1e-9, period  # the line is gone
        assert abs(float(np.mean(out))) < 1e-9, period
        assert float(np.corrcoef(out, swing)[0, 1]) > floor, period


def test_a_swing_as_long_as_the_record_is_partly_absorbed():
    """The known cost of linear detrending, pinned so it is not rediscovered
    later as a bug. A swing whose period is the whole record is, over part of
    its phase, very nearly a line, and up to 37 per cent of it leaves with the
    trend. The Atlantic's 60-70 year swing against records of 66-84 years sits
    exactly here, so this detector damps a real AMO-shaped signal and its
    correlation for one is a floor, not an estimate. METHOD says so too."""
    n = 120
    x = np.arange(n, dtype=float)
    kept = []
    for phase in np.linspace(0, 2 * np.pi, 24, endpoint=False):
        swing = np.sin(2 * np.pi * x / n + phase)
        out = ocean._detrend(0.05 * x + swing)
        kept.append(float(np.corrcoef(out, swing)[0, 1]))
    assert min(kept) > 0.60, min(kept)  # damped, but never destroyed
    assert max(kept) > 0.99  # and at a lucky phase, untouched


def test_z_refuses_what_cannot_be_standardized():
    assert ocean._z(np.array([])) is None
    assert ocean._z(np.array([1.0])) is None
    assert ocean._z(np.full(5, 2.0)) is None  # no spread
    assert ocean._z(np.array([np.nan, 1.0, 2.0])) is None
    got = ocean._z(np.array([1.0, 2.0, 3.0]))
    assert got is not None and abs(float(got.mean())) < 1e-12


def _index(n=90, first=1930, seed=0, seasons=("DJF", "MAM", "JJA", "SON")):
    rng = np.random.default_rng(seed)
    years = np.arange(first, first + n)
    out = {}
    for k, s in enumerate(seasons):
        v = np.zeros(n)
        for i in range(1, n):
            v[i] = 0.7 * v[i - 1] + rng.standard_normal()
        out[s] = (years, v + 0.3 * k)
    return out


def test_candidates_cut_every_season_and_offset():
    idx = _index()
    local = np.arange(1940, 2010)
    cand = ocean.build_candidates(idx, local)
    assert cand is not None
    assert len(cand.labels) == 8  # 4 seasons x 2 offsets
    assert sorted(cand.labels) == sorted(
        f"{s} {o}" for s in ("DJF", "MAM", "JJA", "SON") for o in ("same year", "previous year")
    )
    assert cand.cut(cand.channels).shape == (8, local.size)
    # the channels are detrended; the raw copy kept beside them is not
    for row in cand.channels:
        assert abs(float(np.polyfit(np.arange(row.size), row, 1)[0])) < 1e-9


def test_candidates_refuse_an_overlap_too_short_to_test():
    idx = _index(n=50, first=1960)  # index covers 1960-2009
    assert ocean.build_candidates(idx, np.arange(1930, 2000)) is None  # 1961-1999 is 39
    assert ocean.build_candidates(idx, np.arange(1965, 2009)) is not None


def test_local_years_are_trimmed_rather_than_candidates_dropped():
    """A local year the basin cannot reach must cost that YEAR, not the whole
    set of candidates that needed it. Getting this backwards emptied the
    detector completely, because one early December puts winter a year behind
    the other seasons and so deleted all eight."""
    idx = _index(n=60, first=1950)  # 1950-2009
    local = np.arange(1950, 2000)
    cand = ocean.build_candidates(idx, local)
    assert cand is not None
    assert len(cand.labels) == 8  # every season and offset survives
    # 1950 has no previous year in the index, so it is the year that goes
    assert cand.local_keep.sum() == local.size - 1
    assert local[cand.local_keep].min() == 1951
    assert cand.cut(cand.channels).shape == (8, local.size - 1)


def test_an_interior_gap_in_the_index_does_not_crash_the_detector():
    """The index's years are not guaranteed contiguous: a year short of one
    month loses that season entirely, and a partially published year leaves a
    hole in the middle. Bounding local years by min/max admitted a year whose
    shifted partner was missing and raised KeyError, which the CLI reports as
    the whole detector having failed."""
    idx = _index(n=90, first=1930)
    holed = {}
    for s, (ys, vs) in idx.items():
        drop = ys != 1975  # an interior year, not an edge
        holed[s] = (ys[drop], vs[drop])
    cand = ocean.build_candidates(holed, np.arange(1940, 2010))
    assert cand is not None
    kept = np.arange(1940, 2010)[cand.local_keep]
    # 1975 needs itself, 1976 needs 1975 as its previous year: both must go
    assert 1975 not in kept and 1976 not in kept
    assert 1974 in kept and 1977 in kept
    assert cand.cut(cand.channels).shape == (8, kept.size)


def test_the_statistic_is_the_best_candidate_signed():
    n = 60
    years = np.arange(1950, 1950 + n)
    local = np.sin(np.arange(n) / 4.0)
    idx = _index(n=n, first=1950)
    idx["JJA"] = (years, -local * 5.0)  # a perfect anticorrelation, same year
    cand = ocean.build_candidates(idx, years)
    lz = ocean._z(ocean._detrend(local[cand.local_keep]))
    r, j = ocean._best_lag(lz, cand)
    assert cand.labels[j] == "JJA same year"
    assert r < -0.97  # the sign is kept, the magnitude wins the maximum


def test_reachability_is_arithmetic_not_optimism():
    """seasonality once gated titles on a q its own p floor made impossible."""
    info = ocean._reachable(24, 6000)
    floor, reach, ok = info["p_floor"], info["q_best"], info["reachable"]
    assert floor == pytest.approx(1 / 6001)
    # c(m) * floor, the rank-m case where every test sits at the floor -- NOT
    # m * c(m) * floor, which is the lone-significant-test case and is m times
    # larger. Using the latter overstates the smallest reachable q by 24x and
    # can print "nothing here could have been significant" over a run whose
    # own q-values are below the bar.
    c = sum(1 / k for k in range(1, 25))
    assert reach == pytest.approx(floor * c)
    assert reach != pytest.approx(floor * 24 * c)
    assert ok
    # too few draws for the same family: the engine must say so, not pretend
    ok2 = ocean._reachable(24, 40)["reachable"]
    assert not ok2


def _daily(con, sid, element, first, last, value_of, unit="degC"):
    """One station's daily rows from `first` to `last` inclusive, through the
    Arrow bridge. value_of(year, month) -> value."""
    days = np.arange(np.datetime64(first), np.datetime64(last) + np.timedelta64(1, "D"))
    months = days.astype("datetime64[M]").astype(int) % 12 + 1
    years = days.astype("datetime64[Y]").astype(int) + 1970
    vals = np.array([value_of(int(y), int(m)) for y, m in zip(years, months, strict=True)])
    frame = pl.DataFrame(
        {
            "station_id": np.full(days.size, sid),
            "date": days,
            "element": np.full(days.size, element),
            "value": vals.astype(float),
            "unit": np.full(days.size, unit),
        }
    )
    con.register("_daily_rows", store.ArrowStream(frame))
    con.execute(
        "INSERT INTO daily_obs "
        "SELECT station_id, date, element, value, unit, NULL, NULL FROM _daily_rows"
    )
    con.unregister("_daily_rows")


def test_seasonal_winter_is_named_for_its_january_and_counts_feb_29(tmp_path):
    """Only Decembers carry a value, and it is that December's own calendar
    year, so each winter's mean says exactly which December it absorbed and
    over how many days. December 1999 must land in DJF 2000, over 91 days."""
    con = store.connect(tmp_path)
    _daily(con, "S1", "TMIN", "1998-12-01", "2001-02-28", lambda y, m: float(y) if m == 12 else 0.0)
    years, means = ocean._seasonal(con, "S1", "TMIN", current_year=2030)["tmin_mean_DJF"]
    got = dict(zip(years.tolist(), means.tolist(), strict=True))
    assert got[2000] == pytest.approx(1999 * 31 / 91)  # leap season
    assert got[1999] == pytest.approx(1998 * 31 / 90)
    assert got[2001] == pytest.approx(2000 * 31 / 90)


def test_land_and_ocean_name_a_winter_the_same_way(tmp_path):
    """The one convention that must never drift. If land put December in its
    own year and the ocean in the next, every winter candidate would align a
    year off: the lag would read backwards and the output would still look
    perfectly plausible."""
    con = store.connect(tmp_path)
    marked = (1999, 12)
    _daily(
        con, "S1", "TMIN", "1998-12-01", "2001-02-28", lambda y, m: 5.0 if (y, m) == marked else 0.0
    )
    rows = [
        (y, m, 0.0, -90.0, 5.0 if (y, m) == marked else 0.0)
        for y in range(1998, 2002)
        for m in range(1, 13)
    ]
    con.executemany("INSERT INTO sst_grid VALUES (?, ?, ?, ?, ?)", rows)
    land_y, land_v = ocean._seasonal(con, "S1", "TMIN", current_year=2030)["tmin_mean_DJF"]
    sea_y, sea_v = ocean.seasonal_index(con, (-5, 5, -95, -85), baseline=(1998, 2001))["DJF"]
    assert int(land_y[np.argmax(land_v)]) == int(sea_y[np.argmax(sea_v)]) == 2000


def test_a_short_season_and_the_current_year_are_both_dropped(tmp_path):
    con = store.connect(tmp_path)
    _daily(con, "S1", "PRCP", "1999-01-01", "2003-12-31", lambda y, m: 3.0, unit="mm")
    con.execute("DELETE FROM daily_obs WHERE date BETWEEN DATE '2001-06-01' AND DATE '2001-06-10'")
    years, totals = ocean._seasonal(con, "S1", "PRCP", current_year=2003)["prcp_total_JJA"]
    got = dict(zip(years.tolist(), totals.tolist(), strict=True))
    assert 2001 not in got  # 82 of 92 days, under the 89 a season needs
    assert 2003 not in got  # a season in the current year is never read as finished
    assert got[2000] == pytest.approx(92 * 3.0)  # a total is a total, not a mean


def test_series_names_read_as_a_person_would_say_them():
    assert ocean._label("prcp_total") == "annual precipitation"
    assert ocean._label("tmin_mean_JJA") == "summer (JJA) mean daily low"
    assert ocean._label("tmax_mean_DJF") == "winter (DJF) mean daily high"
    assert ocean._label("prcp_total_SON") == "autumn (SON) precipitation"


def test_seasonal_series_join_the_family_only_when_asked(linked_store):
    plain = ocean.local_composites(
        linked_store, _sel(), min_years=30, current_year=2026, seasonal=False
    )
    both = ocean.local_composites(
        linked_store, _sel(), min_years=30, current_year=2026, seasonal=True
    )
    assert not any(k.endswith(tuple(ocean.SEASONS)) for k in plain)
    assert {"prcp_total_DJF", "prcp_total_MAM", "prcp_total_JJA", "prcp_total_SON"} <= set(both)
    assert set(plain) <= set(both)


def test_the_null_redraws_rather_than_tops_up_and_stops_when_resolved():
    idx = _index(n=90, first=1930, seed=11)
    years = np.arange(1940, 2010)
    cand = ocean.build_candidates(idx, years)
    # A local series that IS one of the candidates: no surrogate ever reaches it.
    lz = ocean._z(ocean._row_detrend(cand.cut(cand.channels))[3])
    r, _j = ocean._best_lag(lz, cand)
    p, draws = ocean._null_p(lz, cand, r, n_start=50, n_max=3200, min_hits=20, seed=0)
    # Discarded and redrawn 50 -> 200 -> 800 -> 3200. Topping up would have
    # returned 4,250 draws, and a p computed on a sample whose size was chosen
    # by looking at it.
    assert draws == 3200
    assert p == pytest.approx(1 / 3201)
    # a fixed-size null never escalates
    assert ocean._null_p(lz, cand, r, n_start=50, seed=0)[1] == 50
    # and whatever the data, the count is always a clean escalation step
    rng = np.random.default_rng(4)
    for k in range(6):
        noise = ocean._z(rng.standard_normal(years.size))
        rr, _ = ocean._best_lag(noise, cand)
        _pp, d = ocean._null_p(noise, cand, rr, n_start=50, n_max=3200, min_hits=20, seed=k)
        assert d in {50, 200, 800, 3200}


def test_a_lone_link_is_nameable_at_the_default_resolution():
    """Seasonal series put the family near 96. At the fixed 6,000 draws this
    used before, a single genuine link among nulls could never be named however
    strong -- while the rank-m figure still said the bar was reachable."""
    now = ocean._reachable(96, ocean.N_SUR_MAX)
    assert now["reachable"] and now["lone_reachable"]
    before = ocean._reachable(96, 6000)
    assert before["reachable"] and not before["lone_reachable"]
    assert now["q_lone"] == pytest.approx(96 * now["q_best"])  # rank-1 is m times rank-m


def test_detail_gives_every_reason_a_title_stayed_silent():
    ev = {
        "series": "tmin_mean_JJA",
        "region": "gulf_of_mexico",
        "first_year": 1960,
        "last_year": 2025,
        "n_years": 66,
        "n_stations": 4,
        "n_candidates": 8,
        "lag_label": "JJA same year",
        "r": 0.4,
        "p_value": 0.001,
        "n_surrogates": 8000,
        "local_slope_sd_per_decade": 0.2,
        "index_slope_c_per_decade": 0.14,
        "reachable": True,
        "names_direction": False,
        "n_within_run": 96,
        "q_within_run": 0.3,
        "lone_reachable": False,
        "q_lone_reachable": 0.0826,
        "p_floor": 0.000167,
        "q_reachable": 0.00086,
    }
    text = ocean._detail(ev)
    assert "summer (JJA) mean daily low" in text
    # both reasons, not whichever branch happened to be written first
    assert "does not survive the family" in text
    assert "standing alone could not" in text


def test_a_window_opening_before_1950_says_the_ocean_there_is_filled():
    """ERSST before about 1950 is interpolation over sparse ship reports, and a
    finding whose window opens there has to say so, or its early decades read
    as measured. Kansas's first stated question opened in 1923."""
    ev = {
        "series": "tmax_mean_SON",
        "region": "north_atlantic",
        "first_year": 1923,
        "last_year": 2025,
        "n_years": 103,
        "n_stations": 39,
        "n_candidates": 8,
        "lag_label": "MAM same year",
        "r": 0.45,
        "p_value": 0.00002,
        "n_surrogates": 512000,
        "local_slope_sd_per_decade": -0.03,
        "index_slope_c_per_decade": 0.07,
        "reachable": True,
        "names_direction": True,
        "n_within_run": 126,
        "q_within_run": 0.01,
        "lone_reachable": True,
        "q_lone_reachable": 0.01,
        "p_floor": 0.000002,
        "q_reachable": 0.00001,
    }
    assert "opens in 1923, before about 1950" in ocean._detail(ev)
    assert "before about 1950" not in ocean._detail({**ev, "first_year": 1950})


def test_a_title_keeps_its_capitals():
    """str.capitalize() lowercases every letter after the first, which is how
    a published title came to read 'Summer (jja) ... gulf of mexico'."""
    ev = {
        "series": "tmin_mean_JJA",
        "region": "gulf_of_mexico",
        "names_direction": True,
        "r": 0.487,
        "lag_label": "JJA same year",
    }
    assert ocean._title(ev).startswith("Summer (JJA) mean daily low rises with Gulf of Mexico")
    quiet = ocean._title({**ev, "names_direction": False})
    assert quiet.startswith("Summer (JJA) mean daily low against Gulf of Mexico")
    falls = ocean._title({**ev, "series": "prcp_total", "region": "nino34", "r": -0.3})
    assert falls.startswith("Annual precipitation falls with Nino 3.4")


def test_every_box_has_a_published_name():
    """A box added to ersst.REGIONS without a display name falls back to its
    snake_case key, which then prints in a published title."""
    assert set(ersst.REGIONS) <= set(ocean.REGION_NAME)
    ev = {
        "series": "tmin_mean_SON",
        "region": "northeast_pacific",
        "names_direction": True,
        "r": 0.4,
        "lag_label": "SON same year",
    }
    assert ocean._title(ev).startswith("Autumn (SON) mean daily low rises with northeast Pacific")


def test_the_null_pays_for_the_lag_search():
    """The max over candidates must be scored the same way in the null as in
    the observation. If the null scored a single candidate, adding candidates
    would buy free significance -- the exact bug this design exists to avoid."""
    rng = np.random.default_rng(0)
    local = rng.standard_normal(70)
    idx = _index(n=80, first=1940, seed=3)
    years = np.arange(1950, 1950 + 70)
    one = ocean.build_candidates({"JJA": idx["JJA"]}, years)
    many = ocean.build_candidates(idx, years)
    assert one.local_keep.sum() == many.local_keep.sum()
    lz = ocean._z(ocean._detrend(local[many.local_keep]))
    # The best of eight is at least as large as the best of two...
    r_one, _ = ocean._best_lag(lz, one)
    r_many, _ = ocean._best_lag(lz, many)
    assert abs(r_many) >= abs(r_one)
    # ...and the SAME correlation is less impressive when more was searched.
    # Comparing each set's own p would prove nothing: p is uniform either way
    # under the null, so two draws would just be two draws.
    for target in (0.2, 0.3, 0.4):
        p_one, _ = ocean._null_p(lz, one, target, n_start=600, seed=1)
        p_many, _ = ocean._null_p(lz, many, target, n_start=600, seed=1)
        assert p_many > p_one, (target, p_one, p_many)


def test_the_null_keeps_the_candidates_correlated_with_each_other():
    """Independent draws per candidate inflate a maximum. A shared phase screen
    must leave the candidates' mutual correlations where it found them -- that
    was worth 0.10 of mean p when it was wrong."""
    from wxledger import surrogate as sg

    rng = np.random.default_rng(0)
    idx = _index(n=90, first=1930, seed=5)
    cand = ocean.build_candidates(idx, np.arange(1940, 2010))
    obs = np.corrcoef(cand.channels)
    kept = []
    for _ in range(40):
        sur = sg.phase_randomize(cand.channels, rng)
        kept.append(np.corrcoef(sur))
    mean_sur = np.mean(kept, axis=0)
    off = ~np.eye(obs.shape[0], dtype=bool)
    assert np.abs(mean_sur[off] - obs[off]).max() < 0.05, (obs, mean_sur)


def _one_draw(channels, rng):
    """One surrogate exactly as phase_randomize drew it until 2026-09-23:
    rng.uniform phases, then a separate Nyquist coin for an even length."""
    length = channels.shape[1]
    spec = np.fft.rfft(channels, axis=1)
    rot = np.exp(1j * rng.uniform(0.0, 2.0 * math.pi, spec.shape[1]))
    rot[0] = 1.0
    if length % 2 == 0:
        rot[-1] = 1.0 if rng.random() < 0.5 else -1.0
    return np.fft.irfft(spec * rot[None, :], length, axis=1)


def _per_draw_null(local_z, cand, observed, *, n_start, seed, n_max=None, min_hits=20):
    """The null as it shipped until 2026-09-23, one surrogate per Python
    iteration. Every p in the ledger before then, and the calibration METHOD
    quotes, came from this loop, so it stays here as the reference the batched
    null has to reproduce."""
    cap = n_start if n_max is None else max(n_max, n_start)
    rng = np.random.default_rng(seed)
    size = n_start
    while True:
        hits = 0
        for _ in range(size):
            sur = _one_draw(cand.channels, rng)
            r = ocean._row_z(ocean._row_detrend(cand.cut(sur))) @ local_z / local_z.size
            if float(np.abs(r).max()) >= abs(observed):
                hits += 1
        if hits >= min_hits or size >= cap:
            return (1 + hits) / (size + 1), size
        size = min(cap, size * 4)


def test_a_surrogate_ensemble_is_the_single_draws_stacked():
    """Blocking must not change WHICH surrogates are drawn. An even length
    takes a Nyquist coin after its phases and an odd one does not, so both are
    checked: a block that took the coins out of order would shuffle every draw
    after the first while each one still looked like a fine surrogate."""
    from wxledger import surrogate as sg

    for length in (90, 91):
        idx = _index(n=length, first=1930, seed=length)
        cand = ocean.build_candidates(idx, np.arange(1940, 2010))
        a = np.random.default_rng(3)
        singly = np.stack([_one_draw(cand.channels, a) for _ in range(40)])
        b = np.random.default_rng(3)
        blocked = np.concatenate(
            [sg.phase_randomize_ensemble(cand.channels, k, b) for k in (1, 7, 32)]
        )
        np.testing.assert_allclose(blocked, singly, rtol=0, atol=1e-12)
        # and the generator is left exactly where forty single draws leave it
        assert a.random() == b.random()


def test_the_batched_null_is_the_per_draw_null(monkeypatch):
    """The same (p, draws) as the one-draw loop, escalation included, at any
    block size. Anything else and every p already in the ledger, and the
    calibration in METHOD, would silently stop describing the detector."""
    rng = np.random.default_rng(8)
    cases = []
    for length, link in ((90, 0.0), (91, 0.0), (90, 1.5), (91, 1.5)):
        idx = _index(n=length, first=1930, seed=40 + length)
        cand = ocean.build_candidates(idx, np.arange(1940, 2010))
        local = rng.standard_normal(int(cand.local_keep.sum()))
        # A planted link, so the escalation path is part of what is compared.
        local = local + link * ocean._detrend(cand.cut(cand.raw)[2])
        lz = ocean._z(ocean._detrend(local))
        cases.append((lz, cand, ocean._best_lag(lz, cand)[0]))
    want = [
        _per_draw_null(lz, c, r, n_start=50, n_max=3200, seed=k)
        for k, (lz, c, r) in enumerate(cases)
    ]
    assert {d for _p, d in want} >= {50, 3200}
    for batch in (1, 7, ocean.NULL_BATCH, 5000):
        monkeypatch.setattr(ocean, "NULL_BATCH", batch)
        got = [
            ocean._null_p(lz, c, r, n_start=50, n_max=3200, seed=k)
            for k, (lz, c, r) in enumerate(cases)
        ]
        assert got == want, batch


def test_seasonal_index_puts_december_in_the_next_winter(tmp_path):
    """A winter that straddles New Year is one winter. Dec 1949 is DJF 1950."""
    con = store.connect(tmp_path)
    rows = []
    for year in range(1899, 1906):
        for month in range(1, 13):
            rows.append((year, month, 0.0, -90.0, 1.0 if (year, month) == (1900, 12) else 0.0))
    con.executemany("INSERT INTO sst_grid VALUES (?, ?, ?, ?, ?)", rows)
    idx = ocean.seasonal_index(con, (-5, 5, -95, -85), baseline=(1900, 1904))
    years, vals = idx["DJF"]
    lookup = dict(zip(years.tolist(), vals.tolist(), strict=True))
    assert lookup[1901] > lookup[1902]  # Dec 1900 landed in DJF 1901


def test_seasonal_index_drops_an_incomplete_season(tmp_path):
    """The dropped month is outside the baseline on purpose: a month missing
    a baseline year loses its climatology, and then EVERY year of that month
    drops out, not just the incomplete one."""
    con = store.connect(tmp_path)
    rows = [
        (y, m, 0.0, -90.0, float(y))
        for y in range(1900, 1911)
        for m in range(1, 13)
        if not (y == 1908 and m == 7)  # JJA 1908 loses a month
    ]
    con.executemany("INSERT INTO sst_grid VALUES (?, ?, ?, ?, ?)", rows)
    idx = ocean.seasonal_index(con, (-5, 5, -95, -85), baseline=(1900, 1905))
    assert 1908 not in idx["JJA"][0].tolist()
    assert 1907 in idx["JJA"][0].tolist()
    assert 1908 in idx["MAM"][0].tolist()


def test_a_month_short_of_its_baseline_is_refused_not_silently_dropped(tmp_path):
    """July missing one baseline year leaves July with no climatology, and the
    join then deletes EVERY July in the record. That used to happen quietly and
    cost the whole JJA season; it now raises."""
    con = store.connect(tmp_path)
    rows = [
        (y, m, 0.0, -90.0, float(y))
        for y in range(1900, 1911)
        for m in range(1, 13)
        if not (y == 1902 and m == 7)  # inside the baseline this time
    ]
    con.executemany("INSERT INTO sst_grid VALUES (?, ?, ?, ?, ?)", rows)
    with pytest.raises(ValueError, match="ragged"):
        ocean.seasonal_index(con, (-5, 5, -95, -85), baseline=(1900, 1905))
    # a baseline clear of the short year is fine, and keeps all four seasons
    idx = ocean.seasonal_index(con, (-5, 5, -95, -85), baseline=(1903, 1908))
    assert set(idx) == {"DJF", "MAM", "JJA", "SON"}


# ------------------------------------------------------------------ contract


def test_method_and_detector_are_declared():
    assert ocean.DETECTOR == "ocean"
    assert ocean.FDR == "by"
    assert isinstance(ocean.METHOD, str) and len(ocean.METHOD) > 500


def test_run_with_no_stations_returns_nothing(tmp_path):
    con = store.connect(tmp_path)
    assert ocean.run(con, _sel(stations=[])) == []


def test_a_ragged_baseline_is_raised_not_swallowed(linked_store):
    """run() skips a basin whose box has no fully covered cell, which is a
    coverage fact. A ragged baseline is a mis-set parameter, and swallowing it
    the same way would report the ocean as asked and silent when it was never
    asked at all."""

    def ragged(*_a, **_k):
        raise ersst.RaggedBaseline("month 9 in 30 of 31 years")

    monkeypatch_target = ocean
    original = monkeypatch_target.seasonal_index
    monkeypatch_target.seasonal_index = ragged
    try:
        with pytest.raises(ersst.RaggedBaseline):
            ocean.run(
                linked_store,
                _sel(),
                min_years=30,
                n_sur=50,
                regions=("gulf_of_mexico",),
                baseline=BASE,
            )
    finally:
        monkeypatch_target.seasonal_index = original


def test_a_box_with_no_covered_cell_is_skipped_quietly(linked_store):
    """The other half of that branch: a basin whose box holds no cell with a
    complete baseline is a coverage fact, and must be skipped, not raised."""

    def uncovered(*_a, **_k):
        raise ValueError("no cells with a complete 1931-2000 baseline")

    original = ocean.seasonal_index
    ocean.seasonal_index = uncovered
    try:
        assert (
            ocean.run(
                linked_store,
                _sel(),
                min_years=30,
                n_sur=50,
                regions=("gulf_of_mexico",),
                baseline=BASE,
            )
            == []
        )
    finally:
        ocean.seasonal_index = original


def test_run_without_sst_loaded_is_quiet_not_broken(tmp_path):
    """`fetch --sst` is opt-in, so an empty sst_grid is the normal state, not
    a failure. A raise here would mark the whole scan failed."""
    con = store.connect(tmp_path)
    assert ocean.run(con, _sel()) == []


def test_is_registered_in_the_cli():
    from wxledger import cli

    assert "ocean" in cli.DETECTORS
    assert cli._MIN_YEARS_KWARG["ocean"] == "min_years"


# --------------------------------------------------------------- end to end


def _store_with_signal(tmp_path, *, coupling: float, seed: int = 0):
    """A store whose precipitation carries `coupling` times a Gulf DJF index."""
    con = store.connect(tmp_path)
    rng = np.random.default_rng(seed)
    years = np.arange(1930, 2021)
    idx = _gulf_grid(con, rng, years)

    # daily_obs goes in through the Arrow bridge, never executemany: the
    # fixture is ~130k rows and executemany costs about 10 ms each.
    sid_col, date_col, val_col = [], [], []
    for s in range(4):
        sid = f"S{s + 1}"
        con.execute(
            "INSERT INTO stations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [sid, 35.4 + s * 0.01, -94.3, 130.0, "AR", f"STATION {s}", None, None, None],
        )
        for k, y in enumerate(years):
            # one wet/dry level per station-year, part ocean and part its own
            wet = coupling * idx[k] + rng.standard_normal() * 0.5
            days = np.arange(np.datetime64(f"{int(y)}-01-01"), np.datetime64(f"{int(y) + 1}-01-01"))
            sid_col.append(np.full(days.size, sid))
            date_col.append(days)
            # Scaled into real millimetres so 1-inch (25.4 mm) days actually
            # occur. At ~2 mm/day the days_prcp_ge_25.4 series is all zeros,
            # silently never builds, and the family that FDR is applied to is
            # half the size every test here assumes.
            val_col.append(np.maximum(0.0, (2.0 + wet + rng.standard_normal(days.size)) * 12.0))
    frame = pl.DataFrame(
        {
            "station_id": np.concatenate(sid_col),
            "date": np.concatenate(date_col),
            "element": np.full(sum(v.size for v in val_col), "PRCP"),
            "value": np.concatenate(val_col),
            "unit": np.full(sum(v.size for v in val_col), "mm"),
        }
    )
    con.register("_obs", store.ArrowStream(frame))
    con.execute(
        "INSERT INTO daily_obs SELECT station_id, date, element, value, unit, NULL, NULL FROM _obs"
    )
    con.unregister("_obs")
    return con


def _gulf_grid(con, rng, years):
    """Load a Gulf-of-Mexico sst_grid and return the annual index behind it."""
    # an ocean-like index: persistent, trending, with a multidecadal swing
    idx = np.zeros(years.size)
    for k in range(1, years.size):
        idx[k] = 0.75 * idx[k - 1] + rng.standard_normal() * 0.4
    idx += 0.004 * np.arange(years.size) + 0.25 * np.sin(np.arange(years.size) / 11.0)
    # Each season gets its own offset and its own noise, so the four channels
    # are correlated but NOT identical. Giving every month one value collapses
    # the eight lag candidates to two and the best-of-eight statistic -- the
    # detector's signature mechanism -- is never exercised.
    season_of = {12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3}
    wobble = rng.standard_normal((4, years.size)) * 0.35
    grid = []
    for k, y in enumerate(years):
        for m in range(1, 13):
            # December drives the FOLLOWING year's DJF, so shift it forward
            base_k = min(k + 1, years.size - 1) if m == 12 else k
            s = season_of[m]
            v = idx[base_k] + wobble[s, base_k]
            for lat in (20.0, 26.0):
                grid.append((int(y), m, lat, -90.0, float(v)))
    con.executemany("INSERT INTO sst_grid VALUES (?, ?, ?, ?, ?)", grid)
    return idx


def _store_with_temperatures(tmp_path, *, night: float, day: float, seed: int = 1):
    """A store whose daily lows carry `night` degrees per unit of the Gulf
    index and whose highs carry `day`. night == day is one warm air mass;
    day == 0 is warmth that reaches only the nights, as moisture would."""
    con = store.connect(tmp_path)
    rng = np.random.default_rng(seed)
    years = np.arange(1930, 2021)
    idx = _gulf_grid(con, rng, years)
    sid_col, date_col, el_col, val_col = [], [], [], []
    for s in range(4):
        sid = f"T{s + 1}"
        con.execute(
            "INSERT INTO stations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [sid, 35.4 + s * 0.01, -94.3, 130.0, "AR", f"STATION {s}", None, None, None],
        )
        for k, y in enumerate(years):
            days = np.arange(np.datetime64(f"{int(y)}-01-01"), np.datetime64(f"{int(y) + 1}-01-01"))
            # each station-year's own weather, separately for night and day
            low = 10.0 + night * idx[k] + rng.standard_normal() * 0.4
            high = 22.0 + day * idx[k] + rng.standard_normal() * 0.4
            for element, level in (("TMIN", low), ("TMAX", high)):
                sid_col.append(np.full(days.size, sid))
                date_col.append(days)
                el_col.append(np.full(days.size, element))
                val_col.append(level + rng.standard_normal(days.size) * 2.0)
    frame = pl.DataFrame(
        {
            "station_id": np.concatenate(sid_col),
            "date": np.concatenate(date_col),
            "element": np.concatenate(el_col),
            "value": np.concatenate(val_col),
            "unit": np.full(sum(v.size for v in val_col), "degC"),
        }
    )
    con.register("_obs", store.ArrowStream(frame))
    con.execute(
        "INSERT INTO daily_obs SELECT station_id, date, element, value, unit, NULL, NULL FROM _obs"
    )
    con.unregister("_obs")
    return con


# Each store is ~130k daily rows, so build one per coupling for the module
# rather than one per test.
BASE = (1931, 2000)  # the synthetic record starts in 1930; 1901 would be empty


@pytest.fixture(scope="module")
def linked_store(tmp_path_factory):
    return _store_with_signal(tmp_path_factory.mktemp("linked"), coupling=2.5)


@pytest.fixture(scope="module")
def null_store(tmp_path_factory):
    return _store_with_signal(tmp_path_factory.mktemp("null"), coupling=0.0)


def _run(con, **kw):
    kw.setdefault("n_sur", 800)
    # No escalation unless a test asks for it: the adaptive null would redraw a
    # strongly linked fixture up to half a million times, and these tests are
    # about plumbing, not resolution. The escalation itself has its own test.
    kw.setdefault("n_sur_max", kw["n_sur"])
    return ocean.run(con, _sel(), min_years=30, regions=("gulf_of_mexico",), baseline=BASE, **kw)


def test_end_to_end_finds_a_planted_link(linked_store):
    found = _run(linked_store)
    assert found, "the engine should produce a tested finding"
    prcp = [f for f in found if f.evidence["series"] == "prcp_total"]
    assert prcp, "precipitation composite should have been built"
    best = min(prcp, key=lambda f: f.p_value)
    assert best.p_value < 0.05, best.evidence
    assert best.evidence["r"] > 0.3, best.evidence


def test_end_to_end_does_not_invent_an_absent_link(null_store):
    found = _run(null_store)
    assert found, "the engine should still test, and report nothing"
    best = min((f for f in found if f.evidence["series"] == "prcp_total"), key=lambda f: f.p_value)
    assert best.p_value > 0.02, best.evidence
    assert not any(f.evidence["names_direction"] for f in found)


def test_evidence_is_json_native(linked_store):
    found = _run(linked_store, n_sur=200)
    assert found
    for f in found:
        json.dumps(f.evidence, allow_nan=False)
    assert len({g.finding_id for g in found}) == len(found)


def test_a_title_claims_a_link_only_when_the_q_supports_it(linked_store):
    for f in _run(linked_store):
        ev = f.evidence
        if ev["names_direction"]:
            assert ev["q_within_run"] <= ocean.TITLE_Q and ev["reachable"]
            assert "no link found" not in f.title
        else:
            assert "no link found" in f.title


def test_a_family_of_many_is_corrected_and_the_gate_can_bite(linked_store):
    """Every other end-to-end test runs one basin, so the family is size one
    and Benjamini-Yekutieli is the identity -- the correction METHOD leans on
    hardest was never exercised by any of them."""
    found = ocean.run(
        linked_store,
        _sel(),
        min_years=30,
        n_sur=800,
        n_sur_max=800,
        regions=("gulf_of_mexico", "global", "caribbean"),
        baseline=BASE,
    )
    assert len(found) > 1, "this test is pointless unless the family is plural"
    m = len(found)
    assert all(f.evidence["n_within_run"] == m for f in found)
    # BY must actually move the numbers: every q is above its own p, and by at
    # least the c(m) the procedure promises.
    from wxledger import fdr as _fdr

    c = _fdr.by_constant(m)
    assert c > 1.0
    for f in found:
        assert f.evidence["q_within_run"] >= f.evidence["p_value"]
    # and the run's own q-values must match the procedure applied to its p's
    expect = _fdr.adjust([f.p_value for f in found], ocean.FDR)
    assert [f.evidence["q_within_run"] for f in found] == [round(q, 8) for q in expect]


def test_a_silent_title_always_says_why(null_store):
    """A finding that fails only the multiplicity gate used to print 'no link
    found' over a body quoting a small p, with nothing reconciling them. The
    no-signal store is the case: the bar IS reachable, so the old code took the
    unreachable branch and explained nothing at all."""
    found = ocean.run(
        null_store,
        _sel(),
        min_years=30,
        n_sur=800,
        n_sur_max=800,
        regions=("gulf_of_mexico", "global"),
        baseline=BASE,
    )
    assert all(f.evidence["reachable"] for f in found), "the bar must be reachable here"
    quiet = [f for f in found if not f.evidence["names_direction"]]
    assert quiet, "expected at least one finding the family declines to name"
    for f in quiet:
        assert "no link found" in f.title
        assert "does not survive the family" in f.detail, f.detail
        # the q itself must appear, not merely prose about it
        assert f"q = {f.evidence['q_within_run']:.4g}" in f.detail, f.detail


def test_an_unreachable_family_never_names_a_direction(linked_store):
    """Too few surrogates for the family size: every title must stay silent
    and the detail must say the bar was arithmetically out of reach."""
    found = ocean.run(
        linked_store,
        _sel(),
        min_years=30,
        n_sur=10,
        n_sur_max=10,  # or the adaptive null escalates and the bar becomes reachable
        regions=("gulf_of_mexico", "global"),
        baseline=BASE,
    )
    assert found
    assert not any(f.evidence["reachable"] for f in found)
    assert not any(f.evidence["names_direction"] for f in found)
    assert any("whatever the data said" in f.detail for f in found)


# ------------------------------------------------------------- day and night


def _day_night_members(rng, x, years, *, night, day, n_stations=5, no_highs=()):
    """tmin_mean_SON and tmax_mean_SON members as _station_members builds them:
    lows carry `night` degrees per unit of x and highs `day`, over weather the
    day and the night share and weather each keeps to itself."""
    shared = rng.standard_normal(years.size) * 0.6
    own_night = rng.standard_normal(years.size) * 0.25
    own_day = rng.standard_normal(years.size) * 0.25
    lows, highs = [], []
    for s in range(n_stations):
        sid = f"D{s}"
        jitter = rng.standard_normal((2, years.size)) * 0.2
        low = 8.0 + s + night * x + shared + own_night + jitter[0]
        high = 20.0 + s + day * x + shared + own_day + jitter[1]
        lows.append({"station": sid, "years": years, "values": low, "stats": {}})
        if sid not in no_highs:
            highs.append({"station": sid, "years": years, "values": high, "stats": {}})
    return {"tmin_mean_SON": lows, "tmax_mean_SON": highs}


SON_LINK = {"series": "tmin_mean_SON", "lag_label": "SON same year", "region": "gulf_of_mexico"}


def test_the_day_night_panel_pairs_each_station_with_itself_in_degrees():
    """Highs beside the SAME station's lows, on the years it reports both, and
    in degrees: highs that swing three times as far as the lows must composite
    to three times the lows. Standardizing would make them equal, and equal is
    exactly the illusion the check exists to remove."""
    years = np.arange(1940, 2020)
    rng = np.random.default_rng(2)
    lows, highs = [], []
    for s in range(4):
        anomaly = rng.standard_normal(years.size)
        # station climates 100 C apart, which must not leak into the composite
        lows.append({"station": f"P{s}", "years": years, "values": 100.0 * s + anomaly})
        highs.append({"station": f"P{s}", "years": years, "values": 110.0 * s + 3 * anomaly})
    for m in (*lows, *highs):
        m["stats"] = {}
    # P3's highs start five years late, and a station with highs but no lows
    # has nothing to pair with.
    highs[3] = dict(highs[3], years=years[5:], values=highs[3]["values"][5:])
    highs.append({"station": "HIGHS_ONLY", "years": years, "values": years * 0.0, "stats": {}})
    panel = ocean._day_night_panel(lows, highs, min_years=30)
    assert panel["built"], panel
    assert panel["n_stations"] == 4
    assert panel["window"] == [1940, 2019]
    np.testing.assert_allclose(panel["high"], 3 * panel["low"], atol=1e-9)
    np.testing.assert_allclose(panel["range"], panel["high"] - panel["low"])
    assert np.abs(panel["low"]).max() < 5  # anomalies, not 0 / 100 / 200 / 300


def test_day_night_tells_moisture_from_one_air_mass():
    """One warm air mass lifts lows and highs by the same degrees and leaves
    the range where it was; moisture lifts the lows alone and narrows it. The
    lows correlate IDENTICALLY in both worlds, which is why a named link on
    lows cannot tell them apart and the range can."""
    index = _index(n=90, first=1930, seed=7)
    years = np.arange(1940, 2020)
    x = index["SON"][1][10:]
    air = ocean._day_night(
        _day_night_members(np.random.default_rng(1), x, years, night=1.0, day=1.0),
        SON_LINK,
        index,
        min_years=30,
        seed=0,
    )
    wet = ocean._day_night(
        _day_night_members(np.random.default_rng(1), x, years, night=1.0, day=0.0),
        SON_LINK,
        index,
        min_years=30,
        seed=0,
    )
    assert air["built"] and wet["built"]
    assert (air["n_stations"], air["n_years"]) == (5, 80)
    assert air["low"] == wet["low"]
    assert air["low"]["c_per_c"] == pytest.approx(1.0, abs=0.2)
    assert air["high"]["c_per_c"] == pytest.approx(1.0, abs=0.2)
    assert abs(air["range"]["c_per_c"]) < 0.15 and abs(air["range"]["r"]) < 0.3
    assert wet["high"]["c_per_c"] == pytest.approx(0.0, abs=0.2)
    assert wet["range"]["c_per_c"] == pytest.approx(-1.0, abs=0.15)
    assert wet["range"]["r"] < -0.5 and wet["range"]["p"] < 0.01


def test_day_night_says_so_when_highs_cannot_join_the_lows():
    """Van Buren's case: lows on a long panel, highs too thin to pair with
    them. The check has to say it cannot tell night from day -- never drop out
    silently, and never fall back to the lows alone."""
    index = _index(n=90, first=1930, seed=7)
    years = np.arange(1940, 2020)
    x = index["SON"][1][10:]
    thin = _day_night_members(
        np.random.default_rng(1), x, years, night=1.0, day=1.0, no_highs=("D0", "D1", "D2")
    )
    dn = ocean._day_night(thin, SON_LINK, index, min_years=30, seed=0)
    assert not dn["built"]
    text = ocean._day_night_text(SON_LINK, dn, "Gulf of Mexico")
    assert text.startswith("- Day and night cannot be told apart here: 2 station(s)"), text
    assert "says nothing about which" in text
    # Enough stations, but their shared years are too short to correlate.
    full = _day_night_members(np.random.default_rng(1), x, years, night=1.0, day=1.0)
    short = {
        name: [dict(m, years=m["years"][-35:], values=m["values"][-35:]) for m in rows]
        for name, rows in full.items()
    }
    dn = ocean._day_night(short, SON_LINK, index, min_years=30, seed=0)
    assert not dn["built"]
    assert "no span of 40 or more years" in dn["reason"], dn


@pytest.fixture(scope="module")
def warm_nights_store(tmp_path_factory):
    return _store_with_temperatures(tmp_path_factory.mktemp("nights"), night=2.0, day=0.0)


def test_the_day_night_check_rides_only_on_named_temperature_links(warm_nights_store):
    """Beside every named mean-daily-low or -high link and nowhere else, and
    never inside the family: the q that named the link must be the q it would
    have had without the check."""
    found = ocean.run(
        warm_nights_store,
        _sel(stations=("T1", "T2", "T3", "T4")),
        min_years=30,
        n_sur=800,
        n_sur_max=800,
        regions=("gulf_of_mexico",),
        baseline=BASE,
    )
    assert found
    named_lows = [
        f
        for f in found
        if f.evidence["names_direction"] and f.evidence["series"].startswith("tmin_mean")
    ]
    assert named_lows, "the planted night warming should have been named"
    for f in found:
        ev = f.evidence
        base = ocean._series_parts(ev["series"])[0]
        assert ("day_night" in ev) == (ev["names_direction"] and base in ocean.DAY_NIGHT_BASES)
        assert ev["n_within_run"] == len(found)
        json.dumps(ev, allow_nan=False)
    for f in named_lows:
        dn = f.evidence["day_night"]
        assert dn["built"], dn
        # warmth planted in the nights only: lows move, highs do not, range narrows
        assert dn["low"]["c_per_c"] > 1.0 and abs(dn["high"]["c_per_c"]) < 0.5, dn
        assert dn["range"]["r"] < -0.5, dn
        assert "Day and night, on one panel" in f.detail


# --------------------------------------------------------- measurement harness


def _null_draw(rng, n_years, phi, trend_per_decade):
    """A local series, and an ocean-like BASIN: four seasonal channels sharing
    most of their variance the way a real basin's seasons do, persistent,
    trending and multidecadal. The local series is built from SEPARATE noise,
    so any rejection is a false one.

    The basin is NOT built by phase randomisation: a null generated the way the
    test randomises would be calibrated by construction and prove nothing.
    """
    n_idx = n_years + 1  # one spare year, so the previous-year offset exists
    shared = np.zeros(n_idx)
    for k in range(1, n_idx):
        shared[k] = 0.8 * shared[k - 1] + rng.standard_normal() * 0.4
    t = np.arange(n_idx, dtype=float)
    shared += 0.006 * t + 0.3 * np.sin(t / 13.0 + rng.uniform(0, 6.28))
    chan = np.vstack([shared + 0.45 * rng.standard_normal(n_idx) for _ in range(4)])
    local = np.zeros(n_years)
    for k in range(1, n_years):
        local[k] = phi * local[k - 1] + rng.standard_normal()
    local += (trend_per_decade / 10.0) * t[:n_years]
    return local, chan


def _score(local, idx_channels, *, n_start, n_max, seed):
    """What run() does between the series and the p-value. `idx_channels` is
    (n_season, n_years) on the same year grid as `local`, so the candidates are
    the four seasons at both offsets, exactly as a basin gives them."""
    years = np.arange(2000, 2000 + local.size)
    index = {
        s: (np.arange(1999, 1999 + idx_channels.shape[1]), idx_channels[k])
        for k, s in enumerate(("DJF", "MAM", "JJA", "SON"))
    }
    cand = ocean.build_candidates(index, years)
    lz = ocean._z(ocean._detrend(local))
    r, _j = ocean._best_lag(lz, cand)
    p, _ = ocean._null_p(lz, cand, r, n_start=n_start, n_max=n_max, seed=seed)
    return r, p


@slow
def test_null_calibration():
    """>= 400 draws with no link planted. Reported in METHOD.

    The local series' memory is swept because a phase-randomised null is
    exactly the thing that gets harder as the memory lengthens, and its trend
    is non-zero because detrending both sides is the design's load-bearing
    step and a calibration on flat series would never exercise it.
    """
    # The default IS what METHOD quotes. A smaller default would mean the
    # committed harness could not reproduce the published figure, and at 400
    # draws the interval is wide enough to sit either side of nominal.
    draws = int(os.environ.get("WXLEDGER_DRAWS", "1200"))
    n_start = int(os.environ.get("WXLEDGER_SUR", str(ocean.N_SUR_START)))
    phis = (0.0, 0.3, 0.6, 0.85)
    tally = {phi: [0, 0] for phi in phis}
    hits = n = 0
    ps = []
    for d in range(draws):
        phi = phis[d % len(phis)]
        rng = np.random.default_rng(50_000 + d)
        local, chan = _null_draw(rng, 80, phi, trend_per_decade=0.25)
        # The production path exactly, escalation included: the published rate
        # has to describe the detector as it ships, not a simplified twin.
        _r, p = _score(local, chan, n_start=n_start, n_max=ocean.N_SUR_MAX, seed=d)
        ps.append(p)
        hit = p < 0.05
        hits += hit
        n += 1
        tally[phi][0] += hit
        tally[phi][1] += 1
    lo, hi = _wilson(hits, n)
    print()
    print(f"draws={n}, surrogates {n_start} escalating to {ocean.N_SUR_MAX}, candidates=8")
    print(f"p<0.05: {hits}/{n} = {hits / n:.4f} [{lo:.4f}, {hi:.4f}]")
    for phi in phis:
        k, m = tally[phi]
        wlo, whi = _wilson(k, m)
        print(f"  local lag-1 {phi}: {k}/{m} = {k / m:.4f} [{wlo:.4f}, {whi:.4f}]")
    print(f"mean p {np.mean(ps):.4f} (0.5 under a well-calibrated null)")
    # Two gates, because the first one alone is nearly toothless: a Wilson
    # LOWER bound below 0.075 still passes at a true rate of 0.10 when the
    # sample is small. The upper bound is what actually bounds the damage.
    assert lo <= 0.075, (lo, hi)
    assert hi <= 0.085, (lo, hi)
    # Mean p is the shape of the null, not just its tail, and it is the
    # statistic that exposed the independent-surrogate bug (0.60 against 0.50)
    # while the tail rate still looked survivable.
    assert 0.45 <= float(np.mean(ps)) <= 0.55, float(np.mean(ps))


@slow
def test_power_probe():
    """A calibrated detector can be calibrated because it is deaf. Plant a real
    coupling and measure what share is found. Reported in METHOD.

    The couplings are chosen to land where actual teleconnections live -- a
    basin explaining a fifth to a third of a local series' departures. A probe
    at r = 0.8 would prove only that the arithmetic runs.
    """
    draws = int(os.environ.get("WXLEDGER_POWER_DRAWS", "60"))
    n_start = int(os.environ.get("WXLEDGER_SUR", str(ocean.N_SUR_START)))
    print()
    for coupling in (0.2, 0.3, 0.45):
        found = n = 0
        rs = []
        for d in range(draws):
            rng = np.random.default_rng(90_000 + d)
            local, chan = _null_draw(rng, 80, 0.3, trend_per_decade=0.25)
            driver = chan[2, 1 : local.size + 1]  # JJA, same year
            local = local / local.std() + coupling * driver / driver.std()
            # Escalation off, deliberately and harmlessly: it only fires below
            # p = 21/2001, where the p < 0.05 decision is already made, and a
            # coupled series escalating to 512,000 draws sixty times over would
            # turn a two-minute probe into an hour without changing one answer.
            r, p = _score(local, chan, n_start=n_start, n_max=n_start, seed=d)
            rs.append(abs(r))
            found += p < 0.05
            n += 1
        lo, hi = _wilson(found, n)
        print(
            f"coupling {coupling}: median |r| {np.median(rs):.2f}, "
            f"found {found}/{n} = {found / n:.3f} [{lo:.3f}, {hi:.3f}]"
        )


def test_a_q_just_over_the_bar_is_not_named():
    """Rounded to four places before the comparison, 0.05004 published as 0.05
    and named a direction. Stored to eight, it stays over the bar."""
    ev = {
        "series": "tmin_mean_SON",
        "region": "gulf_of_mexico",
        "first_year": 1960,
        "last_year": 2025,
        "n_years": 66,
        "n_stations": 5,
        "n_candidates": 8,
        "lag_label": "SON same year",
        "r": 0.5,
        "p_value": 0.001,
        "n_surrogates": 8000,
        "local_slope_sd_per_decade": 0.2,
        "index_slope_c_per_decade": 0.14,
        "reachable": True,
        "lone_reachable": True,
        "q_lone_reachable": 0.01,
        "p_floor": 0.000002,
        "q_reachable": 0.00001,
    }
    f = Finding(detector="ocean", area="A", subject="A", title="", evidence=ev)
    ocean._apply_within_run_q(f, 0.05004, 84)
    assert not ev["names_direction"]
    assert "no link found" in f.title
    assert "q = 0.05004, above" in f.detail
