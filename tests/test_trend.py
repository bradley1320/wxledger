"""trend detector, offline on six synthetic stations that share one weather
history: a +20 percent precipitation step in 1990, a +0.03 C/yr TMAX trend,
and a flat TMIN. Two station_breaks rows exercise the truncation rule."""

from __future__ import annotations

import datetime as dt
import json
import math
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from wxledger import store, trend

IDS = ("S1", "S2", "S3", "S4", "S5", "S6")
FIRST, LAST = 1955, 2024
AREA = "test area"
OBS_COLUMNS = ("station_id", "date", "element", "value", "unit")
BREAK_SQL = (
    "INSERT INTO station_breaks "
    "(station_id, element, break_year, shift, score, ref_stations, computed_at) "
    "VALUES (?, ?, ?, ?, ?, ?, ?)"
)


def _load(con, tmp_path):
    """Daily TMAX, TMIN and PRCP for every station, one CSV for all of them:
    executemany costs ~10 ms per row and this is 460k rows. The weather is
    shared (one rng seeded 0) and each station adds its own small noise, so
    the stations agree the way real neighbours do."""
    dates = pl.date_range(dt.date(FIRST, 1, 1), dt.date(LAST, 12, 31), "1d", eager=True)
    n = dates.len()
    doy = dates.dt.ordinal_day().to_numpy().astype(float)
    year = dates.dt.year().to_numpy()
    shared = np.random.default_rng(0)
    cycle = 12.0 * np.sin(2 * np.pi * (doy - 110) / 365.25)
    tmax_shared = 22.0 + cycle + shared.normal(0, 4, n) + (year - FIRST) * 0.03
    tmin_shared = 10.0 + cycle + shared.normal(0, 4, n)
    wet = shared.random(n) < 0.3
    step = np.where(year >= 1990, 1.2, 1.0)
    prcp_shared = np.where(wet, shared.exponential(8.0, n), 0.0) * step
    frames = []
    for i, sid in enumerate(IDS):
        own = np.random.default_rng(i + 1)
        series = (
            ("TMAX", tmax_shared + own.normal(0, 0.7, n), "degC"),
            ("TMIN", tmin_shared + own.normal(0, 0.7, n), "degC"),
            ("PRCP", prcp_shared * np.clip(own.normal(1.0, 0.15, n), 0.0, None), "mm"),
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
    tmp_path = tmp_path_factory.mktemp("trend")
    con = store.connect(tmp_path)
    _load(con, tmp_path)
    # S1: a step in 2000 leaves 25 complete years, fewer than 30 -> excluded.
    # S2: a step in 1980 leaves 45 -> fitted on 1980-2024 only.
    con.execute(BREAK_SQL, ["S1", "TMAX", 2000, 1.3, 8.0, "S2,S3", store.utcnow()])
    con.execute(BREAK_SQL, ["S2", "TMAX", 1980, -1.0, 6.0, "S1,S3", store.utcnow()])
    sel = SimpleNamespace(
        stations=[*IDS, "NODATA", "S1"],  # an unknown id and a duplicate are both harmless
        area=SimpleNamespace(label=AREA),
        counties=[],
        states=["AR"],
    )
    return trend.run(con, sel, min_years=30)


def _regional(findings, series):
    return next(f for f in findings if f.subject == AREA and f.evidence.get("series") == series)


def test_regional_precipitation_step_is_found(ledger):
    f = _regional(ledger, "prcp_total")
    assert f.p_value < 0.01
    assert "%" in f.title and "rose" in f.title and "1990 onward vs before" in f.title
    assert f.evidence["n_stations"] == 6 and f.evidence["agree"] == 6
    assert f.evidence["significant"] == 6
    assert f.holdout == "confirmed"
    assert 12 < f.evidence["pct_change_1990"] < 28
    assert f.effect_size > 0 and f.evidence["unit"] == "mm"
    assert f.begin_date == dt.date(FIRST, 1, 1) and f.end_date == dt.date(LAST, 12, 31)
    assert f.evidence["halves"]["a"]["stations"] == 3 and f.evidence["halves"]["b"]["p"] < 0.1
    # the shared step is found at every station; with shared interannual noise
    # of about 12 percent the split lands within a few years of 1990, not on it
    cps = [r["changepoint_year"] for r in f.evidence["stations"]]
    assert all(c is not None and 1984 <= c <= 1996 for c in cps)
    assert len(f.evidence["composite"]) == LAST - FIRST + 1


def test_the_precipitation_p_is_reproducible_from_the_finding(ledger):
    """A PRCP finding publishes the RATIO composite, because that is what the
    effect size and the percent change are built on, but the p-value is
    computed on the standardized one. Both used to be called `composite` in
    turn, so the published p could not be recomputed from the published series
    and the two disagreed by a factor of five on the composite slope."""
    f = _regional(ledger, "prcp_total")
    ev = f.evidence
    assert ev["composite_kind"] == "ratio to station mean"
    assert ev["p_basis"] == ev["halves"]["scale"] == "standardized anomaly"
    comp = ev["composite_standardized"]
    years = np.array(sorted(comp), dtype=int)
    values = np.array([comp[y] for y in years], dtype=float)
    # the published series is rounded to 3 dp, so this is close, not identical
    assert trend._block_permutation_p(years, values) == pytest.approx(f.p_value, abs=0.01)
    assert trend._slope_per_decade(years, values) == pytest.approx(
        ev["composite_slope_per_decade"], abs=0.002
    )
    # and the ratio composite is a different series with a different slope
    ratio = ev["composite"]
    rv = np.array([ratio[y] for y in sorted(ratio)], dtype=float)
    assert not np.allclose(rv[: values.size], values)


def test_tmax_trend_and_break_truncation(ledger):
    f = _regional(ledger, "tmax_mean")
    assert f.p_value < 0.01 and "per decade" in f.title and "rose" in f.title
    assert 0.2 < f.effect_size < 0.4
    assert f.evidence["n_stations"] == 5  # S1 is cut at 2000 and falls short of 30
    ex = f.evidence["excluded"]
    assert [e["station_id"] for e in ex] == ["S1"]
    assert ex[0]["segment"] == [2000, 2024] and ex[0]["years"] == 25
    assert ex[0]["breaks"] == [{"break_year": 2000, "shift": 1.3, "score": 8.0}]
    assert "S1" in f.detail
    ids = [r["station_id"] for r in f.evidence["stations"]]
    assert ids == ["S2", "S3", "S4", "S5", "S6"]
    s2 = f.evidence["stations"][0]
    assert s2["segment"] == [1980, 2024] and s2["years"] == 45 and s2["span"] == [1980, 2024]
    assert f.evidence["stations"][1]["segment"] is None
    assert f.holdout == "confirmed"
    # a temperature series publishes the standardized composite itself, so
    # there is no second copy to carry
    assert f.evidence["composite_kind"] == f.evidence["p_basis"] == "standardized anomaly"
    assert "composite_standardized" not in f.evidence
    # the same break truncates every TMAX series of that station
    hot = _regional(ledger, "days_tmax_ge_37.8")
    assert [e["station_id"] for e in hot.evidence["excluded"]] == ["S1"]


def test_flat_series_is_not_a_trend(ledger):
    f = _regional(ledger, "tmin_mean")
    assert f.p_value > 0.05
    assert f.evidence["n_stations"] == 6
    assert f.evidence["excluded"] == []


def test_every_series_gets_one_regional_finding(ledger):
    regional = [f for f in ledger if f.subject == AREA]
    assert {f.evidence["series"] for f in regional} == set(trend.SERIES)
    assert all(f.p_value is not None for f in regional)
    assert all(f.holdout in ("confirmed", "unconfirmed") for f in regional)
    assert all("across" in f.title and "agree" in f.title for f in regional)
    # the within-run q is BH over exactly these findings, so it is never below
    # the raw p and the smallest of them is p * m / 1 at worst
    assert all(f.evidence["n_within_run"] == len(regional) for f in regional)
    assert all(f.evidence["q_within_run"] >= f.p_value * 0.999 for f in regional)


def test_a_direction_needs_significance_as_well_as_coherence(ledger):
    """S4: the verb used to ride on coherence alone, so under a pure null 39
    percent of trend titles asserted a direction. A title may name one only
    when the finding is coherent AND clears the within-run FDR bar."""
    for f in [x for x in ledger if x.subject == AREA]:
        ev = f.evidence
        assert ev["names_direction"] is (ev["coherent"] and ev["q_within_run"] <= trend.TITLE_Q)
        named = " rose " in f.title or " fell " in f.title
        assert not named or ev["names_direction"], f.title
        if not ev["names_direction"] and ev["coherent"]:
            assert "not distinguishable from no trend" in f.title
            assert "does not clear the within-run" in f.detail


def test_the_bar_the_verb_needs_is_the_within_run_q_of_0_05():
    """S4's constant. `test_a_direction_needs_significance_as_well_as_coherence`
    restates the rule symbolically, so it holds whatever TITLE_Q is set to; this
    puts a panel either side of the bar and asserts the wording, so moving the
    bar has to break something. Two panels of the same four stations under the
    same seed, differing only in how fast they rise: both are coherent, so the
    bar is the only thing between them.
    """
    years = np.arange(1960, 2000)
    t = (years - years[0]).astype(float)

    def panel(slope: float) -> object:
        rng = np.random.default_rng(47)
        members = [
            _member(f"Q{k}", years, 30.0 + slope * t + rng.normal(0, 4.0, t.size)) for k in range(4)
        ]
        return trend._regional_finding(AREA, "frost_days", members, [], min_years=30)

    strong, weak = panel(0.06), panel(0.02)
    assert strong.evidence["coherent"] is weak.evidence["coherent"] is True
    qs, qw = strong.evidence["q_within_run"], weak.evidence["q_within_run"]
    assert qs <= trend.TITLE_Q < qw, (qs, qw)
    assert qs < 0.05 < qw < 0.5, (qs, qw)
    assert strong.evidence["names_direction"] is True and " rose " in strong.title
    assert weak.evidence["names_direction"] is False
    assert "not distinguishable from no trend" in weak.title, weak.title
    assert "does not clear the within-run" in weak.detail
    assert "rose" not in weak.title and "fell" not in weak.title


def test_agree_is_counted_against_the_direction_the_title_publishes(ledger):
    """For a PRCP series the effect size comes from the ratio composite and the
    coherence sign used to come from the standardized one; when the two point
    different ways the title says 'rose' while agree counts the fallers."""
    for f in [x for x in ledger if x.subject == AREA]:
        assert f.effect_size != 0
        want = 1 if f.effect_size > 0 else -1
        rows = f.evidence["stations"]
        n = sum(1 for r in rows if (r["slope_per_decade"] or r["mk_tau"] or 0.0) * want > 0)
        assert f.evidence["agree"] == n, f.evidence["series"]
        assert f.evidence["agree"] + f.evidence["disagree"] <= f.evidence["n_stations"]
        # The two guards are published separately: `coherent` is their AND, and
        # the station one divides by every qualifying station, not by the
        # balanced-panel subset.
        ev = f.evidence
        assert ev["station_coherent"] is (ev["agree"] * 2 > ev["n_stations"])
        assert ev["coherent"] is (ev["station_coherent"] and ev["window_coherent"])


def test_per_station_findings(ledger):
    per = {f.subject: f for f in ledger if f.title == "Annual trends"}
    assert set(per) == set(IDS)
    s1 = per["S1"]
    assert s1.p_value is None and s1.holdout == "n/a"
    assert s1.evidence["name"] == "STATION S1"
    rows = {r["series"]: r for r in s1.evidence["rows"]}
    assert set(rows) == set(trend.SERIES)
    tmax = rows["tmax_mean"]
    assert tmax["slope_per_decade"] is None and tmax["mk_p"] is None and tmax["years"] == 25
    assert tmax["segment"] == [2000, 2024]
    assert "2000" in tmax["note"] and "excluded" in tmax["note"]
    assert "2000" in s1.detail
    prcp = rows["prcp_total"]
    assert prcp["years"] == 70 and prcp["span"] == [FIRST, LAST] and prcp["note"] is None
    assert prcp["slope_per_decade"] > 0 and prcp["mk_p"] < 0.01
    assert prcp["first30_mean"] < prcp["last30_mean"]
    assert prcp["changepoint_year"] is not None and 1984 <= prcp["changepoint_year"] <= 1996
    assert 10 < prcp["changepoint_pct"] < 30
    assert s1.begin_date == dt.date(FIRST, 1, 1) and s1.end_date == dt.date(LAST, 12, 31)
    s2 = {r["series"]: r for r in per["S2"].evidence["rows"]}["tmax_mean"]
    assert s2["years"] == 45 and s2["slope_per_decade"] is not None and "1980" in s2["note"]


def test_method_lives_on_the_module_not_in_details(ledger):
    assert isinstance(trend.METHOD, str)
    for needle in ("Theil-Sen", "Mann-Kendall", "odd and even", "hail"):
        assert needle in trend.METHOD
    assert all("Theil-Sen" not in f.detail and "Kendall" not in f.detail for f in ledger)


def test_evidence_is_json_native_and_ids_are_unique(ledger):
    for f in ledger:
        json.dumps(f.evidence, allow_nan=False)
    keys = [(f.subject, f.title) for f in ledger]
    assert len(keys) == len(set(keys))  # finding_id would collide otherwise
    assert len({f.finding_id for f in ledger}) == len(ledger)


def test_stats_on_a_planted_step_and_a_constant():
    years = np.arange(1960, 2020)
    rng = np.random.default_rng(7)
    stepped = 1000 + rng.normal(0, 60, 60) + np.where(years >= 1990, 200.0, 0.0)
    s = trend._stats(years, stepped, kind="prcp")
    assert s["changepoint_year"] == 1990 and 150 < s["changepoint_shift"] < 250
    assert 15 < s["changepoint_pct"] < 25 and s["mk_p"] < 0.01
    assert s["first30"] == [1960, 1989] and s["last30"] == [1990, 2019]
    assert s["last30_mean"] - s["first30_mean"] == pytest.approx(s["changepoint_shift"])
    flat = trend._stats(years, np.full(60, 5.0), kind="days")
    assert flat["mk_p"] == 1.0 and flat["slope_per_decade"] == 0.0
    assert flat["changepoint_year"] is None


def test_a_step_on_a_known_break_year_is_flagged_not_reported_as_weather():
    """CLAUDE.md: a step at the year the station moved is the station. The
    screen only covers TMAX and TMIN, so a PRCP step is checked against the
    breaks found in the station's temperature elements too -- on the real data
    Poteau's 1966 TMAX step sits one year from its 1967 TMIN break."""
    years = np.arange(1960, 2020)
    rng = np.random.default_rng(5)
    values = 1000 + rng.normal(0, 60, 60) + np.where(years >= 1990, 250.0, 0.0)
    breaks = [{"station_id": "S", "element": "TMIN", "break_year": 1991, "shift": 1.0}]
    s = trend._stats(years, values, kind="prcp", breaks=breaks)
    assert s["changepoint_year"] == 1990
    assert s["changepoint_near_break"] == [1991]
    row = trend._row("prcp_total", years, s, {"segment": None}, None)
    assert row["changepoint_near_break"] == [1991]
    assert "suspected station break" in row["note"] and "1990 step" in row["note"]
    f = trend._station_finding(AREA, "S", "STATION S", [row], (1960, 2019), min_years=30)
    assert f.holdout == "station-break"
    assert "suspected station break" in f.detail
    # a break far from the step says nothing about it
    far = trend._stats(years, values, kind="prcp", breaks=[{"break_year": 1975}])
    assert far["changepoint_near_break"] is None
    row = trend._row("prcp_total", years, far, {"segment": None}, None)
    assert row["note"] is None
    g = trend._station_finding(AREA, "S", "STATION S", [row], (1960, 2019), min_years=30)
    assert g.holdout == "n/a"


def test_a_tied_station_slope_is_not_counted_as_a_disagreement():
    """The Theil-Sen slope of a series of small integers is often exactly zero
    (the median pairwise slope is a tie): 8 of 28 stations on 1-inch rain days
    in the real Van Buren area. Counting a tie as disagreement made the title
    read '0 agree' for stations that were merely flat."""
    years = np.arange(1960, 2020)
    values = np.zeros(60)
    values[-5:] = 1.0  # flat, then five late years with one event each
    s = trend._stats(years, values, kind="days")
    assert s["slope_per_decade"] == 0.0 and trend._sign(s["slope_per_decade"]) == 0
    assert s["mk_tau"] > 0 and s["mk_p"] < 0.01
    assert trend._trend_sign(s) == 1
    # and the rounded evidence never carries a negative zero
    assert repr(trend._num(-0.0004, 3)) == "0.0"


def _member(sid, years, values, kind="days"):
    stats = trend._stats(years, values, kind=kind)
    return {
        "station_id": sid,
        "name": sid,
        "years": years,
        "values": values,
        "stats": stats,
        "info": {"segment": None},
    }


def test_a_composite_its_own_stations_contradict_claims_no_direction():
    """Standardizing each station by its own sd lets one quiet station outvote
    two noisy ones, and a changing station roster does the same over time. The
    composite may then point where a minority of its stations do (frost days in
    the first real run: composite +0.5 days/decade, 8 of 12 stations falling).
    The title must not put a verb on that."""
    years = np.arange(1950, 2020)
    t = (years - 1950).astype(float)
    rng = np.random.default_rng(11)
    members = [
        _member("S1", years, 100.0 - 0.2 * t + rng.normal(0, 30, t.size)),
        _member("S2", years, 100.0 - 0.2 * t + rng.normal(0, 30, t.size)),
        _member("S3", years, 50.0 + 0.5 * t + rng.normal(0, 2, t.size)),
    ]
    f = trend._regional_finding(AREA, "frost_days", members, [], min_years=30)
    assert f.effect_size > 0 and f.p_value < 0.05  # the composite rises, significantly
    assert f.evidence["median_station_slope_per_decade"] < 0  # the stations do not
    assert (f.evidence["agree"], f.evidence["disagree"]) == (1, 2)
    assert f.evidence["station_coherent"] is False
    # all three stations span the same years, so there is one balanced window
    # and the window guard cannot be what fails here
    assert f.evidence["window_coherent"] is True
    assert f.evidence["coherent"] is False
    assert "no coherent trend (fewer than half the stations agree)" in f.title
    assert "rose" not in f.title and "fell" not in f.title
    assert "across 3 stations, 1 agree" in f.title
    assert "1 of 3 with the composite's sign, 2 against" in f.detail
    assert "Fewer than half the stations trend the composite's way (1 of 3)" in f.detail
    assert "start year" not in f.detail  # not the guard that failed
    assert "median station slope" in f.detail
    # a majority the other way keeps the plain wording
    up = [_member(f"S{i}", years, 50.0 + 0.5 * t + rng.normal(0, 3, t.size)) for i in range(4)]
    g = trend._regional_finding(AREA, "frost_days", up, [], min_years=30)
    assert g.evidence["coherent"] is True and "rose" in g.title


def test_halves_that_only_half_agree_are_not_confirmed():
    """HALF_P is the bar each spatial half must clear, and nothing used to hold
    it: every existing assertion was on the confirming side, so moving the bar
    from 0.1 to 0.9 kept the suite green while flipping four findings in the
    real ledger to 'confirmed' -- one of them on halves of p = 0.749 and 0.755.

    Here four stations share a weak rise. It is coherent, it clears the
    significance bar, and both halves lean the right way, but neither half is
    itself significant, so the holdout must stay 'unconfirmed'.
    """
    years = np.arange(1950, 2020)
    rng = np.random.default_rng(15)
    t = (years - 1950).astype(float)
    members = [
        _member(f"H{k}", years, 30.0 + 0.02 * t + rng.normal(0, 4.0, t.size)) for k in range(4)
    ]
    f = trend._regional_finding(AREA, "frost_days", members, [], min_years=30)
    ev = f.evidence
    a, b = ev["halves"]["a"], ev["halves"]["b"]
    assert ev["coherent"] is True and ev["names_direction"] is True and "rose" in f.title
    assert (a["stations"], b["stations"]) == (2, 2)
    # both halves agree in direction with the composite ...
    assert trend._sign(a["slope"]) == trend._sign(b["slope"]) == trend._sign(f.effect_size) == 1
    # ... and both sit well above the 0.1 bar and well below anything loose
    assert trend.HALF_P < a["p"] < 0.5 and trend.HALF_P < b["p"] < 0.5, (a["p"], b["p"])
    assert f.holdout == "unconfirmed"
    assert ev["halves"]["scale"] == ev["p_basis"] == "standardized anomaly"


def test_a_one_station_half_is_not_a_spatial_check():
    """A half holding one station asks whether that station agrees with itself.
    It reports no p at all, so the holdout can never confirm on it -- dropping
    the two-station floor let a Van Buren finding whose own title says 'no
    coherent trend' come back 'confirmed' on a single station."""
    years = np.arange(1950, 2020)
    rising = (years - 1950).astype(float) * 0.5
    one = trend._half([(years, rising)], min_years=30)
    assert one == {"stations": 1, "years": 70, "p": None, "slope": None}
    two = trend._half([(years, rising), (years, rising + 1.0)], min_years=30)
    assert two["stations"] == 2 and two["p"] is not None and two["p"] < 0.01
    # and a half too short in years reports nothing either
    short = np.arange(2000, 2020)
    assert trend._half([(short, short * 1.0), (short, short * 1.0)], min_years=30)["p"] is None


def test_a_composite_needs_three_stations_not_two():
    """MIN_STATIONS is both the floor on the panel and the floor on a composite
    year. Two stations agreeing is not a region."""
    years = np.arange(1950, 2020)
    t = (years - 1950).astype(float)
    rng = np.random.default_rng(3)
    two = [_member(f"M{k}", years, 10.0 + 0.3 * t + rng.normal(0, 5, t.size)) for k in range(2)]
    assert trend._regional_finding(AREA, "frost_days", two, [], min_years=30) is None
    three = two + [_member("M2", years, 10.0 + 0.3 * t + rng.normal(0, 5, t.size))]
    f = trend._regional_finding(AREA, "frost_days", three, [], min_years=30)
    assert f is not None and f.evidence["n_composite_stations"] == 3
    assert min(f.evidence["stations_per_year"].values()) >= 3


def test_the_balanced_window_maximises_stations_times_years_not_span():
    """Three long stations and twenty short ones: the widest window is not the
    one carrying the most information, and choosing by span alone rebuilds the
    unbalanced panel this rule exists to avoid."""
    old, new = np.arange(1900, 2020), np.arange(1980, 2020)
    members = [_member(f"O{k}", old, np.linspace(0, 10, old.size)) for k in range(3)]
    members += [_member(f"N{k}", new, np.linspace(0, 4, new.size)) for k in range(20)]
    assert trend._balanced_window(members, min_stations=3, min_years=30) == (1980, 2019)
    # with only the three long stations the wide window is the right answer
    assert trend._balanced_window(members[:3], min_stations=3, min_years=30) == (1900, 2019)


def test_a_flat_composite_is_not_reported_as_a_network_disagreement():
    """The third coherence state. When the composite's Theil-Sen slope is exactly
    zero there is no sign for a station or a start year to share, so `agree` and
    `same_sign` are 0 by construction -- and both other branches then read that
    zero out as if the network had been polled and had disagreed. A symmetric
    tent is the cheapest series that reaches it; a count series reaches it for
    real, because the median pairwise slope lands on the tie whenever most pairs
    are tied."""
    years = np.arange(1960, 2000)
    tent = np.concatenate([np.arange(20, dtype=float), np.arange(20, dtype=float)[::-1]])
    members = [_member(f"F{k}", years, tent + k * 0.001) for k in range(3)]
    f = trend._regional_finding(AREA, "frost_days", members, [], min_years=30)
    ev = f.evidence
    assert ev["composite_sign"] == 0 and f.effect_size == 0.0
    assert (ev["agree"], ev["disagree"]) == (0, 0)
    assert ev["station_coherent"] is False and ev["coherent"] is False
    assert "no coherent trend (the composite slope is flat)" in f.title, f.title
    assert "slope is exactly zero" in f.detail
    # and the detail still carries no statistic name (test_method_lives_on_the_module)
    assert "Theil-Sen" not in f.detail and "Kendall" not in f.detail
    # neither guard may be blamed: each would report its own vacuous 0
    assert "Fewer than half the stations trend" not in f.detail
    assert "depends on where the balanced window starts" not in f.detail
    assert "fewer than half the stations agree" not in f.title
    assert "start years agree" not in f.title
    assert f.holdout == "unconfirmed"


def test_the_block_length_is_the_one_the_calibration_chose():
    """BLOCK is the constant the whole null turns on and the calibration behind
    it is far too slow for a test, so this pins the trade-off it was chosen on.
    A block is shuffled whole, so whatever trend runs inside it survives into the
    null and a straight line's own p climbs steeply with the block length: 0.002
    at block 5, 0.024 at 8, 0.108 at 10 (499 draws, the seed is fixed inside the
    function). Moving BLOCK to 5 buys power the calibration says is not real --
    that block rejects a true null at 0.074 -- and moving it to 10 pays for a
    rate that does not measurably improve. The band is one block wide either
    way, because 7, 8 and 9 are not distinguishable on the false-positive rate.
    """
    years = np.arange(1950, 2020)
    ramp = (years - years[0]).astype(float)
    assert 0.01 < trend._block_permutation_p(years, ramp, n_perm=499) < 0.05
    assert trend._block_permutation_p(years, ramp, block=5, n_perm=499) < 0.005
    assert trend._block_permutation_p(years, ramp, block=10, n_perm=499) > 0.09


def test_the_null_is_a_permutation_and_the_tail_is_inclusive():
    """S1. Every year has to appear exactly once in a draw: sampling blocks
    with replacement duplicated about 35 percent of the positions, a duplicated
    pair is a pairwise slope of exactly zero, and Theil-Sen's median collapsed
    onto that atom -- the old test rejected a true null at 0.101 [0.089, 0.115]
    over the audit's AR(1) grid while claiming 0.05, with a mean p of 0.38. The
    permutation gets 0.059 [0.054, 0.064] and a mean p of 0.48.

    The rotation is what makes it circular, and it is checked here too: without
    it every cut falls at a multiple of the block, so the first position of a
    draw is always a multiple of the block and two years either side of a fixed
    cut can never travel together.

    The comparison against the observed slope is `>=`, not `>`: on a flat
    series every draw ties with an observed slope of zero and the p is 1.0.
    """
    rng = np.random.default_rng(0)
    for n in (30, 31, 60, 63, 70):  # lengths that do and do not divide by the block
        for block in (5, trend.BLOCK, 10):
            for _ in range(50):
                idx = trend._block_permutation_index(rng, n, block)
                assert sorted(idx.tolist()) == list(range(n)), (n, block)
    firsts = {int(trend._block_permutation_index(rng, 64, 8)[0]) % 8 for _ in range(200)}
    assert len(firsts) > 1, firsts  # would be {0} with the rotation removed
    years = np.arange(1950, 2020)
    flat = trend._block_permutation_p(years, np.zeros(70), n_perm=99)
    assert flat == 1.0
    # a real trend is more extreme than anything the null can build out of the
    # same years; a wiggle around zero is not
    rising = np.arange(70, dtype=float) * 0.05 + np.random.default_rng(2).normal(0, 1, 70)
    assert trend._block_permutation_p(years, rising, n_perm=999) < 0.01
    noise = trend._block_permutation_p(years, np.sin(np.arange(70, dtype=float)), n_perm=999)
    assert noise > 0.2
    # too short to cut into three blocks: no p, and the caller falls back to MK
    short = np.arange(1960, 1960 + 3 * trend.BLOCK - 1)
    assert math.isnan(trend._block_permutation_p(short, np.zeros(short.size)))


def test_the_current_year_is_dropped_even_when_it_is_complete(tmp_path):
    """A scan run in January would otherwise trend a two-week year against
    seventy full ones. The day-count filter is not enough on its own: run the
    scan after 31 December and the current year passes it, which is why the year
    filter is `<`, not `<=`. `current_year` is a parameter, so this needs no
    clock freezing -- ask for a year whose data is complete and it must still go.
    """
    con = store.connect(tmp_path)
    con.execute(
        "INSERT INTO daily_obs (station_id, date, element, value, unit) "
        "SELECT 'X', d::DATE, 'PRCP', 1.0, 'mm' FROM ("
        "  SELECT unnest(generate_series(DATE '2000-01-01', DATE '2001-12-31', "
        "  INTERVAL 1 DAY)) AS d)"
    )
    both = trend._annual(con, "X", "PRCP", current_year=2002)
    assert both["prcp_total"][0].tolist() == [2000, 2001]
    assert both["prcp_total"][1].tolist() == [366.0, 365.0]  # both years complete
    cut = trend._annual(con, "X", "PRCP", current_year=2001)
    assert cut["prcp_total"][0].tolist() == [2000], cut["prcp_total"][0]


def test_a_break_after_the_last_complete_year_leaves_no_segment():
    years = np.arange(1950, 2000)
    values = np.zeros(50)
    y, v, info = trend._apply_breaks(
        years,
        values,
        [{"break_year": 2030, "shift": 1.0, "score": 5.0}],
        element="TMAX",
        min_years=30,
    )
    assert y.size == 0 and info["excluded"] is True
    assert info["segment"] is None  # not [2030, 2030]: there is no such segment
    assert "0 complete years after it" in info["note"]
    # a break whose shift did not survive rounding must not crash the note
    _, _, info = trend._apply_breaks(
        years,
        values,
        [{"break_year": 2030, "shift": float("nan"), "score": None}],
        element="TMAX",
        min_years=30,
    )
    assert "shift unknown" in info["note"]


def test_composite_needs_three_stations_per_year():
    a = (np.arange(2000, 2010), np.ones(10))
    b = (np.arange(2000, 2010), np.zeros(10))
    c = (np.arange(2005, 2010), np.full(5, -1.0))
    years, values, counts = trend._composite([a, b, c], min_stations=3)
    assert years.tolist() == list(range(2005, 2010))
    assert values.tolist() == [0.0] * 5 and counts.tolist() == [3] * 5
    years, values, _ = trend._composite([a, b, c], min_stations=1)
    assert years.size == 10 and values[0] == 0.5


def test_pct_change_falls_back_to_halves_before_1990():
    years = np.arange(1900, 1940)
    ratio = np.where(years >= 1920, 1.1, 0.9)
    pct = trend._pct_change(years, ratio)
    assert pct["split_year"] == 1920 and not pct["is_1990"]
    assert pct["pct"] == pytest.approx(22.22, abs=0.01)
    assert trend._pct_change(np.arange(1900, 1915), np.ones(15)) is None


def test_empty_selection_and_unknown_station(tmp_path):
    con = store.connect(tmp_path)
    sel = SimpleNamespace(stations=[], area=SimpleNamespace(label=AREA))
    assert trend.run(con, sel) == []
    sel = SimpleNamespace(stations=["NOPE"], area=SimpleNamespace(label=AREA))
    assert trend.run(con, sel) == []


def test_a_late_joining_station_does_not_drown_the_composite(tmp_path):
    """The Arkansas regression.

    The composite used to span every station's whole record, so a handful of
    very long series set the early years and the roster changed underneath it.
    Across Arkansas that turned a signal 136 of 170 stations agreed on into
    Mann-Kendall p = 0.22. Here six stations share a rising series from 1950,
    and two more join only in 1985; the balanced window must drop
    the late joiners from the composite rather than let their arrival move it.
    """
    con = store.connect(tmp_path)
    dates = pl.date_range(dt.date(1950, 1, 1), dt.date(2019, 12, 31), "1d", eager=True)
    n = dates.len()
    year = dates.dt.year().to_numpy()
    shared = np.random.default_rng(7)
    wet = shared.random(n) < 0.3
    # A steady rise the whole network sees.
    trend_factor = 1.0 + (year - 1950) * 0.006
    base = np.where(wet, shared.exponential(8.0, n), 0.0) * trend_factor
    frames = []
    for i in range(8):
        own = np.random.default_rng(100 + i)
        late = i >= 6  # the two late joiners
        vals = base * np.clip(own.normal(1.0, 0.15, n), 0.0, None)
        keep = year >= 1985 if late else np.ones(n, dtype=bool)
        con.execute(
            "INSERT OR REPLACE INTO stations VALUES "
            "(?, 35.0, -94.0, NULL, 'XX', ?, NULL, NULL, NULL)",
            [f"S{i}", f"S{i}"],
        )
        frames.append(
            pl.DataFrame(
                {"date": dates.filter(keep), "value": np.round(vals[keep], 1)}
            ).with_columns(
                pl.lit(f"S{i}").alias("station_id"),
                pl.lit("PRCP").alias("element"),
                pl.lit("mm").alias("unit"),
            )
        )
    csv = tmp_path / "late.csv"
    pl.concat(frames).select("station_id", "date", "element", "value", "unit").write_csv(csv)
    con.execute(
        "INSERT INTO daily_obs SELECT station_id, date, element, value, unit, NULL, NULL "
        f"FROM read_csv('{csv.as_posix()}', header=true)"
    )
    sel = SimpleNamespace(stations=[f"S{i}" for i in range(8)], area=SimpleNamespace(label=AREA))
    found = trend.run(con, sel, min_years=30)
    reg = _regional(found, "prcp_total")
    assert reg is not None
    ev = reg.evidence
    lo, hi = ev["composite_window"]
    assert lo == 1950 and hi == 2019, ev["composite_window"]
    # The late joiners contribute their own trend to agree but not to the composite.
    assert ev["n_stations"] == 8 and ev["n_composite_stations"] == 6
    assert sum(1 for r in ev["stations"] if r["in_composite"]) == 6
    assert reg.p_value < 0.05, reg.p_value


def test_a_minority_of_agreeing_stations_does_not_claim_a_direction(tmp_path):
    """Coherence is counted against every qualifying station, not against the
    balanced-panel subset -- and this fixture isolates that rule.

    The bug: `agree` counted all stations while the majority test divided by
    the composite members, so 5 of 16 stations passed a majority against a
    denominator of 3, and the title read 'rose 0.4 C per decade' for an area
    where most stations were flat or falling. The earlier version of this test
    could not see the bug come back, because its fixture also failed the
    window-agreement rule and that alone kept `coherent` False.

    So here the twelve cooling stations have a gap rather than a late start:
    1900-1910 and 1990-2019 (CLAUDE.md, GHCN inventory years are a span, not a
    count). They have 41 complete years each, more than enough to qualify and
    to carry their own trend, but they cover only a third of 1900-2019 so they
    cannot join the balanced panel -- and their first year is 1900 like
    everyone else's, so there is exactly ONE candidate window and the window
    rule cannot fire. The composite is the five warming stations; the title
    must refuse a direction because only 5 of 17 stations share it.
    """
    con = store.connect(tmp_path)
    dates = pl.date_range(dt.date(1900, 1, 1), dt.date(2019, 12, 31), "1d", eager=True)
    n = dates.len()
    doy = dates.dt.ordinal_day().to_numpy().astype(float)
    year = dates.dt.year().to_numpy()
    shared = np.random.default_rng(31)
    cycle = 12.0 * np.sin(2 * np.pi * (doy - 110) / 365.25)
    weather = 22.0 + cycle + shared.normal(0, 3, n)
    frames = []
    for i in range(17):
        own = np.random.default_rng(400 + i)
        if i < 5:  # five century-long stations, warming
            keep = np.ones(n, dtype=bool)
            vals = weather + own.normal(0, 0.7, n) + (year - 1900) * 0.02
        else:  # twelve with an eighty-year hole in the middle, cooling
            keep = (year <= 1910) | (year >= 1990)
            vals = weather + own.normal(0, 0.7, n) + np.where(year <= 1910, 2.0, 0.0)
            vals = vals - (year - 1990).clip(0) * 0.03
        con.execute(
            "INSERT OR REPLACE INTO stations VALUES "
            "(?, 35.0, -94.0, NULL, 'XX', ?, NULL, NULL, NULL)",
            [f"G{i}", f"G{i}"],
        )
        frames.append(
            pl.DataFrame(
                {"date": dates.filter(keep), "value": np.round(vals[keep], 1)}
            ).with_columns(
                pl.lit(f"G{i}").alias("station_id"),
                pl.lit("TMAX").alias("element"),
                pl.lit("degC").alias("unit"),
            )
        )
    csv = tmp_path / "minority.csv"
    pl.concat(frames).select("station_id", "date", "element", "value", "unit").write_csv(csv)
    con.execute(
        "INSERT INTO daily_obs SELECT station_id, date, element, value, unit, NULL, NULL "
        f"FROM read_csv('{csv.as_posix()}', header=true)"
    )
    sel = SimpleNamespace(stations=[f"G{i}" for i in range(17)], area=SimpleNamespace(label=AREA))
    reg = _regional(trend.run(con, sel, min_years=30), "tmax_mean")
    assert reg is not None
    ev = reg.evidence
    assert ev["n_stations"] == 17 and ev["n_composite_stations"] == 5
    assert ev["composite_window"] == [1900, 2019], ev["composite_window"]
    assert ev["agree"] == 5, ev["agree"]
    assert [r["years"] for r in ev["stations"]] == [120] * 5 + [41] * 12
    # the window rule is out of the picture: one window, so it agrees with itself
    assert ev["window_sensitivity"]["n_windows"] == 1
    assert ev["window_sensitivity"]["share_same_sign"] == 1.0
    assert ev["window_coherent"] is True
    # ... which leaves the station majority as the only thing that can fail. It
    # fails against every qualifying station and would PASS against the
    # balanced-panel subset, which is the regression this test exists for.
    assert ev["agree"] * 2 <= ev["n_stations"]
    assert ev["agree"] * 2 > ev["n_composite_stations"]
    assert ev["station_coherent"] is False
    assert ev["coherent"] is False
    assert "no coherent trend (fewer than half the stations agree)" in reg.title, reg.title
    assert "rose" not in reg.title and "fell" not in reg.title
    assert "Fewer than half the stations trend the composite's way (5 of 17)" in reg.detail


def test_a_direction_that_depends_on_the_start_year_is_not_claimed():
    """Window sensitivity: a series that rises over its whole span but falls
    over its recent decades must not be titled as a rise. This is the mirror of
    the test above -- here the station majority DOES agree with the composite
    and the finding clears the significance bar, so the window rule is the only
    thing that can take the verb away.

    Oklahoma precipitation is what this is for: 5 of its 64 balanced windows
    reverse its sign. Here five stations run from 1930 and two from 1960, and
    the series peaks in 1985: the 1930 window sees a rise, the 1960 window a
    fall, and the two stations that only see the fall are the two that
    disagree.
    """
    long_years, short_years = np.arange(1930, 2020), np.arange(1960, 2020)
    shared = np.random.default_rng(41).normal(0, 0.15, long_years.size)

    def tent(years: np.ndarray, own_seed: int) -> np.ndarray:
        t = years.astype(float)
        ramp = np.where(t <= 1985, (t - 1930) * 0.03, 55 * 0.03 - (t - 1985) * 0.02)
        own = np.random.default_rng(own_seed).normal(0, 0.045, t.size)
        return 20.0 + ramp + own + shared[-t.size :]

    members = [
        _member(f"L{k}", long_years, tent(long_years, 50 + k), kind="temp") for k in range(5)
    ]
    members += [
        _member(f"S{k}", short_years, tent(short_years, 70 + k), kind="temp") for k in (0, 1)
    ]
    reg = trend._regional_finding(AREA, "tmax_mean", members, [], min_years=30)
    assert reg is not None
    ev = reg.evidence
    sens = ev["window_sensitivity"]
    assert ev["composite_window"] == [1930, 2019] and ev["n_composite_stations"] == 5
    assert sens["n_windows"] == 2
    assert sens["slope_min"] < 0 < sens["slope_max"], sens
    assert sens["share_same_sign"] == 0.5 < trend.WINDOW_AGREEMENT
    # the station majority agrees and the composite is significant, so nothing
    # but the window rule is holding the verb back
    assert (ev["agree"], ev["n_stations"]) == (5, 7)
    assert ev["station_coherent"] is True
    assert ev["q_within_run"] <= trend.TITLE_Q, ev["q_within_run"]
    assert ev["window_coherent"] is False
    assert ev["coherent"] is False and ev["names_direction"] is False
    assert "no coherent trend (only 1 of 2 start years agree)" in reg.title, reg.title
    assert "rose" not in reg.title and "fell" not in reg.title
    assert "The direction depends on where the balanced window starts" in reg.detail
    assert "Fewer than half" not in reg.detail  # not the guard that failed
