"""trend detector, offline on six synthetic stations that share one weather
history: a +20 percent precipitation step in 1990, a +0.03 C/yr TMAX trend,
and a flat TMIN. Two station_breaks rows exercise the truncation rule."""

from __future__ import annotations

import datetime as dt
import json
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
        assert f.evidence["coherent"] is (f.evidence["agree"] * 2 > f.evidence["n_stations"])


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
    assert f.effect_size > 0 and f.p_value < 0.01  # the composite rises, significantly
    assert f.evidence["median_station_slope_per_decade"] < 0  # the stations do not
    assert (f.evidence["agree"], f.evidence["disagree"]) == (1, 2)
    assert f.evidence["coherent"] is False
    assert "no coherent trend" in f.title
    assert "rose" not in f.title and "fell" not in f.title
    assert "across 3 stations, 1 agree" in f.title
    assert "1 of 3 with the composite's sign, 2 against" in f.detail
    assert "median station slope" in f.detail
    # a majority the other way keeps the plain wording
    up = [_member(f"S{i}", years, 50.0 + 0.5 * t + rng.normal(0, 3, t.size)) for i in range(4)]
    g = trend._regional_finding(AREA, "frost_days", up, [], min_years=30)
    assert g.evidence["coherent"] is True and "rose" in g.title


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
    balanced-panel subset.

    The bug: `agree` counted all stations while the majority test divided by
    the composite members, so 5 of 16 stations passed a majority against a
    denominator of 3, and the title read 'rose 0.4 C per decade' for an area
    where most stations were flat or falling. Here five century-long stations
    warm and twelve recent ones cool. The long window wins on stations times
    years, so the composite is the warming five; the title must refuse to name
    a direction because only 5 of 17 stations share it.
    """
    con = store.connect(tmp_path)
    dates = pl.date_range(dt.date(1900, 1, 1), dt.date(2019, 12, 31), "1d", eager=True)
    n = dates.len()
    doy = dates.dt.ordinal_day().to_numpy().astype(float)
    year = dates.dt.year().to_numpy()
    shared = np.random.default_rng(11)
    cycle = 12.0 * np.sin(2 * np.pi * (doy - 110) / 365.25)
    weather = 22.0 + cycle + shared.normal(0, 3, n)
    frames = []
    for i in range(17):
        own = np.random.default_rng(200 + i)
        long_station = i < 5
        slope = 0.02 if long_station else -0.06
        start = 1900 if long_station else 1990
        vals = weather + own.normal(0, 0.7, n) + (year - start) * slope
        keep = year >= start
        con.execute(
            "INSERT OR REPLACE INTO stations VALUES "
            "(?, 35.0, -94.0, NULL, 'XX', ?, NULL, NULL, NULL)",
            [f"T{i}", f"T{i}"],
        )
        frames.append(
            pl.DataFrame(
                {"date": dates.filter(keep), "value": np.round(vals[keep], 1)}
            ).with_columns(
                pl.lit(f"T{i}").alias("station_id"),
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
    sel = SimpleNamespace(stations=[f"T{i}" for i in range(17)], area=SimpleNamespace(label=AREA))
    reg = _regional(trend.run(con, sel, min_years=30), "tmax_mean")
    assert reg is not None
    ev = reg.evidence
    assert ev["n_stations"] == 17 and ev["n_composite_stations"] == 5
    assert ev["composite_window"] == [1900, 2019], ev["composite_window"]
    assert ev["agree"] == 5, ev["agree"]
    assert ev["agree"] * 2 <= ev["n_stations"]
    assert ev["coherent"] is False
    assert "no coherent trend" in reg.title, reg.title
    assert "rose" not in reg.title and "fell" not in reg.title


def test_a_direction_that_depends_on_the_start_year_is_not_claimed(tmp_path):
    """Window sensitivity: a series that rises over its whole span but falls
    over its recent decades must not be titled as a rise.

    Oklahoma precipitation does exactly this: positive from a 1950 start,
    negative from a 1990 one. Here every station rises to 1990 and falls after,
    so the windows disagree and the title has to drop the verb.
    """
    con = store.connect(tmp_path)
    dates = pl.date_range(dt.date(1930, 1, 1), dt.date(2019, 12, 31), "1d", eager=True)
    n = dates.len()
    year = dates.dt.year().to_numpy()
    shared = np.random.default_rng(21)
    wet = shared.random(n) < 0.3
    # Rise to 1990, then fall: whole-span windows see a rise, recent ones a fall.
    factor = np.where(year <= 1990, 1.0 + (year - 1930) * 0.008, 1.48 - (year - 1990) * 0.012)
    base = np.where(wet, shared.exponential(8.0, n), 0.0) * factor
    frames = []
    for i in range(6):
        own = np.random.default_rng(300 + i)
        start = 1930 if i < 3 else 1960  # two families of start years
        keep = year >= start
        vals = base * np.clip(own.normal(1.0, 0.12, n), 0.0, None)
        con.execute(
            "INSERT OR REPLACE INTO stations VALUES "
            "(?, 35.0, -94.0, NULL, 'XX', ?, NULL, NULL, NULL)",
            [f"W{i}", f"W{i}"],
        )
        frames.append(
            pl.DataFrame(
                {"date": dates.filter(keep), "value": np.round(vals[keep], 1)}
            ).with_columns(
                pl.lit(f"W{i}").alias("station_id"),
                pl.lit("PRCP").alias("element"),
                pl.lit("mm").alias("unit"),
            )
        )
    csv = tmp_path / "windows.csv"
    pl.concat(frames).select("station_id", "date", "element", "value", "unit").write_csv(csv)
    con.execute(
        "INSERT INTO daily_obs SELECT station_id, date, element, value, unit, NULL, NULL "
        f"FROM read_csv('{csv.as_posix()}', header=true)"
    )
    sel = SimpleNamespace(stations=[f"W{i}" for i in range(6)], area=SimpleNamespace(label=AREA))
    reg = _regional(trend.run(con, sel, min_years=30), "prcp_total")
    assert reg is not None
    sens = reg.evidence["window_sensitivity"]
    assert sens["n_windows"] >= 2
    assert sens["slope_min"] < 0 < sens["slope_max"], sens
    assert sens["share_same_sign"] < 2 / 3, sens["share_same_sign"]
    assert reg.evidence["coherent"] is False
    assert "no coherent trend" in reg.title, reg.title
