"""Station homogeneity screen. Mirrors src/wxledger/homogeneity.py."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from wxledger import homogeneity, store


def _insert_station(
    con, tmp_path, sid, lat, lon, first_year, last_year, *, step_year=None, step=0.0, seed=0
):
    """Daily TMAX for one synthetic station, loaded through a CSV: DuckDB's
    executemany costs ~10 ms per row and 15k rows per station would take
    minutes. Weather noise is seeded by the date so every station shares it and
    only the planted step separates them."""
    rng = np.random.default_rng(seed)
    con.execute(
        "INSERT OR REPLACE INTO stations VALUES (?, ?, ?, NULL, 'XX', ?, NULL, NULL, NULL)",
        [sid, lat, lon, sid],
    )
    days = np.arange(np.datetime64(f"{first_year}-01-01"), np.datetime64(f"{last_year + 1}-01-01"))
    ordinal = days.astype("datetime64[D]").astype(int)  # days since 1970-01-01
    doy = (ordinal % 365).astype(float)
    base = 20 + 12 * np.sin(2 * np.pi * (doy - 110) / 365)
    shared = np.array([np.random.default_rng(int(o)).normal(0, 4) for o in ordinal])
    own = rng.normal(0, 0.7, days.size)
    values = base + shared + own
    if step_year is not None:
        years = days.astype("datetime64[Y]").astype(int) + 1970
        values = values + np.where(years >= step_year, step, 0.0)
    csv = tmp_path / f"{sid}.csv"
    with csv.open("w", encoding="utf-8") as f:
        for d, v in zip(days, values, strict=True):
            f.write(f"{sid},{d},TMAX,{v:.1f},degC\n")
    con.execute(
        "INSERT INTO daily_obs SELECT station_id, date, element, value, unit, NULL, NULL "
        "FROM read_csv(?, header=false, columns={'station_id':'VARCHAR','date':'DATE',"
        "'element':'VARCHAR','value':'DOUBLE','unit':'VARCHAR'})",
        [csv.as_posix()],
    )


def _sel(*ids):
    return SimpleNamespace(stations=list(ids), area=SimpleNamespace(label="t"))


def test_best_split_finds_a_planted_step():
    vals = np.concatenate([np.zeros(12), np.full(10, 2.0)]) + np.linspace(-0.1, 0.1, 22)
    i, shift, t = homogeneity.best_split(vals)
    assert i == 12 and 1.8 < shift < 2.2 and t > 4


def test_scan_breaks_rejects_small_or_noisy_shifts():
    years = np.arange(1980, 2020)
    rng = np.random.default_rng(3)
    assert homogeneity.scan_breaks(years, rng.normal(0, 0.3, 40)) == []
    stepped = rng.normal(0, 0.3, 40)
    stepped[25:] += 0.4  # below MIN_SHIFT
    assert homogeneity.scan_breaks(years, stepped) == []
    stepped[25:] += 1.2
    found = homogeneity.scan_breaks(years, stepped)
    assert len(found) == 1 and found[0][0] == 2005 and found[0][1] > 1.2
    assert found[0][3] == "step"


def test_scan_breaks_calls_a_ramp_a_drift_not_a_step():
    years = np.arange(1980, 2020)
    rng = np.random.default_rng(5)
    ramp = np.linspace(0.0, 2.0, 40) + rng.normal(0, 0.15, 40)
    found = homogeneity.scan_breaks(years, ramp)
    assert found and all(kind == "drift" for *_, kind in found)
    assert homogeneity.sharpness(ramp, 20) < 0.5
    step = np.concatenate([np.zeros(20), np.full(20, 2.0)]) + rng.normal(0, 0.15, 40)
    assert homogeneity.sharpness(step, 20) > 0.8


def test_ensure_breaks_flags_the_moved_station_only(tmp_path):
    con = store.connect(tmp_path)
    _insert_station(
        con, tmp_path, "MOVED", 35.0, -94.0, 1970, 2009, step_year=1990, step=-1.8, seed=1
    )
    _insert_station(con, tmp_path, "REF1", 35.1, -94.1, 1970, 2009, seed=2)
    _insert_station(con, tmp_path, "REF2", 34.9, -93.9, 1970, 2009, seed=3)
    _insert_station(con, tmp_path, "REF3", 35.2, -93.8, 1970, 2009, seed=4)
    n = homogeneity.ensure_breaks(con, _sel("MOVED", "REF1", "REF2", "REF3"))
    assert n == 1
    b = homogeneity.breaks_for(con, "MOVED", "TMAX")
    assert len(b) == 1 and b[0]["break_year"] == 1990 and -2.4 < b[0]["shift"] < -1.2
    assert b[0]["kind"] == "step"
    assert set(b[0]["ref_stations"]) == {"REF1", "REF2", "REF3"}
    for ref in ("REF1", "REF2", "REF3"):
        assert homogeneity.breaks_for(con, ref) == []
    # cached: a second call does not recompute (ingest_log has every key)
    keys = con.execute("SELECT count(*) FROM ingest_log WHERE source = 'homogeneity'").fetchone()[0]
    assert keys == 8  # 4 stations x TMAX, TMIN (TMIN has no data: logged with 0 breaks)
    assert homogeneity.ensure_breaks(con, _sel("MOVED", "REF1", "REF2", "REF3")) == 1
    assert homogeneity.straddled(b, 1985, 1994) == b
    assert homogeneity.straddled(b, 1990, 2000) == []  # regime begins in 1990: not inside


def test_reference_stations_need_overlap(tmp_path):
    con = store.connect(tmp_path)
    _insert_station(con, tmp_path, "A", 35.0, -94.0, 1980, 2009, seed=1)
    _insert_station(con, tmp_path, "NEAR_SHORT", 35.01, -94.01, 2004, 2009, seed=2)  # 6 y overlap
    _insert_station(con, tmp_path, "FAR_LONG", 36.0, -95.0, 1980, 2009, seed=3)
    refs = homogeneity.reference_stations(con, "A", ["A", "NEAR_SHORT", "FAR_LONG"], "TMAX")
    assert refs == ["FAR_LONG"]
