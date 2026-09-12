"""ERSST v5 grid load and regional anomalies. Offline: every .asc here is a
fixture written to tmp_path and the download is never reached."""

from __future__ import annotations

import datetime as dt

import httpx
import numpy as np
import pytest

from wxledger import ersst, store


def _asc(tmp_path, grid: np.ndarray, name="t.asc"):
    """Write a (months, N_LON, N_LAT) integer grid in the file's own layout."""
    lines = ["".join(f"{v:6d}" for v in row) for month in grid for row in month]
    p = tmp_path / name
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def _blank(months=1, fill=-9999):
    return np.full((months, ersst.N_LON, ersst.N_LAT), fill, dtype=np.int32)


def _at(grid, month, lat, lon_east, value_c):
    """Set one cell by real-world coordinates, in whole hundredths."""
    i = int(np.argmin(abs(ersst.LONS_EAST - lon_east)))
    j = int(np.argmin(abs(ersst.LATS - lat)))
    grid[month - 1, i, j] = int(round(value_c * 100))


# ------------------------------------------------------------------- parsing


def test_parse_scales_and_masks(tmp_path):
    g = _blank(months=2)
    _at(g, 1, 26.0, 270.0, 23.44)
    _at(g, 2, -16.0, 140.0, -1.80)
    out = ersst.parse_file(_asc(tmp_path, g))
    assert out.shape == (2, ersst.N_LON, ersst.N_LAT)
    i, j = int(np.argmin(abs(ersst.LONS_EAST - 270))), int(np.argmin(abs(ersst.LATS - 26)))
    assert out[0, i, j] == pytest.approx(23.44)
    assert np.isnan(out[0, 0, 0])  # -9999 never survives as a value
    assert np.isfinite(out).sum() == 2


def test_parse_rejects_a_changed_layout(tmp_path):
    p = _asc(tmp_path, _blank())
    lines = p.read_text().splitlines()
    lines[7] = lines[7][:-6]  # one short row: a shifted field, not a missing month
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="fixed-width"):
        ersst.parse_file(p)


def test_parse_rejects_a_partial_month(tmp_path):
    p = _asc(tmp_path, _blank())
    p.write_text("\n".join(p.read_text().splitlines()[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="whole number"):
        ersst.parse_file(p)


# ------------------------------------------------------------------- loading


def test_load_drops_land_and_signs_longitude(tmp_path):
    con = store.connect(tmp_path)
    g = _blank()
    _at(g, 1, 26.0, 270.0, 23.44)  # Gulf of Mexico, 270E == -90
    _at(g, 1, 0.0, 20.0, 27.0)  # eastern hemisphere, unchanged
    assert ersst.load_file(con, _asc(tmp_path, g), 2020) == 2
    rows = con.execute("SELECT lat, lon, sst_c FROM sst_grid ORDER BY lon").fetchall()
    assert rows == [(26.0, -90.0, 23.44), (0.0, 20.0, 27.0)]


def test_reload_replaces_only_its_own_year(tmp_path):
    con = store.connect(tmp_path)
    g = _blank()
    _at(g, 1, 0.0, 20.0, 27.0)
    p = _asc(tmp_path, g)
    ersst.load_file(con, p, 2019)
    ersst.load_file(con, p, 2020)
    ersst.load_file(con, p, 2020)
    assert con.execute("SELECT year, count(*) FROM sst_grid GROUP BY 1 ORDER BY 1").fetchall() == [
        (2019, 1),
        (2020, 1),
    ]


# ------------------------------------------------------------- regional series


def _two_year_store(tmp_path, con, *, lat_a=0.0, lat_b=60.0):
    """Two cells at different latitudes, two years, one month. Cell A is
    steady; cell B warms by 3 C in the second year."""
    for year, (a, b) in {2000: (10.0, 20.0), 2001: (10.0, 23.0)}.items():
        g = _blank()
        _at(g, 1, lat_a, 20.0, a)
        _at(g, 1, lat_b, 20.0, b)
        ersst.load_file(con, _asc(tmp_path, g, f"{year}.asc"), year)


def test_cells_are_area_weighted_by_cos_lat(tmp_path):
    con = store.connect(tmp_path)
    _two_year_store(tmp_path, con)
    s = ersst.regional_series(con, (-90, 90, -180, 180), baseline=(2000, 2000))
    got = s.filter(s["year"] == 2000)["sst_c"][0]
    w0, w60 = np.cos(np.deg2rad(0.0)), np.cos(np.deg2rad(60.0))
    assert got == pytest.approx((10 * w0 + 20 * w60) / (w0 + w60))
    assert got != pytest.approx(15.0)  # the unweighted mean, which would be wrong


def test_anomaly_is_per_cell_against_its_own_month(tmp_path):
    con = store.connect(tmp_path)
    _two_year_store(tmp_path, con)
    s = ersst.regional_series(con, (-90, 90, -180, 180), baseline=(2000, 2000))
    by_year = dict(zip(s["year"], s["anomaly_c"], strict=True))
    assert by_year[2000] == pytest.approx(0.0)  # the baseline year departs from itself by zero
    w0, w60 = np.cos(np.deg2rad(0.0)), np.cos(np.deg2rad(60.0))
    assert by_year[2001] == pytest.approx(3 * w60 / (w0 + w60))


def test_a_cell_missing_a_baseline_year_is_excluded(tmp_path):
    """Otherwise the series average is over a different set of cells each
    month, and the change in membership reads as a change in temperature."""
    con = store.connect(tmp_path)
    _two_year_store(tmp_path, con)
    con.execute("DELETE FROM sst_grid WHERE year = 2000 AND lat = 60.0")
    s = ersst.regional_series(con, (-90, 90, -180, 180), baseline=(2000, 2001))
    assert set(s["n_cells"]) == {1}  # only the cell with both baseline years


def test_box_selects_and_wraps_the_dateline(tmp_path):
    con = store.connect(tmp_path)
    g = _blank()
    _at(g, 1, 0.0, 170.0, 28.0)  # -> +170
    _at(g, 1, 0.0, 200.0, 26.0)  # -> -160
    _at(g, 1, 0.0, 20.0, 99.0)  # far outside the box
    ersst.load_file(con, _asc(tmp_path, g), 2000)
    wrapped = ersst.regional_series(con, (-5, 5, 160.0, -150.0), baseline=(2000, 2000))
    assert wrapped["n_cells"][0] == 2
    assert wrapped["sst_c"][0] == pytest.approx(27.0)
    plain = ersst.regional_series(con, (-5, 5, -170.0, -150.0), baseline=(2000, 2000))
    assert plain["n_cells"][0] == 1 and plain["sst_c"][0] == pytest.approx(26.0)


def test_named_region_and_bad_inputs(tmp_path):
    con = store.connect(tmp_path)
    g = _blank()
    _at(g, 1, 26.0, 270.0, 23.44)
    ersst.load_file(con, _asc(tmp_path, g), 2000)
    assert ersst.regional_series(con, "gulf_of_mexico", baseline=(2000, 2000))["n_cells"][0] == 1
    with pytest.raises(ValueError, match="unknown region"):
        ersst.regional_series(con, "gulf_of_mexico_ish")
    with pytest.raises(ValueError, match="backwards"):
        ersst.regional_series(con, "global", baseline=(2000, 1990))
    with pytest.raises(ValueError, match="complete"):  # nothing in the box
        ersst.regional_series(con, "nino34", baseline=(2000, 2000))


def test_a_baseline_holding_a_partial_year_is_refused(tmp_path):
    """An unpublished September leaves September with no climatology, and the
    join then drops every September in the record -- 172 years, not one. Louder
    than a silent hole in the middle of the series."""
    con = store.connect(tmp_path)
    for year, months in ((2000, 12), (2001, 12), (2002, 8)):
        g = _blank(months=months)
        for m in range(1, months + 1):
            _at(g, m, 0.0, 20.0, 27.0)
        ersst.load_file(con, _asc(tmp_path, g, f"{year}.asc"), year)
    with pytest.raises(ValueError, match="ragged"):
        ersst.regional_series(con, (-5, 5, 15, 25), baseline=(2000, 2002))
    # ...and a baseline that stops short of the partial year is fine
    ok = ersst.regional_series(con, (-5, 5, 15, 25), baseline=(2000, 2001))
    assert set(ok["month"].to_list()) == set(range(1, 13))


def test_longitude_runs_to_positive_180_not_negative(tmp_path):
    """The schema comment used to say -180..178; the conversion is `lon > 180`,
    so the dateline cell stays at +180 and -180 never occurs."""
    con = store.connect(tmp_path)
    g = _blank()
    _at(g, 1, 0.0, 180.0, 28.0)
    _at(g, 1, 0.0, 182.0, 26.0)
    ersst.load_file(con, _asc(tmp_path, g), 2000)
    lons = [r[0] for r in con.execute("SELECT DISTINCT lon FROM sst_grid ORDER BY lon").fetchall()]
    assert lons == [-178.0, 180.0]


def test_every_named_region_is_a_well_formed_box():
    for name, (lat_min, lat_max, lon_min, lon_max) in ersst.REGIONS.items():
        assert lat_min < lat_max, name
        assert -90 <= lat_min and lat_max <= 90, name
        assert all(-180 <= v <= 180 for v in (lon_min, lon_max)), name


# --------------------------------------------------------------- ensure_sst


def _fake_downloads(monkeypatch, tmp_path, *, missing=(), months=12, partial=None):
    """Serve a one-cell year file for any year not in `missing`.

    Twelve months by default, because a settled year HAS twelve and staleness
    is judged on months: a fixture serving one month would make every year
    permanently incomplete and every test here meaningless. `partial` overrides
    the count per year, which is how the current year behaves in reality.
    """
    fetched = []

    def fake(url, dest, client=None):
        year = int(url.rsplit(".", 2)[-2])
        fetched.append(year)
        if year in missing:
            raise httpx.HTTPStatusError(
                "404", request=httpx.Request("GET", url), response=httpx.Response(404)
            )
        n = (partial or {}).get(year, months)
        g = _blank(months=n)
        for m in range(1, n + 1):
            _at(g, m, 0.0, 20.0, 27.0)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(_asc(tmp_path, g, f"src{year}.asc").read_bytes())

    monkeypatch.setattr(ersst, "download_file", fake)
    return fetched


def test_ensure_skips_complete_years_and_refetches_an_incomplete_one(tmp_path, monkeypatch):
    con = store.connect(tmp_path)
    fetched = _fake_downloads(monkeypatch, tmp_path, partial={2026: 8})
    today = dt.date(2026, 9, 11)
    first = ersst.ensure_sst(con, tmp_path, first_year=2024, today=today)
    assert first["years_loaded"] == [2024, 2025, 2026]
    second = ersst.ensure_sst(con, tmp_path, first_year=2024, today=today)
    # the whole years are skipped; the one still short of twelve months is not
    assert second["years_loaded"] == [2026]
    assert fetched == [2024, 2025, 2026, 2026]
    assert second["rows_total"] == 12 + 12 + 8
    assert second["incomplete"] == [(2026, 8)]


def test_a_partial_year_is_completed_after_the_calendar_rolls_over(tmp_path, monkeypatch):
    """NOAA publishes a month early in the month AFTER it, so December of year
    Y arrives in January of Y+1 -- by which time Y is no longer the current
    year. Keying staleness on the year froze EVERY year at eleven months,
    permanently, and as an interior hole rather than a short tail."""
    con = store.connect(tmp_path)
    server = {2024: 12, 2025: 8}  # 2025 is mid-year when we first look

    def fake(url, dest, client=None):
        year = int(url.rsplit(".", 2)[-2])
        if year not in server:
            raise httpx.HTTPStatusError(
                "404", request=httpx.Request("GET", url), response=httpx.Response(404)
            )
        dest.parent.mkdir(parents=True, exist_ok=True)
        g = _blank(months=server[year])
        for m in range(1, server[year] + 1):
            _at(g, m, 0.0, 20.0, 27.0)
        dest.write_bytes(_asc(tmp_path, g, f"s{year}.asc").read_bytes())

    monkeypatch.setattr(ersst, "download_file", fake)

    def months():
        return dict(
            con.execute("SELECT year, count(DISTINCT month) FROM sst_grid GROUP BY year").fetchall()
        )

    ersst.ensure_sst(con, tmp_path, first_year=2024, today=dt.date(2025, 9, 12))
    assert months() == {2024: 12, 2025: 8}
    # the calendar rolls over and NOAA finishes 2025; 2025 is no longer current
    server[2025] = 12
    out = ersst.ensure_sst(con, tmp_path, first_year=2024, today=dt.date(2026, 1, 5))
    assert months()[2025] == 12, "a settled-looking year must still be completed"
    assert 2025 in out["refetched_partial"]
    assert out["not_published"] == [2026]
    # and a whole year is not re-downloaded once it is whole
    again = ersst.ensure_sst(con, tmp_path, first_year=2024, today=dt.date(2026, 1, 6))
    assert 2025 not in again["years_loaded"] and 2024 not in again["years_loaded"]


def test_ensure_tolerates_a_current_year_not_published_yet(tmp_path, monkeypatch):
    con = store.connect(tmp_path)
    _fake_downloads(monkeypatch, tmp_path, missing={2026})
    out = ersst.ensure_sst(con, tmp_path, first_year=2024, today=dt.date(2026, 1, 4))
    assert out["years_loaded"] == [2024, 2025] and out["not_published"] == [2026]


def test_ensure_propagates_a_real_failure(tmp_path, monkeypatch):
    con = store.connect(tmp_path)
    _fake_downloads(monkeypatch, tmp_path, missing={2025})
    with pytest.raises(httpx.HTTPStatusError):
        ersst.ensure_sst(con, tmp_path, first_year=2024, today=dt.date(2026, 9, 11))
