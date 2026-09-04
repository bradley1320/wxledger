"""ghcn.py tests. Offline by default: a hand-built .csv.gz stands in for NCEI and
download_station is monkeypatched to copy it into the cache. One live test runs
only with WXLEDGER_NET=1."""

from __future__ import annotations

import gzip
import os
import shutil
import time
from pathlib import Path

import httpx
import pytest

from wxledger import ghcn, store

STATION = "USW00013964"
OTHER = "USC00032580"

# id, date, element, value, mflag, qflag, sflag, obs_time -- no header, like NCEI.
ROWS = [
    (STATION, "19450927", "TMAX", 272, "", "", "0", "2400"),  # 27.2 degC
    (STATION, "19450927", "TMIN", 150, "", "", "0", "2400"),  # 15.0 degC
    (STATION, "19450927", "PRCP", 15, "", "", "0", "2400"),  # 1.5 mm
    (STATION, "19450927", "SNOW", 25, "", "", "0", ""),  # 25.0 mm, factor 1.0
    (STATION, "19450927", "SNWD", 100, "", "", "0", ""),  # 100.0 mm
    (STATION, "19450928", "AWND", 45, "", "", "W", ""),  # 4.5 m/s
    (STATION, "19450928", "WT01", 1, "", "", "0", ""),  # unknown element -> raw
    (STATION, "19450928", "TMAX", 999, "", "X", "0", "2400"),  # qflag -> dropped
    (STATION, "19450928", "PRCP", -9999, "", "", "0", ""),  # sentinel -> dropped
    (STATION, "19450929", "PRCP", 0, "T", "", "0", "2400"),  # trace: kept, mflag T
    (STATION, "19450929", "TOBS", 200, "", "", "0", "1800"),  # 20.0 degC
    (STATION, "19450929", "WSF2", 120, "", "", "W", ""),  # 12.0 m/s
]
N_LOADED = 10
N_DROPPED = 2


def gz_bytes(rows=ROWS) -> bytes:
    return gzip.compress("".join(",".join(map(str, r)) + "\n" for r in rows).encode())


def write_fixture(path: Path, rows=ROWS) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gz_bytes(rows))
    return path


def fake_download(fixture: Path, calls: list):
    """A download_station stand-in that copies the fixture and records each call."""

    def _download(station_id, dest, *, client=None):
        calls.append((station_id, client))
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(fixture, dest)
        return f"fake://{station_id}"

    return _download


def _age(path: Path, days: float) -> None:
    t = time.time() - days * 86400
    os.utime(path, (t, t))


def _count(con, station_id: str) -> int:
    return con.execute(
        "SELECT count(*) FROM daily_obs WHERE station_id = ?", [station_id]
    ).fetchone()[0]


def test_elements_table_matches_readme():
    assert ghcn.ELEMENTS["TMAX"] == ("degC", 0.1)
    assert ghcn.ELEMENTS["TMIN"] == ("degC", 0.1)
    assert ghcn.ELEMENTS["PRCP"] == ("mm", 0.1)
    assert ghcn.ELEMENTS["SNOW"] == ("mm", 1.0)
    assert ghcn.ELEMENTS["SNWD"] == ("mm", 1.0)
    assert ghcn.ELEMENTS["AWND"] == ("m/s", 0.1)
    assert "WT01" not in ghcn.ELEMENTS
    assert ghcn.RAW == ("raw", 1.0)
    factor_case, unit_case = ghcn.element_cases()
    assert "WHEN 'TMAX' THEN 0.1" in factor_case and "ELSE 1.0 END" in factor_case
    assert "WHEN 'AWND' THEN 'm/s'" in unit_case and "ELSE 'raw' END" in unit_case


def test_cache_path_under_raw_dir(tmp_path):
    p = ghcn.cache_path(tmp_path, STATION)
    assert p == tmp_path / "raw" / "ghcn" / "by_station" / f"{STATION}.csv.gz"
    assert p.parent.is_dir()


def test_load_station_converts_units_and_drops_flagged(tmp_path):
    con = store.connect(tmp_path)
    fx = write_fixture(tmp_path / "fx.csv.gz")
    assert ghcn.load_station(con, fx, STATION) == (N_LOADED, N_DROPPED)
    rows = {
        (d.isoformat(), e): (v, u, m, s)
        for d, e, v, u, m, s in con.execute(
            "SELECT date, element, value, unit, mflag, sflag FROM daily_obs"
        ).fetchall()
    }
    assert len(rows) == N_LOADED
    assert rows[("1945-09-27", "TMAX")] == (27.2, "degC", None, "0")
    assert rows[("1945-09-27", "TMIN")] == (15.0, "degC", None, "0")
    assert rows[("1945-09-27", "PRCP")] == (1.5, "mm", None, "0")
    assert rows[("1945-09-27", "SNOW")] == (25.0, "mm", None, "0")
    assert rows[("1945-09-27", "SNWD")] == (100.0, "mm", None, "0")
    assert rows[("1945-09-28", "AWND")] == (4.5, "m/s", None, "W")
    assert rows[("1945-09-28", "WT01")] == (1.0, "raw", None, "0")
    assert rows[("1945-09-29", "PRCP")] == (0.0, "mm", "T", "0")
    assert rows[("1945-09-29", "TOBS")] == (20.0, "degC", None, "0")
    assert rows[("1945-09-29", "WSF2")] == (12.0, "m/s", None, "W")
    assert ("1945-09-28", "TMAX") not in rows  # qflag X
    assert ("1945-09-28", "PRCP") not in rows  # -9999
    types = con.execute("SELECT typeof(date), typeof(value) FROM daily_obs LIMIT 1").fetchone()
    assert types == ("DATE", "DOUBLE")


def test_load_station_is_a_replace_not_an_append(tmp_path):
    con = store.connect(tmp_path)
    fx = write_fixture(tmp_path / "fx.csv.gz")
    ghcn.load_station(con, fx, STATION)
    ghcn.load_station(con, fx, STATION)
    assert _count(con, STATION) == N_LOADED
    # a shorter re-issue of the file shrinks the table rather than leaving orphans
    short = write_fixture(tmp_path / "short.csv.gz", ROWS[:3])
    assert ghcn.load_station(con, short, STATION) == (3, 0)
    assert _count(con, STATION) == 3


def test_load_station_rejects_foreign_station_file(tmp_path):
    con = store.connect(tmp_path)
    ghcn.load_station(con, write_fixture(tmp_path / "good.csv.gz"), STATION)
    bad = write_fixture(tmp_path / "bad.csv.gz", [(OTHER,) + r[1:] for r in ROWS])
    with pytest.raises(ValueError, match=f"{STATION}.*{OTHER}"):
        ghcn.load_station(con, bad, STATION)
    # the transaction rolled back: nothing deleted, nothing polluted
    assert _count(con, STATION) == N_LOADED
    assert _count(con, OTHER) == 0
    # and the connection is usable afterwards (no dangling transaction)
    assert ghcn.load_station(con, bad, OTHER) == (N_LOADED, N_DROPPED)


def test_load_station_rolls_back_when_duckdb_rejects_the_file(tmp_path):
    # A DuckDB-side failure (corrupt gzip) aborts the transaction from inside the
    # engine, a different path from the Python-raised id-guard ValueError. The
    # DELETE must not survive and the connection must not be left mid-transaction.
    con = store.connect(tmp_path)
    ghcn.load_station(con, write_fixture(tmp_path / "good.csv.gz"), STATION)
    corrupt = tmp_path / "corrupt.csv.gz"
    corrupt.write_bytes(ghcn.GZIP_MAGIC + b"not a deflate stream" * 8)
    with pytest.raises(Exception):  # noqa: B017 - the exact duckdb class is not the contract
        ghcn.load_station(con, corrupt, STATION)
    assert _count(con, STATION) == N_LOADED
    assert ghcn.load_station(con, write_fixture(tmp_path / "again.csv.gz"), STATION) == (
        N_LOADED,
        N_DROPPED,
    )


def test_download_station_midstream_failure_leaves_no_partial_cache(tmp_path):
    # The body starts with a valid gzip header and then the connection dies. The
    # partial bytes must not survive as a cache hit: the next URL is tried and,
    # on success, replaces the .part wholesale.
    payload = gz_bytes()

    class DiesMidStream(httpx.SyncByteStream):
        def __iter__(self):
            yield payload[:20]
            raise httpx.ReadError("connection reset by peer")

    def handler(request):
        if request.url.host == "www.ncei.noaa.gov":
            return httpx.Response(200, stream=DiesMidStream())
        return httpx.Response(200, content=payload)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    dest = tmp_path / f"{STATION}.csv.gz"
    url = ghcn.download_station(STATION, dest, client=client)
    assert url.startswith("https://noaa-ghcn-pds")
    assert dest.read_bytes() == payload
    assert not dest.with_suffix(".part").exists()

    # and when every URL dies mid-stream, nothing is left behind at all
    def all_die(request):
        return httpx.Response(200, stream=DiesMidStream())

    client = httpx.Client(transport=httpx.MockTransport(all_die))
    dest2 = tmp_path / f"{OTHER}.csv.gz"
    with pytest.raises(RuntimeError, match="ReadError"):
        ghcn.download_station(OTHER, dest2, client=client)
    assert not dest2.exists()
    assert not dest2.with_suffix(".part").exists()


def test_fetch_station_downloads_loads_and_logs(tmp_path, monkeypatch):
    con = store.connect(tmp_path)
    fx = write_fixture(tmp_path / "fx.csv.gz")
    calls: list = []
    monkeypatch.setattr(ghcn, "download_station", fake_download(fx, calls))
    r = ghcn.fetch_station(con, STATION, tmp_path)
    assert r == {
        "station_id": STATION,
        "rows_loaded": N_LOADED,
        "rows_dropped": N_DROPPED,
        "url": f"fake://{STATION}",
        "skipped": False,
    }
    assert [c[0] for c in calls] == [STATION]
    assert ghcn.cache_path(tmp_path, STATION).exists()
    url, loaded, dropped, note = con.execute(
        "SELECT url, rows_loaded, rows_dropped, note FROM ingest_log "
        "WHERE source = 'ghcn' AND key = ?",
        [STATION],
    ).fetchone()
    assert (url, loaded, dropped) == (f"fake://{STATION}", N_LOADED, N_DROPPED)
    assert note.startswith("file mtime 20")
    units = dict(con.execute("SELECT DISTINCT element, unit FROM daily_obs").fetchall())
    assert units == {
        "TMAX": "degC",
        "TMIN": "degC",
        "TOBS": "degC",
        "PRCP": "mm",
        "SNOW": "mm",
        "SNWD": "mm",
        "AWND": "m/s",
        "WSF2": "m/s",
        "WT01": "raw",
    }


def test_fetch_station_second_call_is_idempotent_and_skipped(tmp_path, monkeypatch):
    con = store.connect(tmp_path)
    calls: list = []
    monkeypatch.setattr(
        ghcn, "download_station", fake_download(write_fixture(tmp_path / "fx.csv.gz"), calls)
    )
    ghcn.fetch_station(con, STATION, tmp_path)
    second = ghcn.fetch_station(con, STATION, tmp_path)
    assert second["skipped"] is True
    assert second["url"] is None
    assert (second["rows_loaded"], second["rows_dropped"]) == (N_LOADED, N_DROPPED)
    assert len(calls) == 1
    assert _count(con, STATION) == N_LOADED


def test_fetch_station_force_redownloads_without_duplicating(tmp_path, monkeypatch):
    con = store.connect(tmp_path)
    calls: list = []
    monkeypatch.setattr(
        ghcn, "download_station", fake_download(write_fixture(tmp_path / "fx.csv.gz"), calls)
    )
    ghcn.fetch_station(con, STATION, tmp_path)
    r = ghcn.fetch_station(con, STATION, tmp_path, force=True)
    assert r["skipped"] is False
    assert r["url"] == f"fake://{STATION}"
    assert len(calls) == 2
    assert _count(con, STATION) == N_LOADED


def test_fetch_station_loads_fresh_cache_when_log_is_missing(tmp_path, monkeypatch):
    # the DuckDB file was rebuilt but raw/ survived: reuse the cache, no download
    con = store.connect(tmp_path)
    fx = write_fixture(ghcn.cache_path(tmp_path, STATION))
    calls: list = []
    monkeypatch.setattr(ghcn, "download_station", fake_download(fx, calls))
    r = ghcn.fetch_station(con, STATION, tmp_path)
    assert calls == []
    assert r["skipped"] is False
    assert r["url"] is None
    assert r["rows_loaded"] == N_LOADED
    logged_url = con.execute(
        "SELECT url FROM ingest_log WHERE source = 'ghcn' AND key = ?", [STATION]
    ).fetchone()
    assert logged_url == (None,)


def test_is_stale(tmp_path):
    con = store.connect(tmp_path)
    year = store.utcnow().year
    p = tmp_path / f"{STATION}.csv.gz"
    assert ghcn.is_stale(p, STATION, con) is True  # missing
    p.write_bytes(gz_bytes())
    assert ghcn.is_stale(p, STATION, con) is False  # fresh
    _age(p, 30)
    assert ghcn.is_stale(p, STATION, con) is True  # old, no inventory: assume active
    assert ghcn.is_stale(p, STATION, con, max_age_days=60) is False  # inside a wider window
    con.execute(
        "INSERT INTO stations (station_id, lat, lon, state, name) "
        "VALUES (?, 35.3333, -94.3653, 'AR', 'FT SMITH RGNL AP')",
        [STATION],
    )
    con.execute("INSERT INTO station_inventory VALUES (?, 'TMAX', 1945, ?)", [STATION, year])
    con.execute("INSERT INTO station_inventory VALUES (?, 'TOBS', 1948, 1948)", [STATION])
    assert ghcn.is_stale(p, STATION, con) is True  # old and still reporting
    con.execute(
        "UPDATE station_inventory SET last_year = ? WHERE station_id = ?", [year - 1, STATION]
    )
    assert ghcn.is_stale(p, STATION, con) is False  # old but closed: never refetch


def test_download_station_falls_back_to_mirror(tmp_path):
    seen: list[str] = []
    payload = gz_bytes()

    def handler(request):
        seen.append(str(request.url))
        if request.url.host == "www.ncei.noaa.gov":
            return httpx.Response(404)
        return httpx.Response(200, content=payload)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    dest = tmp_path / "cache" / f"{STATION}.csv.gz"
    url = ghcn.download_station(STATION, dest, client=client)
    assert url == ghcn.BY_STATION_URLS[1].format(station_id=STATION)
    assert seen == [u.format(station_id=STATION) for u in ghcn.BY_STATION_URLS]
    assert dest.read_bytes() == payload
    assert not dest.with_suffix(".part").exists()


def test_download_station_reports_every_failure(tmp_path):
    def handler(request):
        if request.url.host == "www.ncei.noaa.gov":
            raise httpx.ConnectError("connection refused", request=request)
        return httpx.Response(200, content=b"<html>Access Denied</html>")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    dest = tmp_path / f"{STATION}.csv.gz"
    with pytest.raises(RuntimeError) as exc:
        ghcn.download_station(STATION, dest, client=client)
    msg = str(exc.value)
    for template in ghcn.BY_STATION_URLS:
        assert template.format(station_id=STATION) in msg
    assert "ConnectError" in msg
    assert "not gzip" in msg
    assert not dest.exists()
    assert not dest.with_suffix(".part").exists()


def test_download_station_treats_5xx_as_try_next(tmp_path):
    payload = gz_bytes()
    statuses = iter([503, 200])

    def handler(request):
        status = next(statuses)
        return httpx.Response(status, content=payload if status == 200 else b"")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    dest = tmp_path / f"{STATION}.csv.gz"
    url = ghcn.download_station(STATION, dest, client=client)
    assert url.startswith("https://noaa-ghcn-pds")
    assert dest.read_bytes() == payload


def test_fetch_stations_continues_past_failures(tmp_path, monkeypatch):
    con = store.connect(tmp_path)
    fx = write_fixture(tmp_path / "fx.csv.gz")
    calls: list = []
    copy = fake_download(fx, calls)

    def flaky(station_id, dest, *, client=None):
        if station_id == "BAD":
            raise RuntimeError("no such station")
        return copy(station_id, dest, client=client)

    monkeypatch.setattr(ghcn, "download_station", flaky)
    sentinel = object()
    out = ghcn.fetch_stations(con, ["BAD", STATION, OTHER], tmp_path, client=sentinel)
    assert [r["station_id"] for r in out] == ["BAD", STATION, OTHER]
    assert "no such station" in out[0]["error"]
    assert out[0]["rows_loaded"] == 0
    assert out[1]["rows_loaded"] == N_LOADED
    assert "error" not in out[1]
    # OTHER received STATION's file: the id guard turns that into an error entry
    assert "ValueError" in out[2]["error"]
    assert _count(con, OTHER) == 0
    assert _count(con, STATION) == N_LOADED
    # every download saw the one shared client
    assert {c[1] for c in calls} == {sentinel}


@pytest.mark.skipif(not os.environ.get("WXLEDGER_NET"), reason="set WXLEDGER_NET=1 for live tests")
def test_live_fetch_fort_smith_airport(tmp_path):
    con = store.connect(tmp_path)
    r = ghcn.fetch_station(con, STATION, tmp_path)
    assert r["url"] == ghcn.BY_STATION_URLS[0].format(station_id=STATION)
    assert r["rows_loaded"] > 100_000
    first = con.execute(
        "SELECT value FROM daily_obs WHERE station_id = ? AND date = DATE '1945-09-27' "
        "AND element = 'TMAX'",
        [STATION],
    ).fetchone()
    assert first == (27.2,)
    assert ghcn.fetch_station(con, STATION, tmp_path)["skipped"] is True
