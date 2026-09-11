"""SPC tornado tracks and Census tract populations. Offline: every file here is
a fixture written to tmp_path, and the download is never reached."""

from __future__ import annotations

import datetime as dt

import httpx
import pytest

from wxledger import population, spc, store

HEADER = (
    "om,yr,mo,dy,date,time,tz,st,stf,stn,mag,inj,fat,loss,closs,slat,slon,elat,elon,"
    "len,wid,ns,sn,sg,f1,f2,f3,f4,fc,edat,etime"
)


def _row(
    om,
    yr,
    date,
    st="AR",
    stf="05",
    mag=1,
    slat=35.4,
    slon=-94.3,
    elat=35.5,
    elon=-94.2,
    f=(33, 0, 0, 0),
    fc=0,
):
    f1, f2, f3, f4 = f
    return (
        f"{om},{yr},1,1,{date},12:00:00,3,{st},{stf},1,{mag},0,0,0,0,{slat},{slon},"
        f"{elat},{elon},5.0,100,1,1,1,{f1},{f2},{f3},{f4},{fc},,"
    )


def _write(tmp_path, rows):
    p = tmp_path / "t.csv"
    p.write_text(HEADER + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return p


def test_one_row_per_tornado_with_sentinels_mapped(tmp_path):
    con = store.connect(tmp_path)
    p = _write(
        tmp_path,
        [
            _row(1, 2020, "2020-04-01"),
            _row(2, 2020, "2020-04-02", mag=-9),  # unknown rating
            _row(3, 2020, "2020-04-03", elat=0.0, elon=0.0),  # no end point
            _row(4, 2020, "2020-04-04", f=(35, 35, 93, 0)),  # repeated county
        ],
    )
    loaded, dropped = spc.load_file(con, p)
    assert (loaded, dropped) == (4, 0)
    rows = {
        r[0]: r[1:]
        for r in con.execute(
            "SELECT om, mag, elat, elon, fips FROM tornado_tracks ORDER BY om"
        ).fetchall()
    }
    assert rows["1"] == (1, 35.5, -94.2, ["05033"])
    assert rows["2"][0] is None  # -9 -> NULL, never a rating of -9
    assert rows["3"][1] is None and rows["3"][2] is None  # 0,0 -> NULL: a point, not the equator
    assert rows["4"][3] == ["05035", "05093"]  # de-duplicated, zeros dropped


def test_repeated_year_and_number_are_both_kept(tmp_path):
    """(yr, om) repeats three times in the real file; keying on it would drop a
    tornado. The hash key keeps both rows when their content differs."""
    con = store.connect(tmp_path)
    p = _write(
        tmp_path,
        [
            _row(506, 2002, "2002-05-01", slat=35.1),
            _row(506, 2002, "2002-05-09", slat=36.2),
        ],
    )
    assert spc.load_file(con, p) == (2, 0)


def test_rows_without_a_start_point_are_dropped_and_counted(tmp_path):
    con = store.connect(tmp_path)
    p = _write(tmp_path, [_row(1, 2020, "2020-04-01"), _row(2, 2020, "2020-04-02", slat=0.0)])
    assert spc.load_file(con, p) == (1, 1)


def test_reload_is_idempotent(tmp_path):
    con = store.connect(tmp_path)
    p = _write(tmp_path, [_row(1, 2020, "2020-04-01"), _row(2, 2021, "2021-04-01")])
    spc.load_file(con, p)
    spc.load_file(con, p)
    assert con.execute("SELECT count(*) FROM tornado_tracks").fetchone()[0] == 2


def test_newest_edition_probes_backwards_and_refuses_to_guess():
    seen = []

    def handler(request):
        seen.append(request.url.path.rsplit("/", 1)[-1])
        return httpx.Response(200 if "1950-2024" in str(request.url) else 404)

    c = httpx.Client(transport=httpx.MockTransport(handler))
    assert spc.newest_edition(client=c, today=dt.date(2026, 3, 1)) == spc.filename(2024)
    assert seen == [spc.filename(2025), spc.filename(2024)]

    none = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(404)))
    with pytest.raises(RuntimeError, match="no SPC"):
        spc.newest_edition(client=none, today=dt.date(2026, 3, 1))


def test_ensure_tracks_skips_an_edition_already_loaded(tmp_path, monkeypatch):
    con = store.connect(tmp_path)
    src = _write(tmp_path, [_row(1, 2020, "2020-04-01")])
    monkeypatch.setattr(spc, "newest_edition", lambda client=None: spc.filename(2025))
    fetched = []

    def fake_download(url, dest, client=None):
        fetched.append(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(src.read_bytes())

    monkeypatch.setattr(spc, "download_file", fake_download)
    first = spc.ensure_tracks(con, tmp_path)
    second = spc.ensure_tracks(con, tmp_path)
    assert first["skipped"] is False and first["rows_loaded"] == 1
    assert second["skipped"] is True and len(fetched) == 1


# ------------------------------------------------------------- population


def test_population_skips_the_byte_order_mark_and_keys_on_geoid(tmp_path):
    con = store.connect(tmp_path)
    p = tmp_path / "pop.txt"
    p.write_bytes(
        "﻿STATEFP,COUNTYFP,TRACTCE,POPULATION,LATITUDE,LONGITUDE\n"
        "05,033,020100,4210,+35.4512,-094.3540\n"
        "05,131,000200,1500,+35.3859,-094.3985\n".encode()
    )
    assert population.load_file(con, p, 2020) == 2
    rows = con.execute(
        "SELECT geoid, population, lat, lon FROM tract_population ORDER BY geoid"
    ).fetchall()
    assert rows[0] == ("05033020100", 4210, 35.4512, -94.354)
    assert all(len(r[0]) == 11 for r in rows)


def test_population_vintages_are_separate_and_reload_cleanly(tmp_path):
    con = store.connect(tmp_path)
    p = tmp_path / "pop.txt"
    p.write_text(
        "STATEFP,COUNTYFP,TRACTCE,POPULATION,LATITUDE,LONGITUDE\n05,033,020100,4210,35.45,-94.35\n",
        encoding="utf-8",
    )
    population.load_file(con, p, 2020)
    population.load_file(con, p, 2010)
    population.load_file(con, p, 2020)
    assert con.execute(
        "SELECT vintage, count(*) FROM tract_population GROUP BY 1 ORDER BY 1"
    ).fetchall() == [(2010, 1), (2020, 1)]
    with pytest.raises(ValueError):
        population.ensure_population(con, tmp_path, vintage=1990)
