"""SPC tornado tracks and Census tract populations. Offline: every file here is
a fixture written to tmp_path, and the download is never reached."""

from __future__ import annotations

import datetime as dt

import duckdb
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
        population.ensure_population(con, tmp_path, vintage=1980)


# ------------------------------------------------------------- county counts

F_YEARS = list(range(1990, 1899, -10))


def _forstall_line(fips, values, usps, name):
    return f"{fips} " + " ".join(f"{v:>11}" for v in values) + f" {usps} {name}"


# The 1900-1990 table's layout; totals rows carry values the parser never reads.
FORSTALL = "\n".join(
    [
        "10/14/94",
        "Population of Counties by Decennial Census: 1900 to 1990",
        "",
        " FIPS " + " ".join(f"{y:>11}" for y in F_YEARS),
        _forstall_line("00000", [1] * 10, "US", "United States"),
        _forstall_line("05000", [1] * 10, "AR", "Arkansas"),
        _forstall_line(
            "05033",
            [42493, 36892, 25677, 21318, 22727, 23920, 22549, 25739, 23942, 21270],
            "AR",
            "Crawford County",
        ),
        _forstall_line("12000", [1] * 10, "FL", "Florida"),
        _forstall_line(
            "12025",
            [1937094, 1625781, 1267792, 935047, 495084, 267739, 142955, 42753, 11933, 4955],
            "FL",
            "Dade County",
        ),
        _forstall_line("35000", [1] * 10, "NM", "New Mexico"),
        _forstall_line("35006", [23794] + ["---"] * 9, "NM", "Cibola County"),
    ]
)


def test_the_1900_to_1990_table_keeps_counties_and_renames_but_not_totals():
    rows, states = population.parse_forstall(FORSTALL.replace("\n", "\r\n"))
    assert states == {"05": "AR", "12": "FL", "35": "NM"}
    got = {(y, f): p for y, f, p in rows}
    assert got[(1950, "05033")] == 22727 and got[(1900, "05033")] == 21270
    # Dade is Miami-Dade's old code for the same land: one key across the record
    assert got[(1950, "12086")] == 495084 and not any(f == "12025" for _, f, _ in rows)
    # '---' is a census before the county existed, not a zero
    assert [(y, p) for y, f, p in rows if f == "35006"] == [(1990, 23794)]
    assert not any(f.endswith("000") for _, f, _ in rows)  # no state or national totals


def test_the_county_files_read_population_third_from_the_end():
    y2000 = "05,033,Crawford,53247,35.5,-94.3\n02,188,Northwest Arctic, Borough,7208,67.0,-160.0\n"
    assert population.parse_county_file(y2000, 2000) == [
        (2000, "05033", 53247),
        (2000, "02188", 7208),  # a comma inside a name cannot shift the count
    ]
    y2020 = (
        "﻿STATEFP,COUNTYFP,COUNAME,STNAME,POPULATION,LATITUDE,LONGITUDE\n"
        "05,033,Crawford,Arkansas,60133,+35.589,-094.244\n"
        "46,113,Shannon,South Dakota,13586,+43.335,-102.555\n"
    )
    assert population.parse_county_file(y2020, 2010) == [
        (2010, "05033", 60133),
        (2010, "46102", 13586),  # Shannon is Oglala Lakota under its 2015 code
    ]


def test_county_counts_load_every_census_once_and_then_skip(tmp_path, monkeypatch):
    con = store.connect(tmp_path)
    files = {
        "1900-90.txt": FORSTALL,
        "cou_05_ar.txt": "05,033,Crawford,53247,35.5,-94.3\n",
        "cou_12_fl.txt": "12,086,Miami-Dade,2253362,25.6,-80.4\n",
        "cou_35_nm.txt": "35,006,Cibola,25595,35.1,-107.9\n",
        "CenPop2010_Mean_CO.txt": "STATEFP,COUNTYFP,COUNAME,STNAME,POPULATION,LATITUDE,LONGITUDE\n"
        "05,033,Crawford,Arkansas,61948,+35.5,-094.3\n",
        "CenPop2020_Mean_CO.txt": "﻿STATEFP,COUNTYFP,COUNAME,STNAME,POPULATION,LATITUDE,LONGITUDE\n"
        "05,033,Crawford,Arkansas,60133,+35.5,-094.3\n",
    }
    fetched = []

    def fake_download(url, dest, client=None):
        fetched.append(url.rsplit("/", 1)[-1])
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(files[dest.name].encode("utf-8"))

    monkeypatch.setattr(population, "download_file", fake_download)
    first = population.ensure_county_population(con, tmp_path)
    assert first["skipped"] is False and sorted(fetched) == sorted(files)
    years = con.execute(
        "SELECT year, population FROM county_population WHERE county_fips = '05033' ORDER BY year"
    ).fetchall()
    assert [y for y, _ in years] == list(population.COUNTY_YEARS)
    assert years[-1] == (2020, 60133) and years[5] == (1950, 22727)
    second = population.ensure_county_population(con, tmp_path)
    assert second["skipped"] is True and len(fetched) == len(files)
    keys = {
        r[0]
        for r in con.execute(
            "SELECT key FROM ingest_log WHERE source = ?", ["census_county_pop"]
        ).fetchall()
    }
    assert keys == {"counties:1900-1990", "counties:2000", "counties:2010", "counties:2020"}
    # The same county twice is a parse fault, not a choice: the load fails and the
    # counts already there stay.
    before = con.execute("SELECT count(*) FROM county_population").fetchone()[0]
    with pytest.raises(duckdb.ConstraintException):
        population.load_counties(con, [(1950, "05033", 1), (1950, "05033", 2)])
    assert con.execute("SELECT count(*) FROM county_population").fetchone()[0] == before


# ------------------------------------------------------------- 1990 tracts


def _stf1a(sumlev="140", part="0001", tract="9801  ", cnty="033", lat=35.45, lon=-94.35, pop=4210):
    """One 4,808-byte STF1A record with the fields the parser reads, at the data
    dictionary's columns."""
    b = bytearray(b" " * 4808)

    def put(col, text):
        b[col - 1 : col - 1 + len(text)] = text.encode("ascii")

    put(1, "STF1A   ")
    put(9, "AR")
    put(11, sumlev)
    put(14, "00")
    put(25, part)
    put(29, "0002")
    put(52, tract)
    put(72, cnty)
    put(133, "05")
    put(269, f"{round(lat * 1e6):+09d}")
    put(278, f"{round(lon * 1e6):+010d}")
    put(291, f"{pop:09d}")
    return bytes(b) + b"\r\n"


def test_the_1990_summary_file_gives_every_tract_once():
    lines = [
        _stf1a(sumlev="040", pop=2350725),  # the state
        _stf1a(),  # a block numbering area, whole: suffix blank
        _stf1a(part="0002"),  # the same record's second part repeats the geography
        _stf1a(tract="020101", cnty="131", lat=35.3859, lon=-94.3985, pop=1500),
        _stf1a(tract="  12  ", pop=0),
    ]
    assert population.parse_stf1a_tracts(lines) == [
        ("05033980100", 4210, 35.45, -94.35),
        ("05131020101", 1500, 35.3859, -94.3985),
        ("05033001200", 0, 35.45, -94.35),
    ]


def test_the_1990_tracts_load_state_by_state(tmp_path, monkeypatch):
    import zipfile

    con = store.connect(tmp_path)
    con.execute("INSERT INTO counties VALUES ('05033', 'AR', 'Crawford', 35.59, -94.24, 1540.0)")
    src = tmp_path / "src.zip"
    with zipfile.ZipFile(src, "w") as z:  # a tract can sit in either of a state's files
        z.writestr("STF1AxAR-F01", _stf1a() + _stf1a(part="0002"))
        z.writestr("STF1AxAR-F02", _stf1a(tract="020101", pop=1500))
    fetched = []

    def fake_download(url, dest, client=None):
        fetched.append(url.rsplit("/", 1)[-1])
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(src.read_bytes())

    monkeypatch.setattr(population, "download_file", fake_download)
    got = population.ensure_population(con, tmp_path, vintage=1990)
    assert got["rows_loaded"] == 2 and fetched == ["90STF1A-AR.ZIP"]
    assert con.execute(
        "SELECT geoid, population FROM tract_population WHERE vintage = 1990 ORDER BY 1"
    ).fetchall() == [("05033020101", 1500), ("05033980100", 4210)]


def test_the_2000_tract_file_needs_no_header_and_drops_empty_tracts(tmp_path):
    con = store.connect(tmp_path)
    p = tmp_path / "tract_pop.txt"
    p.write_text("05,033,020100,4210,+35.45,-94.35\n05,043,960100,0,+.,-.\n", encoding="utf-8")
    assert population.load_file(con, p, 2000) == 1


def test_housing_age_loads_one_row_per_band(tmp_path):
    con = store.connect(tmp_path)
    cols = "|".join(f"B25034_E{k:03d}|B25034_M{k:03d}" for k in range(1, 12))
    tract = [100, 0, 5, 5, 10, 10, 10, 10, 10, 20, 20]
    p = tmp_path / "b25034.dat"
    p.write_text(
        f"GEO_ID|{cols}\n0100000US|"
        + "|".join("1|0" for _ in range(11))
        + "\n1400000US05033020101|"
        + "|".join(f"{v}|3" for v in tract)
        + "\n",
        encoding="utf-8",
    )
    assert population.load_housing(con, p, 2021) == 1
    got = dict(con.execute("SELECT built_to, units FROM tract_housing").fetchall())
    assert got == {
        2021: 0,
        2019: 5,
        2009: 5,
        1999: 10,
        1989: 10,
        1979: 10,
        1969: 10,
        1959: 10,
        1949: 20,
        1939: 20,
    }


# ------------------------------------------------------------- census maps

BOX = (34.0, 36.0, -95.0, -93.0)


def _tracts(con, vintage, rows):
    con.executemany(
        "INSERT INTO tract_population VALUES (?, ?, ?, ?, ?)", [(vintage, *r) for r in rows]
    )


def test_a_county_missing_from_a_census_takes_its_states_ratio(tmp_path):
    """Virginia Beach has 2020 tracts and no 1950 count: its people were counted in
    Princess Anne County, which has a 1950 count and no 2020 tracts. The state's
    ratio is the scale that covers both, so that is what such a county takes."""
    con = store.connect(tmp_path)
    _tracts(
        con,
        2020,
        [
            ("05001000100", 1000, 35.0, -94.0),
            ("05003000100", 3000, 35.0, -94.0),
            ("05005000100", 4000, 35.0, -94.0),
        ],
    )
    con.executemany(
        "INSERT INTO county_population VALUES (?, ?, ?)",
        [(1950, "05001", 500), (1950, "05003", 3000), (1950, "05777", 2500)]
        + [(2020, f, p) for f, p in (("05001", 1000), ("05003", 3000), ("05005", 4000))],
    )
    maps = population.census_maps(con, BOX, [1950, 1960, 2020])
    assert list(maps[1950]["pop"]) == [500.0, 3000.0, (500 + 3000 + 2500) / 8000 * 4000]
    assert maps[1950]["own_share"] == 0.5
    assert maps[1950]["method"] == "2020 tracts, scaled to county counts"
    # a census with no counts loaded at all: the tracts stand in, and it says so
    assert list(maps[1960]["pop"]) == [1000.0, 3000.0, 4000.0]
    assert maps[1960]["own_share"] == 0.0 and maps[1960]["method"] == "2020 tracts"
    assert maps[2020]["method"] == "2020 tracts" and maps[2020]["own_share"] == 1.0


def test_housing_age_moves_a_countys_people_to_where_the_houses_stood(tmp_path):
    """An old town whose houses all predate 1950 and a suburb built in the 1990s hold
    1,000 people each today. In 1950 the county held 600, and the housing says they
    lived in the town: county scaling alone would put 300 in a suburb not yet built."""
    con = store.connect(tmp_path)
    town, suburb = ("05001000100", 1000, 35.0, -94.0), ("05001000200", 1000, 35.0, -94.6)
    _tracts(con, 2020, [town, suburb])
    con.executemany(
        "INSERT INTO county_population VALUES (?, ?, ?)",
        [(1950, "05001", 600), (2020, "05001", 2000)],
    )
    bands = [2021, 2019, 2009, 1999, 1989, 1979, 1969, 1959, 1949, 1939]
    con.executemany(
        "INSERT INTO tract_housing VALUES (2021, ?, ?, ?)",
        [(town[0], b, 400 if b == 1939 else 0) for b in bands]
        + [(suburb[0], b, 400 if b == 1999 else 0) for b in bands],
    )
    moved = population.census_maps(con, BOX, [1950])[1950]
    assert list(moved["pop"]) == pytest.approx([600.0, 0.0], abs=1e-9)
    assert moved["method"] == "2020 tracts, scaled to county counts, moved by housing age"
    scaled = population.census_maps(con, BOX, [1950], housing=False)[1950]
    assert list(scaled["pop"]) == [300.0, 300.0]


def test_a_census_with_tracts_is_its_own_map_and_earlier_ones_start_from_the_nearest(tmp_path):
    con = store.connect(tmp_path)
    _tracts(con, 1990, [("05001000100", 700, 35.0, -94.0)])
    _tracts(con, 2020, [("05001000100", 1000, 35.0, -94.0), ("05001000200", 900, 35.0, -94.6)])
    maps = population.census_maps(con, BOX, [1950, 1990, 2000])
    assert maps[1990]["method"] == "1990 tracts" and list(maps[1990]["pop"]) == [700.0]
    assert maps[1950]["method"] == "1990 tracts"  # the nearest later map, not 2020's
    assert maps[2000]["method"] == "2020 tracts"
    # the backcast check forces a base, even over a census that has tracts of its own
    forced = population.census_maps(con, BOX, [1990], base=2020, housing=False)
    assert forced[1990]["method"] == "2020 tracts" and len(forced[1990]["pop"]) == 2
