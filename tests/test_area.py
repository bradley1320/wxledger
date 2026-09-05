"""Area resolution. Mirrors src/wxledger/area.py.

Offline by default: the GHCN station index is a hand-cut slice of the real
ghcnd-stations.txt / ghcnd-inventory.txt (verbatim lines, padding included),
the gazetteer is a synthetic zip in the real format, and area._download is
monkeypatched to serve those. Distances quoted in comments were computed from
the real coordinates; Van Buren city to Fort Smith airport is 13.1 km.
"""

from __future__ import annotations

import argparse
import io
import os
import zipfile
from datetime import date
from pathlib import Path

import httpx
import pytest

from wxledger import area, store

# Reference downloads for the optional real-file test. No default on purpose
# (the same rule as WXLEDGER_ZONE_DBX in test_storm_events.py): a default that
# names one machine's directory makes the test run there and skip silently
# everywhere else, so the suite reports the same green either way.
REF_DIR = Path(os.environ["WXLEDGER_REF_DIR"]) if os.environ.get("WXLEDGER_REF_DIR") else None


def _ref_zips_missing() -> bool:
    return REF_DIR is None or not all(
        (REF_DIR / n).exists() for n in ("gaz_counties.zip", "gaz_places.zip")
    )


VAN_BUREN = (35.451176, -94.354003)
FS_AIRPORT = (35.3333, -94.3653)

# ghcnd-stations.txt lines, verbatim except that trailing blanks are dropped
# (the two flagged rows keep their inner padding so GSN/HCN/WMO land in the
# right columns). One synthetic row (USX...) has a blank STATE.
STATION_LINES = [
    "CA001010066  48.8667 -123.2833    4.0 BC ACTIVE PASS",  # not US: skipped
    "US1ARCF0005  35.4769  -94.3607  170.7 AR VAN BUREN 2.1 NNW",  # 2.9 km, 15 yr
    "USC00031172  35.3000  -94.3000  128.0 AR CAMP CHAFFEE",  # 17.5 km, 19 yr
    "USC00032580  35.3667  -94.4000 -999.9 AR FT SMITH",  # 10.3 km, 46 yr, no elev
    "USC00035160  35.5756  -94.3811  228.6 AR NATURAL DAM",  # 14.1 km, PRCP only 53 yr
    "USC00035508  35.4833  -93.8167  118.9 AR OZARK",  # 48.8 km, 103 yr
    "USC00035512  35.5125  -93.8683  253.0 AR OZARK 2" + " " * 28 + "HCN",  # 44.5 km, 33 yr
    "USC00345160  35.1000  -95.1000 -999.9 OK LEQUIRE",  # 78.2 km, 5 yr, no elev
    "USC00347862  35.4572  -94.8047  201.2 OK SALLISAW 2 NW",  # 40.8 km, 123 yr
    "USC00347952  35.2936  -99.6283  569.4 OK SAYRE",  # 478 km, 91 yr
    "USC00348170  35.5656  -94.5203  203.6 OK SHORT 1 E",  # 19.7 km, 5 yr
    "USC00348416  35.2450  -94.6250  150.9 OK SPIRO",  # 33.6 km, 69 yr
    "USW00013963  34.7272  -92.2358   76.5 AR LITTLE ROCK AP ADAMS FLD",  # 209 km, 89 yr
    "USW00013964  35.3333  -94.3653  136.6 AR FT SMITH RGNL AP" + " " * 15 + "GSN     72344",
    "USX00000001  40.0000 -100.0000   10.0    NO STATE (SYNTHETIC)",  # blank state
]

INVENTORY_LINES = [
    "CA001010066  48.8667 -123.2833 PRCP 1984 1996",
    "CA001010066  48.8667 -123.2833 SNOW 1984 1996",
    "US1ARCF0005  35.4769  -94.3607 PRCP 2011 2025",
    "US1ARCF0005  35.4769  -94.3607 SNOW 2011 2025",
    "USC00031172  35.3000  -94.3000 TMAX 1944 1959",
    "USC00031172  35.3000  -94.3000 PRCP 1941 1959",
    "USC00032580  35.3667  -94.4000 TMAX 1900 1945",
    "USC00032580  35.3667  -94.4000 TMIN 1900 1945",
    "USC00032580  35.3667  -94.4000 PRCP 1900 1945",
    "USC00035160  35.5756  -94.3811 PRCP 1963 2015",
    "USC00035160  35.5756  -94.3811 SNOW 1963 2015",
    "USC00035508  35.4833  -93.8167 TMAX 1892 1994",
    "USC00035508  35.4833  -93.8167 PRCP 1892 1994",
    "USC00035512  35.5125  -93.8683 TMAX 1994 2026",
    "USC00035512  35.5125  -93.8683 PRCP 1994 2026",
    "USC00345160  35.1000  -95.1000 PRCP 1943 1947",
    "USC00345160  35.1000  -95.1000 SNOW 1946 1946",
    "USC00347862  35.4572  -94.8047 TMAX 1893 2015",
    "USC00347862  35.4572  -94.8047 PRCP 1893 2015",
    "USC00347862  35.4572  -94.8047 SNOW 1916 2015",
    "USC00347952  35.2936  -99.6283 TMAX 1936 1975",
    "USC00347952  35.2936  -99.6283 PRCP 1936 2026",
    "USC00348170  35.5656  -94.5203 PRCP 2003 2007",
    "USC00348416  35.2450  -94.6250 PRCP 1941 2009",
    "USC00348416  35.2450  -94.6250 SNOW 1942 2009",
    "USW00013963  34.7272  -92.2358 TMAX 1938 2026",
    "USW00013963  34.7272  -92.2358 PRCP 1938 2026",
    "USW00013964  35.3333  -94.3653 TMAX 1945 2026",
    "USW00013964  35.3333  -94.3653 TMIN 1945 2026",
    "USW00013964  35.3333  -94.3653 PRCP 1945 2026",
    "USW00013964  35.3333  -94.3653 SNOW 1945 2026",
    "USX00000001  40.0000 -100.0000 PRCP 1950 2000",
]

# Census 2024 gazetteer rows (real values). Tab-delimited; the real file pads
# the last column with blanks, mimicked below.
COUNTY_HEADER = "USPS GEOID ANSICODE NAME ALAND AWATER ALAND_SQMI AWATER_SQMI INTPTLAT INTPTLONG"
COUNTY_ROWS = [
    "AR 05033 00069161 Crawford_County 1541738664 26917846 595.269 10.393 35.582959 -94.236193",
    "AR 05047 00066853 Franklin_County 1577218107 28853849 608.967 11.141 35.508558 -93.887665",
    "AR 05119 00069177 Pulaski_County 1964166348 126982682 758.369 49.028 34.770311 -92.312996",
    "AR 05131 00069181 Sebastian_County 1375759906 34508912 531.184 13.324 35.196981 -94.274989",
    "AR 05143 00069905 Washington_County 2438377043 27867454 941.463 10.76 35.978001 -94.217269",
    "LA 22017 00558458 Caddo_Parish 2277984207 148927901 879.535 57.501 32.580106 -93.88497",
    "NM 35013 00929109 Doña_Ana_County 9863137493 17594316 3808.179 6.793 32.349919 -106.834968",
    "OK 40079 01101827 Le_Flore_County 4116567831 49740071 1589.416 19.205 34.897356 -94.695074",
    "OK 40135 01101855 Sequoyah_County 1744556598 105070319 673.577 40.568 35.502435 -94.750757",
    "TX 48201 01383886 Harris_County 4421854725 181483397 1707.288 70.071 29.857273 -95.393037",
]
PLACE_HEADER = (
    "USPS GEOID ANSICODE NAME LSAD FUNCSTAT ALAND AWATER ALAND_SQMI AWATER_SQMI INTPTLAT INTPTLONG"
)
PLACE_ROWS = [
    "AR 0500970 02403086 Alma_city 25 A 14844270 441575 5.731 0.17 35.492375 -94.213947",
    "AR 0524550 02403647 Fort_Smith_city 25 A 166249647 10982893 64.189 4.241 35.349276 -94.370883",
    "AR 0552970 02404457 Ozark_city 25 A 20541640 114603 7.931 0.044 35.501858 -93.848378",
    "AR 0571480 02405637 Van_Buren_city 25 A 40095553 1762475 15.481 0.68 35.451176 -94.354003",
    "IN 1878470 02397709 Van_Buren_town 43 A 1510619 0 0.583 0. 40.615756 -85.503921",
    "ME 2378535 02377964 Van_Buren_CDP 57 S 11196088 841492 4.323 0.325 47.167047 -67.948881",
]


def _tabbed(header: str, rows: list[str]) -> bytes:
    """Space-separated authoring form -> the real tab-delimited file, with the
    underscores inside names turned back into spaces and trailing padding."""
    lines = [header.replace(" ", "\t")] + [r.replace(" ", "\t").replace("_", " ") for r in rows]
    return "".join(line + "      \n" for line in lines).encode("utf-8")


def _zip_bytes(member: str, data: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(member, data)
    return buf.getvalue()


FIXTURE_FILES = {
    "ghcnd-stations.txt": ("\n".join(STATION_LINES) + "\n").encode(),
    "ghcnd-inventory.txt": ("\n".join(INVENTORY_LINES) + "\n").encode(),
    "2024_Gaz_counties_national.zip": _zip_bytes(
        "2024_Gaz_counties_national.txt", _tabbed(COUNTY_HEADER, COUNTY_ROWS)
    ),
    "2024_Gaz_place_national.zip": _zip_bytes(
        "2024_Gaz_place_national.txt", _tabbed(PLACE_HEADER, PLACE_ROWS)
    ),
}


def _patch_download(monkeypatch, files: dict[str, bytes] | None = None) -> list[str]:
    """Replace area._download with one that writes fixture bytes; returns the
    list of URLs requested so tests can assert on cache behaviour."""
    files = FIXTURE_FILES if files is None else files
    calls: list[str] = []

    def fake(url: str, dest: Path, *, client=None) -> None:
        calls.append(url)
        dest.write_bytes(files[url.rsplit("/", 1)[1]])

    monkeypatch.setattr(area, "_download", fake)
    return calls


def _loaded_store(tmp_path, monkeypatch):
    con = store.connect(tmp_path)
    _patch_download(monkeypatch)
    area.ensure_gazetteer(con, tmp_path)
    area.ensure_station_index(con, tmp_path)
    return con


def _ns(**kw) -> argparse.Namespace:
    base = {"place": None, "radius": "50mi", "county": None, "state": None}
    base.update(kw)
    return argparse.Namespace(**base)


# --------------------------------------------------------------------------- #
# Pure functions
# --------------------------------------------------------------------------- #


def test_parse_radius():
    assert area.parse_radius("50mi") == pytest.approx(80.4672)
    assert area.parse_radius("50 mi") == pytest.approx(80.4672)
    assert area.parse_radius("50") == pytest.approx(80.4672)
    assert area.parse_radius("80km") == pytest.approx(80.0)
    assert area.parse_radius(" 12.5 KM ") == pytest.approx(12.5)
    for bad in ("", "abc", "-5", "0", "50 furlongs", "mi"):
        with pytest.raises(ValueError):
            area.parse_radius(bad)


def test_parse_area_requires_exactly_one_kind(capsys):
    with pytest.raises(SystemExit) as e:
        area.parse_area(_ns())
    assert e.value.code == 2
    assert "exactly one" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        area.parse_area(_ns(place="Van Buren, AR", state="AR"))
    with pytest.raises(SystemExit):
        area.parse_area(_ns(place="Van Buren, AR", radius="50 furlongs"))
    with pytest.raises(SystemExit):
        area.parse_area(_ns(place="Van Buren"))  # no state
    with pytest.raises(SystemExit):
        area.parse_area(_ns(state="Arkansas"))


def test_parse_area_kinds():
    a = area.parse_area(_ns(place="van buren, ar", radius="80km"))
    assert a == area.Area("place", "Van Buren, AR", 80.0)
    assert area.parse_area(_ns(place="Van Buren AR")).value == "Van Buren, AR"
    assert area.parse_area(_ns(place="McAlester, ok")).value == "McAlester, OK"
    assert area.parse_area(_ns(county="05033")) == area.Area("county", "05033")
    assert area.parse_area(_ns(county=" crawford county , ar")).value == "crawford county, AR"
    assert area.parse_area(_ns(state="ar")) == area.Area("state", "AR")


def test_label_and_slug():
    place = area.Area("place", "Van Buren, AR", 50 * area.KM_PER_MILE)
    assert place.label == "Van Buren, AR (50 mi)"
    assert place.slug == "van-buren-ar-50mi"
    assert area.Area("place", "St. Louis, MO", 16.09344).slug == "st-louis-mo-10mi"
    county = area.Area("county", "05033")
    assert county.label == "05033"  # unresolved: raw value
    assert county.slug == "county-05033"
    resolved = area.Area("county", "05033", display="Crawford County, AR")
    assert resolved.label == "Crawford County, AR"
    assert resolved.slug == "county-05033"
    assert area.Area("county", "Crawford, AR").slug == "county-crawford-ar"
    assert area.Area("state", "ar").label == "AR"
    assert area.Area("state", "AR").slug == "state-ar"


def test_label_and_slug_separate_radii_that_are_not_whole_miles():
    """'--radius 80km' and '--radius 50mi' -- the CLI's own two examples --
    select different stations, so they must not share a ledger key or a report
    directory. Whole miles keep their bare form so stored findings keep theirs."""
    fifty = area.Area("place", "Van Buren, AR", 50 * area.KM_PER_MILE)
    eighty_km = area.Area("place", "Van Buren, AR", 80.0)
    assert eighty_km.label == "Van Buren, AR (49.71 mi)"
    assert eighty_km.slug == "van-buren-ar-49-71mi"
    assert (eighty_km.label, eighty_km.slug) != (fifty.label, fifty.slug)
    # Across the old rounding band [79.663, 81.272) km every radius said 50 mi.
    labels = {area.Area("place", "Van Buren, AR", km).label for km in (79.7, 80.0, 80.4672, 81.2)}
    assert len(labels) == 4
    # A radius under half a mile used to label '(0 mi)'.
    assert area.Area("place", "Van Buren, AR", 0.2 * area.KM_PER_MILE).label.endswith("(0.2 mi)")


def test_haversine_known_distance():
    d = area.haversine_km(*VAN_BUREN, *FS_AIRPORT)
    assert 12.5 < d < 13.8
    assert area.haversine_km(*VAN_BUREN, *VAN_BUREN) == 0.0
    # Symmetric and a quarter of the equator is ~10,008 km.
    assert area.haversine_km(*FS_AIRPORT, *VAN_BUREN) == pytest.approx(d)
    assert area.haversine_km(0, 0, 0, 90) == pytest.approx(10007.5, rel=1e-3)


# --------------------------------------------------------------------------- #
# Downloads
# --------------------------------------------------------------------------- #


def test_download_streams_to_part_then_replaces(tmp_path):
    client = httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, content=b"ok"))
    )
    dest = tmp_path / "f.txt"
    area._download("https://example.invalid/f.txt", dest, client=client)
    assert dest.read_bytes() == b"ok"
    assert not (tmp_path / "f.txt.part").exists()

    failing = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(404)))
    with pytest.raises(httpx.HTTPStatusError):
        area._download("https://example.invalid/g.txt", tmp_path / "g.txt", client=failing)
    assert not (tmp_path / "g.txt").exists()
    assert not (tmp_path / "g.txt.part").exists()


# --------------------------------------------------------------------------- #
# Gazetteer
# --------------------------------------------------------------------------- #


def test_ensure_gazetteer_loads_and_is_idempotent(tmp_path, monkeypatch):
    con = store.connect(tmp_path)
    calls = _patch_download(monkeypatch)
    area.ensure_gazetteer(con, tmp_path)
    assert len(calls) == 2
    assert (tmp_path / "raw" / "gazetteer" / "2024_Gaz_counties_national.zip").exists()

    row = con.execute(
        "SELECT state, name, lat, lon, land_sqkm FROM counties WHERE county_fips = '05033'"
    ).fetchone()
    assert row[:2] == ("AR", "Crawford County")
    assert row[2:4] == pytest.approx((35.582959, -94.236193))
    assert row[4] == pytest.approx(1541.738664)
    assert con.execute("SELECT name FROM counties WHERE county_fips = '35013'").fetchone() == (
        "Doña Ana County",
    )
    row = con.execute("SELECT state, name, lat, lon FROM places WHERE geoid = '0571480'").fetchone()
    assert row == ("AR", "Van Buren city", *VAN_BUREN)
    assert con.execute("SELECT count(*) FROM counties").fetchone()[0] == len(COUNTY_ROWS)
    assert con.execute("SELECT count(*) FROM places").fetchone()[0] == len(PLACE_ROWS)

    log = dict(
        con.execute("SELECT key, rows_loaded FROM ingest_log WHERE source = 'gazetteer'").fetchall()
    )
    assert log == {"counties": len(COUNTY_ROWS), "places": len(PLACE_ROWS)}

    area.ensure_gazetteer(con, tmp_path)  # populated: no download, no change
    assert len(calls) == 2
    assert con.execute("SELECT count(*) FROM counties").fetchone()[0] == len(COUNTY_ROWS)


@pytest.mark.skipif(
    _ref_zips_missing(),
    reason="set WXLEDGER_REF_DIR=<dir with gaz_counties.zip and gaz_places.zip>",
)
def test_ensure_gazetteer_real_zips(tmp_path, monkeypatch):
    real = {
        "2024_Gaz_counties_national.zip": (REF_DIR / "gaz_counties.zip").read_bytes(),
        "2024_Gaz_place_national.zip": (REF_DIR / "gaz_places.zip").read_bytes(),
    }
    con = store.connect(tmp_path)
    _patch_download(monkeypatch, real)
    area.ensure_gazetteer(con, tmp_path)
    assert con.execute("SELECT count(*) FROM counties").fetchone()[0] > 3000
    assert con.execute("SELECT count(*) FROM places").fetchone()[0] > 30000
    row = con.execute("SELECT state, name, land_sqkm FROM counties WHERE county_fips = '05033'")
    assert row.fetchone() == ("AR", "Crawford County", pytest.approx(1541.738664))
    row = con.execute("SELECT state, name, lat, lon FROM places WHERE geoid = '0571480'")
    assert row.fetchone() == ("AR", "Van Buren city", *VAN_BUREN)


# --------------------------------------------------------------------------- #
# Station index
# --------------------------------------------------------------------------- #


def test_ensure_station_index_parses_fixed_width(tmp_path, monkeypatch):
    con = _loaded_store(tmp_path, monkeypatch)
    us_stations = [line for line in STATION_LINES if line.startswith("US")]
    us_inventory = [line for line in INVENTORY_LINES if line.startswith("US")]
    assert con.execute("SELECT count(*) FROM stations").fetchone()[0] == len(us_stations)
    assert con.execute("SELECT count(*) FROM station_inventory").fetchone()[0] == len(us_inventory)
    assert (
        con.execute("SELECT count(*) FROM stations WHERE station_id LIKE 'CA%'").fetchone()[0] == 0
    )

    cols = "lat, lon, elev_m, state, name, gsn_flag, hcn_crn_flag, wmo_id"
    ap = con.execute(f"SELECT {cols} FROM stations WHERE station_id = 'USW00013964'").fetchone()
    assert ap == (35.3333, -94.3653, 136.6, "AR", "FT SMITH RGNL AP", "GSN", None, "72344")
    dt = con.execute(f"SELECT {cols} FROM stations WHERE station_id = 'USC00032580'").fetchone()
    assert dt == (35.3667, -94.4, None, "AR", "FT SMITH", None, None, None)
    oz = con.execute(f"SELECT {cols} FROM stations WHERE station_id = 'USC00035512'").fetchone()
    assert oz[3:7] == ("AR", "OZARK 2", None, "HCN")
    assert con.execute(
        "SELECT elev_m FROM stations WHERE station_id = 'USC00345160'"
    ).fetchone() == (None,)
    assert con.execute(
        "SELECT state FROM stations WHERE station_id = 'USX00000001'"
    ).fetchone() == (None,)
    inv = con.execute(
        "SELECT element, first_year, last_year FROM station_inventory "
        "WHERE station_id = 'USC00032580' ORDER BY element"
    ).fetchall()
    assert inv == [("PRCP", 1900, 1945), ("TMAX", 1900, 1945), ("TMIN", 1900, 1945)]

    log = {
        r[0]: r[1:]
        for r in con.execute(
            "SELECT key, rows_loaded, rows_dropped FROM ingest_log WHERE source = 'ghcn'"
        ).fetchall()
    }
    assert log == {"stations": (len(us_stations), 1), "inventory": (len(us_inventory), 2)}


def test_ensure_station_index_cache_and_reload(tmp_path, monkeypatch):
    con = store.connect(tmp_path)
    calls = _patch_download(monkeypatch)
    area.ensure_station_index(con, tmp_path)
    assert len(calls) == 2
    n = con.execute("SELECT count(*) FROM stations").fetchone()[0]

    area.ensure_station_index(con, tmp_path)  # fresh files, populated tables
    assert len(calls) == 2

    # Empty table with a fresh file: reload from the cache, no download.
    con.execute("DELETE FROM station_inventory")
    area.ensure_station_index(con, tmp_path)
    assert len(calls) == 2
    assert con.execute("SELECT count(*) FROM station_inventory").fetchone()[0] > 0

    # Stale files: re-download and reload; DELETE + INSERT keeps counts stable.
    old = 40 * 86400
    for name in ("ghcnd-stations.txt", "ghcnd-inventory.txt"):
        p = tmp_path / "raw" / "ghcn" / name
        os.utime(p, (p.stat().st_atime - old, p.stat().st_mtime - old))
    area.ensure_station_index(con, tmp_path, max_age_days=30)
    assert len(calls) == 4
    assert con.execute("SELECT count(*) FROM stations").fetchone()[0] == n


def test_ensure_station_index_refuses_to_wipe_on_bad_download(tmp_path, monkeypatch):
    """A 200 with an HTML error page must not DELETE the index and insert
    nothing, and the bad file must not stay cached as 'fresh' for 30 days."""
    con = _loaded_store(tmp_path, monkeypatch)
    n = con.execute("SELECT count(*) FROM stations").fetchone()[0]
    p = tmp_path / "raw" / "ghcn" / "ghcnd-stations.txt"
    old = 40 * 86400
    os.utime(p, (p.stat().st_atime - old, p.stat().st_mtime - old))
    stub = b"<html><body>Service temporarily unavailable</body></html>\n"
    bad = dict(FIXTURE_FILES, **{"ghcnd-stations.txt": stub})
    _patch_download(monkeypatch, bad)
    with pytest.raises(RuntimeError, match="0 US rows"):
        area.ensure_station_index(con, tmp_path)
    assert con.execute("SELECT count(*) FROM stations").fetchone()[0] == n
    assert not p.exists()

    # The server recovers: only the discarded file is fetched again, and the
    # inventory (still fresh and populated) is left alone.
    calls = _patch_download(monkeypatch)
    area.ensure_station_index(con, tmp_path)
    assert calls == [area.GHCN_BASE + "ghcnd-stations.txt"]
    assert con.execute("SELECT count(*) FROM stations").fetchone()[0] == n


# --------------------------------------------------------------------------- #
# resolve
# --------------------------------------------------------------------------- #


def test_resolve_place_van_buren_50mi(tmp_path, monkeypatch):
    con = _loaded_store(tmp_path, monkeypatch)
    spec = area.parse_area(_ns(place="Van Buren, AR", radius="50mi"))
    sel = area.resolve(con, spec)
    assert sel.area == spec
    assert sel.center == pytest.approx(VAN_BUREN)
    # Both Fort Smith ids, sorted by coverage years desc then id.
    assert sel.stations == [
        "USC00347862",  # 123 yr
        "USC00035508",  # 103 yr
        "USW00013964",  # 82 yr, airport 1945-
        "USC00348416",  # 69 yr
        "USC00035160",  # 53 yr, PRCP only
        "USC00032580",  # 46 yr, downtown 1900-1945
        "USC00035512",  # 33 yr
    ]
    assert "USW00013963" not in sel.stations  # Little Rock: 209 km away
    assert "US1ARCF0005" not in sel.stations  # 2.9 km away but 15 years
    assert sel.counties == ["05033", "05047", "05131", "05143", "40079", "40135"]
    assert sel.states == ["AR", "OK"]
    assert any("approximation" in n for n in sel.notes)
    assert any("Van Buren city" in n for n in sel.notes)


def test_resolve_min_years_filters(tmp_path, monkeypatch):
    con = _loaded_store(tmp_path, monkeypatch)
    spec = area.parse_area(_ns(place="Van Buren, AR"))
    loose = area.resolve(con, spec, min_years=10).stations
    assert "US1ARCF0005" in loose and "USC00031172" in loose
    assert "USC00348170" not in loose  # 5 years
    strict = area.resolve(con, spec, min_years=40).stations
    assert "USC00035512" not in strict  # 33 years
    assert "USC00032580" in strict and "USW00013964" in strict


def test_resolve_place_small_radius_keeps_nearest_county(tmp_path, monkeypatch):
    con = _loaded_store(tmp_path, monkeypatch)
    sel = area.resolve(con, area.Area("place", "Van Buren, AR", 5.0), min_years=10)
    assert sel.stations == ["US1ARCF0005"]
    assert sel.counties == ["05033"]  # no centroid within 5 km; nearest added
    assert sel.states == ["AR"]


def test_resolve_place_suffix_priority_and_prefix(tmp_path, monkeypatch):
    con = _loaded_store(tmp_path, monkeypatch)
    # Same name exists as city (AR), town (IN) and CDP (ME): state picks.
    assert area.resolve(con, area.Area("place", "Van Buren, IN")).center == pytest.approx(
        (40.615756, -85.503921)
    )
    # Prefix fallback: 'Fort' -> 'Fort Smith city', with a note saying so.
    sel = area.resolve(con, area.Area("place", "Fort, AR"))
    assert sel.center == pytest.approx((35.349276, -94.370883))
    assert any("by prefix" in n for n in sel.notes)


def test_resolve_place_not_found_lists_near_misses(tmp_path, monkeypatch, capsys):
    con = _loaded_store(tmp_path, monkeypatch)
    with pytest.raises(SystemExit) as e:
        area.resolve(con, area.Area("place", "Buren, AR"))
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert "not found" in err and "Van Buren city" in err
    with pytest.raises(SystemExit):
        area.resolve(con, area.Area("place", "Nowhere, ZZ"))


def test_resolve_county_forms(tmp_path, monkeypatch):
    con = _loaded_store(tmp_path, monkeypatch)
    expected = ["USW00013964", "USC00035160", "USC00032580"]  # within 33.2 km of centroid
    for text in ("05033", "Crawford, AR", "crawford county, ar", "Crawford County AR"):
        sel = area.resolve(con, area.parse_area(_ns(county=text)))
        assert sel.stations == expected, text
        assert sel.counties == ["05033"] and sel.states == ["AR"]
        assert sel.center == pytest.approx((35.582959, -94.236193))
        assert sel.area.value == "05033"
        assert sel.area.label == "Crawford County, AR"
        assert sel.area.slug == "county-05033"
    assert "USC00035512" not in sel.stations  # 34.2 km: just outside
    assert any("no polygons" in n for n in sel.notes)


def test_resolve_county_prefix_and_not_found(tmp_path, monkeypatch, capsys):
    con = _loaded_store(tmp_path, monkeypatch)
    sel = area.resolve(con, area.Area("county", "Caddo, LA"))
    assert sel.area.label == "Caddo Parish, LA"
    assert any("by prefix" in n for n in sel.notes)
    with pytest.raises(SystemExit) as e:
        area.resolve(con, area.Area("county", "Sebast, AR"))  # near miss: ILIKE '%sebast%'
    assert e.value.code == 2
    assert "Sebastian County" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        area.resolve(con, area.Area("county", "99999"))


def test_resolve_state(tmp_path, monkeypatch):
    con = _loaded_store(tmp_path, monkeypatch)
    sel = area.resolve(con, area.parse_area(_ns(state="ar")))
    assert sel.center is None
    assert sel.states == ["AR"]
    assert sel.counties == ["05033", "05047", "05119", "05131", "05143"]
    assert sel.stations == [
        "USC00035508",
        "USW00013963",
        "USW00013964",
        "USC00035160",
        "USC00032580",
        "USC00035512",
    ]
    assert sel.area.label == "AR" and sel.area.slug == "state-ar"
    ok = area.resolve(con, area.Area("state", "OK"))
    assert ok.stations == ["USC00347862", "USC00347952", "USC00348416"]
    with pytest.raises(SystemExit):
        area.resolve(con, area.Area("state", "ZZ"))


def _load_daily(con, station_id: str, years, element: str = "TMAX") -> None:
    con.executemany(
        "INSERT INTO daily_obs VALUES (?, ?, ?, 20.0, 'degC', NULL, NULL)",
        [(station_id, date(y, 6, 1), element) for y in years],
    )


def test_loaded_years_counts_years_not_span(tmp_path, monkeypatch):
    """The inventory span counts 1900-1910 plus 2000-2026 as 127 years; this
    counts the years that exist. Nothing loaded means absent, not zero."""
    con = _loaded_store(tmp_path, monkeypatch)
    _load_daily(con, "USC00035508", [1892, 1893, 1994])  # 103-year span, 3 years
    _load_daily(con, "USC00035508", [1994], element="PRCP")  # same year, both elements
    _load_daily(con, "USC00347862", [1900, 1901], element="SNOW")  # not TMAX/PRCP
    assert area.loaded_years(con, ["USC00035508", "USC00347862", "USW00013964"]) == {
        "USC00035508": 3
    }
    assert area.loaded_years(con, []) == {}
    ids = ["USC00035508", "USC00347862"]
    assert area.span_only_stations(con, ids, min_years=30) == ["USC00035508"]
    assert area.span_only_stations(con, ids, min_years=3) == []


def test_resolve_records_stations_carried_on_span_alone(tmp_path, monkeypatch):
    """A station qualifies on last_year - first_year + 1, so one holding four
    years of a 82-year span is fetched and counted like any other. The roster
    still has to be built before anything is downloaded, so resolve keeps it
    and says so instead."""
    con = _loaded_store(tmp_path, monkeypatch)
    spec = area.parse_area(_ns(place="Van Buren, AR", radius="50mi"))
    assert area.resolve(con, spec).span_only == []  # nothing fetched yet
    _load_daily(con, "USC00035508", range(1892, 1897))  # 103-year span, 5 years
    _load_daily(con, "USC00347862", range(1893, 1953))  # 123-year span, 60 years
    sel = area.resolve(con, spec)
    assert sel.span_only == ["USC00035508"]
    assert "USC00035508" in sel.stations  # kept, not silently dropped
    note = next(n for n in sel.notes if "span alone" in n)
    assert "1 of 7 station(s)" in note and "USC00035508" in note
    assert area.resolve(con, spec, min_years=3).span_only == []
    # Same disclosure for the county and state kinds.
    assert area.resolve(con, area.Area("state", "AR")).span_only == ["USC00035508"]
    assert area.resolve(con, area.Area("county", "05033")).span_only == []


def test_resolve_before_fetch_explains(tmp_path, capsys):
    con = store.connect(tmp_path)
    with pytest.raises(SystemExit) as e:
        area.resolve(con, area.Area("place", "Van Buren, AR", 80.0))
    assert e.value.code == 2
    assert "wxledger fetch" in capsys.readouterr().err


@pytest.mark.skipif(not os.environ.get("WXLEDGER_NET"), reason="set WXLEDGER_NET=1 for live tests")
def test_live_reference_downloads(tmp_path):
    con = store.connect(tmp_path)
    area.ensure_gazetteer(con, tmp_path)
    area.ensure_station_index(con, tmp_path)
    sel = area.resolve(con, area.Area("place", "Van Buren, AR", 50 * area.KM_PER_MILE))
    assert {"USC00032580", "USW00013964"} <= set(sel.stations)
    assert "05033" in sel.counties
