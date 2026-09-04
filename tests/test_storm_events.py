"""Storm Events loader. Offline: fixtures are built in tmp_path and the
download functions are monkeypatched."""

from __future__ import annotations

import csv
import gzip
import os
import shutil
from datetime import datetime
from pathlib import Path

import pytest

from wxledger import store, storm_events

HEADER = (
    "BEGIN_YEARMONTH,BEGIN_DAY,BEGIN_TIME,END_YEARMONTH,END_DAY,END_TIME,EPISODE_ID,EVENT_ID,"
    "STATE,STATE_FIPS,YEAR,MONTH_NAME,EVENT_TYPE,CZ_TYPE,CZ_FIPS,CZ_NAME,WFO,BEGIN_DATE_TIME,"
    "CZ_TIMEZONE,END_DATE_TIME,INJURIES_DIRECT,INJURIES_INDIRECT,DEATHS_DIRECT,DEATHS_INDIRECT,"
    "DAMAGE_PROPERTY,DAMAGE_CROPS,SOURCE,MAGNITUDE,MAGNITUDE_TYPE,FLOOD_CAUSE,CATEGORY,"
    "TOR_F_SCALE,TOR_LENGTH,TOR_WIDTH,TOR_OTHER_WFO,TOR_OTHER_CZ_STATE,TOR_OTHER_CZ_FIPS,"
    "TOR_OTHER_CZ_NAME,BEGIN_RANGE,BEGIN_AZIMUTH,BEGIN_LOCATION,END_RANGE,END_AZIMUTH,"
    "END_LOCATION,BEGIN_LAT,BEGIN_LON,END_LAT,END_LON,EPISODE_NARRATIVE,EVENT_NARRATIVE,"
    "DATA_SOURCE"
).split(",")

TORNADO_1950 = {
    "BEGIN_YEARMONTH": "195004",
    "BEGIN_DAY": "28",
    "BEGIN_TIME": "1445",
    "END_YEARMONTH": "195004",
    "END_DAY": "28",
    "END_TIME": "1445",
    "EVENT_ID": "10096222",
    "STATE": "OKLAHOMA",
    "STATE_FIPS": "40",
    "YEAR": "1950",
    "MONTH_NAME": "April",
    "EVENT_TYPE": "Tornado",
    "CZ_TYPE": "C",
    "CZ_FIPS": "149",
    "CZ_NAME": "WASHITA",
    "BEGIN_DATE_TIME": "28-APR-50 14:45:00",
    "CZ_TIMEZONE": "CST",
    "END_DATE_TIME": "28-APR-50 14:45:00",
    "INJURIES_DIRECT": "0",
    "INJURIES_INDIRECT": "0",
    "DEATHS_DIRECT": "0",
    "DEATHS_INDIRECT": "0",
    "DAMAGE_PROPERTY": "250K",
    "DAMAGE_CROPS": "0",
    "MAGNITUDE": "0",
    "TOR_F_SCALE": "F3",
    "TOR_LENGTH": "3.4",
    "TOR_WIDTH": "400",
    "BEGIN_LAT": "35.12",
    "BEGIN_LON": "-99.2",
    "END_LAT": "35.17",
    "END_LON": "-99.2",
    "DATA_SOURCE": "PUB",
}
WINTER_STORM_2011 = {
    "BEGIN_YEARMONTH": "201102",
    "BEGIN_DAY": "1",
    "BEGIN_TIME": "0",
    "END_YEARMONTH": "201102",
    "END_DAY": "2",
    "END_TIME": "1200",
    "EPISODE_ID": "47000",
    "EVENT_ID": "280001",
    "STATE": "ARKANSAS",
    "STATE_FIPS": "5",
    "YEAR": "2011",
    "MONTH_NAME": "February",
    "EVENT_TYPE": "Winter Storm",
    "CZ_TYPE": "Z",
    "CZ_FIPS": "119",
    "CZ_NAME": "NORTHERN CRAWFORD",
    "WFO": "TSA",
    "BEGIN_DATE_TIME": "01-FEB-11 00:00:00",
    "CZ_TIMEZONE": "CST-6",
    "END_DATE_TIME": "02-FEB-11 12:00:00",
    "INJURIES_DIRECT": "0",
    "INJURIES_INDIRECT": "0",
    "DEATHS_DIRECT": "0",
    "DEATHS_INDIRECT": "0",
    "DAMAGE_PROPERTY": "0",
    "DAMAGE_CROPS": "0",
    "SOURCE": "Trained Spotter",
    "EPISODE_NARRATIVE": "A major winter storm.",
    "EVENT_NARRATIVE": "Up to 20 inches of snow.",
    "DATA_SOURCE": "CSV",
}
TSTM_WIND = {
    "BEGIN_YEARMONTH": "201105",
    "BEGIN_DAY": "24",
    "BEGIN_TIME": "905",
    "END_YEARMONTH": "201105",
    "END_DAY": "24",
    "END_TIME": "910",
    "EPISODE_ID": "47500",
    "EVENT_ID": "300001",
    "STATE": "ARKANSAS",
    "STATE_FIPS": "5",
    "YEAR": "2011",
    "MONTH_NAME": "May",
    "EVENT_TYPE": "Thunderstorm Wind",
    "CZ_TYPE": "C",
    "CZ_FIPS": "33",
    "CZ_NAME": "CRAWFORD",
    "WFO": "TSA",
    "BEGIN_DATE_TIME": "24-MAY-11 09:05:00",
    "CZ_TIMEZONE": "CST-6",
    "END_DATE_TIME": "24-MAY-11 09:10:00",
    "INJURIES_DIRECT": "1",
    "INJURIES_INDIRECT": "0",
    "DEATHS_DIRECT": "0",
    "DEATHS_INDIRECT": "0",
    "DAMAGE_PROPERTY": "1.5M",
    "DAMAGE_CROPS": "",
    "SOURCE": "Emergency Manager",
    "MAGNITUDE": "61",
    "MAGNITUDE_TYPE": "EG",
    "BEGIN_LOCATION": "VAN BUREN",
    "BEGIN_LAT": "35.45",
    "BEGIN_LON": "-94.35",
    "END_LAT": "35.45",
    "END_LON": "-94.35",
    "EVENT_NARRATIVE": 'Trees down, "several" on homes.\nOne injury.',
    "DATA_SOURCE": "CSV",
}
MARINE = {
    "BEGIN_YEARMONTH": "201105",
    "BEGIN_DAY": "25",
    "BEGIN_TIME": "2400",
    "END_YEARMONTH": "201105",
    "END_DAY": "25",
    "END_TIME": "2400",
    "EPISODE_ID": "47600",
    "EVENT_ID": "300002",
    "STATE": "GULF OF MEXICO",
    "STATE_FIPS": "75",
    "YEAR": "2011",
    "MONTH_NAME": "May",
    "EVENT_TYPE": "Marine Thunderstorm Wind",
    "CZ_TYPE": "M",
    "CZ_FIPS": "650",
    "CZ_NAME": "GALVESTON BAY",
    "WFO": "HGX",
    "CZ_TIMEZONE": "CST-6",
    "DAMAGE_PROPERTY": "K",
    "DAMAGE_CROPS": "",
    "MAGNITUDE": "40",
    "MAGNITUDE_TYPE": "MG",
    "DATA_SOURCE": "CSV",
}
ROWS = [TORNADO_1950, WINTER_STORM_2011, TSTM_WIND, MARINE]

# Newest edition (April 2026): Crawford is split into two zones. The duplicate
# AR119 line, the 3-digit FIPS and the short row are deliberate rejects.
ZONE_SNIPPET = "\r\n".join(
    [
        "NM|201|ABQ|Northwest Plateau|NM201|McKinley|35031|M|nw|36.4270|-108.4064",
        "AR|119|TSA|Northern Crawford|AR119|Crawford|05033|C|nw|35.6812|-94.2435",
        "AR|219|TSA|Southern Crawford|AR219|Crawford|05033|C|nw|35.4943|-94.2424",
        "AR|119|TSA|Northern Crawford|AR119|Crawford|05033|C|nw|35.6812|-94.2435",
        "XX|001|XXX|Placeholder|XX001|Nowhere|999|C|nw|0.0|0.0",
        "short|row",
        "",
    ]
)
# Older edition (March 2025): one zone per county, the numbering 1996-2025
# Storm Events rows carry. NM201 also appears with a different zone_name so
# the test can check that the newest edition wins on a shared key.
ZONE_SNIPPET_OLD = "\r\n".join(
    [
        "NM|201|ABQ|NW Plateau|NM201|McKinley|35031|M|nw|36.4270|-108.4064",
        "AR|019|TSA|Crawford|AR019|Crawford|05033|C|nw|35.5889|-94.2430",
        "",
    ]
)
ZONE_PAGE_HTML = (
    '<a href="/source/gis/Shapefiles/County/bp18mr25.dbx">Mar 2025</a>'
    '<a href="/source/gis/Shapefiles/County/bp16ap26.dbx">Apr 2026</a>'
    '<a href="/source/gis/Shapefiles/County/bp01my18.dbx">May 2018</a>'
)
ZONE_EDITIONS = {"bp16ap26.dbx": ZONE_SNIPPET, "bp18mr25.dbx": ZONE_SNIPPET_OLD}


def write_fixture(path: Path, rows=ROWS) -> Path:
    with gzip.open(path, "wt", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HEADER, quoting=csv.QUOTE_MINIMAL)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in HEADER})
    return path


def seed_geo(con) -> None:
    con.executemany(
        "INSERT OR REPLACE INTO counties VALUES (?, ?, ?, ?, ?, ?)",
        [
            ("05033", "AR", "Crawford County", 35.582959, -94.236193, 1541.74),
            ("40149", "OK", "Washita County", 35.29, -98.99, 2600.0),
        ],
    )
    con.execute(
        "INSERT OR REPLACE INTO zone_counties VALUES "
        "('AR', '119', 'TSA', 'Northern Crawford', '05033', 'Crawford')"
    )


def events_by_id(con) -> dict:
    cols = (
        "source_id, event_type, begin_ts, end_ts, state, state_fips, cz_type, cz_fips, "
        "damage_property, damage_crops, magnitude, tor_f_scale, injuries_direct, narrative, wfo"
    )
    out = {}
    for row in con.execute(f"SELECT {cols} FROM events").fetchall():
        out[row[0]] = dict(zip(cols.replace(" ", "").split(","), row, strict=True))
    return out


# ---------------------------------------------------------------------- damage


@pytest.mark.parametrize(
    ("text", "want"),
    [
        (None, None),
        ("", None),
        ("   ", None),
        ("0", 0.0),
        ("0.00K", 0.0),
        ("25K", 25000.0),
        ("25k", 25000.0),
        ("1.5M", 1.5e6),
        ("2B", 2e9),
        ("5H", 500.0),
        ("1500", 1500.0),
        ("$1,500", 1500.0),
        ("K", None),
        ("M", None),
        ("garbage", None),
        ("1.5.5K", None),
        ("-5K", None),
    ],
)
def test_parse_damage(text, want):
    assert storm_events.parse_damage(text) == want


def test_parse_damage_sql_matches_python(tmp_path):
    con = store.connect(tmp_path)
    storm_events.register_parse_damage(con)
    storm_events.register_parse_damage(con)  # second call is a no-op, not an error
    got = con.execute(
        "SELECT parse_damage('25K'), parse_damage(NULL), parse_damage(''), parse_damage('x')"
    ).fetchone()
    assert got == (25000.0, None, None, None)


# ----------------------------------------------------------------------- zones


def test_newest_zone_file_any_order():
    html = (
        '<a href="/source/gis/Shapefiles/County/bp18mr25.dbx">x</a>'
        '<a href="bp01my18.dbx">y</a> <a href="bp16ap26.dbx">z</a>'
    )
    assert storm_events.newest_zone_file(html) == "bp16ap26.dbx"
    reversed_html = "bp16ap26.dbx bp01my18.dbx bp18mr25.dbx"
    assert storm_events.newest_zone_file(reversed_html) == "bp16ap26.dbx"
    # Ordered by (yy, month, dd), not by day-of-month or page position.
    assert storm_events.newest_zone_file("bp01de25.dbx bp16ap26.dbx") == "bp16ap26.dbx"
    assert storm_events.newest_zone_file("bp16no25.dbx bp01de25.dbx") == "bp01de25.dbx"
    assert storm_events.newest_zone_file("bp09ja26.dbx bp30de25.dbx") == "bp09ja26.dbx"


def test_newest_zone_file_fallback_warns():
    with pytest.warns(UserWarning, match="falling back"):
        assert storm_events.newest_zone_file("<html>nothing here</html>") == "bp16ap26.dbx"


def test_zone_files_oldest_first_and_deduplicated():
    html = ZONE_PAGE_HTML + ' <a href="bp16ap26.dbx">again</a> bp99xx26.dbx'
    assert storm_events.zone_files(html) == ["bp01my18.dbx", "bp18mr25.dbx", "bp16ap26.dbx"]
    assert storm_events.zone_files("nothing") == []


def test_parse_listing_keeps_newest_cdate():
    html = (
        'href="StormEvents_details-ftp_v1.0_d2025_c20260501.csv.gz"'
        'href="StormEvents_details-ftp_v1.0_d2025_c20260819.csv.gz"'
        'href="StormEvents_details-ftp_v1.0_d1950_c20260323.csv.gz"'
        'href="StormEvents_fatalities-ftp_v1.0_d1950_c20260323.csv.gz"'
    )
    assert storm_events.parse_listing(html) == {
        1950: "StormEvents_details-ftp_v1.0_d1950_c20260323.csv.gz",
        2025: "StormEvents_details-ftp_v1.0_d2025_c20260819.csv.gz",
    }


def _patch_zone_download(monkeypatch, editions: dict[str, str], html=ZONE_PAGE_HTML) -> list[str]:
    """Serve each edition by name; a name not in `editions` fails like the
    dead 2018 link does. Bytes, not text: text mode on Windows would turn the
    CRLF fixture into CR CR LF."""
    calls: list[str] = []

    def fake_download(url, dest, *, client=None):
        calls.append(url.rsplit("/", 1)[1])
        name = url.rsplit("/", 1)[1]
        if name not in editions:
            raise OSError(f"404 {name}")
        Path(dest).write_bytes(editions[name].encode("utf-8"))

    monkeypatch.setattr(storm_events, "download_file", fake_download)
    monkeypatch.setattr(storm_events, "zone_page_html", lambda client=None: html)
    return calls


def _log_zone(con):
    return con.execute(
        "SELECT rows_loaded, rows_dropped, url, note FROM ingest_log "
        "WHERE source = 'nws' AND key = 'zone_counties'"
    ).fetchone()


def test_load_zone_file_rejects_and_cleans(tmp_path):
    con = store.connect(tmp_path)
    p = tmp_path / "x.dbx"
    # A doubled CR (what a CRLF file looks like after one more text-mode
    # write) must not leak a newline into the state key.
    p.write_bytes(ZONE_SNIPPET.replace("\r\n", "\r\r\n").encode("utf-8"))
    assert storm_events.load_zone_file(con, p) == (3, 2)
    assert con.execute("SELECT DISTINCT length(state) FROM zone_counties").fetchall() == [(2,)]
    # An HTML stub saved under a .dbx name loads nothing and rejects every line.
    stub = tmp_path / "stub.dbx"
    stub.write_bytes(b"<!DOCTYPE html>\n<html lang='en'>\n<body>Not Found</body>\n</html>\n")
    assert storm_events.load_zone_file(con, stub) == (0, 4)


def test_ensure_zone_counties(tmp_path, monkeypatch):
    calls = _patch_zone_download(monkeypatch, ZONE_EDITIONS)
    con = store.connect(tmp_path)
    with pytest.warns(UserWarning, match="skipping zone file bp01my18"):
        storm_events.ensure_zone_counties(con, tmp_path)
    # Newest first (it decides success), then the older editions in age order.
    assert calls == ["bp16ap26.dbx", "bp01my18.dbx", "bp18mr25.dbx"]
    assert (tmp_path / "raw" / "nws" / "bp16ap26.dbx").exists()
    assert (tmp_path / "raw" / "nws" / "bp18mr25.dbx").exists()
    rows = con.execute(
        "SELECT zone, county_fips, cwa, zone_name FROM zone_counties "
        "WHERE state = 'AR' ORDER BY zone"
    ).fetchall()
    # Legacy AR019 survives next to the 2026 split zones: all reach Crawford.
    assert rows == [
        ("019", "05033", "TSA", "Crawford"),
        ("119", "05033", "TSA", "Northern Crawford"),
        ("219", "05033", "TSA", "Southern Crawford"),
    ]
    # Shared key (NM, 201, 35031): the newest edition's name wins.
    assert con.execute(
        "SELECT zone_name FROM zone_counties WHERE state = 'NM' AND zone = '201'"
    ).fetchone() == ("Northwest Plateau",)
    assert con.execute("SELECT count(*) FROM zone_counties").fetchone()[0] == 4
    # 2 rows from the old edition + 3 distinct from the new; 2 rejects in the new.
    assert _log_zone(con) == (
        5,
        2,
        storm_events.ZONE_BASE + "bp16ap26.dbx",
        "files=bp18mr25.dbx,bp16ap26.dbx",
    )

    # Fresh cache and populated table: nothing fetched.
    storm_events.ensure_zone_counties(con, tmp_path)
    assert len(calls) == 3
    # force re-downloads every edition and stays idempotent.
    with pytest.warns(UserWarning, match="skipping zone file"):
        storm_events.ensure_zone_counties(con, tmp_path, force=True)
    assert len(calls) == 6
    assert con.execute("SELECT count(*) FROM zone_counties").fetchone()[0] == 4


def test_ensure_zone_counties_refreshes_stale_cache(tmp_path, monkeypatch):
    calls = _patch_zone_download(monkeypatch, ZONE_EDITIONS, html='<a href="bp16ap26.dbx">')
    con = store.connect(tmp_path)
    storm_events.ensure_zone_counties(con, tmp_path)
    assert calls == ["bp16ap26.dbx"]
    cached = tmp_path / "raw" / "nws" / "bp16ap26.dbx"
    old = store.utcnow().timestamp() - 91 * 86400
    os.utime(cached, (old, old))
    storm_events.ensure_zone_counties(con, tmp_path)
    assert calls == ["bp16ap26.dbx", "bp16ap26.dbx"]
    # Older editions are served from the cache on a refresh; the newest is refetched.
    monkeypatch.setattr(storm_events, "zone_page_html", lambda client=None: ZONE_PAGE_HTML)
    os.utime(cached, (old, old))
    with pytest.warns(UserWarning, match="skipping zone file bp01my18"):
        storm_events.ensure_zone_counties(con, tmp_path)
    assert calls[2:] == ["bp16ap26.dbx", "bp01my18.dbx", "bp18mr25.dbx"]
    os.utime(cached, (old, old))
    with pytest.warns(UserWarning, match="skipping zone file bp01my18"):
        storm_events.ensure_zone_counties(con, tmp_path)
    assert calls[5:] == ["bp16ap26.dbx", "bp01my18.dbx"]


def test_ensure_zone_counties_keeps_table_when_refresh_fails(tmp_path, monkeypatch):
    _patch_zone_download(monkeypatch, ZONE_EDITIONS, html='<a href="bp16ap26.dbx">')
    con = store.connect(tmp_path)
    storm_events.ensure_zone_counties(con, tmp_path)

    def boom(url, dest, *, client=None):
        raise OSError("network down")

    monkeypatch.setattr(storm_events, "download_file", boom)
    with pytest.warns(UserWarning, match="keeping cached table"):
        storm_events.ensure_zone_counties(con, tmp_path, force=True)
    assert con.execute("SELECT count(*) FROM zone_counties").fetchone()[0] == 3

    def no_page(client=None):
        raise OSError("page down")

    monkeypatch.setattr(storm_events, "zone_page_html", no_page)
    with pytest.warns(UserWarning, match="keeping cached table"):
        storm_events.ensure_zone_counties(con, tmp_path, force=True)

    # With an empty table the failure must surface.
    con2 = store.connect(tmp_path / "other")
    with pytest.raises(OSError, match="page down"):
        storm_events.ensure_zone_counties(con2, tmp_path / "other")


REAL_DBX = os.environ.get("WXLEDGER_ZONE_DBX")


@pytest.mark.skipif(not REAL_DBX, reason="set WXLEDGER_ZONE_DBX=<path to bpDDmmYY.dbx>")
def test_ensure_zone_counties_real_file(tmp_path, monkeypatch):
    src = tmp_path / "bp16ap26.dbx"
    shutil.copy(REAL_DBX, src)
    _patch_zone_download(
        monkeypatch, {"bp16ap26.dbx": src.read_text(encoding="utf-8")}, '<a href="bp16ap26.dbx">'
    )
    con = store.connect(tmp_path)
    storm_events.ensure_zone_counties(con, tmp_path)
    got = con.execute(
        "SELECT zone, county_fips FROM zone_counties WHERE state = 'AR' AND zone IN ('119', '219') "
        "ORDER BY zone"
    ).fetchall()
    assert got == [("119", "05033"), ("219", "05033")]
    assert con.execute("SELECT count(*) FROM zone_counties").fetchone()[0] > 4000


# ---------------------------------------------------------------------- states


def test_state_code_map_requires_gazetteer(tmp_path):
    con = store.connect(tmp_path)
    with pytest.raises(RuntimeError, match="ensure_gazetteer"):
        storm_events.state_code_map(con)
    seed_geo(con)
    assert storm_events.state_code_map(con) == {"05": "AR", "40": "OK"}


# ------------------------------------------------------------------------ load


def test_load_file(tmp_path):
    con = store.connect(tmp_path)
    seed_geo(con)
    gz = write_fixture(tmp_path / "StormEvents_details-ftp_v1.0_d2011_c20260323.csv.gz")

    assert storm_events.load_file(con, gz, state_fips=None) == (4, 3)
    ev = events_by_id(con)
    assert set(ev) == {"10096222", "280001", "300001", "300002"}

    tor = ev["10096222"]
    assert tor["begin_ts"] == datetime(1950, 4, 28, 14, 45)
    assert tor["end_ts"] == datetime(1950, 4, 28, 14, 45)
    assert (tor["state"], tor["state_fips"], tor["cz_type"], tor["cz_fips"]) == (
        "OK",
        "40",
        "C",
        "149",
    )
    assert tor["damage_property"] == 250000.0
    assert tor["damage_crops"] == 0.0
    assert tor["tor_f_scale"] == "F3"

    ws = ev["280001"]
    assert ws["begin_ts"] == datetime(2011, 2, 1, 0, 0)
    assert ws["end_ts"] == datetime(2011, 2, 2, 12, 0)
    assert (ws["state"], ws["state_fips"], ws["cz_type"], ws["cz_fips"]) == (
        "AR",
        "05",
        "Z",
        "119",
    )
    assert ws["wfo"] == "TSA"

    tw = ev["300001"]
    assert tw["begin_ts"] == datetime(2011, 5, 24, 9, 5)
    assert tw["damage_property"] == 1.5e6
    assert tw["damage_crops"] is None
    assert tw["magnitude"] == 61.0
    assert tw["injuries_direct"] == 1
    assert tw["narrative"] == 'Trees down, "several" on homes.\nOne injury.'

    mar = ev["300002"]
    assert mar["begin_ts"] == datetime(2011, 5, 25)  # 2400 is not a time: midnight of the date
    assert mar["state"] is None  # 75 is not a state in the gazetteer
    assert mar["damage_property"] is None  # bare 'K'

    ec = con.execute(
        "SELECT source_id, county_fips, via FROM event_counties ORDER BY source_id"
    ).fetchall()
    assert ec == [
        ("10096222", "40149", "county"),
        ("280001", "05033", "zone"),
        ("300001", "05033", "county"),
    ]
    assert con.execute("SELECT DISTINCT source FROM event_counties").fetchone() == (
        "ncei_storm_events",
    )

    # Idempotent reload.
    assert storm_events.load_file(con, gz, state_fips=None) == (4, 3)
    assert con.execute("SELECT count(*) FROM events").fetchone()[0] == 4
    assert con.execute("SELECT count(*) FROM event_counties").fetchone()[0] == 3
    # Temp tables are gone.
    names = {
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_type LIKE 'LOCAL%'"
        ).fetchall()
    }
    assert not names & {"se_raw", "se_states"}


def test_load_file_state_filter(tmp_path):
    con = store.connect(tmp_path)
    seed_geo(con)
    gz = write_fixture(tmp_path / "se.csv.gz")
    assert storm_events.load_file(con, gz, state_fips=["05"]) == (2, 2)
    ids = {r[0] for r in con.execute("SELECT source_id FROM events").fetchall()}
    assert ids == {"280001", "300001"}
    # Unpadded codes are accepted; an empty list loads nothing.
    assert storm_events.load_file(con, gz, state_fips=["5", "40"]) == (3, 3)
    assert storm_events.load_file(con, gz, state_fips=[]) == (0, 0)


def test_load_file_reissue_moves_county(tmp_path):
    """A re-issued year that moves an event must not leave the old county row."""
    con = store.connect(tmp_path)
    seed_geo(con)
    con.execute(
        "INSERT OR REPLACE INTO counties VALUES ('05131', 'AR', 'Sebastian County', 35.2, -94.3, 1)"
    )
    gz = write_fixture(tmp_path / "a.csv.gz", [TSTM_WIND])
    storm_events.load_file(con, gz, state_fips=None)
    moved = dict(TSTM_WIND, CZ_FIPS="131", CZ_NAME="SEBASTIAN")
    gz2 = write_fixture(tmp_path / "b.csv.gz", [moved])
    storm_events.load_file(con, gz2, state_fips=None)
    assert con.execute("SELECT county_fips FROM event_counties").fetchall() == [("05131",)]


# ----------------------------------------------------------------------- fetch


def _patch_year_download(monkeypatch, rows=ROWS) -> list[str]:
    calls: list[str] = []

    def fake_download(url, dest, *, client=None):
        calls.append(url)
        write_fixture(Path(dest), rows)

    monkeypatch.setattr(storm_events, "download_file", fake_download)
    return calls


def _log(con, year):
    return con.execute(
        "SELECT url, rows_loaded, note FROM ingest_log WHERE key = ?", [f"storm_events:{year}"]
    ).fetchone()


def test_fetch_year_skip_and_superset(tmp_path, monkeypatch):
    calls = _patch_year_download(monkeypatch)
    con = store.connect(tmp_path)
    seed_geo(con)
    fn = "StormEvents_details-ftp_v1.0_d2011_c20260323.csv.gz"

    r = storm_events.fetch_year(con, 2011, fn, tmp_path, state_fips=["05"])
    assert r == {
        "year": 2011,
        "filename": fn,
        "rows_loaded": 2,
        "rows_counties": 2,
        "rows_rejected": 0,
        "skipped": False,
    }
    assert _log(con, 2011) == (storm_events.BASE_URL + fn, 2, "states=05")
    assert storm_events.cache_path(tmp_path, fn).exists()

    # Same file, same states: skipped, nothing downloaded.
    r = storm_events.fetch_year(con, 2011, fn, tmp_path, state_fips=["05"])
    assert r["skipped"] is True and r["rows_loaded"] == 2
    assert len(calls) == 1

    # New state: reload the union from the cached file (no download).
    r = storm_events.fetch_year(con, 2011, fn, tmp_path, state_fips=["40"])
    assert (r["skipped"], r["rows_loaded"]) == (False, 3)
    assert _log(con, 2011)[2] == "states=05,40"
    assert len(calls) == 1
    # Subset of the union: skipped.
    assert storm_events.fetch_year(con, 2011, fn, tmp_path, state_fips=["40"])["skipped"]

    # All states: reload, note says ALL, and after that any subset is skipped.
    r = storm_events.fetch_year(con, 2011, fn, tmp_path, state_fips=None)
    assert (r["skipped"], r["rows_loaded"]) == (False, 4)
    assert _log(con, 2011)[2] == "states=ALL"
    assert storm_events.fetch_year(con, 2011, fn, tmp_path, state_fips=["05"])["skipped"]
    assert storm_events.fetch_year(con, 2011, fn, tmp_path, state_fips=None)["skipped"]

    # force: download again even though everything is covered.
    r = storm_events.fetch_year(con, 2011, fn, tmp_path, state_fips=["05"], force=True)
    assert r["skipped"] is False
    assert len(calls) == 2
    assert _log(con, 2011)[2] == "states=ALL"  # union is kept, never narrowed


def test_fetch_year_new_cdate_replaces_cache(tmp_path, monkeypatch):
    calls = _patch_year_download(monkeypatch)
    con = store.connect(tmp_path)
    seed_geo(con)
    old = "StormEvents_details-ftp_v1.0_d2011_c20260323.csv.gz"
    new = "StormEvents_details-ftp_v1.0_d2011_c20260901.csv.gz"
    storm_events.fetch_year(con, 2011, old, tmp_path, state_fips=["05"])
    r = storm_events.fetch_year(con, 2011, new, tmp_path, state_fips=["05"])
    assert r["skipped"] is False
    assert len(calls) == 2
    assert not storm_events.cache_path(tmp_path, old).exists()
    assert storm_events.cache_path(tmp_path, new).exists()
    assert _log(con, 2011)[0].endswith(new)
    assert con.execute("SELECT count(*) FROM events").fetchone()[0] == 2


def test_fetch_events(tmp_path, monkeypatch):
    calls = _patch_year_download(monkeypatch)
    con = store.connect(tmp_path)
    seed_geo(con)
    listing = {
        1950: "StormEvents_details-ftp_v1.0_d1950_c20260323.csv.gz",
        2011: "StormEvents_details-ftp_v1.0_d2011_c20260323.csv.gz",
    }
    monkeypatch.setattr(storm_events, "list_detail_files", lambda client=None: listing)

    out = storm_events.fetch_events(con, ["ar"], tmp_path)
    assert [r["year"] for r in out] == [1950, 2011]
    assert all(r["rows_loaded"] == 2 and not r["skipped"] for r in out)
    assert len(calls) == 2
    assert _log(con, 1950)[2] == "states=05"

    # A year the listing lacks and a year whose download fails both come back
    # as error dicts (with rows_loaded=0 so cli's print does not KeyError).
    def flaky(url, dest, *, client=None):
        if "d1950" in url:
            raise RuntimeError("503 from NCEI")
        write_fixture(Path(dest))

    monkeypatch.setattr(storm_events, "download_file", flaky)
    out = storm_events.fetch_events(con, None, tmp_path, years=[1950, 1999, 2011], force=True)
    assert out[0]["year"] == 1950 and "503" in out[0]["error"] and out[0]["rows_loaded"] == 0
    assert out[1] == {
        "year": 1999,
        "error": "not in listing",
        "rows_loaded": 0,
        "rows_counties": 0,
        "skipped": False,
    }
    assert out[2]["year"] == 2011 and out[2]["rows_loaded"] == 4
    assert _log(con, 2011)[2] == "states=ALL"

    with pytest.raises(ValueError, match="ZZ"):
        storm_events.fetch_events(con, ["AR", "ZZ"], tmp_path)


def test_download_file_streams_via_part(tmp_path, monkeypatch):
    import httpx

    def handler(request):
        return httpx.Response(200, content=b"hello" * 1000)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    dest = tmp_path / "sub" / "x.bin"
    storm_events.download_file("https://example.invalid/x.bin", dest, client=client)
    assert dest.read_bytes() == b"hello" * 1000
    assert not (tmp_path / "sub" / "x.bin.part").exists()

    def fail(request):
        return httpx.Response(404)

    bad = httpx.Client(transport=httpx.MockTransport(fail))
    with pytest.raises(httpx.HTTPStatusError):
        storm_events.download_file("https://example.invalid/y.bin", tmp_path / "y.bin", client=bad)
    assert not (tmp_path / "y.bin").exists()


def test_list_detail_files_uses_client(monkeypatch):
    import httpx

    def handler(request):
        assert str(request.url) == storm_events.BASE_URL
        return httpx.Response(
            200, text='<a href="StormEvents_details-ftp_v1.0_d1950_c20260323.csv.gz">x</a>'
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert storm_events.list_detail_files(client=client) == {
        1950: "StormEvents_details-ftp_v1.0_d1950_c20260323.csv.gz"
    }


@pytest.mark.skipif(not os.environ.get("WXLEDGER_NET"), reason="set WXLEDGER_NET=1 for live tests")
def test_live_listing_and_zone_page():
    listing = storm_events.list_detail_files()
    assert 1950 in listing and max(listing) >= 2025
    name = storm_events.newest_zone_file(storm_events.zone_page_html())
    assert storm_events.ZONE_FILE_RE.fullmatch(name)


def test_empty_state_list_is_rejected_before_any_download(tmp_path, monkeypatch):
    """An empty list is neither 'all' nor a filter. Left alone it downloaded
    every year, loaded nothing and logged 'states=' (unparseable), so the
    next run re-downloaded everything again."""
    calls = _patch_year_download(monkeypatch)
    con = store.connect(tmp_path)
    seed_geo(con)
    fn = "StormEvents_details-ftp_v1.0_d2011_c20260323.csv.gz"
    with pytest.raises(ValueError, match="non-empty"):
        storm_events.fetch_year(con, 2011, fn, tmp_path, state_fips=[])
    monkeypatch.setattr(storm_events, "list_detail_files", lambda client=None: {2011: fn})
    with pytest.raises(ValueError, match="non-empty"):
        storm_events.fetch_events(con, [], tmp_path)
    assert calls == []
    assert con.execute("SELECT count(*) FROM ingest_log").fetchone()[0] == 0


def test_load_file_calls_parse_damage_once_per_distinct_string(tmp_path, monkeypatch):
    """The UDF costs ~1.5 ms per call on this stack; row-wise evaluation made
    a nationwide year take minutes. It must run once per distinct string."""
    calls: list[str | None] = []
    real = storm_events.parse_damage

    def counting(text):
        calls.append(text)
        return real(text)

    # A fresh store has no UDF yet, so load_file registers the wrapper.
    monkeypatch.setattr(storm_events, "parse_damage", counting)
    con = store.connect(tmp_path)
    seed_geo(con)
    rows = [
        dict(TSTM_WIND, EVENT_ID=str(600000 + i), DAMAGE_PROPERTY=p, DAMAGE_CROPS=c)
        for i, (p, c) in enumerate([("25K", "0"), ("25K", "0"), ("25K", ""), ("1.5M", "25K")])
    ]
    gz = write_fixture(tmp_path / "dmg.csv.gz", rows)
    assert storm_events.load_file(con, gz, state_fips=None) == (4, 4)
    assert sorted(calls) == ["0", "1.5M", "25K"]
    got = con.execute(
        "SELECT source_id, damage_property, damage_crops FROM events ORDER BY source_id"
    ).fetchall()
    assert got == [
        ("600000", 25000.0, 0.0),
        ("600001", 25000.0, 0.0),
        ("600002", 25000.0, None),
        ("600003", 1.5e6, 25000.0),
    ]
    # Temp lookup is gone afterwards.
    assert (
        con.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_name = 'se_damage'"
        ).fetchone()[0]
        == 0
    )
