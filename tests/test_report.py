"""report.py: findings.md / findings.csv for one area, offline against a tmp store.

Evidence here is built by hand to the keys the renderers read; the detectors
are tested in their own files. What matters here is that each detector's rows
collapse into the right tables, that names resolve, and that nothing crashes
on a shape the renderer did not expect."""

from __future__ import annotations

import csv
from datetime import date
from types import SimpleNamespace

import duckdb

from wxledger import store
from wxledger.findings import Finding, write_findings
from wxledger.report import (
    CSV_COLUMNS,
    MONTHS,
    fmt_effect,
    fmt_effect_row,
    fmt_q,
    fmt_return_period,
    load_coverage,
    load_findings,
    method_text,
    render_evidence,
    render_markdown,
    write_report,
)

AREA = SimpleNamespace(label="Van Buren, AR (50 mi)", slug="van-buren-ar-50mi")
OTHER = SimpleNamespace(label="Tulsa, OK (50 mi)", slug="tulsa-ok-50mi")
AIRPORT, OZARK, COUNTY = "USW00013964", "USC00035508", "05033"
METHODS = {
    "records": "RECORDS-METHOD once.",
    "anomaly": "ANOMALY-METHOD once.",
    "seasonality": "SEASONALITY-METHOD once.",
    "trend": "TREND-METHOD once.",
}
TITLE_OTHER = "Other area finding that must not appear"
BASELINE = "counties within 200 km, AR"


def _con(tmp_path):
    con = store.connect(tmp_path / "data")
    con.execute(
        "INSERT INTO stations VALUES (?, 35.33, -94.36, 141.0, 'AR', 'FT SMITH RGNL AP', "
        "NULL, NULL, NULL)",
        [AIRPORT],
    )
    con.execute(
        "INSERT INTO stations VALUES (?, 35.49, -93.83, 120.0, 'AR', 'OZARK', NULL, NULL, NULL)",
        [OZARK],
    )
    con.execute(
        "INSERT INTO counties VALUES (?, 'AR', 'Crawford County', 35.59, -94.24, 1540.0)", [COUNTY]
    )
    return con


def _f(detector, subject, title, **kw):
    return Finding(detector=detector, area=AREA.label, subject=subject, title=title, **kw)


def _months(*counts):
    return dict(zip(MONTHS, counts, strict=True))


def records_findings():
    regional = _f(
        "records",
        AREA.label,
        "Record highs outnumber record lows 587 to 265 across 20 open stations in 2017 to 2026",
        detail="Pooled over the open, untagged stations.",
        effect_size=2.2,
        p_value=1e-7,
        q_value=1e-6,
        n_tests=12,
        evidence={
            "highs": 587,
            "lows": 265,
            "window_years": [2017, 2026],
            "by_season": {
                "SON": {"highs": 107, "lows": 55},
                "DJF": {"highs": 240, "lows": 60},
                "MAM": {"highs": 150, "lows": 70},
                "JJA": {"highs": 90, "lows": 80},
            },
            "excluded": [{"station_id": OZARK, "reason": "closed 1994"}],
        },
    )
    airport = _f(
        "records",
        AIRPORT,
        "Record highs outnumber record lows 69 to 13 in 2017 to 2026",
        effect_size=5.3,
        p_value=1e-4,
        q_value=4e-4,
        n_tests=12,
        begin_date=date(2017, 1, 1),
        end_date=date(2026, 8, 31),
        evidence={
            "highs": 69,
            "lows": 13,
            "episodes": {"highs": 41, "lows": 9},
            "window_years": [2017, 2026],
        },
    )
    ozark = _f(
        "records",
        OZARK,
        "Record lows outnumber record highs 101 to 6 in 1985 to 1994",
        effect_size=0.06,
        p_value=1e-9,
        q_value=1e-8,
        n_tests=12,
        holdout="station-break",
        evidence={
            "highs": 6,
            "lows": 101,
            "episodes_high": 5,
            "episodes_low": 60,
            "window_years": [1985, 1994],
        },
    )
    dec_a = _f(
        "records",
        AIRPORT,
        "Record ratio by decade",
        evidence={
            "by_decade": [
                {"decade": 1950, "highs": 40, "lows": 55},
                {"decade": 2020, "highs": 30, "lows": 4},
            ]
        },
    )
    dec_o = _f(
        "records",
        OZARK,
        "Record ratio by decade",
        evidence={
            "by_decade": [
                {"decade": 1950, "highs": 12, "lows": 14},
                {"decade": 1980, "highs": 6, "lows": 101},
            ]
        },
    )
    mar_a = _f(
        "records",
        AIRPORT,
        "Largest record margins in 2017 to 2026",
        evidence={
            "records": [
                {
                    "date": "2021-02-16",
                    "element": "TMIN",
                    "kind": "low",
                    "value": -22.1,
                    "previous_record": -10.0,
                    "previous_year": 2007,
                    "margin": 12.1,
                },
                {
                    "date": "2024-02-26",
                    "element": "TMAX",
                    "kind": "high",
                    "value": 28.9,
                    "previous_record": 26.1,
                    "previous_year": 2017,
                    "margin": 2.8,
                },
            ]
        },
    )
    mar_o = _f(
        "records",
        OZARK,
        "Largest record margins in 1985 to 1994",
        evidence={
            "records": [
                {
                    "date": "1989-12-23",
                    "element": "TMIN",
                    "kind": "low",
                    "value": -24.4,
                    "previous_record": -17.8,
                    "previous_year": 1963,
                    "margin": 6.6,
                }
            ]
        },
    )
    return [regional, airport, ozark, dec_a, dec_o, mar_a, mar_o]


def anomaly_findings():
    coverage = _f(
        "anomaly",
        AIRPORT,
        "Data coverage",
        evidence={
            "elements": {
                "PRCP": {
                    "first_date": "1945-09-27",
                    "last_date": "2026-08-31",
                    "days": 29500,
                    "complete_years": 79,
                },
                "TMAX": {
                    "first_date": "1945-09-27",
                    "last_date": "2026-08-31",
                    "days": 29400,
                    "complete_years": 79,
                },
            },
            "screened_out": [
                {
                    "date": "1948-07-04",
                    "element": "TMIN",
                    "value": 33.9,
                    "neighbour_min": 21.1,
                    "neighbour_max": 26.1,
                    "gap": 7.8,
                },
                {
                    # below every neighbour: the detector's gap is a magnitude
                    # in the direction it screened, so it arrives positive too
                    "date": "1955-01-20",
                    "element": "TMIN",
                    "value": -20.0,
                    "neighbour_min": -12.2,
                    "neighbour_max": -9.4,
                    "gap": 7.8,
                },
            ],
        },
    )
    warm = _f(
        "anomaly",
        AIRPORT,
        "Most extreme warm days (TMAX)",
        return_period_years=79.0,
        begin_date=date(2011, 8, 3),
        end_date=date(2011, 8, 3),
        evidence={
            "element": "TMAX",
            "k_days": 1,
            "direction": "high",
            "years_in_pool": 79,
            "events": [
                {
                    "begin_date": "2011-08-03",
                    "end_date": "2011-08-03",
                    "value": 46.1,
                    "climatology_mean": 34.36,
                    "anomaly": 11.7,
                    "z": 3.3,
                    "return_period_years": 79.0,
                    "years_in_pool": 79,
                }
            ],
            "absolute": [
                {"kind": "highest TMAX", "date": "2011-08-03", "value": 46.1},
                {"kind": "lowest TMAX", "date": "1989-12-23", "value": -14.4},
            ],
        },
    )
    wet7 = _f(
        "anomaly",
        AIRPORT,
        "Wettest 7-day windows (PRCP)",
        return_period_years=81.0,
        evidence={
            "element": "PRCP",
            "k_days": 7,
            "direction": "high",
            "years_in_pool": 81,
            "events": [
                {
                    "begin_date": "2022-06-04",
                    "end_date": "2022-06-10",
                    # the DAILY MEAN over the window; the week's total was 278 mm
                    "value": 39.73,
                    "climatology_mean": 3.75,
                    "anomaly": 36.0,
                    "ratio": 10.58,
                    "window_total_mm": 278.1,
                    "return_period_years": 81.0,
                    "years_in_pool": 81,
                }
            ],
        },
    )
    cold7 = _f(
        "anomaly",
        AIRPORT,
        "Most extreme cold 7-day spells (TMAX)",
        return_period_years=40.0,
        evidence={
            "element": "TMAX",
            "k_days": 7,
            "direction": "low",
            "years_in_pool": 80,
            "events": [
                {
                    "begin_date": "1983-12-19",
                    "end_date": "1983-12-25",
                    "value": -8.2,
                    "climatology_mean": 10.6,
                    "anomaly": -18.9,
                    "z": -4.2,
                    "return_period_years": 40.0,
                    "years_in_pool": 80,
                    "regime": "pre-1994 site",
                }
            ],
            "absolute": [{"kind": "ignored: k=7", "date": "1983-12-19", "value": -8.2}],
        },
    )
    wet = _f(
        "anomaly",
        AIRPORT,
        "Wettest days (PRCP)",
        return_period_years=82.0,
        evidence={
            "element": "PRCP",
            "k_days": 1,
            "direction": "high",
            "years_in_pool": 82,
            "events": [
                {
                    "begin_date": "2015-12-27",
                    "end_date": "2015-12-27",
                    "value": 143.0,
                    "climatology_mean": 2.27,
                    "anomaly": 140.7,
                    "ratio": 63.0,
                    "return_period_years": 82.0,
                    "years_in_pool": 82,
                }
            ],
            "absolute": [{"kind": "wettest day", "date": "1973-11-24", "value": 172.97}],
        },
    )
    return [coverage, warm, cold7, wet, wet7]


def seasonality_findings():
    calendar = _f(
        "seasonality",
        COUNTY,
        "Crawford, AR: event calendar",
        evidence={
            "county_fips": COUNTY,
            "county_name": "Crawford",
            "state": "AR",
            "calendar": {
                "Tornado": _months(1, 0, 3, 11, 13, 2, 0, 0, 0, 2, 2, 1),
                "Hail": _months(2, 11, 59, 76, 40, 11, 8, 5, 11, 3, 8, 5),
            },
            "counts": {"Hail": 239, "Tornado": 35},
        },
    )
    hail = _f(
        "seasonality",
        COUNTY,
        "Hail in Crawford, AR peaks 7 days earlier than its neighbours",
        detail="HAIL-DETAIL: county sample 137 days.",
        effect_size=0.094,
        p_value=0.002,
        q_value=0.06,
        n_tests=40,
        holdout="confirmed",
        evidence={
            "event_type": "Hail",
            "county_n": 137,
            "baseline_n": 2100,
            "baseline_rule": BASELINE,
            "peak_county": "May 12",
            "peak_baseline": "May 19",
            "peak_shift_days": -7,
            "displaced_pct": 9.4,
            "kde_county": [0.1] * 5,
            "kde_baseline": [0.1] * 5,
        },
    )
    wind = _f(
        "seasonality",
        COUNTY,
        "Thunderstorm Wind in Crawford, AR peaks 3 days later than its neighbours",
        detail="WIND-DETAIL must not print: q above 0.1.",
        effect_size=0.041,
        p_value=0.2,
        q_value=0.4,
        n_tests=40,
        holdout="unconfirmed",
        evidence={
            "event_type": "Thunderstorm Wind",
            "county_n": 259,
            "baseline_n": 3300,
            "baseline_rule": BASELINE,
            "peak_county": "May 26",
            "peak_baseline": "May 23",
            "peak_shift_days": 3,
            "displaced_pct": 4.1,
        },
    )
    return [calendar, hail, wind]


def trend_findings():
    regional = _f(
        "trend",
        AREA.label,
        "Annual precipitation is 19 percent higher since 1990",
        effect_size=45.2,
        p_value=0.003,
        q_value=0.009,
        n_tests=6,
        holdout="confirmed",
        evidence={
            "series": "annual precipitation",
            "unit": "mm",
            "slope_per_decade": 45.2,
            "change": 194.0,
            "change_pct": 18.8,
            "mk_p": 0.003,
            "stations_agree": 4,
            "stations_total": 5,
        },
    )
    prcp = _f(
        "trend",
        AIRPORT,
        "Annual precipitation at the airport",
        effect_size=41.0,
        p_value=0.01,
        q_value=0.02,
        n_tests=6,
        evidence={
            "series": "annual precipitation",
            "unit": "mm",
            "slope_per_decade": 41.0,
            "mk_p": 0.01,
            "break_year": 1990,
        },
    )
    temp = _f(
        "trend",
        AIRPORT,
        "Mean temperature at the airport",
        effect_size=0.12,
        p_value=0.3,
        q_value=0.4,
        n_tests=6,
        evidence={
            "series": "mean temperature",
            "unit": "degC",
            "slope_per_decade": 0.12,
            "mk_p": 0.3,
        },
    )
    return [regional, prcp, temp]


def _seed(con) -> None:
    for det, items in (
        ("records", records_findings()),
        ("anomaly", anomaly_findings()),
        ("seasonality", seasonality_findings()),
        ("trend", trend_findings()),
    ):
        write_findings(con, items, detector=det, area=AREA.label)
    other = Finding(detector="records", area=OTHER.label, subject="USW00013968", title=TITLE_OTHER)
    write_findings(con, [other], detector="records", area=OTHER.label)


def _md(con, **kw) -> str:
    return render_markdown(load_findings(con, AREA.label), label=AREA.label, methods=METHODS, **kw)


def _section(md: str, name: str) -> str:
    start = md.index(f"\n## {name}\n")
    nxt = md.find("\n## ", start + 1)
    return md[start : nxt if nxt > 0 else len(md)]


# --------------------------------------------------------------------------- files


def test_write_report_writes_both_files_for_the_area_only(tmp_path):
    con = _con(tmp_path)
    _seed(con)
    paths = write_report(con, AREA, out_root=tmp_path / "out")
    assert [p.name for p in paths] == ["findings.md", "findings.csv"]
    assert all(p.exists() for p in paths)
    assert paths[0].parent == tmp_path / "out" / AREA.slug

    raw = paths[0].read_bytes()
    assert b"\r\n" not in raw  # LF on every platform, like the CSV DuckDB writes beside it
    md = raw.decode("utf-8")
    assert md.startswith(f"# {AREA.label}\n")
    assert "18 findings, 8 tested (with q), 10 descriptive; 2 stations, 1 county" in md
    assert TITLE_OTHER not in md
    assert "Tulsa" not in md

    # the COPY helper view must not leak into the ledger
    n = con.execute("SELECT count(*) FROM duckdb_views() WHERE view_name LIKE 'wx_report%'")
    assert n.fetchone()[0] == 0


def test_csv_has_subject_name_and_the_stable_columns(tmp_path):
    con = _con(tmp_path)
    _seed(con)
    _, csv_path = write_report(con, AREA, out_root=tmp_path / "out")
    with csv_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        assert reader.fieldnames == list(CSV_COLUMNS)
    assert "subject_name" in CSV_COLUMNS
    assert len(rows) == 18
    names = {(r["subject"], r["subject_name"]) for r in rows}
    assert (AIRPORT, "FT SMITH RGNL AP") in names
    assert (OZARK, "OZARK") in names
    assert (COUNTY, "Crawford County, AR") in names
    assert (AREA.label, "area") in names
    # tested first, smallest q first
    assert rows[0]["subject"] == OZARK
    assert float(rows[0]["q_value"]) == 1e-8
    assert rows[-1]["q_value"] == ""


def test_empty_area_still_writes_both_files(tmp_path):
    con = store.connect(tmp_path / "data")
    paths = write_report(con, AREA, out_root=tmp_path / "out")
    assert all(p.exists() for p in paths)
    md = paths[0].read_text(encoding="utf-8")
    assert "0 findings, 0 tested (with q), 0 descriptive; 0 stations, 0 counties" in md
    assert "No findings recorded" in md
    assert "## How to read" in md
    lines = paths[1].read_text(encoding="utf-8").splitlines()
    assert lines == [",".join(CSV_COLUMNS)]


# --------------------------------------------------------------------------- head, summary


def test_summary_lists_tested_rows_only_with_names(tmp_path):
    con = _con(tmp_path)
    _seed(con)
    md = _md(con)
    assert "records 12, seasonality 40, trend 6" in _section(md, "How to read")
    summary = _section(md, "Summary")
    # the |---|---| rule does not start with "| ", so the body is everything but the header
    lines = [ln for ln in summary.splitlines() if ln.startswith("| ")]
    assert lines[0] == "| Detector | Where | Finding | q | Effect | Holdout |"  # no Status column
    body = lines[1:]
    assert len(body) == 8
    assert body[0].startswith(f"| records | {OZARK} OZARK | Record lows outnumber")
    assert "| records | area | Record highs outnumber record lows 587" in summary
    assert f"| records | {AIRPORT} FT SMITH RGNL AP |" in summary
    assert f"| seasonality | {COUNTY} Crawford County, AR |" in summary
    assert "| trend | area |" in summary
    for descriptive in ("Record ratio by decade", "Data coverage", "event calendar", "Wettest"):
        assert descriptive not in summary


def test_summary_status_column_only_when_a_row_was_reviewed():
    base = {
        "detector": "records",
        "area": "L",
        "subject": "S",
        "title": "t",
        "p_value": 0.01,
        "q_value": 0.02,
        "evidence": {"highs": 1, "lows": 2},
    }
    md = render_markdown([base], methods={"records": ""})
    assert "| Detector | Where | Finding | q | Effect | Holdout |\n" in md
    md = render_markdown([{**base, "status": "rejected"}], methods={"records": ""})
    assert "| Detector | Where | Finding | q | Effect | Holdout | Status |" in md
    assert "| rejected |" in md


def test_effect_column_formats_per_detector(tmp_path):
    con = _con(tmp_path)
    _seed(con)
    summary = _section(_md(con), "Summary")
    assert "| 69:13 |" in summary and "| 6:101 |" in summary and "| 587:265 |" in summary
    assert "| 9% displaced, peak -7 d |" in summary
    assert "| 4% displaced, peak +3 d |" in summary
    assert "| +45 mm/decade (+19%) |" in summary
    assert "| +41 mm/decade |" in summary
    assert "| +0.12 degC/decade |" in summary
    # the helper alone: each detector's shape, a fraction scaled to percent, the fallback
    assert fmt_effect_row({"detector": "records", "evidence": {"highs": 3, "lows": 0}}) == "3:0"
    assert fmt_effect_row({"detector": "records", "evidence": None, "effect_size": 1.234}) == "1.23"
    assert fmt_effect_row({"detector": "seasonality", "evidence": {"tv": 0.094}}) == "9% displaced"
    trend_pct = {"detector": "trend", "evidence": {"pct_per_decade": 3.7}}
    assert fmt_effect_row(trend_pct) == "+3.7%/decade"
    assert fmt_effect_row({"detector": "anomaly", "evidence": {"events": []}}) == ""


# --------------------------------------------------------------------------- per detector


def test_records_regional_paragraph_and_area_tables(tmp_path):
    con = _con(tmp_path)
    _seed(con)
    sec = _section(_md(con), "records")
    assert sec.count(METHODS["records"]) == 1
    assert sec.count("### ") == 4  # Regional, Per station, Record ratio by decade, Largest margins

    assert "### Regional" in sec
    assert "Pooled over the open, untagged stations." in sec
    heads = ("| DJF ", "| MAM ", "| JJA ", "| SON ", "| All ")
    season = [ln for ln in sec.splitlines() if ln[:6] in heads]
    assert season == [
        "| DJF | 240 | 60 |",
        "| MAM | 150 | 70 |",
        "| JJA | 90 | 80 |",
        "| SON | 107 | 55 |",
        "| All | 587 | 265 |",
    ]
    assert f"Excluded (1). closed 1994 (1): {OZARK}." in sec

    # per station: one row each, tested by q; episodes read from either shape
    assert "| Station | Name | Window | H days | L days | Episodes H:L | q | Holdout |" in sec
    ozark = f"| {OZARK} | OZARK | 1985-1994 | 6 | 101 | 5:60 | <0.001 | station-break |"
    airport = f"| {AIRPORT} | FT SMITH RGNL AP | 2017-2026 | 69 | 13 | 41:9 | <0.001 | n/a |"
    assert ozark in sec and airport in sec
    assert sec.index(ozark) < sec.index(airport)
    assert "Record highs outnumber record lows 69 to 13" not in sec  # no per-finding headings

    # decades: one wide table, stations as rows, decades as columns, H:L cells
    assert "| Station | Name | 1950s | 1980s | 2020s |" in sec
    assert f"| {AIRPORT} | FT SMITH RGNL AP | 40:55 |  | 30:4 |" in sec
    assert f"| {OZARK} | OZARK | 12:14 | 6:101 |  |" in sec

    # margins: merged across stations, one block per element (TMAX before TMIN,
    # largest first inside each), with the station name
    margins = [ln for ln in sec.splitlines() if "| TMIN | low |" in ln or "| TMAX | high |" in ln]
    assert [ln.split(" | ")[-1].rstrip(" |") for ln in margins] == ["2.8", "12.1", "6.6"]
    assert margins[1].startswith(f"| {AIRPORT} | FT SMITH RGNL AP | 2021-02-16 |")


def test_anomaly_rows_collapse_into_one_block_per_station(tmp_path):
    con = _con(tmp_path)
    _seed(con)
    breaks = {
        AIRPORT: [
            {"element": "TMAX", "break_year": 1994, "shift": 1.3, "kind": "step"},
            {"element": "TMAX", "break_year": 2010, "shift": -0.9, "kind": "drift"},
        ]
    }
    sec = _section(_md(con, breaks=breaks), "anomaly")
    assert sec.count(METHODS["anomaly"]) == 1
    assert sec.count(f"### {AIRPORT} FT SMITH RGNL AP") == 1
    assert sec.count("| What | Date(s) |") == 1  # one table for all the station's findings
    assert "Most extreme warm days (TMAX)" not in sec  # titles are not repeated as headings

    # coverage: one line per element in TMAX/TMIN/PRCP order, breaks from the store
    tmax = (
        "- TMAX: 1945-09-27 to 2026-08-31, 79 complete years; "
        "breaks 1994 (+1.3), 2010 (-0.9, drift)"
    )
    assert tmax in sec
    assert "- PRCP: 1945-09-27 to 2026-08-31, 79 complete years" in sec
    assert sec.index("- TMAX:") < sec.index("- PRCP:")

    # one row per finding: what, lead dates, value, climatology, anomaly, z or ratio, rp/Y, regime
    assert "| TMAX 1d high | 2011-08-03 | 46.1 C | 34.4 | +11.7 | 3.3 | 79/79 |  |" in sec
    cold = (
        "| TMAX 7d low | 1983-12-19 to 1983-12-25 | -8.2 C | 10.6 | -18.9 | -4.2 | 40/80 | "
        "pre-1994 site |"
    )
    assert cold in sec
    assert "| PRCP 1d high | 2015-12-27 | 143.0 mm | 2.3 | +140.7 | 63.0x | 82/82 |  |" in sec
    # a multi-day PRCP value is the DAILY MEAN of the window, not its total:
    # labelling 39.7 'mm' understates a 278 mm week sevenfold
    wet7 = (
        "| PRCP 7d high | 2022-06-04 to 2022-06-10 | 39.7 mm/day | 3.8 | +36.0 | 10.6x | 81/81 |  |"
    )
    assert wet7 in sec

    # the neighbour screen is gathered once, above the station blocks
    assert sec.index("### Screened out") < sec.index(f"### {AIRPORT}")
    assert f"| {AIRPORT} | 1948-07-04 | TMIN | 33.9 | 21.1 | 26.1 | +7.8 |" in sec
    # a value below every neighbour is signed the way the reader reads it
    assert f"| {AIRPORT} | 1955-01-20 | TMIN | -20.0 | -12.2 | -9.4 | -7.8 |" in sec

    # absolute extremes come from the k=1 findings only
    assert "**Absolute extremes**" in sec
    assert "| wettest day | 1973-11-24 | 173.0 mm |" in sec
    assert "| lowest TMAX | 1989-12-23 | -14.4 C |" in sec
    assert "ignored: k=7" not in sec
    block = sec[sec.index(f"### {AIRPORT}") :]
    assert block.count("\n") <= 30


def test_seasonality_calendar_months_as_columns_and_tested_table(tmp_path):
    con = _con(tmp_path)
    _seed(con)
    sec = _section(_md(con), "seasonality")
    assert sec.count(METHODS["seasonality"]) == 1
    assert f"### Crawford County, AR ({COUNTY})" in sec
    header = "| Type | " + " | ".join(MONTHS) + " | Days |"
    assert header in sec
    assert "| Hail | 2 | 11 | 59 | 76 | 40 | 11 | 8 | 5 | 11 | 3 | 8 | 5 | 239 |" in sec
    assert "| Tornado | 1 | 0 | 3 | 11 | 13 | 2 | 0 | 0 | 0 | 2 | 2 | 1 | 35 |" in sec
    assert "**Tested**" in sec
    hail = f"| Hail | 137 | 2100 | {BASELINE} | May 12 | May 19 | -7 | 9 | 0.06 | confirmed |"
    wind = (
        f"| Thunderstorm Wind | 259 | 3300 | {BASELINE} | May 26 | May 23 | +3 | 4 | 0.4 | "
        "unconfirmed |"
    )
    assert hail in sec and wind in sec
    assert sec.index(hail) < sec.index(wind)
    assert "HAIL-DETAIL" in sec  # q 0.06 < 0.1 prints the detail paragraph
    assert "WIND-DETAIL" not in sec
    assert "kde_county" not in sec
    assert "0.1, 0.1" not in sec


def test_trend_regional_and_per_station_tables(tmp_path):
    con = _con(tmp_path)
    _seed(con)
    sec = _section(_md(con), "trend")
    assert sec.count(METHODS["trend"]) == 1
    assert (
        "| Series | Change | Per decade | p | q | Composite | Stations agree | Windows agree "
        "| Median station | Coherent | Holdout |" in sec
    )
    row = (
        "| annual precipitation | +194 mm (+19%) | +45 mm/decade | 0.003 | 0.009 |  | 4/5 |  "
        "|  |  | confirmed |"
    )
    assert row in sec
    header = (
        "| Station | Name | annual precipitation (mm/decade) | mean temperature (degC/decade) |"
    )
    assert header in sec
    assert f"| {AIRPORT} | FT SMITH RGNL AP | +41†‡ | +0.12 |" in sec
    assert "† Mann-Kendall p < 0.05" in sec


# ------------------------------------- what a number needs beside it to be read
#
# Each of these pins one thing the audit found the report dropping or merging:
# a caveat that stayed in one table, a zero that meant three different things,
# a sort that let one element fill every row, four evidence keys the trend
# METHOD promises and the table never printed, and the detail paragraph that
# reached neither file.


def _records_station(subject, name, title, **kw):
    ev = {"name": name, "highs": 77, "lows": 22, "window_years": [2017, 2026]}
    ev.update(kw.pop("evidence", {}))
    return {
        "detector": "records",
        "area": "L",
        "subject": subject,
        "subject_name": name,
        "title": title,
        "p_value": 1e-4,
        "q_value": 8e-4,
        "evidence": ev,
        **kw,
    }


def test_summary_carries_the_evaluable_caveat_the_station_table_carries():
    """A record count over a window most of which could not set a record is a
    number without its denominator, and the summary is where it is read."""
    row = _records_station(
        "USR0000OWIC",
        "WICHITA OKLAHOMA",
        "Record highs outnumber record lows 77 to 22 in 2017 to 2026",
        evidence={"evaluable_years": {"TMAX": [2022, 2026], "TMIN": [2022, 2026]}},
    )
    md = render_markdown([row], label="L", methods={"records": ""})
    summary = _section(md, "Summary")
    assert "77 to 22 in 2017 to 2026 (eval 2022-2026) |" in summary
    # and the per-station table still carries it in the window cell
    assert "| 2017-2026 (eval 2022-2026) |" in _section(md, "records")


def test_summary_leaves_a_fully_evaluable_window_alone():
    row = _records_station(
        "USW00013964",
        "FT SMITH RGNL AP",
        "Record highs outnumber record lows 77 to 22 in 2017 to 2026",
        evidence={"evaluable_years": {"TMAX": [2017, 2026], "TMIN": [2017, 2026]}},
    )
    summary = _section(render_markdown([row], label="L", methods={"records": ""}), "Summary")
    assert "(eval" not in summary


def _decade_rows():
    # OWIC's record starts in 1992, so with a 30-year rule nothing before 2022
    # can be a record: three decades of 0:0 that were never in the running.
    owic = {
        "detector": "records",
        "area": "L",
        "subject": "USR0000OWIC",
        "subject_name": "WICHITA OKLAHOMA",
        "title": "Record ratio by decade",
        "evidence": {
            "name": "WICHITA OKLAHOMA",
            "by_decade": [
                {"decade": 1990, "highs": 0, "lows": 0},
                {"decade": 2000, "highs": 0, "lows": 0},
                {"decade": 2010, "highs": 0, "lows": 0},
                {"decade": 2020, "highs": 77, "lows": 22},
            ],
        },
    }
    # Wister observed nothing at all in the 1990s and 2000s, and its 1940s and
    # 1950s are inside its first thirty years: same 0:0, three different causes
    wister = {
        "detector": "records",
        "area": "L",
        "subject": "USC00349724",
        "subject_name": "WISTER 3S",
        "title": "Record ratio by decade",
        "evidence": {
            "name": "WISTER 3S",
            "by_decade": [
                {"decade": 1940, "highs": 0, "lows": 0},
                {"decade": 1950, "highs": 0, "lows": 0},
                {"decade": 1990, "highs": 0, "lows": 0},
                {"decade": 2000, "highs": 0, "lows": 0},
                {"decade": 2010, "highs": 4, "lows": 24},
                {"decade": 2020, "highs": 0, "lows": 0},
            ],
        },
    }
    rule = _records_station(
        "USR0000OWIC",
        "WICHITA OKLAHOMA",
        "Record highs outnumber record lows 77 to 22 in 2017 to 2026",
        evidence={"min_years_per_date": 30},
    )
    return [owic, wister, rule]


def _decade_table(md: str) -> str:
    sec = _section(md, "records")
    start = sec.index("### Record ratio by decade")
    nxt = sec.find("\n### ", start + 1)
    return sec[start : nxt if nxt > 0 else len(sec)]


def _decade_row(md: str, station: str) -> str:
    return next(ln for ln in _decade_table(md).splitlines() if ln.startswith(f"| {station} |"))


def test_decade_table_separates_unevaluable_from_unobserved_from_empty():
    coverage = {
        "USR0000OWIC": {"decades": {1990, 2000, 2010, 2020}, "first_year": 1992},
        "USC00349724": {"decades": {1940, 1950, 2010, 2020}, "first_year": 1940},
    }
    md = render_markdown(_decade_rows(), label="L", coverage=coverage, methods={"records": ""})
    # 1990s-2010s could not set a record at all: the station's own record only
    # starts in 1992. They must not read as three decades that set none.
    assert (
        _decade_row(md, "USR0000OWIC")
        == "| USR0000OWIC | WICHITA OKLAHOMA |  |  | n/e | n/e | n/e | 77:22 |"
    )
    # Wister: 1940s/1950s unevaluable, 1990s/2000s never observed (blank),
    # 2010s real counts, 2020s evaluated and empty -- one string each
    assert (
        _decade_row(md, "USC00349724")
        == "| USC00349724 | WISTER 3S | n/e | n/e |  |  | 4:24 | 0:0 |"
    )
    sec = _section(md, "records")
    assert "`n/e` is a decade in which no record could be set" in sec
    assert "not comparable" in sec


def test_decade_table_keeps_every_count_when_it_cannot_tell():
    """No coverage and no rule: nothing is blanked or marked. Guessing here
    would delete real counts -- most stations' early decades hold records."""
    md = render_markdown(_decade_rows()[:2], label="L", methods={"records": ""})
    assert _decade_row(md, "USR0000OWIC").endswith("| 0:0 | 0:0 | 0:0 | 77:22 |")
    body = [ln for ln in _decade_table(md).splitlines() if ln.startswith("| US")]
    assert not any("n/e" in ln for ln in body)


def test_decade_table_prefers_the_detectors_own_flags():
    """The shape asked of records.py: a per-decade evaluable/observed count.
    When it is there the renderer trusts it and needs no daily_obs at all."""
    row = {
        "detector": "records",
        "area": "L",
        "subject": "S1",
        "subject_name": "N1",
        "title": "Record ratio by decade",
        "evidence": {
            "by_decade": [
                {"decade": 1990, "highs": 0, "lows": 0, "observed": 0, "evaluable": 0},
                {"decade": 2000, "highs": 0, "lows": 0, "observed": 3650, "evaluable": 0},
                {"decade": 2010, "highs": 0, "lows": 0, "observed": 3650, "evaluable": 3600},
                {"decade": 2020, "highs": None, "lows": None, "observed": 0, "evaluable": 0},
            ]
        },
    }
    md = render_markdown([row], label="L", methods={"records": ""})
    assert _decade_row(md, "S1") == "| S1 | N1 |  | n/e | 0:0 |  |"


def test_decade_table_marks_a_gap_the_first_year_rule_cannot_reach():
    """A station's first year only proves the decades before first + min_years.
    Wister opened in 1940 and its 1990s and 2000s are far past 1970, but a gap
    means no calendar day in them had thirty earlier years behind it either.
    load_coverage says so outright; without that the cell reads 0:0, which is
    the affirmative claim the table exists to make."""
    wister, rule = _decade_rows()[1], _decade_rows()[2]  # rule carries min_years 30
    weak = {"USC00349724": {"decades": {1940, 1950, 1990, 2000, 2010, 2020}, "first_year": 1940}}
    md = render_markdown([wister, rule], label="L", coverage=weak, methods={"records": ""})
    assert (
        _decade_row(md, "USC00349724")
        == "| USC00349724 | WISTER 3S | n/e | n/e | 0:0 | 0:0 | 4:24 | 0:0 |"
    )
    strong = {"USC00349724": {**weak["USC00349724"], "evaluable_decades": {2010, 2020}}}
    md = render_markdown([wister, rule], label="L", coverage=strong, methods={"records": ""})
    assert (
        _decade_row(md, "USC00349724")
        == "| USC00349724 | WISTER 3S | n/e | n/e | n/e | n/e | 4:24 | 0:0 |"
    )


def test_margins_table_is_not_monopolised_by_the_wider_element():
    """TMIN margins are structurally larger than TMAX ones, so one sort on
    margin fills all 25 rows with record lows under a headline that says
    record highs outnumber them."""
    lows = [
        {
            "date": f"2021-02-{d:02d}",
            "element": "TMIN",
            "kind": "low",
            "value": -20.0,
            "margin": 15.0 - d * 0.1,
        }
        for d in range(1, 29)
    ]
    highs = [
        {
            "date": f"2024-06-{d:02d}",
            "element": "TMAX",
            "kind": "high",
            "value": 40.0,
            "margin": 3.0 - d * 0.1,
        }
        for d in range(1, 6)
    ]
    row = {
        "detector": "records",
        "area": "L",
        "subject": "S1",
        "subject_name": "N1",
        "title": "Largest record margins in 2017 to 2026",
        "evidence": {"records": lows + highs},
    }
    sec = _section(render_markdown([row], label="L", methods={"records": ""}), "records")
    body = [ln for ln in sec.splitlines() if ln.startswith("| S1 |")]
    assert len(body) == 25
    assert sum(1 for ln in body if "| TMAX | high |" in ln) == 5  # all it has
    assert sum(1 for ln in body if "| TMIN | low |" in ln) == 20  # the rest
    assert "TMAX 5 of 5, TMIN 20 of 28" in sec
    assert "degC for TMAX and TMIN" in sec


def _trend_regional(label, **kw):
    ev = {
        "series": "frost_days",
        "label": label,
        "unit": "days",
        "n_stations": 82,
        "agree": 51,
        "slope_per_decade": -2.2,
        "n_composite_stations": 25,
        "composite_window": [1963, 2025],
        "median_station_slope_per_decade": -0.533,
        "coherent": False,
        "window_sensitivity": {"n_windows": 50, "same_sign": 27, "share_same_sign": 0.54},
    }
    ev.update(kw.pop("evidence", {}))
    return {
        "detector": "trend",
        "area": "L",
        "subject": "L",
        "title": f"{label}: no coherent trend, composite -2.2 days per decade",
        "p_value": 0.0105,
        "q_value": 0.0277,
        "holdout": "confirmed",
        "evidence": ev,
        **kw,
    }


def test_trend_regional_table_publishes_the_coherence_verdict_and_the_composite():
    """51 of 82 stations agreeing reads as settled; the detector refused to
    name a direction because only 27 of 50 windows agree, and the composite
    was fitted on 25 stations, not 82."""
    sec = _section(
        render_markdown([_trend_regional("frost days")], label="L", methods={"trend": ""}), "trend"
    )
    assert "| 25 of 82, 1963-2025 | 51/82 | 27/50 | -0.533 | no | confirmed |" in sec
    assert "Coherent is the detector's own verdict" in sec
    assert "the 'Stations agree' denominator is the larger set" in sec
    # trend.py gates the title on coherence AND a within-run BH bar, so a
    # coherent series can still be 'not distinguishable from no trend'. The
    # legend must not sell 'yes' as the detector naming a direction.
    assert "'yes' is not the converse" in sec


def test_trend_regional_detail_renders_but_never_contradicts_its_own_row():
    sound = _trend_regional(
        "annual precipitation",
        detail="Composite of 4 stations, 1942-2025. Spatial halves: p = 0.000196 and p = 0.0074.",
        evidence={"coherent": True, "agree": 27, "n_stations": 28},
    )
    # trend.py appends its station-coherence sentence to a window-only failure,
    # where the same row shows 51 of 82 agreeing: not printable as it stands
    contradictory = _trend_regional(
        "frost days",
        detail="Station trends: 51 of 82 with the composite's sign. Fewer than half the "
        "stations trend the composite's way, so the direction is not a network signal.",
    )
    sec = _section(
        render_markdown([sound, contradictory], label="L", methods={"trend": ""}), "trend"
    )
    assert "- **annual precipitation** Composite of 4 stations, 1942-2025." in sec
    assert "Spatial halves: p = 0.000196" in sec
    assert "Fewer than half the stations" not in sec
    # the caveat itself still reaches the reader, from the row's own columns
    assert "| 27/50 | -0.533 | no |" in sec


def test_trend_per_station_notes_say_why_a_cell_is_blank():
    regional = _trend_regional(
        "annual mean daily high",
        evidence={
            "excluded": [
                {
                    "station_id": "USW00093993",
                    "name": "FAYETTEVILLE DRAKE FLD",
                    "reason": "TMAX: suspected break in 2020 (+1.0 C against neighbours);\n"
                    "4 complete years after it, fewer than 30: excluded",
                }
            ],
            "stations": [{"station_id": AIRPORT, "name": "FT SMITH RGNL AP", "slope": 0.4}],
        },
    )
    sec = _section(render_markdown([regional], label="L", methods={"trend": ""}), "trend")
    assert "Excluded from the composite" in sec
    assert (
        "- **USW00093993 FAYETTEVILLE DRAKE FLD** TMAX: suspected break in 2020 "
        "(+1.0 C against neighbours); 4 complete years after it, fewer than 30: excluded" in sec
    )


def test_records_per_station_notes_carry_the_tested_detail():
    tested = _records_station(
        "USR0000OWIC",
        "WICHITA OKLAHOMA",
        "Record highs outnumber record lows 77 to 22 in 2017 to 2026",
        detail="The years-before rule leaves only 2022-2026 of this window evaluable.",
    )
    descriptive = {
        "detector": "records",
        "area": "L",
        "subject": "USC00349724",
        "subject_name": "WISTER 3S",
        "title": "Record highs and lows are balanced 3 to 3 in 2017 to 2026",
        "detail": "A descriptive row's detail restates the table above it.",
        "evidence": {"highs": 3, "lows": 3, "window_years": [2017, 2026]},
    }
    sec = _section(
        render_markdown([tested, descriptive], label="L", methods={"records": ""}), "records"
    )
    assert (
        "- **USR0000OWIC WICHITA OKLAHOMA** The years-before rule leaves only 2022-2026 "
        "of this window evaluable." in sec
    )
    assert "A descriptive row's detail" not in sec


def test_csv_carries_every_detail_on_one_line(tmp_path):
    con = _con(tmp_path)
    multiline = _f(
        "seasonality",
        COUNTY,
        "Hail calendar",
        detail="Line one.\n\n| a | b |\n| --- | --- |\n| 1 | 2 |",
        evidence={"event_type": "Hail"},
    )
    _seed(con)
    write_findings(
        con, [*seasonality_findings(), multiline], detector="seasonality", area=AREA.label
    )
    _, csv_path = write_report(con, AREA, out_root=tmp_path / "out")
    with csv_path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert "detail" in CSV_COLUMNS
    details = {r["detail"] for r in rows}
    assert "Line one. | a | b | | --- | --- | | 1 | 2 |" in details  # one cell, one line
    assert "Pooled over the open, untagged stations." in details
    assert not any("\n" in d for d in details)


def test_load_coverage_reads_the_decades_a_station_observed(tmp_path):
    con = _con(tmp_path)
    rows = [(AIRPORT, f"{y}-06-01", el) for y in (1992, 1999, 2021) for el in ("TMAX", "TMIN")]
    rows += [(OZARK, "1985-06-01", "PRCP")]  # not a temperature: not coverage
    for sid, day, el in rows:
        con.execute(
            "INSERT INTO daily_obs VALUES (?, ?, ?, 20.0, 'degC', NULL, NULL)", [sid, day, el]
        )
    cov = load_coverage(con, [AIRPORT, OZARK, ""])
    assert cov[AIRPORT] == {"decades": {1990, 2020}, "first_year": 1992}
    assert OZARK not in cov
    assert load_coverage(con, []) == {}


def test_write_report_asks_the_store_which_decades_were_evaluable(tmp_path):
    """The wiring, end to end: write_report reads the years-before threshold off
    the records findings and hands it to load_coverage, so the decade table can
    say 'no record could be set here' instead of '0:0'. Without the threshold
    every unit below still passes and the shipped report still lies."""
    con = _con(tmp_path)
    for y in (1990, 1991, 2010, 2011):  # a gap: the 2000s observe but never qualify
        for d in (1, 2):
            for el in ("TMAX", "TMIN"):
                con.execute(
                    "INSERT INTO daily_obs VALUES (?, ?, ?, 20.0, 'degC', NULL, NULL)",
                    [AIRPORT, f"{y}-01-{d:02d}", el],
                )
    for el in ("TMAX", "TMIN"):
        con.execute(
            "INSERT INTO daily_obs VALUES (?, '2000-06-01', ?, 20.0, 'degC', NULL, NULL)",
            [AIRPORT, el],
        )
    write_findings(
        con,
        [
            _f(
                "records",
                AIRPORT,
                "Record ratio by decade",
                evidence={
                    "by_decade": [
                        {"decade": 1990, "highs": 0, "lows": 0},
                        {"decade": 2000, "highs": 0, "lows": 0},
                        {"decade": 2010, "highs": 1, "lows": 0},
                    ]
                },
            ),
            _f(
                "records",
                AIRPORT,
                "Record highs outnumber record lows 1 to 0 in 2010 to 2011",
                q_value=0.01,
                evidence={"highs": 1, "lows": 0, "min_years_per_date": 2},
            ),
        ],
        detector="records",
        area=AREA.label,
    )
    md = write_report(con, AREA, out_root=tmp_path / "out")[0].read_text(encoding="utf-8")
    row = next(ln for ln in md.splitlines() if ln.startswith(f"| {AIRPORT} | FT SMITH RGNL AP | n"))
    assert row == f"| {AIRPORT} | FT SMITH RGNL AP | n/e | n/e | 1:0 |"


def test_load_coverage_names_the_decades_a_record_could_be_set_in(tmp_path):
    """records._evaluable in SQL: a calendar day counts once min_years_per_date
    earlier years hold data on it. Jan 1 in 1990, 1991 and 2010, Jan 2 in 1990
    and 1991, Jan 3 in 2000 alone: only 2010's Jan 1 has two earlier years on
    its own calendar day, so only the 2010s are evaluable. The first-year rule
    could not have said that -- 2000 is 60 years past the start and unevaluable
    anyway, because what disqualifies it is the gap, not the start."""
    con = _con(tmp_path)
    days = [(1990, 1), (1990, 2), (1991, 1), (1991, 2), (2000, 3), (2010, 1)]
    for y, d in days:
        for el in ("TMAX", "TMIN"):
            con.execute(
                "INSERT INTO daily_obs VALUES (?, ?, ?, 20.0, 'degC', NULL, NULL)",
                [AIRPORT, f"{y}-01-{d:02d}", el],
            )
    cov = load_coverage(con, [AIRPORT], min_years_per_date=2)
    assert cov[AIRPORT]["decades"] == {1990, 2000, 2010}
    assert cov[AIRPORT]["first_year"] == 1990
    assert cov[AIRPORT]["evaluable_decades"] == {2010}
    # Feb 29 folds onto Feb 28, so a leap Mar 1 shares its day with every other
    # Mar 1 rather than drifting a slot: two Mar 1s behind the third makes it
    # evaluable, which an unfolded ordinal day would miss.
    for y in (2012, 2013, 2014):
        con.execute(
            "INSERT INTO daily_obs VALUES (?, ?, 'TMAX', 20.0, 'degC', NULL, NULL)",
            [OZARK, f"{y}-03-01"],
        )
    assert load_coverage(con, [OZARK], min_years_per_date=2)[OZARK]["evaluable_decades"] == {2010}
    # without the threshold the caller gets the cheap query and no claim at all
    assert "evaluable_decades" not in load_coverage(con, [OZARK])[OZARK]


def test_load_coverage_survives_a_store_without_daily_obs(tmp_path):
    con = duckdb.connect(str(tmp_path / "empty.duckdb"))
    assert load_coverage(con, [AIRPORT]) == {}


# ------------------------------------- the shapes the detectors write today
#
# The tests above build evidence the renderers were designed around. These
# four pin them to the keys the current detector modules actually emit, so a
# rename over there shows up as a blank cell in a failing assert rather than
# in a shipped report.


def test_records_reads_the_detector_shape():
    regional = {
        "detector": "records",
        "area": "L",
        "subject": "L",
        "title": "Across 7 stations, record highs outnumber record lows 338 to 129 in 2017 to 2026",
        "p_value": 1e-9,
        "q_value": 1e-8,
        "evidence": {
            "highs": 338,
            "lows": 129,
            "high_episodes": 207,
            "low_episodes": 79,
            "window_years": [2017, 2026],
            "season": {
                "DJF": {"highs": 139, "lows": 64},
                "MAM": {"highs": 81, "lows": 30},
                "JJA": {"highs": 43, "lows": 4},
                "SON": {"highs": 75, "lows": 31},
            },
            "stations": [{"station_id": AIRPORT, "name": "FT SMITH RGNL AP"}],
            "excluded": [
                {"station_id": "USC00030006", "reason": "too short"},
                {"station_id": "USC00035508", "reason": "closed"},
                {"station_id": "USC00032442", "reason": "closed"},
            ],
        },
    }
    station = {
        "detector": "records",
        "area": "L",
        "subject": AIRPORT,
        "title": "Record highs outnumber record lows 69 to 13 in 2017 to 2026",
        "p_value": 1e-4,
        "q_value": 4e-4,
        "holdout": "n/a",
        "evidence": {
            "name": "FT SMITH RGNL AP",
            "highs": 69,
            "lows": 13,
            "high_episodes": 41,
            "low_episodes": 9,
            "window_years": [2017, 2026],
            "evaluable_years": {"TMAX": [2017, 2026], "TMIN": [2017, 2026]},
            "by_year": [{"year": y, "highs": 1, "lows": 0} for y in range(2017, 2027)],
        },
    }
    # the years-before rule left this station only the last three years of its
    # window: the window column alone would say the count covers ten
    short = {
        "detector": "records",
        "area": "L",
        "subject": "USC00035512",
        "subject_name": "OZARK 2",
        "title": "Record highs outnumber record lows 23 to 3 in 2017 to 2026",
        "p_value": 3e-4,
        "q_value": 0.0092,
        "holdout": "n/a",
        "evidence": {
            "name": "OZARK 2",
            "highs": 23,
            "lows": 3,
            "high_episodes": 14,
            "low_episodes": 2,
            "window_years": [2017, 2026],
            "evaluable_years": {"TMAX": [2024, 2026], "TMIN": [2025, 2026]},
        },
    }
    md = render_markdown([regional, station, short], label="L", methods={"records": ""})
    sec = _section(md, "records")
    assert "| DJF | 139 | 64 |" in sec and "| All | 338 | 129 |" in sec
    # excluded stations are grouped by reason, not one tag per id
    assert "Excluded (3). closed (2): USC00032442, USC00035508. too short (1): USC00030006." in sec
    assert f"| {AIRPORT} | FT SMITH RGNL AP | 2017-2026 | 69 | 13 | 41:9 | <0.001 | n/a |" in sec
    assert "by_year" not in sec  # the per-station row stays one line
    # a window the years-before rule only partly opened says so, in the window cell
    assert "| USC00035512 | OZARK 2 | 2017-2026 (eval 2024-2026) | 23 | 3 | 14:2 |" in sec


def test_anomaly_reads_the_detector_shape():
    coverage = {
        "detector": "anomaly",
        "area": "L",
        "subject": AIRPORT,
        "title": "Data coverage",
        "evidence": {
            "name": "FT SMITH RGNL AP",
            "elements": {
                "TMAX": {
                    "first_date": "1945-09-27",
                    "last_date": "2026-08-31",
                    "years_with_data": 82,
                    "complete_years": 79,
                },
            },
            "breaks": [
                {
                    "element": "TMAX",
                    "break_year": 1994,
                    "shift": 1.3,
                    "kind": "step",
                    "ref_stations": ["USC00030798"],
                }
            ],
        },
    }
    warm = {
        "detector": "anomaly",
        "area": "L",
        "subject": AIRPORT,
        "title": "Most extreme warm days (TMAX)",
        "return_period_years": 79.0,
        "evidence": {
            "element": "TMAX",
            "k_days": 1,
            "direction": "high",
            "name": "FT SMITH RGNL AP",
            "years_in_pool": 79,
            "events": [
                {
                    "begin_date": "2011-08-03",
                    "end_date": "2011-08-03",
                    "value": 46.11,
                    "climatology_mean": 34.36,
                    "anomaly": 11.75,
                    "z": 3.27,
                    "return_period_years": 79.0,
                    "years_in_pool": 79,
                    "regime": "after",
                    "break_year": 1994,
                }
            ],
            "absolute_by": "highest value",
            "absolute": [
                {"date": "2011-08-03", "value": 46.11, "anomaly": 11.75},
                {"date": "1936-08-10", "value": 45.6, "anomaly": 11.0},
            ],
            "screened_out": [
                {
                    "begin_date": "1948-07-04",
                    "end_date": "1948-07-04",
                    "value": 33.9,
                    "neighbours": 4,
                    "neighbour_gap": 7.8,
                    "neighbour_min": 21.1,
                    "neighbour_max": 26.1,
                }
            ],
        },
    }
    week = {
        **warm,
        "title": "Most extreme warm 7-day spells (TMAX)",
        "evidence": {
            **warm["evidence"],
            "k_days": 7,
            "events": [{"begin_date": "1954-06-28", "end_date": "1954-07-04", "value": 41.0}],
            "absolute": None,
            # the same bad day, seen again inside the 7-day window
            "screened_out": [
                {
                    "begin_date": "1948-06-28",
                    "end_date": "1948-07-04",
                    "value": 30.2,
                    "neighbour_gap": 5.4,
                    "neighbour_min": 20.0,
                    "neighbour_max": 24.8,
                }
            ],
        },
    }
    md = render_markdown([coverage, warm, week], label="L", methods={"anomaly": ""})
    sec = _section(md, "anomaly")
    # the element and the gap come off the parent finding, not the screened row
    assert sec.count("| USW00013964 | 1948-07-04 | TMAX |") == 1  # k=1 wins, k=7 is a repeat
    assert "| USW00013964 | 1948-07-04 | TMAX | 33.9 | 21.1 | 26.1 | +7.8 |" in sec
    assert "- TMAX: 1945-09-27 to 2026-08-31, 79 complete years; breaks 1994 (+1.3)" in sec
    assert "| TMAX 1d high | 2011-08-03 | 46.1 C | 34.4 | +11.8 | 3.3 | 79/79 | after 1994 |" in sec
    # absolute rows carry no kind of their own: one row per element and direction
    assert "| highest TMAX | 2011-08-03 | 46.1 C |" in sec
    assert "1936-08-10" not in sec


def test_seasonality_reads_the_detector_shape():
    calendar = {
        "detector": "seasonality",
        "area": "L",
        "subject": COUNTY,
        "subject_name": "Crawford County, AR",
        "title": "Crawford, AR: event calendar",
        "evidence": {
            "name": "Crawford County",
            "state": "AR",
            "calendar": {
                "Hail": {
                    "n_days": 137,
                    "n_rows": 239,
                    "years": [1996, 2026],
                    "months": [2, 9, 26, 33, 25, 11, 7, 5, 7, 3, 5, 4],
                    "county_days_per_year": [0.06] * 12,
                    "neighbours_median_per_year": [0.05] * 12,
                    "zone_type": False,
                    "status": "tested",
                },
                "Drought": {
                    "n_days": 41,
                    "months": [4, 4, 5, 3, 2, 1, 3, 3, 3, 4, 5, 4],
                    "zone_type": True,
                    "status": "zone bookkeeping rows, not onsets",
                },
            },
            "notes": [
                "Hail: the severe-hail threshold rose from 0.75 to 1 inch in January 2010, so "
                "hail days over 1996-2009 and 2010-2026 count different storms.",
            ],
        },
    }
    hail = {
        "detector": "seasonality",
        "area": "L",
        "subject": COUNTY,
        "subject_name": "Crawford County, AR",
        "title": "Hail in Crawford, AR: fewer storm days than its neighbours from May 10 to Jun 27",
        "detail": "HAIL-DETAIL.",
        "effect_size": 9.4,
        "p_value": 0.0005,
        "q_value": 0.02,
        "holdout": "confirmed",
        "evidence": {
            "event_type": "Hail",
            "county_n": 137,
            "baseline_n": 6017,
            "baseline": {"rule": "ring", "km": 200, "n_counties": 19},
            "baseline_label": "its neighbours within 200 km",
            "tv_percent": 9.4,
            "D": 0.0035,
            "peak_county": "Apr 20",
            "peak_baseline": "Apr 29",
            "peak_shift_days": -9,
            "window": {"sign": "deficit", "begin": "May 10", "end": "Jun 27"},
            "n_perm": 2000,
            "seed": 0,
            "bandwidth_days": 15.0,
        },
    }
    md = render_markdown([calendar, hail], label="L", methods={"seasonality": ""})
    sec = _section(md, "seasonality")
    assert "| Type | " + " | ".join(MONTHS) + " | Days | Status |" in sec
    assert "| Hail | 2 | 9 | 26 | 33 | 25 | 11 | 7 | 5 | 7 | 3 | 5 | 4 | 137 | tested |" in sec
    assert "| Drought | 4 | 4 | 5 | 3 | 2 | 1 | 3 | 3 | 3 | 4 | 5 | 4 | 41 | zone bookkeep" in sec
    row = (
        "| Hail | 137 | 6017 | its neighbours within 200 km | Apr 20 | Apr 29 | -9 | 9 | 0.02 | "
        "confirmed |"
    )
    assert row in sec
    assert "HAIL-DETAIL." in sec
    # a count that changed because the definition changed is not weather, and
    # METHOD promises the calendar names the changes that touch its own types
    assert "- Hail: the severe-hail threshold rose from 0.75 to 1 inch in January 2010" in sec
    assert "| seasonality | 05033 Crawford County, AR |" in md
    assert "| 9% displaced, peak -9 d |" in md


def test_trend_reads_the_detector_shape():
    regional = {
        "detector": "trend",
        "area": "L",
        "subject": "L",
        "title": "Annual precipitation rose about 13% (1990 onward vs before) across 28 stations",
        "p_value": 0.00212,
        "q_value": 0.0064,
        "holdout": "confirmed",
        "evidence": {
            "series": "prcp_total",
            "label": "annual precipitation",
            "unit": "mm",
            "n_stations": 28,
            "agree": 27,
            "significant": 9,
            "slope_per_decade": 18.4,
            "pct_change_1990": 13.2,
            "pct_change": {"split_year": 1990, "pct": 13.2, "before": [1900, 1989]},
            "composite": {str(y): 0.5 for y in range(1900, 2026)},
            "stations": [{"station_id": AIRPORT, "name": "FT SMITH RGNL AP"}],
            # the four the METHOD promises and the report used to drop: the
            # composite is fitted on 4 of the 28 stations, not on all of them
            "n_composite_stations": 4,
            "composite_window": [1942, 2025],
            "median_station_slope_per_decade": 27.655,
            "coherent": True,
            "window_sensitivity": {
                "n_windows": 10,
                "same_sign": 10,
                "share_same_sign": 1.0,
                "slope_min": 0.1312,
                "slope_max": 0.1842,
                "windows": [{"window": [1940, 2025], "slope_per_decade": 0.1349}],
            },
        },
    }
    station = {
        "detector": "trend",
        "area": "L",
        "subject": AIRPORT,
        "subject_name": "FT SMITH RGNL AP",
        "title": "Annual trends",
        "evidence": {
            "name": "FT SMITH RGNL AP",
            "min_years": 30,
            "rows": [
                {
                    "series": "prcp_total",
                    "label": "annual precipitation",
                    "unit": "mm",
                    "slope_per_decade": 43.7,
                    "mk_p": 0.011,
                    "changepoint_year": 1990,
                    "note": None,
                },
                {
                    "series": "tmax_mean",
                    "label": "annual mean daily high",
                    "unit": "degC",
                    "slope_per_decade": -0.0,
                    "mk_p": 0.4,
                    "changepoint_year": None,
                    "segment": None,
                    "note": None,
                },
            ],
        },
    }
    md = render_markdown([regional, station], label="L", methods={"trend": ""})
    sec = _section(md, "trend")
    regional_row = (
        "| annual precipitation | +13% | +18 mm/decade | 0.00212 | 0.0064 | 4 of 28, 1942-2025 "
        "| 27/28 | 10/10 | +27.7 | yes | confirmed |"
    )
    assert regional_row in sec
    header = (
        "| Station | Name | annual precipitation (mm/decade) | "
        "annual mean daily high (degC/decade) |"
    )
    assert header in sec
    assert f"| {AIRPORT} | FT SMITH RGNL AP | +43.7†‡ | +0 |" in sec  # never "-0"
    assert "1900" not in sec  # the 126-year composite stays out of the report
    assert "| +18 mm/decade (+13%) |" in md  # the summary's Effect cell


def test_unknown_detector_falls_back_to_the_generic_renderer():
    rows = [
        {
            "detector": "bogus",
            "area": "x",
            "subject": "S1",
            "title": "Odd thing",
            "detail": "Some **detail**.",
            "begin_date": date(2016, 1, 1),
            "end_date": date(2016, 1, 31),
            "evidence": {
                "monthly": {"county": _months(*range(12)), "baseline": _months(*range(12, 24))},
                "note": "counts | with a pipe",
                "years": 30,
                "seed": 42,
                "station": {"name": "hidden-station-row"},
                "rows": [{"a": i} for i in range(30)],
            },
        },
        {"detector": "bogus", "subject": "S2", "title": "line1\nline2", "q_value": 0.02},
    ]
    md = render_markdown(rows, methods={"bogus": ""})
    assert md.startswith("# x\n")
    assert "## bogus" in md
    assert "### Odd thing" in md
    assert "S1 · 2016-01-01 to 2016-01-31" in md
    assert "Some **detail**." in md
    assert "| note | counts \\| with a pipe |" in md
    # monthly dicts render one row per key with the months as columns
    assert "**monthly**" in md
    assert "|  | Jan | Feb | Mar |" in md
    assert "| county | 0 | 1 | 2 |" in md
    assert "| baseline | 12 | 13 |" in md
    # hidden keys stay hidden; long lists are capped
    assert "seed" not in md and "hidden-station-row" not in md
    assert "... 5 more" in md
    # a multi-line title stays one heading, and a tested row reaches the summary
    assert "### line1 line2\n" in md
    assert "### line1\n" not in md
    assert "| bogus | S2 | line1 line2 | 0.02 |" in md


def test_nothing_crashes_on_none_or_odd_evidence():
    odd = {
        "events": "oops",
        "elements": 5,
        "calendar": [1, 2],
        "by_decade": "x",
        "records": {"a": 1},
        "by_season": 7,
        "screened_out": {"x": 1},
        "absolute": 3,
        "series": ["a"],
        "stations": "many",
        "name": None,
    }
    dets = ("records", "anomaly", "seasonality", "trend", "bogus")
    rows = []
    for det in dets:
        rows += [
            {"detector": det, "area": "L", "subject": "S-none", "title": f"{det} none"},
            {
                "detector": det,
                "area": "L",
                "subject": "S-list",
                "title": f"{det} list",
                "evidence": [[1]],
            },
            {
                "detector": det,
                "area": "L",
                "subject": "S-text",
                "title": f"{det} txt",
                "evidence": "{",
            },
            {
                "detector": det,
                "area": "L",
                "subject": "S-odd",
                "title": f"{det} odd",
                "evidence": odd,
                "q_value": 0.5,
                "p_value": 0.4,
                "holdout": None,
            },
            {
                "detector": det,
                "area": "L",
                "subject": "L",
                "title": f"{det} regional",
                "evidence": odd,
            },
            {
                "detector": det,
                "area": "L",
                "subject": "12345",
                "title": f"{det} county",
                "evidence": {
                    "event_type": "Hail",
                    "peak_shift_days": "soon",
                    "calendar": {"Hail": 3},
                },
            },
        ]
    md = render_markdown(rows, label="L", methods=dict.fromkeys(dets, ""))
    assert md.startswith("# L\n")
    for det in dets:
        assert f"\n## {det}\n" in md
    assert "30 findings, 5 tested (with q), 25 descriptive; 4 stations, 1 county" in md


def test_a_signed_cell_that_rounds_to_zero_is_not_minus_zero():
    row = {
        "detector": "anomaly",
        "area": "L",
        "subject": "S",
        "title": "Most extreme warm days (TMAX)",
        "evidence": {
            "element": "TMAX",
            "k_days": 1,
            "direction": "high",
            "events": [
                {
                    "end_date": "2000-01-01",
                    "value": 10.0,
                    "climatology_mean": 10.04,
                    "anomaly": -0.04,
                    "z": -0.01,
                }
            ],
        },
    }
    md = render_markdown([row], label="L", methods={"anomaly": ""})
    assert "| -0.0 |" not in md
    assert "| +0.0 |" in md


def test_method_text_comes_from_the_module_or_is_blank():
    assert method_text("no_such_detector") == ""
    assert method_text("../evil") == ""
    assert method_text("records", {"records": "X"}) == "X"
    assert method_text("records", {"records": None}) == ""
    assert isinstance(method_text("records"), str)  # the real module, whatever it says


# --------------------------------------------------------------------------- helpers


def test_format_helpers():
    assert fmt_q(None) == ""
    assert fmt_q(0.0004) == "<0.001"
    assert fmt_q(0.001) == "0.001"
    assert fmt_q(0.023456) == "0.0235"
    assert fmt_q(1.0) == "1"
    assert fmt_q(float("nan")) == ""
    assert fmt_q("not a number") == ""  # public helper: blank, never a crash
    assert fmt_effect(None) == ""
    assert fmt_effect(3.456) == "3.46"
    assert fmt_effect(0.00351) == "0.00351"
    assert fmt_effect(-0.0) == "0"  # a slope that rounded to zero is not "-0"
    assert fmt_effect("not a number") == ""
    assert fmt_return_period(None) == ""
    assert fmt_return_period(120.04) == "120.0"


def test_render_evidence_shapes():
    assert render_evidence(None) == ""
    assert render_evidence({}) == ""
    assert render_evidence({"seed": 1, "kde_county": [1, 2]}) == ""  # hidden keys only
    assert render_evidence(42) == "42"
    assert render_evidence("x" * 300).endswith("...")
    assert len(render_evidence("x" * 300)) == 200
    assert render_evidence([1, 2, 3]) == "1, 2, 3"
    kv = render_evidence({"a": 1, "b": "two"})
    assert kv.splitlines()[0] == "| Key | Value |"
    assert "| b | two |" in kv
    ragged = render_evidence([{"a": 1}, {"b": 2}])
    assert "| a | b |" in ragged
    monthly = render_evidence(_months(*range(12)))
    assert monthly.splitlines()[0] == "|  | " + " | ".join(MONTHS) + " |"
    assert render_evidence([[1, 2], [3, 4]]).startswith("```json")
    assert render_evidence(object()).startswith("```json")
    # a JSON string from the ledger column is accepted by render_markdown
    row = {"detector": "d", "subject": "s", "title": "t", "evidence": '{"k": 1}'}
    assert "| k | 1 |" in render_markdown([row], methods={"d": ""})
