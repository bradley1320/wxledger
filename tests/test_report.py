"""report.py: findings.md / findings.csv for one area, offline against a tmp store."""

from __future__ import annotations

import csv
from datetime import date
from types import SimpleNamespace

from wxledger import store
from wxledger.findings import Finding, write_findings
from wxledger.report import (
    CSV_COLUMNS,
    fmt_effect,
    fmt_q,
    fmt_return_period,
    load_findings,
    render_evidence,
    render_markdown,
    write_report,
)

AREA = SimpleNamespace(label="Van Buren, AR (50mi)", slug="van-buren-ar-50mi")
OTHER = SimpleNamespace(label="Tulsa, OK (50mi)", slug="tulsa-ok-50mi")

TITLE_RECORD = "Warmest January day on record"
TITLE_SEASON = "Second severe window in October"
TITLE_ODD = "Evidence shaped like a matrix"
TITLE_OTHER = "Other area finding that must not appear"


def _seed(con) -> None:
    tested = Finding(
        detector="records",
        area=AREA.label,
        subject="USW00013964",
        title=TITLE_RECORD,
        detail="TMAX beat the previous **January** record by 3.5 degC.",
        effect_size=3.456,
        p_value=0.0002,
        q_value=0.0004,
        return_period_years=120.04,
        begin_date=date(2016, 1, 1),
        end_date=date(2025, 12, 31),
        n_tests=40,
        holdout="confirmed",
        evidence=[
            {"date": f"2016-01-{d:02d}", "tmax": 20.0 + d / 10, "rank": d} for d in range(1, 28)
        ],
    )
    descriptive = Finding(
        detector="seasonality",
        area=AREA.label,
        subject="05033",
        title=TITLE_SEASON,
        detail="Counts by month against the regional curve.",
        evidence={
            "observed": {"May": 12, "Oct": 7},
            "expected": {"May": 10.1, "Oct": 2.3},
            "note": "counts | with a pipe",
            "years": 30,
        },
    )
    odd = Finding(
        detector="anomaly",
        area=AREA.label,
        subject="USC00032580",
        title=TITLE_ODD,
        evidence=[[1, 2], [3, 4]],
    )
    other = Finding(detector="records", area=OTHER.label, subject="USW00013968", title=TITLE_OTHER)
    write_findings(con, [tested], detector="records", area=AREA.label)
    write_findings(con, [descriptive], detector="seasonality", area=AREA.label)
    write_findings(con, [odd], detector="anomaly", area=AREA.label)
    write_findings(con, [other], detector="records", area=OTHER.label)


def test_write_report_writes_both_files_for_the_area_only(tmp_path):
    con = store.connect(tmp_path / "data")
    _seed(con)
    paths = write_report(con, AREA, out_root=tmp_path / "out")
    assert [p.name for p in paths] == ["findings.md", "findings.csv"]
    assert all(p.exists() for p in paths)
    assert paths[0].parent == tmp_path / "out" / AREA.slug

    raw = paths[0].read_bytes()
    assert b"\r\n" not in raw  # LF on every platform, like the CSV DuckDB writes beside it
    md = raw.decode("utf-8")
    assert md.startswith(f"# {AREA.label}\n")
    for title in (TITLE_RECORD, TITLE_SEASON, TITLE_ODD):
        assert title in md
    assert TITLE_OTHER not in md
    assert "Tulsa" not in md
    assert "3 findings (1 with a q-value, 2 descriptive)" in md

    with paths[1].open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        assert reader.fieldnames == list(CSV_COLUMNS)
    assert len(rows) == 3
    assert {r["title"] for r in rows} == {TITLE_RECORD, TITLE_SEASON, TITLE_ODD}
    assert rows[0]["title"] == TITLE_RECORD  # tested finding first
    assert rows[0]["q_value"].startswith("0.0004")

    # the COPY helper view must not leak into the ledger
    n = con.execute("SELECT count(*) FROM duckdb_views() WHERE view_name LIKE 'wx_report%'")
    assert n.fetchone()[0] == 0


def test_markdown_formats_and_sections(tmp_path):
    con = store.connect(tmp_path / "data")
    _seed(con)
    rows = load_findings(con, AREA.label)
    md = render_markdown(rows, label=AREA.label)

    # summary row of the tested finding: q below 0.001, effect 2dp, return period 1dp
    summary_row = next(line for line in md.splitlines() if TITLE_RECORD in line and "|" in line)
    assert "| <0.001 |" in summary_row
    assert "| 3.46 |" in summary_row
    assert "| 120.0 |" in summary_row
    assert "| confirmed |" in summary_row

    # sections in detector order, subject/date line, verbatim detail
    assert md.index("## records") < md.index("## anomaly") < md.index("## seasonality")
    assert "USW00013964 · 2016-01-01 to 2025-12-31" in md
    assert "beat the previous **January** record" in md

    # list-of-dicts evidence: capped at 25 rows then '... n more'
    assert "| date | tmax | rank |" in md
    assert "... 2 more" in md
    assert "| 2016-01-25 |" in md
    assert "| 2016-01-26 |" not in md

    # nested dict evidence: scalar key/value table plus bold nested headings
    assert "**observed**" in md and "**expected**" in md
    assert "| May | 12 |" in md
    assert "| note | counts \\| with a pipe |" in md

    # unexpected shape falls back to fenced json
    assert "```json" in md

    # caveat footer
    assert "## Caveats" in md
    assert "candidate, not a conclusion" in md


def test_render_markdown_handles_none_evidence_and_missing_keys():
    rows = [
        {
            "detector": "records",
            "area": "x",
            "subject": "S1",
            "title": "T1",
            "detail": None,
            "evidence": None,
            "q_value": None,
        },
        {"detector": "anomaly", "subject": "S2", "title": "T2", "q_value": 0.02, "holdout": "n/a"},
    ]
    md = render_markdown(rows)
    assert md.startswith("# x\n")
    assert "### T1" in md and "### T2" in md
    # tested one sorts first in the summary even though it was listed second
    assert md.index("| anomaly | S2 |") < md.index("| records | S1 |")


def test_multiline_title_stays_one_heading():
    md = render_markdown([{"detector": "a", "subject": "s", "title": "line1\nline2"}], label="L")
    assert "### line1 line2\n" in md
    assert "### line1\n" not in md


def test_empty_area_still_writes_both_files(tmp_path):
    con = store.connect(tmp_path / "data")
    paths = write_report(con, AREA, out_root=tmp_path / "out")
    assert all(p.exists() for p in paths)
    md = paths[0].read_text(encoding="utf-8")
    assert "0 findings" in md
    assert "No findings recorded" in md
    lines = paths[1].read_text(encoding="utf-8").splitlines()
    assert lines == [",".join(CSV_COLUMNS)]


def test_format_helpers():
    assert fmt_q(None) == ""
    assert fmt_q(0.0004) == "<0.001"
    assert fmt_q(0.001) == "0.001"
    assert fmt_q(0.023456) == "0.0235"
    assert fmt_q(1.0) == "1"
    assert fmt_effect(None) == ""
    assert fmt_effect(3.456) == "3.46"
    assert fmt_return_period(None) == ""
    assert fmt_return_period(120.04) == "120.0"
    assert fmt_q(float("nan")) == ""


def test_render_evidence_shapes():
    assert render_evidence(None) == ""
    assert render_evidence({}) == ""
    assert render_evidence(42) == "42"
    assert render_evidence("x" * 300).endswith("...")
    assert len(render_evidence("x" * 300)) == 200
    assert render_evidence([1, 2, 3]) == "1, 2, 3"
    kv = render_evidence({"a": 1, "b": "two"})
    assert kv.splitlines()[0] == "| Key | Value |"
    assert "| b | two |" in kv
    ragged = render_evidence([{"a": 1}, {"b": 2}])
    assert "| a | b |" in ragged
    assert render_evidence([[1, 2], [3, 4]]).startswith("```json")
    assert render_evidence(object()).startswith("```json")
    # a JSON string from the ledger column is accepted by render_markdown
    md = render_markdown([{"detector": "d", "subject": "s", "title": "t", "evidence": '{"k": 1}'}])
    assert "| k | 1 |" in md
