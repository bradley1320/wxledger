"""Render an area's findings from the ledger to files a person can read.

Output is one folder per area under out/: findings.md for reading and
findings.csv for sorting in a spreadsheet. The markdown puts the tested
findings first, ranked by q-value, then the descriptive ones. Nothing here
changes the ledger; the report is a view of it.

The area argument is duck-typed (needs .label and .slug) so this module does
not import area.py: the CLI resolves the area, the report only names it.
"""

from __future__ import annotations

import json
import math
from datetime import date, datetime
from pathlib import Path
from typing import Any

import duckdb

from wxledger.store import utcnow

# Sections come out in this order; detectors not listed follow alphabetically.
DETECTOR_ORDER = ("records", "anomaly", "seasonality")
MAX_TABLE_ROWS = 25
MAX_STR = 200
MAX_DEPTH = 3

CSV_COLUMNS = (
    "finding_id",
    "detector",
    "subject",
    "title",
    "effect_size",
    "p_value",
    "q_value",
    "return_period_years",
    "begin_date",
    "end_date",
    "n_tests",
    "holdout",
    "status",
)
MD_COLUMNS = CSV_COLUMNS + ("area", "detail", "evidence", "created_at")

# Tested findings first by q ascending, then descriptive ones by detector rank,
# subject, title. Shared by the markdown and the CSV so the two agree.
_DETECTOR_RANK_SQL = (
    "CASE detector "
    + " ".join(f"WHEN '{d}' THEN {i}" for i, d in enumerate(DETECTOR_ORDER))
    + f" ELSE {len(DETECTOR_ORDER)} END"
)
ORDER_SQL = (
    "ORDER BY (q_value IS NULL), q_value ASC NULLS LAST, "
    f"{_DETECTOR_RANK_SQL}, detector, subject, title"
)

_CSV_VIEW = "wx_report_csv"
_CSV_VAR = "wx_report_area"

CAVEATS = """## Caveats

Everything above is a candidate, not a conclusion. Review takes this ledger and tries to \
kill every candidate: station move, reporting change, known climate signal, or chance given \
how many tests ran. Only survivors get written up.

- **Multiple comparisons.** q is the Benjamini-Hochberg adjusted value within one detector \
run (`n_tests` in the CSV); a raw p-value is never reported on its own. A q near the \
threshold with a small effect is what chance looks like.
- **Reporting bias.** Storm report counts rose severalfold after about 1990 from Doppler \
radar, spotter networks and population, not from more storms; and Storm Events carries \
tornadoes only before 1955 and only tornado, hail and wind before 1996. A trend in raw \
counts is usually the reporting system.
- **Station history.** A step change at a station relocation, instrument change or \
observing-time change is the station, not the weather. Check the station's history (HOMR) \
before believing a changepoint.
- **Holdout.** Anything found on 1900 to 2000 must reproduce on 2001 onward or it is \
tagged unconfirmed.
"""


# --------------------------------------------------------------------------- formatting


def _missing(x: Any) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def fmt_q(q: float | None) -> str:
    """Three significant figures; below 0.001 the exact value stops mattering."""
    if _missing(q):
        return ""
    if q < 0.001:
        return "<0.001"
    return f"{q:.3g}"


def fmt_effect(x: float | None) -> str:
    """Three significant figures: effect sizes range from a 0.003 density
    difference (seasonality) to a ratio of 5 (records); two decimals showed
    the first kind as 0.00."""
    return "" if _missing(x) else f"{x:.3g}"


def fmt_return_period(x: float | None) -> str:
    return "" if _missing(x) else f"{x:.1f}"


def fmt_date(d: Any) -> str:
    if d is None:
        return ""
    if isinstance(d, datetime):
        return d.date().isoformat()
    if isinstance(d, date):
        return d.isoformat()
    return str(d)


def truncate(s: str, limit: int = MAX_STR) -> str:
    return s if len(s) <= limit else s[: limit - 3] + "..."


def _escape_cell(s: str) -> str:
    """Make a string safe inside a markdown table cell: no pipes, no newlines."""
    return truncate(s.replace("|", "\\|").replace("\r", " ").replace("\n", " ").strip())


def fmt_value(v: Any) -> str:
    """One evidence value as short text, for table cells and inline use."""
    if _missing(v):
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if not math.isfinite(v):
            return str(v)
        if v != 0 and (abs(v) >= 1e6 or abs(v) < 1e-4):
            return f"{v:.3g}"
        return f"{v:.4f}".rstrip("0").rstrip(".")
    if isinstance(v, datetime | date):
        return fmt_date(v)
    if isinstance(v, str):
        return _escape_cell(v)
    if isinstance(v, dict | list):
        return _escape_cell(json.dumps(v, default=str))
    return _escape_cell(str(v))


# --------------------------------------------------------------------------- evidence


def _is_scalar(x: Any) -> bool:
    return x is None or isinstance(x, str | int | float | bool | date | datetime)


def _md_table(header: list[str], rows: list[list[str]]) -> str:
    head = "| " + " | ".join(header) + " |"
    rule = "|" + "|".join("---" for _ in header) + "|"
    body = ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join([head, rule, *body])


def _records_table(records: list[dict[str, Any]]) -> str:
    """List of dicts -> one table. Keys are the union in first-seen order so a
    ragged list still renders instead of falling through to raw JSON."""
    keys: list[str] = []
    for r in records:
        for k in r:
            if k not in keys:
                keys.append(k)
    shown = records[:MAX_TABLE_ROWS]
    rows = [[fmt_value(r.get(k)) for k in keys] for r in shown]
    out = _md_table([_escape_cell(str(k)) for k in keys], rows)
    if len(records) > MAX_TABLE_ROWS:
        out += f"\n\n... {len(records) - MAX_TABLE_ROWS} more"
    return out


def _kv_table(d: dict[str, Any]) -> str:
    return _md_table(["Key", "Value"], [[_escape_cell(str(k)), fmt_value(v)] for k, v in d.items()])


def _json_block(v: Any) -> str:
    try:
        text = json.dumps(v, indent=2, default=str)
    except Exception:
        text = repr(v)
    if len(text) > 4000:
        text = text[:4000] + "\n..."
    return "```json\n" + text + "\n```"


def _render_value(v: Any, depth: int) -> str:
    if v is None:
        return ""
    if isinstance(v, dict):
        if not v:
            return ""
        if depth >= MAX_DEPTH:
            return _json_block(v)
        scalars = {k: x for k, x in v.items() if _is_scalar(x)}
        nested = {k: x for k, x in v.items() if not _is_scalar(x)}
        parts = []
        if scalars:
            parts.append(_kv_table(scalars))
        for k, x in nested.items():
            body = _render_value(x, depth + 1)
            parts.append(f"**{_escape_cell(str(k))}**\n\n{body}" if body else f"**{k}**")
        return "\n\n".join(parts)
    if isinstance(v, list):
        if not v:
            return ""
        if all(isinstance(x, dict) for x in v):
            return _records_table(v)
        if all(_is_scalar(x) for x in v):
            text = ", ".join(fmt_value(x) for x in v[:MAX_TABLE_ROWS])
            if len(v) > MAX_TABLE_ROWS:
                text += f" ... {len(v) - MAX_TABLE_ROWS} more"
            return text
        return _json_block(v)
    if _is_scalar(v):
        return fmt_value(v)
    return _json_block(v)


def render_evidence(evidence: Any) -> str:
    """Evidence as markdown, chosen by shape. Anything the shape rules do not
    cover, and anything that raises, comes out as a fenced JSON block: a
    report that crashes on one odd finding is worse than one ugly section."""
    try:
        return _render_value(evidence, 0)
    except Exception:
        return _json_block(evidence)


def _coerce_evidence(ev: Any) -> Any:
    """The JSON column comes back from DuckDB as text; rows built by hand in
    tests may already be Python objects. Accept both."""
    if isinstance(ev, str):
        try:
            return json.loads(ev)
        except ValueError:
            return ev
    return ev


# --------------------------------------------------------------------------- markdown


def _subject_line(row: dict[str, Any]) -> str:
    subject = str(row.get("subject") or "")
    b, e = fmt_date(row.get("begin_date")), fmt_date(row.get("end_date"))
    if b and e and b != e:
        span = f"{b} to {e}"
    else:
        span = b or e
    return f"{subject} · {span}" if span else subject


def _summary_table(rows: list[dict[str, Any]]) -> str:
    header = [
        "Detector",
        "Subject",
        "Finding",
        "q",
        "Effect",
        "Return period (y)",
        "Holdout",
        "Status",
    ]
    body = [
        [
            _escape_cell(str(r.get("detector") or "")),
            _escape_cell(str(r.get("subject") or "")),
            _escape_cell(str(r.get("title") or "")),
            fmt_q(r.get("q_value")),
            fmt_effect(r.get("effect_size")),
            fmt_return_period(r.get("return_period_years")),
            _escape_cell(str(r.get("holdout") or "")),
            _escape_cell(str(r.get("status") or "")),
        ]
        for r in rows
    ]
    return _md_table(header, body)


def _detector_rank(name: str) -> tuple[int, str]:
    return (DETECTOR_ORDER.index(name) if name in DETECTOR_ORDER else len(DETECTOR_ORDER), name)


def _sorted_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Same order as ORDER_SQL, so rows handed in unsorted still come out
    tested-first by q, then descriptive by detector and subject."""

    def key(r: dict[str, Any]) -> tuple:
        q = r.get("q_value")
        tested = not _missing(q)
        return (
            0 if tested else 1,
            q if tested else 0.0,
            _detector_rank(str(r.get("detector") or "")),
            str(r.get("subject") or ""),
            str(r.get("title") or ""),
        )

    return sorted(rows, key=key)


def _finding_section(row: dict[str, Any]) -> str:
    # A heading is one line by definition; a title with an embedded newline
    # would otherwise leave its tail as stray body text under a broken heading.
    title = str(row.get("title") or "(untitled)").replace("\r", " ").replace("\n", " ")
    parts = [f"### {truncate(title)}", _subject_line(row)]
    detail = (row.get("detail") or "").strip()
    if detail:
        parts.append(detail)
    ev = render_evidence(_coerce_evidence(row.get("evidence")))
    if ev:
        parts.append(ev)
    return "\n\n".join(parts)


def render_markdown(
    rows: list[dict[str, Any]],
    *,
    label: str | None = None,
    generated: datetime | None = None,
) -> str:
    """The whole findings.md for one area, from ledger rows as dicts.

    rows are what load_findings returns (or any dicts with the same keys;
    missing keys read as None). label defaults to the rows' area column."""
    rows = _sorted_rows(list(rows))
    if label is None:
        label = next((str(r["area"]) for r in rows if r.get("area")), "findings")
    when = (generated or utcnow()).strftime("%Y-%m-%d %H:%M:%S UTC")
    n = len(rows)
    n_tested = sum(1 for r in rows if not _missing(r.get("q_value")))
    plural = "" if n == 1 else "s"
    head = [
        f"# {label}",
        f"generated {when}, {n} finding{plural} "
        f"({n_tested} with a q-value, {n - n_tested} descriptive)",
    ]
    if not rows:
        head.append("No findings recorded for this area. Run `wxledger scan` first.")
        return "\n\n".join([*head, CAVEATS.rstrip()]) + "\n"

    out = [*head, "## Summary", _summary_table(rows)]
    by_detector: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_detector.setdefault(str(r.get("detector") or ""), []).append(r)
    for det in sorted(by_detector, key=_detector_rank):
        out.append(f"## {det}")
        out.extend(_finding_section(r) for r in by_detector[det])
    out.append(CAVEATS.rstrip())
    return "\n\n".join(out) + "\n"


# --------------------------------------------------------------------------- ledger io


def load_findings(con: duckdb.DuckDBPyConnection, area_label: str) -> list[dict[str, Any]]:
    """Every finding for one area as dicts, evidence parsed from JSON.

    Findings are a few hundred rows per area at most, so pulling them into
    Python is fine here; this is not a nationwide table."""
    cur = con.execute(
        f"SELECT {', '.join(MD_COLUMNS)} FROM findings WHERE area = ? {ORDER_SQL}", [area_label]
    )
    cols = [c[0] for c in cur.description]
    rows = [dict(zip(cols, rec, strict=True)) for rec in cur.fetchall()]
    for r in rows:
        r["evidence"] = _coerce_evidence(r.get("evidence"))
    return rows


def write_csv(con: duckdb.DuckDBPyConnection, area_label: str, path: Path) -> Path:
    """COPY the area's findings to CSV.

    COPY cannot take a prepared parameter and neither can CREATE VIEW, so the
    area goes in through a session variable read by a TEMP view; a relation's
    create_view() would persist into the ledger file. The view is dropped
    either way."""
    con.execute(f"SET VARIABLE {_CSV_VAR} = ?", [area_label])
    con.execute(
        f"CREATE OR REPLACE TEMP VIEW {_CSV_VIEW} AS "
        f"SELECT {', '.join(CSV_COLUMNS)} FROM findings "
        f"WHERE area = getvariable('{_CSV_VAR}') {ORDER_SQL}"
    )
    try:
        target = Path(path).resolve().as_posix().replace("'", "''")
        con.execute(f"COPY {_CSV_VIEW} TO '{target}' (HEADER, DELIMITER ',')")
    finally:
        con.execute(f"DROP VIEW IF EXISTS {_CSV_VIEW}")
    return Path(path)


def write_report(
    con: duckdb.DuckDBPyConnection, area: Any, *, out_root: Path | str = "out"
) -> list[Path]:
    """Write out_root/<area.slug>/findings.md and findings.csv; return both.

    An area with no findings still gets both files (the markdown says so, the
    CSV is a header row) so a downstream step can rely on their existence."""
    out_dir = Path(out_root) / area.slug
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_findings(con, area.label)
    md_path = out_dir / "findings.md"
    # newline="\n": the CSV next to it comes out of DuckDB with LF, and a report
    # that is byte-identical across platforms diffs cleanly.
    md_path.write_text(render_markdown(rows, label=area.label), encoding="utf-8", newline="\n")
    csv_path = write_csv(con, area.label, out_dir / "findings.csv")
    return [md_path, csv_path]
