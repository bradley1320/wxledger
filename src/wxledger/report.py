"""Render an area's findings from the ledger to files a person can read.

Output is one folder per area under out/: findings.md for reading and
findings.csv for sorting in a spreadsheet. The markdown opens with a short
key, then a summary of the tested findings ranked by q, then one section per
detector rendered in that detector's own shape: records as area-wide tables,
anomaly as one compact block per station, seasonality as one block per
county, trend as two tables. A detector this module does not know falls back
to a generic walk of each finding's evidence. Nothing here changes the
ledger; the report is a view of it.

The first Van Buren report was 1.3 MB, 64 percent of it 420 structurally
identical anomaly blocks, because every finding repeated its method text and
its station row. Method text now comes from each detector's METHOD constant,
printed once per section, and a finding's row keeps only what differs.

Detectors are free to evolve their evidence; every lookup here tolerates a
missing key (blank cell) and an unexpected shape (generic fallback), because
a report that crashes on one odd finding is worse than one ugly cell.

Every finding carries a `detail` paragraph and the two files used to drop
almost all of it. The CSV now carries every one, newlines collapsed; the
markdown carries the ones a table cannot restate -- the tested rows under the
records per-station table, the trend composite roster, the seasonality blocks
under DETAIL_Q -- and leaves the anomaly details out, because those are a
restatement of the rows printed beside them.

A zero is not evidence of absence. 'Record ratio by decade' prints 0:0 for a
decade that set no records, and the detector writes the same 0:0 for a decade
in which no record could be set and for one the station never observed; the
renderer separates the three from load_coverage and the years-before rule
rather than blanking cells on a guess, which would delete real counts.

The area argument is duck-typed (needs .label and .slug) so this module does
not import area.py: the CLI resolves the area, the report only names it.
"""

from __future__ import annotations

import importlib
import json
import math
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

import duckdb

from wxledger.store import utcnow

# Sections come out in this order; detectors not listed follow alphabetically.
DETECTOR_ORDER = ("records", "anomaly", "seasonality", "trend")
MAX_TABLE_ROWS = 25
MAX_MARGIN_ROWS = 25
MAX_SCREENED_ROWS = 60
MAX_STR = 200
MAX_DEPTH = 3
DETAIL_Q = 0.1  # seasonality findings under this q print their detail paragraph
SIGNIFICANT_P = 0.05  # marker threshold in the trend per-station table
P_MARK, BREAK_MARK = "†", "‡"

MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_FULL_MONTHS = (
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
)
_MONTH_INDEX = {m.lower(): i for i, m in enumerate(MONTHS)}
_MONTH_INDEX.update({m: i for i, m in enumerate(_FULL_MONTHS)})
SEASONS = ("DJF", "MAM", "JJA", "SON")
ELEMENT_ORDER = ("TMAX", "TMIN", "PRCP")
UNITS = {"TMAX": "C", "TMIN": "C", "PRCP": "mm"}

# Evidence keys the generic renderer never prints: bulky arrays and run
# parameters that belong in METHOD, plus the station row detectors once
# attached to every finding.
HIDDEN_KEYS = frozenset(
    {"kde_county", "kde_baseline", "station", "era", "rule", "seed", "n_perm", "bandwidth_days"}
)

CSV_COLUMNS = (
    "finding_id",
    "detector",
    "subject",
    "subject_name",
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
    "detail",
)
MD_COLUMNS = CSV_COLUMNS + ("area", "evidence", "created_at")

# detail is the reader's context and every finding has one, but the markdown
# only has room for the details a table cannot restate. The CSV carries all of
# them so nothing the detectors write is lost between the ledger and the two
# files a person actually opens. Newlines are collapsed on the way out: the
# seasonality calendar detail is multi-line markdown up to 2,574 characters,
# and a whole table inside one spreadsheet cell is worse than a long line.
_FLAT_DETAIL_SQL = r"regexp_replace(f.detail, '\s*[\r\n]+\s*', ' ', 'g')"

# subject_name is a station name, a county name with its state, or 'area' for
# the regional findings whose subject is the area label itself. Both files
# get it from the same expression so they agree.
_SUBJECT_NAME_SQL = (
    "CASE WHEN f.subject = f.area THEN 'area' "
    "WHEN s.station_id IS NOT NULL THEN coalesce(s.name, '') "
    "WHEN c.county_fips IS NOT NULL THEN c.name || ', ' || c.state "
    "ELSE '' END"
)
_FROM_SQL = (
    "FROM findings f "
    "LEFT JOIN stations s ON s.station_id = f.subject "
    "LEFT JOIN counties c ON c.county_fips = f.subject"
)

# Tested findings first by q ascending, then descriptive ones by detector rank,
# subject, title. Shared by the markdown and the CSV so the two agree.
_DETECTOR_RANK_SQL = (
    "CASE f.detector "
    + " ".join(f"WHEN '{d}' THEN {i}" for i, d in enumerate(DETECTOR_ORDER))
    + f" ELSE {len(DETECTOR_ORDER)} END"
)
ORDER_SQL = (
    "ORDER BY (f.q_value IS NULL), f.q_value ASC NULLS LAST, "
    f"{_DETECTOR_RANK_SQL}, f.detector, f.subject, f.title"
)

_CSV_VIEW = "wx_report_csv"
_CSV_VAR = "wx_report_area"


def _select_sql(columns: tuple[str, ...], *, flat_detail: bool = False) -> str:
    """The SELECT list for one of the two files. flat_detail collapses each
    detail's newlines into spaces, which the CSV wants and the markdown (where
    a detail may be a markdown table) must not have."""

    def one(c: str) -> str:
        if c == "subject_name":
            return f"{_SUBJECT_NAME_SQL} AS subject_name"
        if c == "detail" and flat_detail:
            return f"{_FLAT_DETAIL_SQL} AS detail"
        return f"f.{c}"

    return ", ".join(one(c) for c in columns)


# --------------------------------------------------------------------------- formatting


def _missing(x: Any) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def fmt_q(q: float | None) -> str:
    """Three significant figures; below 0.001 the exact value stops mattering.

    Anything that is not a finite number reads as blank rather than raising:
    the ledger's q is a DOUBLE, but this helper is public and a q that arrived
    as text must not take the whole section down to the generic fallback."""
    v = _num(q)
    if v is None:
        return ""
    if v < 0.001:
        return "<0.001"
    return f"{v:.3g}"


def fmt_effect(x: float | None) -> str:
    """Three significant figures: the generic fallback when a detector has no
    formatter of its own. Effect sizes range from a 0.003 density difference
    to a ratio of 5; two decimals showed the first kind as 0.00."""
    v = _num(x)
    return "" if v is None else f"{v:.3g}"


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
        if v == 0:  # a slope that rounded to zero must not print as -0
            return "0"
        if abs(v) >= 1e6 or abs(v) < 1e-4:
            return f"{v:.3g}"
        return f"{v:.4f}".rstrip("0").rstrip(".")
    if isinstance(v, datetime | date):
        return fmt_date(v)
    if isinstance(v, str):
        return _escape_cell(v)
    if isinstance(v, dict | list):
        return _escape_cell(json.dumps(v, default=str))
    return _escape_cell(str(v))


def _num(x: Any) -> float | None:
    """A finite float, or None for anything that is not a plain number."""
    if x is None or isinstance(x, bool):
        return None
    if isinstance(x, int | float):
        if isinstance(x, float) and not math.isfinite(x):
            return None
        return float(x) + 0.0  # + 0.0 turns a negative zero into a plain one
    if isinstance(x, str):
        try:
            v = float(x)
        except ValueError:
            return None
        return v + 0.0 if math.isfinite(v) else None
    return None


def _int(x: Any) -> int | None:
    v = _num(x)
    return None if v is None else int(round(v))


def _zero(v: float, nd: int) -> float:
    """A value that rounds to zero comes back as a plain zero. -0.04 at one
    decimal is '-0.0', a minus sign the number does not have, and the first
    ledger printed slopes as '-0' for exactly this reason."""
    return 0.0 if round(v, nd) == 0 else v


def _signed(x: Any, nd: int = 1) -> str:
    v = _num(x)
    return "" if v is None else f"{_zero(v, nd):+.{nd}f}"


def _fmt1(x: Any) -> str:
    """One decimal, for measured values in the anomaly tables: GHCN-Daily
    resolves to a tenth, so 34.36 C of climatology is false precision and
    143 mm of rain should still read as 143.0. Anything not a number falls
    through to the generic formatter rather than vanishing."""
    v = _num(x)
    return fmt_value(x) if v is None else f"{_zero(v, 1):.1f}"


def _pick(d: Any, *keys: str, default: Any = None) -> Any:
    """First non-null value among several candidate keys. Detectors are
    rewritten independently of this module, so a synonym costs nothing and a
    missing key degrades to a blank cell instead of a crash."""
    if not isinstance(d, dict):
        return default
    for k in keys:
        v = d.get(k)
        if v is not None:
            return v
    return default


# --------------------------------------------------------------------------- evidence


def _is_scalar(x: Any) -> bool:
    return x is None or isinstance(x, str | int | float | bool | date | datetime)


def _md_table(header: list[Any], rows: list[list[Any]]) -> str:
    """Every cell goes through fmt_value, so callers may pass raw evidence
    values or pre-formatted strings and either way pipes and newlines are
    escaped and long strings truncated."""
    head = "| " + " | ".join(fmt_value(h) for h in header) + " |"
    rule = "|" + "|".join("---" for _ in header) + "|"
    body = ["| " + " | ".join(fmt_value(c) for c in r) + " |" for r in rows]
    return "\n".join([head, rule, *body])


def _month_index(key: Any) -> int | None:
    s = str(key).strip().lower()
    if s in _MONTH_INDEX:
        return _MONTH_INDEX[s]
    if s.isdigit() and 1 <= int(s) <= 12:
        return int(s) - 1
    return None


def _is_monthly(d: Any) -> bool:
    """A dict keyed by months (abbreviated, full or 1..12), at least six of
    them, with no key repeated under two spellings."""
    if not isinstance(d, dict) or len(d) < 6:
        return False
    idx = [_month_index(k) for k in d]
    return all(i is not None for i in idx) and len(set(idx)) == len(idx)


def _month_cells(d: dict[Any, Any]) -> list[Any]:
    cells: list[Any] = [None] * 12
    for k, v in d.items():
        i = _month_index(k)
        if i is not None:
            cells[i] = v
    return cells


def _monthly_table(rows: dict[Any, dict[Any, Any]], label: str = "") -> str:
    return _md_table([label, *MONTHS], [[k, *_month_cells(v)] for k, v in rows.items()])


def _records_table(records: list[dict[str, Any]]) -> str:
    """List of dicts -> one table. Keys are the union in first-seen order so a
    ragged list still renders instead of falling through to raw JSON."""
    keys: list[str] = []
    for r in records:
        for k in r:
            if k not in keys and str(k) not in HIDDEN_KEYS:
                keys.append(k)
    shown = records[:MAX_TABLE_ROWS]
    rows = [[r.get(k) for k in keys] for r in shown]
    out = _md_table([str(k) for k in keys], rows)
    if len(records) > MAX_TABLE_ROWS:
        out += f"\n\n... {len(records) - MAX_TABLE_ROWS} more"
    return out


def _kv_table(d: dict[str, Any]) -> str:
    return _md_table(["Key", "Value"], [[str(k), v] for k, v in d.items()])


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
        v = {k: x for k, x in v.items() if str(k) not in HIDDEN_KEYS}
        if not v:
            return ""
        if _is_monthly(v):
            return _monthly_table({"": v})
        if all(_is_monthly(x) for x in v.values()):
            return _monthly_table(v)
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
    cover, and anything that raises, comes out as a fenced JSON block."""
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


def _ev(row: dict[str, Any]) -> dict[str, Any]:
    """The row's evidence as a dict; anything else reads as empty so every
    per-detector lookup can assume a dict."""
    ev = _coerce_evidence(row.get("evidence"))
    return ev if isinstance(ev, dict) else {}


# --------------------------------------------------------------------------- row helpers


@dataclass
class _Ctx:
    label: str
    breaks: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    # station id -> {'decades': set of decades observed, 'first_year': int}
    coverage: dict[str, dict[str, Any]] = field(default_factory=dict)


def _detector_rank(name: str) -> tuple[int, str]:
    return (DETECTOR_ORDER.index(name) if name in DETECTOR_ORDER else len(DETECTOR_ORDER), name)


def _q_key(r: dict[str, Any]) -> tuple[int, float]:
    q = _num(r.get("q_value"))
    return (1, 0.0) if q is None else (0, q)


def _sorted_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Same order as ORDER_SQL, so rows handed in unsorted still come out
    tested-first by q, then descriptive by detector and subject."""

    def key(r: dict[str, Any]) -> tuple:
        return (
            *_q_key(r),
            _detector_rank(str(r.get("detector") or "")),
            str(r.get("subject") or ""),
            str(r.get("title") or ""),
        )

    return sorted(rows, key=key)


def _is_tested(r: dict[str, Any]) -> bool:
    return not _missing(r.get("p_value")) or not _missing(r.get("q_value"))


def _is_regional(r: dict[str, Any], label: str) -> bool:
    subject = str(r.get("subject") or "")
    if r.get("subject_name") == "area":
        return True
    return bool(subject) and (subject == label or subject == str(r.get("area") or ""))


def _subject_kind(r: dict[str, Any], label: str) -> str:
    if _is_regional(r, label):
        return "area"
    return "county" if re.fullmatch(r"\d{5}", str(r.get("subject") or "")) else "station"


def _name(r: dict[str, Any]) -> str:
    """Station or county name: the ledger join first, the evidence second."""
    n = r.get("subject_name")
    if n and n != "area":
        return str(n)
    n = _pick(_ev(r), "name", "station_name")
    return "" if n is None else str(n)


def _where(r: dict[str, Any], label: str) -> str:
    if _is_regional(r, label):
        return "area"
    return f"{r.get('subject') or ''} {_name(r)}".strip()


def _title(r: dict[str, Any]) -> str:
    # A heading is one line by definition; a title with an embedded newline
    # would otherwise leave its tail as stray body text under a broken heading.
    return truncate(str(r.get("title") or "(untitled)").replace("\r", " ").replace("\n", " "))


def _year_of(d: Any) -> int | None:
    if isinstance(d, datetime | date):
        return d.year
    m = re.match(r"\s*(\d{4})", str(d or ""))
    return int(m.group(1)) if m else None


def _window(r: dict[str, Any], ev: dict[str, Any]) -> str:
    w = _pick(ev, "window_years", "window", "years")
    if isinstance(w, list | tuple) and len(w) >= 2:
        return f"{fmt_value(w[0])}-{fmt_value(w[1])}"
    if isinstance(w, str):
        return w
    a, b = _year_of(r.get("begin_date")), _year_of(r.get("end_date"))
    if a and b:
        return f"{a}-{b}" if a != b else str(a)
    return ""


def _window_years(r: dict[str, Any], ev: dict[str, Any]) -> tuple[int | None, int | None]:
    w = _pick(ev, "window_years", "window", "years")
    if isinstance(w, list | tuple) and len(w) >= 2:
        return _int(w[0]), _int(w[1])
    return _year_of(r.get("begin_date")), _year_of(r.get("end_date"))


def _evaluable_text(r: dict[str, Any], ev: dict[str, Any]) -> str:
    """'(eval 2024-2026)' when the years-before rule leaves only part of the
    window able to set a record, blank when the whole window is evaluable.

    This is the caveat the rule exists to expose: Ozark 2's '23 to 3 in 2017
    to 2026' (q 0.009) could only have set a record in its last three years,
    and the window column alone says the opposite. The detector puts the span
    per element in `evaluable_years`; the union is what the count covers."""
    raw = _pick(ev, "evaluable_years", "evaluable_span")
    spans: list[Any] = []
    if isinstance(raw, dict):
        spans = list(raw.values())
    elif isinstance(raw, list | tuple):
        spans = list(raw) if any(isinstance(x, list | tuple) for x in raw) else [raw]
    pairs = [
        (_int(s[0]), _int(s[1]))
        for s in spans
        if isinstance(s, list | tuple) and len(s) >= 2 and _int(s[0]) is not None
    ]
    pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
    if not pairs:
        return ""
    first, last = min(a for a, _ in pairs), max(b for _, b in pairs)
    ws, we = _window_years(r, ev)
    if ws is None or we is None or (first <= ws and last >= we):
        return ""
    return f" (eval {first})" if first == last else f" (eval {first}-{last})"


def _plural(n: int, one: str, many: str | None = None) -> str:
    return f"{n} {one if n == 1 else (many or one + 's')}"


# --------------------------------------------------------------------------- effect per detector


def _displaced_pct(ev: dict[str, Any]) -> float | None:
    """Percent of storm days displaced. A key that names a fraction (total
    variation distance in 0..1) is scaled; a key that names a percent is not."""
    pct = _num(
        _pick(
            ev,
            "tv_percent",
            "tv_pct",
            "displaced_pct",
            "pct_displaced",
            "percent_displaced",
            "displaced",
        )
    )
    if pct is not None:
        return pct
    frac = _num(_pick(ev, "tv", "tvd", "total_variation", "displaced_fraction"))
    return None if frac is None else frac * 100.0


def _baseline_text(ev: dict[str, Any]) -> str:
    """How the baseline was chosen. The detector writes the sentence in
    'baseline_label' and the machine-readable ring under 'baseline'; older
    rows carry a plain string under one of the other names."""
    for key in ("baseline_label", "baseline_rule", "baseline", "baseline_region"):
        v = ev.get(key)
        if isinstance(v, str) and v:
            return v
        if isinstance(v, dict):
            rule = str(_pick(v, "rule", default="") or "")
            km, n = _int(v.get("km")), _int(_pick(v, "n_counties", "counties"))
            parts = [f"{rule} {km} km" if rule == "ring" and km else rule]
            if n is not None:
                parts.append(f"{n} counties")
            text = ", ".join(p for p in parts if p)
            if text:
                return text
    return ""


def _pct_change(ev: dict[str, Any]) -> float | None:
    """The percent change a trend finding reports. 'pct_change' is a dict
    (split year, before and after spans) in the current detector and a bare
    number in older rows; both read the same here."""
    v = _pick(ev, "pct_change_1990", "change_pct", "percent_change", "pct_change", "change_percent")
    if isinstance(v, dict):
        v = _pick(v, "pct", "percent", "value")
    return _num(v)


def _trend_slope_text(r: dict[str, Any], ev: dict[str, Any]) -> str:
    pct = _num(_pick(ev, "pct_per_decade", "percent_per_decade", "slope_pct_per_decade"))
    if pct is not None:
        return f"{pct:+.1f}%/decade"
    slope = _num(_pick(ev, "slope_per_decade", "per_decade", "slope"))
    if slope is None:
        slope = _num(r.get("effect_size"))
    if slope is None:
        return ""
    unit = str(_pick(ev, "unit", "units") or "").strip()
    return f"{slope:+.2g} {unit}/decade" if unit else f"{slope:+.2g}/decade"


def _trend_change_text(ev: dict[str, Any]) -> str:
    unit = str(_pick(ev, "unit", "units") or "").strip()
    nat = _num(_pick(ev, "change", "total_change", "change_total"))
    pct = _pct_change(ev)
    parts = []
    if nat is not None:
        parts.append(f"{nat:+.3g} {unit}".rstrip())
    if pct is not None:
        parts.append(f"({pct:+.0f}%)" if parts else f"{pct:+.0f}%")
    return " ".join(parts)


def fmt_effect_row(r: dict[str, Any]) -> str:
    """The summary's Effect cell, in each detector's own terms: records as
    record days H:L, seasonality as percent displaced and peak shift, trend
    as change per decade in natural units (plus the percent when the
    detector gives one). Anything else, or a missing key, falls back to the
    bare effect_size."""
    det, ev = str(r.get("detector") or ""), _ev(r)
    try:
        if det == "records":
            h, lo = _int(_pick(ev, "highs", "high_days")), _int(_pick(ev, "lows", "low_days"))
            if h is not None and lo is not None:
                return f"{h}:{lo}"
        elif det == "seasonality":
            parts = []
            tv = _displaced_pct(ev)
            shift = _int(_pick(ev, "peak_shift_days", "shift_days", "peak_shift"))
            if tv is not None:
                parts.append(f"{tv:.0f}% displaced")
            if shift is not None:
                parts.append(f"peak {shift:+d} d")
            if parts:
                return ", ".join(parts)
        elif det == "trend":
            slope = _trend_slope_text(r, ev)
            pct = _pct_change(ev)
            if slope and pct is not None:
                return f"{slope} ({pct:+.0f}%)"
            if slope:
                return slope
    except Exception:
        pass
    return fmt_effect(r.get("effect_size"))


# --------------------------------------------------------------------------- head and summary


def _how_to_read(rows: list[dict[str, Any]]) -> str:
    n_tests: dict[str, int] = {}
    for r in rows:
        n = _int(r.get("n_tests"))
        det = str(r.get("detector") or "")
        if n and det:
            n_tests[det] = max(n_tests.get(det, 0), n)
    tests = (
        ", ".join(
            f"{d} {n}" for d, n in sorted(n_tests.items(), key=lambda kv: _detector_rank(kv[0]))
        )
        or "none in this area"
    )
    return "\n".join(
        [
            "## How to read",
            "",
            "- **Candidate.** Every row is a claim the scan could not rule out on its own. "
            "Review tries to kill each one (station history, reporting change, known climate "
            "signal, chance given how many tests ran); nothing here is a conclusion.",
            f"- **q.** Benjamini-Hochberg false-discovery rate within one detector run for this "
            f"area (tests per detector: {tests}). A q of 0.05 means about one row in twenty at "
            "that level is chance. A raw p is never shown on its own.",
            "- **Effect.** records: record-high days to record-low days (H:L) in the window. "
            "seasonality: percent of the county's storm days that would have to move to match "
            "the baseline calendar, and the shift of the peak in days (negative = earlier). "
            "trend: change per decade in the series' own unit (mm, degC, days). anomaly rows "
            "carry no test: a return period capped at the record length is a rank, not a "
            "probability.",
            "- **Holdout.** records: 'station-break' means a suspected station change (from "
            "station_breaks) sits inside the record period, so the count is right and the cause "
            "is probably the instrument. seasonality: 'sign+p', the second half of the record "
            "repeats the sign of the departure with a permutation p below 0.1 ('confirmed') or "
            "does not ('unconfirmed'). trend: 'station halves', the two halves of the station "
            "set agree in sign. 'n/a' means no holdout applies.",
            "- **Standing caveat.** Hundreds of tests ran, and q values near the threshold with "
            "small effects are what chance looks like; storm report counts rose severalfold "
            "after about 1990 from radar, spotters and population, not from more storms. A step "
            "at one station is the station, not the weather, until its history (HOMR) says "
            "otherwise.",
        ]
    )


def _summary_table(rows: list[dict[str, Any]], label: str) -> str:
    tested = sorted(
        (r for r in rows if _is_tested(r)),
        key=lambda r: (
            *_q_key(r),
            _detector_rank(str(r.get("detector") or "")),
            str(r.get("subject") or ""),
            str(r.get("title") or ""),
        ),
    )
    if not tested:
        return "No tested findings: every row in this area is descriptive."
    show_status = any((r.get("status") or "candidate") != "candidate" for r in tested)
    header = ["Detector", "Where", "Finding", "q", "Effect", "Holdout"]
    if show_status:
        header.append("Status")
    body = []
    for r in tested:
        cells = [
            r.get("detector") or "",
            _where(r, label),
            # The summary is the first table a reader meets and, for a records
            # row, the only one they may read. '77 to 22 in 2017 to 2026' over
            # a window where the years-before rule opened only 2022 onward is a
            # count without its denominator, so the caveat rides with the title
            # here exactly as it does in the per-station Window cell.
            _title(r) + _evaluable_text(r, _ev(r)),
            fmt_q(r.get("q_value")),
            fmt_effect_row(r),
            r.get("holdout") or "",
        ]
        if show_status:
            cells.append(r.get("status") or "")
        body.append(cells)
    return _md_table(header, body)


# --------------------------------------------------------------------------- generic renderer


def _subject_line(row: dict[str, Any]) -> str:
    subject = str(row.get("subject") or "")
    b, e = fmt_date(row.get("begin_date")), fmt_date(row.get("end_date"))
    span = f"{b} to {e}" if b and e and b != e else (b or e)
    return f"{subject} · {span}" if span else subject


def _finding_section(row: dict[str, Any], level: int = 3) -> str:
    parts = [f"{'#' * level} {_title(row)}", _subject_line(row)]
    detail = (row.get("detail") or "").strip()
    if detail:
        parts.append(detail)
    ev = render_evidence(_coerce_evidence(row.get("evidence")))
    if ev:
        parts.append(ev)
    return "\n\n".join(parts)


def _generic_sections(rows: list[dict[str, Any]], level: int = 3) -> list[str]:
    return [_finding_section(r, level) for r in _sorted_rows(rows)]


def _render_generic(rows: list[dict[str, Any]], ctx: _Ctx) -> list[str]:
    return _generic_sections(rows)


# --------------------------------------------------------------------------- records


def _hl(pair: tuple[Any, Any] | None) -> str:
    if pair is None:
        return ""
    return f"{fmt_value(pair[0])}:{fmt_value(pair[1])}"


def _season_rows(ev: dict[str, Any]) -> list[tuple[str, Any, Any]]:
    raw = _pick(ev, "by_season", "seasons", "season", "seasonal")
    rows: list[tuple[str, Any, Any]] = []
    if isinstance(raw, dict):
        for s, v in raw.items():
            if isinstance(v, dict):
                rows.append((str(s), _pick(v, "highs", "H", "high"), _pick(v, "lows", "L", "low")))
            elif isinstance(v, list | tuple) and len(v) >= 2:
                rows.append((str(s), v[0], v[1]))
    elif isinstance(raw, list):
        for v in raw:
            if isinstance(v, dict):
                s = _pick(v, "season", "name", default="")
                rows.append((str(s), _pick(v, "highs", "H", "high"), _pick(v, "lows", "L", "low")))
    order = {s: i for i, s in enumerate(SEASONS)}
    rows.sort(key=lambda t: (order.get(t[0], len(order)), t[0]))
    return rows


def _excluded_text(ev: dict[str, Any]) -> str:
    """The stations the pool left out, grouped by reason: thirty ids each
    tagged '(too short)' is a wall, the same ids under three headings is a
    list a reviewer can scan."""
    raw = _pick(ev, "excluded", "excluded_stations", "stations_excluded")
    if isinstance(raw, dict):
        raw = [{"station_id": k, "reason": v} for k, v in raw.items()]
    if not isinstance(raw, list) or not raw:
        return ""
    groups: dict[str, list[str]] = {}
    n = 0
    for x in raw:
        if isinstance(x, dict):
            sid = str(_pick(x, "station_id", "station", "id", default=""))
            why = str(_pick(x, "reason", "why", "note", default="") or "")
        else:
            sid, why = fmt_value(x), ""
        groups.setdefault(why, []).append(sid)
        n += 1
    parts = []
    for why, ids in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        shown = ", ".join(sorted(ids)[:MAX_TABLE_ROWS])
        if len(ids) > MAX_TABLE_ROWS:
            shown += f", +{len(ids) - MAX_TABLE_ROWS} more"
        parts.append(f"{why} ({len(ids)}): {shown}" if why else shown)
    return f"Excluded ({n}). " + " ".join(f"{p}." for p in parts)


def _records_regional(r: dict[str, Any]) -> str:
    ev = _ev(r)
    parts = ["### Regional", f"**{_title(r)}**"]
    detail = (r.get("detail") or "").strip()
    if detail:
        parts.append(detail)
    meta = []
    w = _window(r, ev)
    if w:
        meta.append(f"window {w}")
    if _is_tested(r):
        meta.append(f"q {fmt_q(r.get('q_value')) or 'n/a'}")
    if r.get("holdout"):
        meta.append(f"holdout {r['holdout']}")
    if meta:
        parts.append(", ".join(meta) + ".")
    seasons = _season_rows(ev)
    h, lo = _pick(ev, "highs", "high_days"), _pick(ev, "lows", "low_days")
    if seasons or h is not None or lo is not None:
        body = [[s, hh, ll] for s, hh, ll in seasons]
        if h is not None or lo is not None:
            body.append(["All", h, lo])
        parts.append(_md_table(["Season", "H", "L"], body))
    excluded = _excluded_text(ev)
    if excluded:
        parts.append(excluded)
    return "\n\n".join(parts)


def _episodes(ev: dict[str, Any]) -> str:
    eh = _pick(ev, "episodes_high", "episode_highs", "high_episodes")
    el = _pick(ev, "episodes_low", "episode_lows", "low_episodes")
    if eh is None and el is None:
        ep = ev.get("episodes")
        if isinstance(ep, dict):
            eh, el = _pick(ep, "highs", "high", "H"), _pick(ep, "lows", "low", "L")
        elif isinstance(ep, list | tuple) and len(ep) >= 2:
            eh, el = ep[0], ep[1]
    if eh is None and el is None:
        return ""
    return _hl((eh, el))


def _records_station_table(rows: list[dict[str, Any]]) -> str:
    header = ["Station", "Name", "Window", "H days", "L days", "Episodes H:L", "q", "Holdout"]
    body = []
    for r in sorted(rows, key=lambda r: (*_q_key(r), str(r.get("subject") or ""))):
        ev = _ev(r)
        body.append(
            [
                r.get("subject") or "",
                _name(r),
                _window(r, ev) + _evaluable_text(r, ev),
                _pick(ev, "highs", "high_days"),
                _pick(ev, "lows", "low_days"),
                _episodes(ev),
                fmt_q(r.get("q_value")),
                r.get("holdout") or "",
            ]
        )
    return _md_table(header, body)


def _detail_notes(rows: list[dict[str, Any]]) -> str:
    """The tested findings' own detail paragraphs as bullets under a table.

    A table cell holds a number; the sentence that says which part of the
    window could actually set a record, or that the count is right and the
    cause is probably the instrument, lives in `detail` and reached neither
    output file before. Only the tested rows get one: the descriptive rows are
    the bulk of the ledger and their detail restates the table above it."""
    parts = []
    for r in sorted(rows, key=lambda r: (*_q_key(r), str(r.get("subject") or ""))):
        detail = " ".join((r.get("detail") or "").split())
        if not detail or not _is_tested(r):
            continue
        who = " ".join(x for x in (str(r.get("subject") or ""), _name(r)) if x)
        parts.append(f"- **{who}** {detail}" if who else f"- {detail}")
    return "\n".join(parts)


@dataclass
class _Decade:
    """One station-decade cell of the ratio table.

    highs/lows are the detector's counts. evaluable and observed are three-way:
    True, False, or None for 'the ledger does not say'. The detector writes a
    zero for a decade it could not evaluate and for a decade the station never
    observed, so a bare 0:0 means three different things; these two flags are
    what separates them, from whichever source could establish them."""

    highs: Any = None
    lows: Any = None
    evaluable: bool | None = None
    observed: bool | None = None

    def has_records(self) -> bool:
        return bool(_num(self.highs) or _num(self.lows))


def _tri(v: Any) -> bool | None:
    """A flag a detector may write as a bool or as a count of days."""
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    n = _num(v)
    return None if n is None else n > 0


def _decade_entry(v: Any) -> _Decade:
    d = _Decade(highs=_pick(v, "highs", "H"), lows=_pick(v, "lows", "L"))
    d.evaluable = _tri(_pick(v, "evaluable", "evaluable_days", "n_evaluable", "days_evaluable"))
    d.observed = _tri(_pick(v, "observed", "observed_days", "n_observed", "days_observed"))
    return d


def _decade_cells(bd: Any) -> dict[int, _Decade]:
    cells: dict[int, _Decade] = {}
    if isinstance(bd, list):
        for d in bd:
            if isinstance(d, dict):
                dec = _int(_pick(d, "decade", "year"))
                if dec is not None:
                    cells[dec] = _decade_entry(d)
    elif isinstance(bd, dict):
        for k, v in bd.items():
            dec = _int(k)
            if dec is None:
                continue
            if isinstance(v, dict):
                cells[dec] = _decade_entry(v)
            elif isinstance(v, list | tuple) and len(v) >= 2:
                cells[dec] = _Decade(highs=v[0], lows=v[1])
    return cells


NOT_EVALUABLE = "n/e"


def _decade_caption(min_years: int | None) -> str:
    """What a cell means, above the table rather than in a detail the report
    never printed. Roughly two in five populated cells were an unevaluable
    zero, all of them early, so the grid manufactured a left-to-right rise
    that is the rule rather than the weather -- and that rise is the exact
    comparison the table exists to support."""
    rule = (
        f"a day only counts once {min_years} earlier years hold data on the same calendar day"
        if min_years
        else "a day only counts once enough earlier years hold data on the same calendar day"
    )
    return (
        "Record-high days to record-low days (H:L) per decade, one row per station. Under the "
        f"years-before rule ({rule}) the early columns are not comparable with the late ones. "
        f"A blank cell is a decade with no TMAX or TMIN observation at that station; "
        f"`{NOT_EVALUABLE}` is a decade in which no record could be set, because no calendar day "
        "in it had that many earlier years of data behind it; `0:0` is a decade that could set a "
        "record on at least some calendar days and set none."
    )


def _min_years_before(rows: list[dict[str, Any]]) -> int | None:
    """The years-before rule's threshold, as the detector recorded it on its
    own findings. Not a constant here: it is a run parameter, and a renderer
    that hardcoded 30 would mislabel the day someone changes it."""
    for r in rows:
        n = _int(_pick(_ev(r), "min_years_per_date", "min_years_before", "min_years"))
        if n is not None and n > 0:
            return n
    return None


def _decade_evaluable(
    cell: _Decade, decade: int, cov: dict[str, Any], min_years: int | None
) -> bool | None:
    """Whether a record could be set in this decade at this station.

    Three sources, best first. The detector's own flag wins. Failing that,
    load_coverage applies the years-before rule to the station's own days and
    says outright which decades hold an evaluable one; that is the whole answer,
    True or False. Failing that too, one direction is still decidable from the
    station's first year alone: if the whole decade falls inside the first
    `min_years` years of the record, no calendar day in it has enough earlier
    years behind it. The converse does not follow from a first year -- a gap
    leaves a later decade unevaluable as well, which is why the first-year rule
    proved only 344 of Arkansas's 426 unevaluable cells -- so that last source
    returns False or None and never a confident True."""
    if cell.evaluable is not None:
        return cell.evaluable
    seen = cov.get("evaluable_decades")
    if isinstance(seen, set):
        return decade in seen
    first_year = _int(cov.get("first_year"))
    if first_year is None or min_years is None:
        return None
    return False if decade + 9 < first_year + min_years else None


def _decade_text(
    cell: _Decade | None, decade: int, cov: dict[str, Any], min_years: int | None
) -> str:
    if cell is None:
        return ""
    if cell.has_records():  # counts always print, whatever the flags claim
        return _hl((cell.highs, cell.lows))
    observed = cell.observed
    seen: Any = cov.get("decades")
    if observed is None and isinstance(seen, set):
        observed = decade in seen
    if observed is False:
        return ""
    if _decade_evaluable(cell, decade, cov, min_years) is False:
        return NOT_EVALUABLE
    if cell.highs is None and cell.lows is None:
        return ""
    return _hl((cell.highs, cell.lows))


def _records_decade_table(rows: list[dict[str, Any]], ctx: _Ctx, min_years: int | None) -> str:
    per_station: dict[tuple[str, str], dict[int, _Decade]] = {}
    decades: set[int] = set()
    for r in rows:
        cells = _decade_cells(_ev(r).get("by_decade"))
        decades.update(cells)
        per_station.setdefault((str(r.get("subject") or ""), _name(r)), {}).update(cells)
    cols = sorted(decades)
    header = ["Station", "Name", *[f"{d}s" for d in cols]]
    body = [
        [
            sid,
            name,
            *[_decade_text(cells.get(d), d, ctx.coverage.get(sid, {}), min_years) for d in cols],
        ]
        for (sid, name), cells in sorted(per_station.items())
    ]
    return _md_table(header, body)


def _margin_quota(
    merged: list[tuple[str, str, dict[str, Any]]], limit: int
) -> tuple[list[tuple[str, str, dict[str, Any]]], list[tuple[str, int, int]]]:
    """Top rows per element, not top rows overall.

    A record low beats a record high by construction: pooled over this ledger
    TMIN margins run to 15.6 C against 8.9 C for TMAX, and the gap holds
    through the whole distribution, so one sort on margin fills all 25 rows
    with record lows under a headline that says record highs outnumber them.
    The first TMAX row would rank 105th in Arkansas, so a bigger cap is not a
    fix; a per-element quota is. Slots an element cannot fill go to the others,
    so the table is never shorter than the single-sort one was."""
    groups: dict[str, list[tuple[str, str, dict[str, Any]]]] = {}
    for item in merged:
        groups.setdefault(str(item[2].get("element") or ""), []).append(item)
    for g in groups.values():
        g.sort(key=lambda t: -(_num(t[2].get("margin")) or float("-inf")))
    order = sorted(groups, key=_element_rank)
    taken: dict[str, int] = dict.fromkeys(order, 0)
    n = 0
    while n < limit and any(taken[el] < len(groups[el]) for el in order):
        for el in order:  # one row each, round and round, so a short element
            if n >= limit:  # gives its slots back rather than blanking them
                break
            if taken[el] < len(groups[el]):
                taken[el] += 1
                n += 1
    shown = [item for el in order for item in groups[el][: taken[el]]]
    shown.sort(
        key=lambda t: (_element_rank(t[2].get("element")), -(_num(t[2].get("margin")) or 0.0))
    )
    return shown, [(el, taken[el], len(groups[el])) for el in order]


def _records_margin_table(rows: list[dict[str, Any]]) -> str:
    merged: list[tuple[str, str, dict[str, Any]]] = []
    for r in rows:
        recs = _ev(r).get("records")
        if isinstance(recs, list):
            merged.extend(
                (str(r.get("subject") or ""), _name(r), rec)
                for rec in recs
                if isinstance(rec, dict)
            )
    shown, counts = _margin_quota(merged, MAX_MARGIN_ROWS)
    header = [
        "Station",
        "Name",
        "Date",
        "Element",
        "Kind",
        "Value",
        "Previous",
        "Prev. year",
        "Margin",
    ]
    body = [
        [
            sid,
            name,
            _pick(rec, "date", "end_date"),
            rec.get("element"),
            rec.get("kind"),
            rec.get("value"),
            _pick(rec, "previous_record", "previous", "prev"),
            _pick(rec, "previous_year", "prev_year"),
            rec.get("margin"),
        ]
        for sid, name, rec in shown
    ]
    out = _md_table(header, body)
    hidden = [(el, n, total) for el, n, total in counts if total > n]
    note = "Value, Previous and Margin are in the element's own unit (degC for TMAX and TMIN)."
    if hidden:
        more = ", ".join(f"{el or 'other'} {n} of {total}" for el, n, total in counts)
        note += (
            f" Largest per element ({more}); {sum(t - n for _, n, t in hidden)} more in the ledger."
        )
    return out + "\n\n" + note


def _render_records(rows: list[dict[str, Any]], ctx: _Ctx) -> list[str]:
    regional, decade, margins, station, other = [], [], [], [], []
    for r in rows:
        ev, title = _ev(r), str(r.get("title") or "")
        if _is_regional(r, ctx.label):
            regional.append(r)
        elif "by_decade" in ev or title == "Record ratio by decade":
            decade.append(r)
        elif isinstance(ev.get("records"), list) or title.startswith("Largest record margins"):
            margins.append(r)
        elif "highs" in ev or "lows" in ev:
            station.append(r)
        else:
            other.append(r)
    out = [_records_regional(r) for r in _sorted_rows(regional)]
    if station:
        out += ["### Per station", _records_station_table(station), _detail_notes(station)]
    if decade:
        min_years = _min_years_before(rows)
        out += [
            "### Record ratio by decade",
            _decade_caption(min_years),
            _records_decade_table(decade, ctx, min_years),
        ]
    if margins:
        out += ["### Largest margins", _records_margin_table(margins)]
    return out + _generic_sections(other)


# --------------------------------------------------------------------------- anomaly


def _element_rank(el: Any) -> tuple[int, str]:
    s = str(el or "")
    return (ELEMENT_ORDER.index(s) if s in ELEMENT_ORDER else len(ELEMENT_ORDER), s)


def _neighbour_bounds(d: dict[str, Any]) -> tuple[Any, Any]:
    nmin = _pick(d, "neighbour_min", "neighbours_min", "neighbor_min", "nbr_min", "min_neighbour")
    nmax = _pick(d, "neighbour_max", "neighbours_max", "neighbor_max", "nbr_max", "max_neighbour")
    nb = _pick(d, "neighbours", "neighbors")
    if isinstance(nb, dict):
        nmin = nmin if nmin is not None else _pick(nb, "min", "low")
        nmax = nmax if nmax is not None else _pick(nb, "max", "high")
    elif isinstance(nb, list) and nb and all(_num(x) is not None for x in nb):
        nmin = nmin if nmin is not None else min(nb)
        nmax = nmax if nmax is not None else max(nb)
    return nmin, nmax


def _gap_text(d: dict[str, Any], value: Any, nmin: Any, nmax: Any) -> str:
    """The neighbour gap, signed toward the outlier.

    The detector's `neighbour_gap` is a magnitude in the direction it was
    screening, so a reading that fell 5 C BELOW every neighbour also arrives
    positive; '+5.0' next to a value under the neighbour minimum reads as five
    degrees above them. Sign it from the value against the bounds, and leave
    the detector's own sign where there are no bounds to judge by."""
    gap = _num(_pick(d, "gap", "neighbour_gap", "gap_c", "difference", "delta"))
    if gap is None:
        return ""
    v, lo, hi = _num(value), _num(nmin), _num(nmax)
    if v is not None:
        if hi is not None and v > hi:
            gap = abs(gap)
        elif lo is not None and v < lo:
            gap = -abs(gap)
    return _signed(gap)


def _screened_table(screened: list[tuple[str, str, int, dict[str, Any]]]) -> str:
    """One row per screened value across the whole area. A day rejected on the
    1-day value is usually rejected again inside the 7- and 30-day windows, so
    rows are deduplicated per (station, date, element) keeping the shortest
    window: that is the raw reading the reviewer wants to see."""
    header = ["Station", "Date", "Element", "Value", "Nbr min", "Nbr max", "Gap"]
    best: dict[tuple[str, str, str], tuple[int, list[Any]]] = {}
    for sid, element, k, d in screened:
        station = str(_pick(d, "station_id", "station", default=sid))
        el = str(_pick(d, "element", default=element) or "")
        when = fmt_date(_pick(d, "date", "end_date", "begin_date"))
        key = (station, when, el)
        if key in best and best[key][0] <= k:
            continue
        nmin, nmax = _neighbour_bounds(d)
        best[key] = (
            k,
            [
                station,
                when,
                el,
                _fmt1(d.get("value")),
                _fmt1(nmin),
                _fmt1(nmax),
                _gap_text(d, d.get("value"), nmin, nmax),
            ],
        )
    body = [cells for _, cells in best.values()]
    body.sort(key=lambda c: (str(c[1]), str(c[0]), str(c[2])))
    out = _md_table(header, body[:MAX_SCREENED_ROWS])
    if len(body) > MAX_SCREENED_ROWS:
        out += f"\n\n... {len(body) - MAX_SCREENED_ROWS} more"
    return out


def _break_text(b: dict[str, Any]) -> str:
    year = _pick(b, "break_year", "year")
    shift = _num(_pick(b, "shift", "step"))
    kind = str(_pick(b, "kind", default="") or "")
    text = f"{fmt_value(year)}" if year is not None else ""
    tail = []
    if shift is not None:
        tail.append(f"{shift:+.1f}")
    if kind and kind != "step":
        tail.append(kind)
    return f"{text} ({', '.join(tail)})" if tail else text


def _element_breaks(
    el: str, d: dict[str, Any], ev: dict[str, Any], cached: list[dict[str, Any]] | None
) -> list[dict[str, Any]]:
    """Breaks for one element: the coverage entry's own list first, then the
    finding's, then the station_breaks table handed in by write_report."""
    raw = d.get("breaks")
    if raw is None:
        top = ev.get("breaks")
        if isinstance(top, dict):
            raw = top.get(el)
        elif isinstance(top, list):
            raw = [b for b in top if isinstance(b, dict) and b.get("element") in (el, None)]
    if raw is None and cached:
        raw = [b for b in cached if b.get("element") == el]
    if isinstance(raw, list):
        return [b if isinstance(b, dict) else {"break_year": b} for b in raw]
    return []


def _coverage_lines(rows: list[dict[str, Any]], sid: str, ctx: _Ctx) -> list[str]:
    lines = []
    cached = ctx.breaks.get(sid)
    for r in rows:
        ev = _ev(r)
        elements = ev.get("elements")
        items: list[tuple[str, Any]] = []
        if isinstance(elements, dict):
            items = [(str(k), v) for k, v in elements.items()]
        elif isinstance(elements, list):
            items = [
                (str(_pick(d, "element", "name", default="")), d)
                for d in elements
                if isinstance(d, dict)
            ]
        for el, d in sorted(items, key=lambda kv: _element_rank(kv[0])):
            if not isinstance(d, dict):
                continue
            first, last = _pick(d, "first_date", "first"), _pick(d, "last_date", "last")
            span = f"{fmt_value(first)} to {fmt_value(last)}" if first or last else "no data"
            cy = _pick(d, "complete_years", "complete")
            text = f"- {el}: {span}"
            if cy is not None:
                text += f", {fmt_value(cy)} complete years"
            brk = [_break_text(b) for b in _element_breaks(el, d, ev, cached)]
            if brk:
                text += "; breaks " + ", ".join(t for t in brk if t)
            lines.append(text)
    if not lines and cached:
        by_el: dict[str, list[str]] = {}
        for b in cached:
            by_el.setdefault(str(b.get("element") or ""), []).append(_break_text(b))
        for el, texts in sorted(by_el.items(), key=lambda kv: _element_rank(kv[0])):
            lines.append(f"- {el}: breaks " + ", ".join(t for t in texts if t))
    return lines


def _anomaly_sort_key(r: dict[str, Any]) -> tuple:
    ev = _ev(r)
    direction = str(ev.get("direction") or "")
    return (
        _element_rank(ev.get("element")),
        _int(ev.get("k_days")) or 0,
        0 if direction == "high" else 1,
        str(r.get("title") or ""),
    )


def _lead_event(ev: dict[str, Any]) -> dict[str, Any]:
    events = ev.get("events")
    if isinstance(events, list) and events and isinstance(events[0], dict):
        return events[0]
    return {}


def _regime_text(lead: dict[str, Any], ev: dict[str, Any]) -> str:
    """'before 1994' / 'after 1994': which side of a suspected station break
    the event sits on, blank when it sits with the bulk of the record."""
    regime = _pick(lead, "regime", default=ev.get("regime"))
    if regime in (None, ""):
        return ""
    year = _int(_pick(lead, "break_year", "regime_break_year", default=ev.get("break_year")))
    return f"{regime} {year}" if year is not None else str(regime)


def _element_unit(el: str, k: int | None, ev: dict[str, Any]) -> str:
    """The unit of one anomaly row's value.

    A k-day row is the MEAN of its days, not their total, so precipitation is
    millimetres per day: the wettest week at Fort Smith reads 39.7 in the
    evidence and rained 278 mm, and labelling that cell 'mm' understates the
    week sevenfold. Temperatures are already a daily mean at every k. The
    detector's own 'unit' wins when it writes one."""
    unit = _pick(ev, "unit", "units")
    if unit:
        return str(unit)
    if el == "PRCP" and k is not None and k > 1:
        return "mm/day"
    return UNITS.get(el, "")


def _anomaly_table(rows: list[dict[str, Any]]) -> str:
    header = ["What", "Date(s)", "Value", "Clim. mean", "Anomaly", "z / ratio", "RP/Y", "Regime"]
    body = []
    for r in sorted(rows, key=_anomaly_sort_key):
        ev, lead = _ev(r), _lead_event(_ev(r))
        el = str(ev.get("element") or "")
        k = _int(ev.get("k_days"))
        what = " ".join(x for x in (el, f"{k}d" if k else "", str(ev.get("direction") or "")) if x)
        b = _pick(lead, "begin_date", "date", default=r.get("begin_date"))
        e = _pick(lead, "end_date", "date", default=r.get("end_date"))
        b, e = fmt_date(b), fmt_date(e)
        dates = f"{b} to {e}" if b and e and b != e else (b or e)
        unit = _element_unit(el, k, ev)
        value = _fmt1(lead.get("value"))
        value_text = f"{value} {unit}".strip() if value else ""
        z, ratio = _num(lead.get("z")), _num(lead.get("ratio"))
        zr = (
            f"{_zero(z, 1):.1f}"
            if z is not None
            else (f"{_zero(ratio, 1):.1f}x" if ratio is not None else "")
        )
        rp = _num(_pick(lead, "return_period_years", "rp", default=r.get("return_period_years")))
        years = _int(_pick(lead, "years_in_pool", "years", default=ev.get("years_in_pool")))
        if rp is not None and years is not None:
            rpy = f"{rp:.0f}/{years}"
        else:
            rpy = fmt_return_period(rp)
        body.append(
            [
                what or _title(r),
                dates,
                value_text,
                _fmt1(_pick(lead, "climatology_mean", "clim_mean")),
                _signed(lead.get("anomaly")),
                zr,
                rpy,
                _regime_text(lead, ev),
            ]
        )
    return _md_table(header, body)


def _absolute_kind(d: dict[str, Any], ev: dict[str, Any]) -> str:
    """What an absolute row is the extreme of. The detector names the element
    and direction on the finding, not on each row, so the kind is built here:
    one row per kind survives, which is what 'hottest, coldest, wettest' means."""
    kind = _pick(d, "kind", "label")
    if kind is not None:
        return str(kind)
    element = str(_pick(d, "element", default=ev.get("element")) or "")
    direction = str(_pick(d, "direction", default=ev.get("direction")) or "")
    if element == "PRCP":
        return {"high": "wettest day", "low": "driest day"}.get(direction, f"extreme {element}")
    word = {"high": "highest", "low": "lowest"}.get(direction, "extreme")
    return f"{word} {element}".strip()


def _absolute_table(rows: list[dict[str, Any]]) -> str:
    """The k = 1 findings' raw extremes, one row per kind: the detector lists
    its top few values per kind and only the first is the record."""
    seen: set[str] = set()
    body = []
    for r in sorted(rows, key=_anomaly_sort_key):
        ev = _ev(r)
        k = _int(ev.get("k_days"))
        if k not in (None, 1):
            continue
        raw = ev.get("absolute")
        if isinstance(raw, dict):
            raw = [
                {"kind": kind, **(v if isinstance(v, dict) else {"value": v})}
                for kind, v in raw.items()
            ]
        if not isinstance(raw, list):
            continue
        for d in raw:
            if not isinstance(d, dict):
                continue
            kind = _absolute_kind(d, ev)
            if kind in seen:
                continue
            seen.add(kind)
            unit = str(_pick(d, "unit") or _element_unit(str(ev.get("element") or ""), k, ev))
            v = _fmt1(d.get("value"))
            body.append(
                [
                    kind,
                    fmt_date(_pick(d, "date", "end_date")),
                    f"{v} {unit}".strip() if v else "",
                ]
            )
    return _md_table(["Kind", "Date", "Value"], body) if body else ""


def _anomaly_station_block(sid: str, bucket: dict[str, list[dict[str, Any]]], ctx: _Ctx) -> str:
    everything = bucket["coverage"] + bucket["events"] + bucket["other"]
    name = next((n for n in (_name(r) for r in everything) if n), "")
    parts = [f"### {sid} {name}".rstrip()]
    cov = _coverage_lines(bucket["coverage"], sid, ctx)
    if cov:
        parts.append("\n".join(cov))
    if bucket["events"]:
        parts.append(_anomaly_table(bucket["events"]))
        absolute = _absolute_table(bucket["events"])
        if absolute:
            parts.append("**Absolute extremes**\n\n" + absolute)
    parts.extend(_generic_sections(bucket["other"], level=4))
    return "\n\n".join(parts)


def _render_anomaly(rows: list[dict[str, Any]], ctx: _Ctx) -> list[str]:
    screened: list[tuple[str, str, int, dict[str, Any]]] = []
    by_station: dict[str, dict[str, list[dict[str, Any]]]] = {}
    other = []
    for r in rows:
        ev, sid, title = _ev(r), str(r.get("subject") or ""), str(r.get("title") or "")
        so = ev.get("screened_out")
        if isinstance(so, list):
            element = str(ev.get("element") or "")
            k = _int(ev.get("k_days")) or 1
            screened.extend((sid, element, k, d) for d in so if isinstance(d, dict))
        has_events = isinstance(ev.get("events"), list)
        has_coverage = isinstance(ev.get("elements"), dict | list) or title == "Data coverage"
        if isinstance(so, list) and not has_events and not has_coverage:
            continue  # a finding that only carries the screen; the table above shows it
        if _is_regional(r, ctx.label):
            other.append(r)
            continue
        bucket = by_station.setdefault(sid, {"coverage": [], "events": [], "other": []})
        if has_coverage:
            bucket["coverage"].append(r)
        elif has_events:
            bucket["events"].append(r)
        else:
            bucket["other"].append(r)
    out = []
    if screened:
        out += ["### Screened out", _screened_table(screened)]
    out += [_anomaly_station_block(sid, by_station[sid], ctx) for sid in sorted(by_station)]
    return out + _generic_sections(other)


# --------------------------------------------------------------------------- seasonality


def _calendar_months(months: Any) -> list[Any] | None:
    """Twelve cells from whatever the calendar holds for one event type: a
    dict keyed by month, a bare 12-list, or the detector's per-type record
    with the counts under 'months'."""
    if isinstance(months, dict):
        if _is_monthly(months):
            return _month_cells(months)
        inner = _pick(months, "months", "days", "by_month", "counts")
        return _calendar_months(inner) if inner is not None else None
    if isinstance(months, list | tuple) and len(months) == 12:
        return list(months)
    return None


def _calendar_table(ev: dict[str, Any]) -> str:
    cal = ev.get("calendar")
    if not isinstance(cal, dict):
        return ""
    counts = ev.get("counts") if isinstance(ev.get("counts"), dict) else {}
    body, has_status = [], False
    for t in sorted(cal, key=str):
        cells = _calendar_months(cal[t])
        if cells is None:
            continue
        rec = cal[t] if isinstance(cal[t], dict) else {}
        total = counts.get(t)
        if total is None:
            total = _int(_pick(rec, "n_days", "days", "total"))
        if total is None:
            nums = [_num(c) for c in cells]
            total = (
                sum(n for n in nums if n is not None) if any(n is not None for n in nums) else None
            )
            total = _int(total)
        status = str(_pick(rec, "status", default="") or "")
        has_status = has_status or bool(status)
        body.append([t, *cells, total, status])
    if not body:
        return ""
    if has_status:
        return _md_table(["Type", *MONTHS, "Days", "Status"], body)
    return _md_table(["Type", *MONTHS, "Days"], [row[:-1] for row in body])


def _calendar_notes(ev: dict[str, Any]) -> str:
    """The calendar's own reporting-definition notes as bullets.

    A count that changed because the definition changed is not weather: only
    tornado, hail and wind exist before the 1996 schema and the severe-hail
    threshold rose in January 2010. METHOD tells the reader each calendar
    names the changes that touch its own types, so the calendar table cannot
    be the only thing that survives here."""
    raw = ev.get("notes")
    if not isinstance(raw, list):
        return ""
    lines = []
    for n in raw:
        text = str(n).replace("\r", " ").replace("\n", " ").strip()
        if text:
            lines.append(f"- {text}")
    return "\n".join(lines)


def _seasonality_tested_table(rows: list[dict[str, Any]]) -> str:
    header = [
        "Type",
        "County days",
        "Baseline days",
        "Baseline",
        "Peak county",
        "Peak baseline",
        "Shift d",
        "Displaced %",
        "q",
        "Holdout",
    ]
    body = []
    for r in sorted(rows, key=lambda r: (*_q_key(r), str(r.get("title") or ""))):
        ev = _ev(r)
        shift = _int(_pick(ev, "peak_shift_days", "shift_days", "peak_shift"))
        tv = _displaced_pct(ev)
        body.append(
            [
                _pick(ev, "event_type", "type", default=_title(r)),
                _pick(ev, "county_n", "county_days", "n_county"),
                _pick(ev, "baseline_n", "baseline_days", "n_baseline"),
                _baseline_text(ev),
                _pick(ev, "peak_county", "county_peak"),
                _pick(ev, "peak_baseline", "baseline_peak"),
                f"{shift:+d}" if shift is not None else "",
                f"{tv:.0f}" if tv is not None else "",
                fmt_q(r.get("q_value")),
                r.get("holdout") or "",
            ]
        )
    return _md_table(header, body)


def _seasonality_county_block(fips: str, bucket: dict[str, list[dict[str, Any]]], ctx: _Ctx) -> str:
    everything = bucket["calendar"] + bucket["tested"] + bucket["other"]
    label = next((n for n in (_name(r) for r in everything) if n), "")
    if not label:
        ev = _ev(everything[0]) if everything else {}
        county, st = _pick(ev, "county_name", "county"), _pick(ev, "state", "st")
        label = ", ".join(str(x) for x in (county, st) if x)
    parts = [f"### {label} ({fips})" if label else f"### {fips}"]
    for r in bucket["calendar"]:
        ev = _ev(r)
        table = _calendar_table(ev)
        if table:
            parts.append(table)
        notes = _calendar_notes(ev)
        if notes:
            parts.append(notes)
    if bucket["tested"]:
        parts += ["**Tested**", _seasonality_tested_table(bucket["tested"])]
        for r in sorted(bucket["tested"], key=_q_key):
            q = _num(r.get("q_value"))
            detail = (r.get("detail") or "").strip()
            if q is not None and q < DETAIL_Q and detail:
                parts.append(f"**{_title(r)}** (q {fmt_q(q)})\n\n{detail}")
    parts.extend(_generic_sections(bucket["other"], level=4))
    return "\n\n".join(parts)


def _render_seasonality(rows: list[dict[str, Any]], ctx: _Ctx) -> list[str]:
    by_county: dict[str, dict[str, list[dict[str, Any]]]] = {}
    other = []
    for r in rows:
        ev = _ev(r)
        if _is_regional(r, ctx.label):
            other.append(r)
            continue
        bucket = by_county.setdefault(
            str(r.get("subject") or ""), {"calendar": [], "tested": [], "other": []}
        )
        if isinstance(ev.get("calendar"), dict):
            bucket["calendar"].append(r)
        elif _is_tested(r) or ("event_type" in ev and "peak_shift_days" in ev):
            bucket["tested"].append(r)
        else:
            bucket["other"].append(r)
    out = [_seasonality_county_block(f, by_county[f], ctx) for f in sorted(by_county)]
    return out + _generic_sections(other)


# --------------------------------------------------------------------------- trend


def _series_name(r: dict[str, Any], ev: dict[str, Any]) -> str:
    """The column header for one series. 'label' is the readable name
    ('annual precipitation'); 'series' is the key ('prcp_total')."""
    return str(_pick(ev, "label", "series", "variable", "quantity", default="") or "") or _title(r)


def _agree_text(ev: dict[str, Any]) -> str:
    agree = _int(_pick(ev, "stations_agree", "n_agree", "agree", "agreeing"))
    total = _int(_pick(ev, "stations_total", "n_stations", "total_stations", "total"))
    stations = ev.get("stations")
    if isinstance(stations, list):
        if total is None:
            total = len(stations)
        if agree is None and all(isinstance(s, dict) for s in stations):
            flags = [_pick(s, "agrees", "agree", "same_sign") for s in stations]
            if any(f is not None for f in flags):
                agree = sum(1 for f in flags if f)
    if agree is None and total is None:
        return ""
    return f"{fmt_value(agree)}/{fmt_value(total)}"


def _has_break(r: dict[str, Any], ev: dict[str, Any]) -> bool:
    if r.get("holdout") == "station-break":
        return True
    for k in (
        "break_year",
        "changepoint_year",
        "changepoint",
        "breaks",
        "segments",
        "segment",
        "note",
    ):
        v = ev.get(k)
        if isinstance(v, list | dict):
            if v:
                return True
        elif v not in (None, False, 0, ""):
            return True
    return False


def _trend_p(r: dict[str, Any], ev: dict[str, Any]) -> float | None:
    p = _num(_pick(ev, "mk_p", "p_mk", "p"))
    return p if p is not None else _num(r.get("p_value"))


def _composite_text(ev: dict[str, Any]) -> str:
    """'4 of 28, 1942-2025': the station set the composite slope was actually
    fitted on, and its window.

    The detector parks both in the evidence precisely because 'across 28
    stations' would read as the composite's denominator. It is not: Oklahoma's
    annual mean daily high shows 30/114 agreeing beside a composite of 9
    stations, a denominator 12.7 times too large, and the report had no column
    that said so."""
    n = _int(_pick(ev, "n_composite_stations", "composite_stations", "n_composite"))
    total = _int(_pick(ev, "stations_total", "n_stations", "total_stations", "total"))
    w = _pick(ev, "composite_window", "window_years", "window")
    span = ""
    if isinstance(w, list | tuple) and len(w) >= 2:
        span = f"{fmt_value(w[0])}-{fmt_value(w[1])}"
    if n is None:
        return span
    count = f"{n} of {total}" if total is not None else str(n)
    return f"{count}, {span}" if span else count


def _windows_text(ev: dict[str, Any]) -> str:
    """'27/50': how many refitted start years keep the composite's sign. The
    column the Arkansas frost-days row needed: 51 of 82 stations agree, which
    reads as settled, while only 27 of 50 windows do, which is why the detector
    refused to name a direction."""
    ws = ev.get("window_sensitivity")
    if not isinstance(ws, dict):
        return ""
    same, n = _int(_pick(ws, "same_sign", "agree")), _int(_pick(ws, "n_windows", "windows", "n"))
    if same is None or n is None:
        return ""
    return f"{same}/{n}"


def _median_station_text(ev: dict[str, Any]) -> str:
    v = _num(
        _pick(ev, "median_station_slope_per_decade", "median_slope_per_decade", "median_slope")
    )
    return "" if v is None else f"{_zero(v, 3):+.3g}"


def _coherent_text(ev: dict[str, Any]) -> str:
    v = ev.get("coherent")
    return "" if not isinstance(v, bool) else ("yes" if v else "no")


TREND_LEGEND = (
    "Composite is the stations the composite slope was fitted on, out of every station with a "
    "fitted slope, and the years it spans; the 'Stations agree' denominator is the larger set, "
    "not the composite's. Median station is the median of the per-station slopes, in the unit of "
    "the Per decade column. Windows agree counts the start years the detector refitted from that "
    "keep the composite's sign. Coherent is the detector's own verdict on whether a direction is a "
    "network signal at all: 'no' means it declined to name one, whatever the other columns look "
    "like, and the title in the Summary says so. A 'yes' is not the converse -- the detector can "
    "be coherent and still find the composite indistinguishable from no trend -- so the title, "
    "not this column, is where it commits."
)


def _trend_regional_table(rows: list[dict[str, Any]]) -> str:
    header = [
        "Series",
        "Change",
        "Per decade",
        "p",
        "q",
        "Composite",
        "Stations agree",
        "Windows agree",
        "Median station",
        "Coherent",
        "Holdout",
    ]
    body = []
    for r in sorted(rows, key=lambda r: (*_q_key(r), str(r.get("title") or ""))):
        ev = _ev(r)
        body.append(
            [
                _series_name(r, ev),
                _trend_change_text(ev),
                _trend_slope_text(r, ev),
                fmt_q(_trend_p(r, ev)),
                fmt_q(r.get("q_value")),
                _composite_text(ev),
                _agree_text(ev),
                _windows_text(ev),
                _median_station_text(ev),
                _coherent_text(ev),
                r.get("holdout") or "",
            ]
        )
    return _md_table(header, body) + "\n\n" + TREND_LEGEND


# The detector appends its station-coherence sentence to any result that is not
# coherent, including one that failed on window sensitivity alone, so Arkansas
# frost days carries "Fewer than half the stations trend the composite's way"
# beside the 51 of 82 in its own row. Rendering that paragraph would print a
# self-contradiction, so the guard drops exactly those details and nothing else;
# it stops firing the moment trend.py names the test that failed.
_STATION_COHERENCE_CLAIM = "fewer than half the stations"


def _trend_detail_is_sound(r: dict[str, Any], ev: dict[str, Any]) -> bool:
    detail = str(r.get("detail") or "")
    if _STATION_COHERENCE_CLAIM not in detail.lower():
        return True
    agree = _int(_pick(ev, "stations_agree", "n_agree", "agree", "agreeing"))
    total = _int(_pick(ev, "stations_total", "n_stations", "total_stations", "total"))
    return not (agree is not None and total and agree * 2 > total)


def _trend_regional_notes(rows: list[dict[str, Any]]) -> str:
    """Each series' detail under the Regional table, keyed by series rather
    than by the area label every regional row shares. This is where the
    composite roster, the individually-significant counts and the two spatial
    half p-values live; the table has room for none of them."""
    parts = []
    for r in sorted(rows, key=lambda r: (*_q_key(r), str(r.get("title") or ""))):
        ev = _ev(r)
        detail = " ".join((r.get("detail") or "").split())
        if detail and _trend_detail_is_sound(r, ev):
            parts.append(f"- **{_series_name(r, ev)}** {detail}")
    return "\n".join(parts)


def _trend_excluded_notes(regional: list[dict[str, Any]]) -> str:
    """The stations left out of the composite after a suspected break, with the
    detector's reason, deduplicated across series.

    A station excluded for a break and a station that never had thirty complete
    years are the same blank cell in the per-station table, and the difference
    exists nowhere else in either output file."""
    seen: dict[tuple[str, str], str] = {}
    for r in regional:
        raw = _ev(r).get("excluded")
        if not isinstance(raw, list):
            continue
        for x in raw:
            if not isinstance(x, dict):
                continue
            sid = str(_pick(x, "station_id", "station", "id", default="") or "")
            why = " ".join(str(_pick(x, "reason", "why", "note", default="") or "").split())
            if sid and why:
                seen.setdefault((sid, why), str(_pick(x, "name", default="") or ""))
    if not seen:
        return ""
    lines = []
    for (sid, why), name in sorted(seen.items()):
        who = f"{sid} {name}".strip()
        lines.append(f"- **{who}** {why}")
    head = "Excluded from the composite (a blank cell above may be this, not a short record):"
    return "\n".join([head, "", *lines])


def _trend_station_table(rows: list[dict[str, Any]], series_order: list[str]) -> str:
    cells: dict[tuple[str, str], dict[str, str]] = {}
    units: dict[str, str] = {}
    for r in rows:
        ev = _ev(r)
        s = _series_name(r, ev)
        if s not in series_order:
            series_order.append(s)
        unit = str(_pick(ev, "unit", "units") or "").strip()
        if unit and s not in units:
            units[s] = unit
        slope = _num(_pick(ev, "slope_per_decade", "per_decade", "slope"))
        if slope is None:
            slope = _num(r.get("effect_size"))
        text = "" if slope is None else f"{slope:+.3g}"
        p = _trend_p(r, ev)
        if text and p is not None and p < SIGNIFICANT_P:
            text += P_MARK
        if text and _has_break(r, ev):
            text += BREAK_MARK
        cells.setdefault((str(r.get("subject") or ""), _name(r)), {})[s] = text
    header = ["Station", "Name"]
    header += [f"{s} ({units[s]}/decade)" if s in units else f"{s} (/decade)" for s in series_order]
    body = [
        [sid, name, *[c.get(s, "") for s in series_order]]
        for (sid, name), c in sorted(cells.items())
    ]
    legend = (
        f"{P_MARK} Mann-Kendall p < {SIGNIFICANT_P:g}; {BREAK_MARK} a suspected break or "
        "two-segment fit inside the series."
    )
    return _md_table(header, body) + "\n\n" + legend


def _station_rows_from_regional(regional: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A regional finding may carry its per-station slopes as a list instead
    of the detector writing one finding per station. Lift them into rows."""
    lifted = []
    for r in regional:
        ev = _ev(r)
        stations = ev.get("stations")
        if not isinstance(stations, list):
            continue
        for s in stations:
            if not isinstance(s, dict):
                continue
            sid = _pick(s, "station_id", "station", "id")
            if sid is None:
                continue
            lifted.append(
                {
                    "subject": str(sid),
                    "subject_name": _pick(s, "name", default=""),
                    "evidence": {"unit": ev.get("unit"), **s, "label": _series_name(r, ev)},
                }
            )
    return lifted


def _series_rows(r: dict[str, Any], ev: dict[str, Any]) -> list[dict[str, Any]]:
    """One station's finding carries every series it fitted as a list under
    'rows'; the per-station table wants one row per series, so split it."""
    raw = _pick(ev, "rows", "series_rows")
    if not isinstance(raw, list):
        return []
    out = []
    for s in raw:
        if isinstance(s, dict) and _pick(s, "label", "series", "variable", "quantity") is not None:
            out.append({**r, "evidence": {"name": ev.get("name"), **s}})
    return out


def _render_trend(rows: list[dict[str, Any]], ctx: _Ctx) -> list[str]:
    regional, station, other = [], [], []
    for r in rows:
        ev = _ev(r)
        if _is_regional(r, ctx.label):
            regional.append(r)
            continue
        split = _series_rows(r, ev)
        if split:
            station.extend(split)
        elif (
            _pick(ev, "label", "series", "variable", "quantity") is not None
            or _num(_pick(ev, "slope_per_decade", "per_decade", "slope")) is not None
        ):
            station.append(r)
        else:
            other.append(r)
    out = []
    series_order: list[str] = []
    if regional:
        out += ["### Regional", _trend_regional_table(regional), _trend_regional_notes(regional)]
        series_order = [_series_name(r, _ev(r)) for r in regional]
        series_order = list(dict.fromkeys(series_order))
    if not station:
        station = _station_rows_from_regional(regional)
    if station:
        out += [
            "### Per station",
            _trend_station_table(station, series_order),
            _trend_excluded_notes(regional),
        ]
    return out + _generic_sections(other)


# --------------------------------------------------------------------------- markdown


RENDERERS = {
    "records": _render_records,
    "anomaly": _render_anomaly,
    "seasonality": _render_seasonality,
    "trend": _render_trend,
}


def method_text(detector: str, overrides: dict[str, str] | None = None) -> str:
    """The detector module's METHOD paragraph(s), or '' when the module has
    none, cannot be imported, or the name is not even a module name. Any
    failure is swallowed: another builder may be mid-edit on that file."""
    if overrides is not None and detector in overrides:
        return overrides[detector] or ""
    if not detector.isidentifier():
        return ""
    try:
        mod = importlib.import_module(f"wxledger.{detector}")
    except Exception:
        return ""
    text = getattr(mod, "METHOD", "")
    return str(text).strip() if isinstance(text, str) else ""


def _render_detector(det: str, rows: list[dict[str, Any]], ctx: _Ctx) -> list[str]:
    renderer = RENDERERS.get(det, _render_generic)
    try:
        parts = renderer(rows, ctx)
    except Exception:
        parts = _generic_sections(rows)
    return [p for p in parts if p]


def render_markdown(
    rows: list[dict[str, Any]],
    *,
    label: str | None = None,
    generated: datetime | None = None,
    breaks: dict[str, list[dict[str, Any]]] | None = None,
    coverage: dict[str, dict[str, Any]] | None = None,
    methods: dict[str, str] | None = None,
) -> str:
    """The whole findings.md for one area, from ledger rows as dicts.

    rows are what load_findings returns (or any dicts with the same keys;
    missing keys read as None). label defaults to the rows' area column.
    breaks maps station id to station_breaks rows for the coverage lines;
    coverage is load_coverage's map, which separates a decade a station did
    not observe from one it observed and set no record in; methods overrides
    the METHOD text per detector (tests, mostly)."""
    rows = _sorted_rows(list(rows))
    if label is None:
        label = next((str(r["area"]) for r in rows if r.get("area")), "findings")
    ctx = _Ctx(label=label, breaks=dict(breaks or {}), coverage=dict(coverage or {}))
    when = (generated or utcnow()).strftime("%Y-%m-%d %H:%M:%S UTC")
    n = len(rows)
    n_tested = sum(1 for r in rows if _is_tested(r))
    kinds = {k: set() for k in ("station", "county", "area")}
    for r in rows:
        kinds[_subject_kind(r, label)].add(str(r.get("subject") or ""))
    head = [
        f"# {label}",
        f"generated {when}, {_plural(n, 'finding')}, {n_tested} tested (with q), "
        f"{n - n_tested} descriptive; {_plural(len(kinds['station']), 'station')}, "
        f"{_plural(len(kinds['county']), 'county', 'counties')}",
    ]
    if not rows:
        head.append("No findings recorded for this area. Run `wxledger scan` first.")
        return "\n\n".join([*head, _how_to_read(rows)]) + "\n"

    out = [*head, _how_to_read(rows), "## Summary", _summary_table(rows, label)]
    by_detector: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_detector.setdefault(str(r.get("detector") or ""), []).append(r)
    for det in sorted(by_detector, key=_detector_rank):
        out.append(f"## {det}")
        method = method_text(det, methods)
        if method:
            out.append(method)
        out.extend(_render_detector(det, by_detector[det], ctx))
    return "\n\n".join(out) + "\n"


# --------------------------------------------------------------------------- ledger io


def load_findings(con: duckdb.DuckDBPyConnection, area_label: str) -> list[dict[str, Any]]:
    """Every finding for one area as dicts, evidence parsed from JSON, with
    subject_name joined from stations or counties.

    Findings are a few hundred rows per area at most, so pulling them into
    Python is fine here; this is not a nationwide table."""
    cur = con.execute(
        f"SELECT {_select_sql(MD_COLUMNS)} {_FROM_SQL} WHERE f.area = ? {ORDER_SQL}", [area_label]
    )
    cols = [c[0] for c in cur.description]
    rows = [dict(zip(cols, rec, strict=True)) for rec in cur.fetchall()]
    for r in rows:
        r["evidence"] = _coerce_evidence(r.get("evidence"))
    return rows


def load_breaks(
    con: duckdb.DuckDBPyConnection, station_ids: list[str]
) -> dict[str, list[dict[str, Any]]]:
    """station_breaks rows for these stations, keyed by station id, as dicts
    named by the table's columns (so a column added later comes along)."""
    ids = list(dict.fromkeys(s for s in station_ids if s))
    if not ids:
        return {}
    ph = ", ".join("?" for _ in ids)
    try:
        cur = con.execute(
            f"SELECT * FROM station_breaks WHERE station_id IN ({ph}) "
            "ORDER BY station_id, element, break_year",
            ids,
        )
        cols = [c[0] for c in cur.description]
        recs = cur.fetchall()
    except duckdb.Error:
        return {}
    out: dict[str, list[dict[str, Any]]] = {}
    for rec in recs:
        d = dict(zip(cols, rec, strict=True))
        out.setdefault(str(d.get("station_id")), []).append(d)
    return out


# records.series folds Feb 29 onto Feb 28 (series.with_doy) so a calendar day
# keeps one index in every year; the years-before rule counts earlier years per
# that index, so this has to fold the same way or the counts drift by a day
# every fourth year. value is NOT NULL in the schema, so a NaN is the only bad
# row the loader can leave behind and series.load_series drops it here too.
_DOY_SQL = (
    "dayofyear(date) - CASE WHEN dayofyear(date) > 59 AND year(date) % 4 = 0 "
    "AND (year(date) % 100 <> 0 OR year(date) % 400 = 0) THEN 1 ELSE 0 END"
)


def load_coverage(
    con: duckdb.DuckDBPyConnection,
    station_ids: list[str],
    *,
    min_years_per_date: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Which decades each station observed TMAX or TMIN in, the first year it
    did, and -- given the years-before rule's threshold -- which decades a
    record could have been set in at all.

    The decade table's `by_decade` fabricates a zero for every decade of the
    station's span, so a decade with no thermometer reading at all prints the
    same '0:0' as a decade that was tested and set nothing -- Wister 3S reads
    0:0 for the 1980s and 1990s, in which it recorded nothing -- and so does a
    decade too early in the record for any day to have `min_years_per_date`
    earlier years behind it. daily_obs is the only place either difference
    exists until the detector carries it.

    `evaluable_decades` reproduces records._evaluable in SQL: distinct
    (element, calendar day, year), the count of earlier years on the same
    calendar day, and the decades in which at least one day clears the bar. It
    costs a window function over the stations' temperature rows -- 3.9 s for
    Arkansas's 214 stations against 1.5 s for the plain aggregate, on a 56 M row
    daily_obs -- which is why the threshold is a parameter: a caller without it
    gets the cheap query and the renderer falls back to what a first year alone
    can prove. Both are one grouped aggregate, not a pull: a few hundred rows
    come back for a whole state."""
    ids = list(dict.fromkeys(s for s in station_ids if s))
    if not ids:
        return {}
    ph = ", ".join("?" for _ in ids)
    where = f"station_id IN ({ph}) AND element IN ('TMAX', 'TMIN') AND NOT isnan(value)"
    if min_years_per_date is None:
        sql = (
            "SELECT station_id, (year(date) // 10) * 10 AS decade, min(year(date)) AS first_year, "
            f"NULL AS evaluable FROM daily_obs WHERE {where} GROUP BY 1, 2"
        )
    else:
        sql = (
            f"WITH days AS (SELECT station_id, element, year(date) AS yr, {_DOY_SQL} AS doy "
            f"FROM daily_obs WHERE {where} GROUP BY 1, 2, 3, 4), "
            "ranked AS (SELECT station_id, yr, row_number() OVER "
            "(PARTITION BY station_id, element, doy ORDER BY yr) - 1 AS n_before FROM days) "
            "SELECT station_id, (yr // 10) * 10 AS decade, min(yr) AS first_year, "
            f"count(*) FILTER (WHERE n_before >= {int(min_years_per_date)}) AS evaluable "
            "FROM ranked GROUP BY 1, 2"
        )
    try:
        recs = con.execute(sql, ids).fetchall()
    except duckdb.Error:
        return {}
    out: dict[str, dict[str, Any]] = {}
    for sid, decade, first_year, evaluable in recs:
        cov = out.setdefault(str(sid), {"decades": set(), "first_year": None})
        cov["decades"].add(int(decade))
        first = _int(first_year)
        if first is not None and (cov["first_year"] is None or first < cov["first_year"]):
            cov["first_year"] = first
        if evaluable is not None:
            seen = cov.setdefault("evaluable_decades", set())
            if _num(evaluable):
                seen.add(int(decade))
    return out


def write_csv(con: duckdb.DuckDBPyConnection, area_label: str, path: Path) -> Path:
    """COPY the area's findings to CSV.

    COPY cannot take a prepared parameter and neither can CREATE VIEW, so the
    area goes in through a session variable read by a TEMP view; a relation's
    create_view() would persist into the ledger file. The view is dropped
    either way."""
    con.execute(f"SET VARIABLE {_CSV_VAR} = ?", [area_label])
    con.execute(
        f"CREATE OR REPLACE TEMP VIEW {_CSV_VIEW} AS "
        f"SELECT {_select_sql(CSV_COLUMNS, flat_detail=True)} {_FROM_SQL} "
        f"WHERE f.area = getvariable('{_CSV_VAR}') {ORDER_SQL}"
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
    stations = [
        str(r.get("subject") or "") for r in rows if _subject_kind(r, area.label) == "station"
    ]
    breaks = load_breaks(con, stations)
    # Only records rows: 'min_years' means a different run parameter on anomaly
    # and trend, and _min_years_before accepts that spelling too.
    coverage = load_coverage(
        con,
        stations,
        min_years_per_date=_min_years_before([r for r in rows if r.get("detector") == "records"]),
    )
    md_path = out_dir / "findings.md"
    # newline="\n": the CSV next to it comes out of DuckDB with LF, and a report
    # that is byte-identical across platforms diffs cleanly.
    md_path.write_text(
        render_markdown(rows, label=area.label, breaks=breaks, coverage=coverage),
        encoding="utf-8",
        newline="\n",
    )
    csv_path = write_csv(con, area.label, out_dir / "findings.csv")
    return [md_path, csv_path]
