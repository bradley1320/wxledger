"""Render an area's findings from the ledger to files a person can read.

Output is one folder per area under out/: findings.md for reading and
findings.csv for sorting in a spreadsheet. The markdown opens with a short
key, then a summary of the tested findings ranked by q, then one section per
detector rendered in that detector's own shape: records as area-wide tables,
anomaly as one compact block per station, seasonality as one block per
county, trend as two tables, scan as a table of clusters named by the counties
they cover, motifs as one block per station, sweep as its significant series
plus a census of how wide the search was. A detector this module does not know
falls back to a generic walk of each finding's evidence. Nothing here changes
the ledger; the report is a view of it.

The three wide engines change what "too long" means. records, anomaly,
seasonality and trend return tens to hundreds of rows each; sweep enumerates
thousands of series and scan every window in the area, so a section that
printed its input would be the whole document. Their renderers print the
significant rows and say how many they left out, and the summary gives every
detector the same room rather than letting the loudest one own it. findings.csv
still carries every row either way: the markdown is the reading copy, not the
archive. Measured on Van Buren (39 stations, 11 counties, 2026-09-05): 614
findings from the first four detectors render to 142 KB, and the same ledger
with scan's 32, motifs' 406 and sweep's 766 renders to 248 KB. The same
renderers unfixed produced 4.65 MB, 4.45 MB of it two engines' rows walked one
heading at a time.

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
DETECTOR_ORDER = (
    "records",
    "anomaly",
    "seasonality",
    "trend",
    "snow",
    "scan",
    "tracks",
    "motifs",
    "sweep",
)
MAX_TABLE_ROWS = 25
MAX_MARGIN_ROWS = 25
MAX_SCREENED_ROWS = 60
MAX_STR = 200
MAX_DEPTH = 3
# The summary used to print every tested row. That was fine while a detector
# ran a few hundred tests; sweep enumerates thousands of series and motifs
# returns two findings per station and element, so an uncapped summary would
# be most of the report -- and the loudest engine would own it. Each detector
# gets the same room, its best rows by q, and the count left out is printed.
MAX_SUMMARY_PER_DETECTOR = 20
MAX_CLUSTER_ROWS = 40  # scan
MAX_MOTIF_ROWS = 12  # motifs, per station and kind
MAX_SWEEP_ROWS = 40  # sweep, per section
# Of those 40, how many are held back for the smallest q values the interest
# ranking would otherwise cut. See _sweep_shown.
SWEEP_Q_RESERVE = 8
MAX_CENSUS_WINDOWS = 24  # sweep, rows in the search-size table
# The generic walk: an unknown detector, or a renderer that raised. One
# heading per finding, so this is the cap that keeps a wide engine from
# becoming the whole document. See _capped_generic.
MAX_GENERIC_SECTIONS = 60
DETAIL_Q = 0.1  # seasonality findings under this q print their detail paragraph
SIGNIFICANT_P = 0.05  # marker threshold in the trend per-station table
SIGNIFICANT_Q = 0.05  # what scan and sweep call significant when they rank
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
# Tied q-values are common -- BY's step-up gives whole runs of rows the same q
# -- and a tie used to fall through to the station name, so motifs' lowest-p row
# ranked 273rd and never reached the summary's twenty. p breaks the tie first.
ORDER_SQL = (
    "ORDER BY (f.q_value IS NULL), f.q_value ASC NULLS LAST, f.p_value ASC NULLS LAST, "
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
    # 5-digit FIPS -> 'Crawford County, AR'. A spatial cluster is a place, and
    # a reader should never have to decode a centroid; write_report fills this
    # from the counties table for every FIPS the ledger mentions.
    counties: dict[str, str] = field(default_factory=dict)


def _detector_rank(name: str) -> tuple[int, str]:
    return (DETECTOR_ORDER.index(name) if name in DETECTOR_ORDER else len(DETECTOR_ORDER), name)


def _q_key(r: dict[str, Any]) -> tuple[int, float]:
    q = _num(r.get("q_value"))
    return (1, 0.0) if q is None else (0, q)


def _significant(r: dict[str, Any], level: float = SIGNIFICANT_Q) -> bool:
    """Does this row clear the display threshold?

    Written out rather than spelled `(_num(r['q_value']) or 1.0) <= level`,
    which is what two sections used to say and which is wrong at exactly the
    place it matters: a q of 0.0 is falsy, so `or 1.0` turned the strongest
    finding a run can produce into the weakest. q reaches 0.0 whenever a
    detector's smallest p underflows -- records' binomtest is exactly 0.0 at
    1,100 record days to 0 (measured), and BH carries a zero straight
    through -- and the ledger's q is a plain DOUBLE that no engine-side floor
    here can be relied on to have shaped. The symptom was a report whose
    sweep section said 'No series reached q <= 0.05' above a summary listing
    that series at '<0.001'. A missing or non-finite q is not significant."""
    q = _num(r.get("q_value"))
    return q is not None and q <= level


def _sorted_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Same order as ORDER_SQL, so rows handed in unsorted still come out
    tested-first by q, then descriptive by detector and subject."""

    def key(r: dict[str, Any]) -> tuple:
        p = _num(r.get("p_value"))
        return (
            *_q_key(r),
            math.inf if p is None else p,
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
    """'area' | 'county' | 'cluster' | 'station'.

    scan's subject is the cluster it found -- '35.582,-94.236 r=42km' -- which
    is neither a station nor a county, and counting it as a station put four
    circles in the header's station count and sent them to load_breaks as
    station ids. The detector decides, because only the detector knows."""
    if _is_regional(r, label):
        return "area"
    if re.fullmatch(r"\d{5}", str(r.get("subject") or "")):
        return "county"
    return "cluster" if str(r.get("detector") or "") in ("scan", "tracks") else "station"


def _name(r: dict[str, Any]) -> str:
    """Station or county name: the ledger join first, the evidence second."""
    n = r.get("subject_name")
    if n and n != "area":
        return str(n)
    n = _pick(_ev(r), "name", "station_name")
    return "" if n is None else str(n)


def _where(r: dict[str, Any], label: str, ctx: _Ctx | None = None) -> str:
    if _is_regional(r, label):
        return "area"
    if _subject_kind(r, label) == "cluster":
        # A cluster's subject is its centre and radius ('35.314,-93.803
        # r=25km'). The summary is where most readers meet it, and a centroid
        # there undoes the whole point of naming the counties further down.
        place = _cluster_place(_ev(r), ctx or _Ctx(label=label), [])
        if place:
            return place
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
        elif det == "scan":
            obs, exp, rr = _cluster_counts(ev)
            if rr is not None:
                counts = f" ({obs:g} vs {exp:.1f})" if obs is not None and exp is not None else ""
                return f"RR {rr:.2f}{counts}"
        elif det == "tracks":
            obs = _num(ev.get("observed"))
            exp = _tracks_expected(ev)
            if obs is not None and exp:
                return f"O/E {obs / exp:.2f} ({obs:g} vs {exp:.1f} days)"
        elif det == "sweep":
            interest = _sweep_interest(r, ev)
            effect = fmt_effect(r.get("effect_size"))
            if interest is not None:
                score = f"interest {interest:.3g}"
                return f"{effect}, {score}" if effect else score
    except Exception:
        pass
    return fmt_effect(r.get("effect_size"))


# --------------------------------------------------------------------------- head and summary


def fdr_method(detector: str) -> str:
    """'bh' or 'by': the FDR procedure the detector module declares, read the
    way cli reads it, so the document names the correction each family actually
    got. A module that cannot be imported or declares none is 'bh', the
    default every detector was written to."""
    if not detector.isidentifier():
        return "bh"
    try:
        mod = importlib.import_module(f"wxledger.{detector}")
    except Exception:
        return "bh"
    method = getattr(mod, "FDR", "bh")
    return method if method in ("bh", "by") else "bh"


def _q_methods(detectors: list[str]) -> str:
    """'Benjamini-Hochberg for records and trend; Benjamini-Yekutieli, ...'."""
    by_method: dict[str, list[str]] = {"bh": [], "by": []}
    for d in detectors:
        by_method[fdr_method(d)].append(d)

    def names(ds: list[str]) -> str:
        return ds[0] if len(ds) == 1 else ", ".join(ds[:-1]) + " and " + ds[-1]

    parts = []
    if by_method["bh"]:
        parts.append(f"Benjamini-Hochberg for {names(by_method['bh'])}")
    if by_method["by"]:
        parts.append(
            f"Benjamini-Yekutieli for {names(by_method['by'])}, whose families can pull in "
            "opposite directions, where Benjamini-Hochberg's guarantee does not hold"
        )
    return "; ".join(parts)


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
    # One FDR family per detector is the contract every detector is written to,
    # and it is also the one thing this document does to the arithmetic: n
    # families each controlled at 0.05 is not one document controlled at 0.05.
    # Under the global null with independent tests, Simes' identity makes each
    # family's chance of at least one rejection exactly 0.05, so the document's
    # is 1 - 0.95^n. Measured end to end through this renderer over 2,000 null
    # draws (every p drawn Uniform(0,1), seven families): 610 draws showed at
    # least one row at q <= 0.05, 0.305 with a 95% Wilson interval of 0.285 to
    # 0.326, against the 0.302 the formula gives. Stating it is the difference
    # between a reader who discounts one loud row in a quiet report and a
    # reader who believes it.
    ordered = sorted(n_tests, key=_detector_rank)
    methods = f": {_q_methods(ordered)}" if ordered else ""
    n_families = len({str(r.get("detector") or "") for r in rows if _is_tested(r)})
    family_note = ""
    if n_families > 1:
        chance = 1.0 - (1.0 - SIGNIFICANT_Q) ** n_families
        family_note = (
            f" Within one detector, never across the report: {n_families} detectors ran tests "
            f"here, so even on data with no signal at all this document would be expected to "
            f"show at least one row at q <= {SIGNIFICANT_Q:g} about {chance * 100:.0f}% of the "
            "time (measured through this renderer on 2,000 null draws: 30.5%, 95% CI 28.5-32.6%)."
        )
    return "\n".join(
        [
            "## How to read",
            "",
            "- **Candidate.** Every row is a claim the scan could not rule out on its own. "
            "Review tries to kill each one (station history, reporting change, known climate "
            "signal, chance given how many tests ran); nothing here is a conclusion.",
            f"- **q.** False-discovery rate within one detector run for this area (tests per "
            f"detector: {tests}){methods}. A q of 0.05 means about one row in twenty at that "
            f"level is chance. A raw p is never shown on its own.{family_note}",
            "- **Effect.** records: record-high days to record-low days (H:L) in the window. "
            "seasonality: percent of the county's storm days that would have to move to match "
            "the baseline calendar, and the shift of the peak in days (negative = earlier). "
            "trend: change per decade in the series' own unit (mm, degC, days). scan: relative "
            "risk of the cluster against its stratum's own baseline, with observed against "
            "expected. tracks: separate storm days with a tornado in the window over the days "
            "its background expects. sweep: the series' own effect and the engine's interest "
            "score, which is "
            "what its ranking means. anomaly and motifs rows carry no test: a return period "
            "capped at the record length, or a distance to the nearest matching shape, is a "
            "rank, not a probability.",
            "- **Nobody asked these questions.** scan, motifs and sweep enumerate their own "
            "hypotheses -- every cluster of every event type in every stratum, every station's "
            "own least-repeated window, every series at every window -- so the number of tests "
            "behind one row is large and stated, and the q column is the only thing standing "
            "between the reader and a search that was designed to find something. sweep's "
            "section prints its census for exactly that reason.",
            "- **Holdout.** records: 'station-break' means a suspected station change (from "
            "station_breaks) sits inside the record period, so the count is right and the cause "
            "is probably the instrument. seasonality: 'sign+p', the second half of the record "
            "repeats the sign of the departure with a permutation p below 0.1 ('confirmed') or "
            "does not ('unconfirmed'). trend and sweep: the two halves of the station set agree "
            "in sign. scan: the cluster is re-tested on the era's second half. motifs: "
            "'station-break' again, the shape is dated within a year of a suspected station "
            "change. 'n/a' means no holdout applies.",
            "- **Standing caveat.** Hundreds of tests ran, and q values near the threshold with "
            "small effects are what chance looks like; storm report counts rose severalfold "
            "after about 1990 from radar, spotters and population, not from more storms. A step "
            "at one station is the station, not the weather, until its history (HOMR) says "
            "otherwise.",
        ]
    )


def _summary_table(rows: list[dict[str, Any]], label: str, ctx: _Ctx | None = None) -> str:
    # The one ordering, not a copy of it: a copy here kept breaking q ties by
    # station name after _sorted_rows learned to break them by p.
    tested = _sorted_rows([r for r in rows if _is_tested(r)])
    if not tested:
        return "No tested findings: every row in this area is descriptive."
    shown, dropped = _summary_rows(tested)
    show_status = any((r.get("status") or "candidate") != "candidate" for r in tested)
    header = ["Detector", "Where", "Finding", "q", "Effect", "Holdout"]
    if show_status:
        header.append("Status")
    body = []
    for r in shown:
        cells = [
            r.get("detector") or "",
            _where(r, label, ctx),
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
    table = _md_table(header, body)
    if dropped:
        table += (
            f"\n\n... {_plural(dropped, 'more tested row')} not shown here; every one of them "
            "is in its detector's section below and in findings.csv."
        )
    return table


def _summary_rows(tested: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """(rows to print, rows left out). Each detector's best MAX_SUMMARY_PER_DETECTOR
    by q, in the q order the caller already sorted them into.

    One rule rather than a global cap, because the failure is not length but
    monopoly: motifs found the same near-zero precipitation shape at 26
    stations in one Van Buren run, every one of them at q below 0.001, and a
    cap by rank alone would have pushed every other detector's findings off
    the page with 26 restatements of one thing. What is left out is counted
    under the table and lives in its detector's own section."""
    keep: list[dict[str, Any]] = []
    per: dict[str, int] = {}
    for r in tested:
        det = str(r.get("detector") or "")
        per[det] = per.get(det, 0) + 1
        if per[det] <= MAX_SUMMARY_PER_DETECTOR:
            keep.append(r)
    return keep, len(tested) - len(keep)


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


def _one_line(exc: BaseException) -> str:
    for line in str(exc).splitlines():
        if line.strip():
            return line.strip()
    return exc.__class__.__name__


def _capped_generic(rows: list[dict[str, Any]], level: int = 3) -> list[str]:
    """The generic walk, but never the whole document.

    One heading and one evidence table per finding is fine for the tens of
    rows a question-led detector returns and ruinous for the thousands a wide
    engine returns: the first render of this report was 4.65 MB, 4.45 MB of it
    two engines walked one heading at a time. Any path that can meet a wide
    engine's row count -- a detector this module has never heard of, or a
    renderer that raised -- comes through here instead, best rows by q first."""
    ordered = _sorted_rows(rows)
    out = [_finding_section(r, level) for r in ordered[:MAX_GENERIC_SECTIONS]]
    if len(ordered) > MAX_GENERIC_SECTIONS:
        out.append(
            f"... {len(ordered) - MAX_GENERIC_SECTIONS} more finding(s), ranked after these by "
            "q; every one of them is in findings.csv."
        )
    return out


def _render_generic(rows: list[dict[str, Any]], ctx: _Ctx) -> list[str]:
    return _capped_generic(rows)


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


# --------------------------------------------------------------------------- places


def _fips(x: Any) -> str | None:
    """A 5-digit county FIPS from whatever the evidence holds.

    JSON has no fixed-width integers, so an engine that puts a FIPS through
    int() writes 5033 for Crawford County and 40001 for Adair. Both spellings
    resolve here; anything else is not a FIPS and comes back None rather than
    reaching the counties table as a bad key."""
    if x is None or isinstance(x, bool):
        return None
    if isinstance(x, int):
        return f"{x:05d}" if 1000 <= x <= 99999 else None
    s = str(x).strip()
    if re.fullmatch(r"\d{5}", s):
        return s
    return "0" + s if re.fullmatch(r"\d{4}", s) else None


def _county_label(fips: str, ctx: _Ctx, fallback: Any = None) -> str:
    name = ctx.counties.get(fips) or (str(fallback).strip() if fallback else "")
    return f"{_escape_cell(name)} ({fips})" if name else fips


def _county_labels(raw: Any, ctx: _Ctx, *, counts: bool = False) -> list[str]:
    """Named counties from a list of FIPS, a list of {fips, name} records, a
    FIPS-keyed dict, or a single one of any of those. A plain string that is
    not a FIPS is taken as a name already written out. `counts` appends the
    per-county number the engine attached, which is how a reader sees that a
    cluster is one county with thirty reports rather than six with five."""
    if raw is None:
        return []
    if isinstance(raw, dict):
        items: list[Any] = (
            [raw]
            if any(k in raw for k in ("fips", "county_fips", "county"))
            else [{"fips": k, "name": v} for k, v in raw.items()]
        )
    elif isinstance(raw, list | tuple):
        items = list(raw)
    else:
        items = [raw]
    out: list[str] = []
    for x in items[: MAX_TABLE_ROWS * 4]:
        n = None
        if isinstance(x, dict):
            f = _fips(_pick(x, "fips", "county_fips", "county", "id"))
            name = _pick(x, "name", "county_name", "label")
            n = _int(_pick(x, "n", "count", "observed", "n_events"))
        else:
            f, name = _fips(x), None
        if f is not None:
            text = _county_label(f, ctx, name)
        elif isinstance(x, str) and x.strip():
            text = _escape_cell(x)
        else:
            continue
        out.append(f"{text}: {n}" if counts and n is not None else text)
    return list(dict.fromkeys(out))


def _county_fips_in(rows: list[dict[str, Any]]) -> list[str]:
    """Every county FIPS the ledger's evidence mentions, for load_county_names.

    Deliberately shallow and key-driven rather than a walk of every value: a
    five-digit number in some engine's unrelated field is not a county, and a
    recursive scan of thousands of sweep rows to find out would cost more than
    the join it feeds."""
    keys = (
        "counties",
        "county_fips",
        "county_list",
        "covered_counties",
        "centre_county",
        "center_county",
        "centre_fips",
        "center_fips",
    )
    out: list[str] = []
    for r in rows:
        ev = _ev(r)
        buckets = [ev]
        clusters = ev.get("clusters")
        if isinstance(clusters, list):
            buckets += [c for c in clusters if isinstance(c, dict)]
        for d in buckets:
            for k in keys:
                v = d.get(k)
                if v is None:
                    continue
                if isinstance(v, dict):
                    v = list(v.keys())
                items = v if isinstance(v, list | tuple) else [v]
                for x in items:
                    f = _fips(
                        _pick(x, "fips", "county_fips", "county", "id")
                        if isinstance(x, dict)
                        else x
                    )
                    if f:
                        out.append(f)
    return list(dict.fromkeys(out))


# --------------------------------------------------------------------------- scan


def _coords_text(ev: dict[str, Any]) -> str:
    """The cluster centre as coordinates: the last resort, never the first."""
    c = _pick(ev, "centre", "center", "centroid", "origin")
    lat = lon = None
    if isinstance(c, dict):
        lat, lon = _num(_pick(c, "lat", "latitude", "y")), _num(_pick(c, "lon", "lng", "x"))
    elif isinstance(c, list | tuple) and len(c) >= 2:
        lat, lon = _num(c[0]), _num(c[1])
    if lat is None:
        lat = _num(_pick(ev, "centre_lat", "center_lat", "lat"))
    if lon is None:
        lon = _num(_pick(ev, "centre_lon", "center_lon", "lon"))
    return "" if lat is None or lon is None else f"{lat:.2f}, {lon:.2f}"


def _cluster_place(ev: dict[str, Any], ctx: _Ctx, counties: list[str]) -> str:
    """Where the cluster is, in words. A centroid tells a reader nothing they
    can check, so the county at the centre comes first, then the county roster,
    and the coordinates only when nothing else was written down."""
    f = _fips(_pick(ev, "centre_county", "center_county", "centre_fips", "center_fips"))
    if f is not None:
        return _county_label(f, ctx, _pick(ev, "centre_name", "center_name", "county_name"))
    # centre_label is what scan.py writes: the nearest county centroid's name,
    # resolved when the cluster was found rather than here.
    name = _pick(ev, "centre_label", "center_label", "centre_name", "center_name", "place", "near")
    if name:
        return _escape_cell(str(name))
    if counties:
        return counties[0] + (f" +{len(counties) - 1}" if len(counties) > 1 else "")
    return _coords_text(ev)


def _radius_text(ev: dict[str, Any]) -> str:
    """Kilometres, with a decimal below ten.

    A radius of exactly zero is the smallest thing the grid can resolve, not a
    missing value and not a point: the strongest cluster in the real Van Buren
    run is one 0.1 degree cell, and both '0' and '0.1' in a Radius column read
    as a renderer that lost a number. So a zero says which cell size it means,
    the way the engine's own title does."""
    km = _num(_pick(ev, "radius_km", "radius", "r_km"))
    if km is None:
        mi = _num(_pick(ev, "radius_mi", "radius_miles"))
        km = None if mi is None else mi * 1.609344
    if km is None:
        return ""
    if km <= 0:
        deg = _num(_pick(ev, "grid_deg", "cell_deg", "grid"))
        return f"1 cell ({deg:g} deg)" if deg else "1 cell"
    return f"{km:.0f}" if km >= 10 else f"{km:.1f}"


def _stratum_text(ev: dict[str, Any]) -> str:
    """The least-biased subset the cluster was counted in: 'EF1+', 'hail with
    a measured magnitude', 'all reports'. Storm reports track observers, so a
    cluster without its stratum is not readable evidence."""
    v = _pick(ev, "stratum", "subset", "strata", "restriction", "filter", "stratum_label")
    if isinstance(v, dict):
        v = _pick(v, "label", "name", "rule")
    return "" if v is None else _escape_cell(str(v))


def _cluster_counts(ev: dict[str, Any]) -> tuple[float | None, float | None, float | None]:
    obs = _num(_pick(ev, "observed", "n_observed", "obs", "count", "n"))
    exp = _num(_pick(ev, "expected", "n_expected", "exp", "baseline_expected"))
    rr = _num(_pick(ev, "relative_risk", "rr", "risk_ratio", "ratio", "lift"))
    if rr is None and obs is not None and exp:
        rr = obs / exp
    return obs, exp, rr


def _is_cluster(ev: dict[str, Any]) -> bool:
    """A row that describes one cluster, as opposed to a scan-wide note."""
    if not ev:
        return False
    obs, exp, rr = _cluster_counts(ev)
    return (obs is not None and exp is not None) or rr is not None


def _scan_clusters(rows: list[dict[str, Any]]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """(row, cluster evidence) pairs. An engine may write one finding per
    cluster or one finding carrying a list of them; both arrive here."""
    out: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for r in rows:
        ev = _ev(r)
        nested = ev.get("clusters")
        if isinstance(nested, list) and any(isinstance(c, dict) for c in nested):
            for c in nested:
                if isinstance(c, dict):
                    out.append((r, {**{k: v for k, v in ev.items() if k != "clusters"}, **c}))
        elif _is_cluster(ev):
            out.append((r, ev))
    return out


def _cluster_sort_key(pair: tuple[dict[str, Any], dict[str, Any]]) -> tuple:
    r, ev = pair
    rr = _cluster_counts(ev)[2]
    return (*_q_key(r), -(rr or 0.0), str(r.get("title") or ""))


SCAN_LEGEND = (
    "Expected is not events per unit area: an area with more roads and more people reports more "
    "of everything, so the baseline is this place's own share of ALL reports in the same period, "
    "or a stratum chosen to be reportable at a constant rate (a tornado rated F1/EF1 and up, hail "
    "with a measured size). Relative risk is observed over expected inside the cluster against "
    "the same outside it, on that baseline. A cluster "
    "is named by the counties it covers, and the counties are the claim -- the radius is how the "
    "search was cut, not a boundary anybody drew."
)


def _scan_cluster_table(pairs: list[tuple[dict[str, Any], dict[str, Any]]], ctx: _Ctx) -> str:
    header = [
        "Type",
        "Stratum",
        "Centre",
        "Radius km",
        "Years",
        "Observed",
        "Expected",
        "RR",
        "q",
        "Holdout",
    ]
    body = []
    for r, ev in pairs[:MAX_CLUSTER_ROWS]:
        obs, exp, rr = _cluster_counts(ev)
        counties = _county_labels(
            _pick(ev, "counties", "county_fips", "county_list", "covered_counties"), ctx
        )
        body.append(
            [
                _cluster_type(r, ev),
                _stratum_text(ev),
                _cluster_place(ev, ctx, counties),
                _radius_text(ev),
                _window(r, ev),
                "" if obs is None else f"{obs:g}",
                "" if exp is None else f"{exp:.1f}",
                "" if rr is None else f"{rr:.2f}",
                fmt_q(r.get("q_value")),
                r.get("holdout") or "",
            ]
        )
    out = _md_table(header, body)
    if len(pairs) > MAX_CLUSTER_ROWS:
        out += f"\n\n... {len(pairs) - MAX_CLUSTER_ROWS} more cluster(s), in findings.csv"
    return out + "\n\n" + SCAN_LEGEND


def _cluster_type(r: dict[str, Any], ev: dict[str, Any]) -> str:
    """The event type a cluster is made of. `parent_type` is scan.py's: a
    stratum's parent, so 'Tornado (F1/EF1+)' still reads as Tornado in the
    Type column and keeps the restriction in the Stratum column beside it."""
    v = _pick(ev, "event_type", "type", "parent_type", "element")
    return _escape_cell(str(v)) if v is not None else _title(r)


def _flags_text(ev: dict[str, Any]) -> str:
    """The engine's own reasons to distrust its cluster. Never suppressed: a
    scan that flags its finding as possible bookkeeping has done the reader's
    hardest work, and burying it in the CSV would waste it."""
    raw = _pick(ev, "reporting_flags", "flags", "warnings")
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        return ""
    return "; ".join(_escape_cell(str(x)) for x in raw if str(x).strip())


def _split_off_flags(detail: Any, flags: str) -> tuple[str, str]:
    """(detail without the engine's reporting sentence, that sentence).

    An engine is free to write its flags into the detail paragraph as well as
    into the evidence, and scan.py does. Printing both is a restatement;
    printing only the detail's copy means the caveat is whatever survives the
    truncation. Removing it from the paragraph is the only arrangement where
    the reader always gets the whole warning exactly once.
    """
    text = " ".join(str(detail or "").split())
    if not flags:
        return text, ""
    # _escape_cell caps each flag at MAX_STR, so a long one is a prefix of
    # what the detail holds; match on the part that is certainly verbatim.
    stem = flags.split("...")[0]
    if stem and stem in text:
        text = text.replace(stem, "")
        text = re.sub(r"(?:\breporting checks:)?[\s;.]*$", "", text, flags=re.I).rstrip()
    return text, flags


def _scan_significant_notes(pairs: list[tuple[dict[str, Any], dict[str, Any]]], ctx: _Ctx) -> str:
    """One block per significant cluster: the counties it covers, whatever the
    engine flagged about it, and its own detail paragraph.

    Only the significant ones. The county roster is what a reviewer walks
    county by county, and printing it for every window the sweep looked at
    would bury the handful that mean anything; the rest are one table row each
    above, and every one of them is in findings.csv."""
    lines: list[str] = []
    for r, ev in pairs:
        if not _significant(r):
            continue
        q = _num(r.get("q_value"))
        counties = _county_labels(
            _pick(ev, "counties", "county_fips", "county_list", "covered_counties"),
            ctx,
            counts=True,
        )
        where = "; ".join(counties[:MAX_TABLE_ROWS])
        if len(counties) > MAX_TABLE_ROWS:
            where += f"; +{len(counties) - MAX_TABLE_ROWS} more"
        place = _cluster_place(ev, ctx, [])
        head = f"{_title(r)}"
        if place and place not in head:
            head += f" -- {place}"
        lines.append(f"- **{head}** (q {fmt_q(q)})")
        if where:
            lines.append(f"  - Counties: {where}")
        else:
            # A deficit cluster can hold no reports of its type at all, so the
            # engine has no county breakdown to give: say that, rather than
            # 'none recorded', which reads as a renderer that lost them.
            obs = _cluster_counts(ev)[0]
            why = (
                "no reports of this type inside the circle"
                if obs is not None and obs == 0
                else "no county breakdown recorded"
            )
            lines.append(f"  - Counties: {why}; centred on {place or 'an unnamed point'}")
        detail, flags = _split_off_flags(r.get("detail"), _flags_text(ev))
        # Never suppressed and never truncated. scan.py appends its own
        # reporting-check sentence to the end of the detail paragraph, which
        # put the single most important caveat on a cluster in the last place
        # the 1,200-character cut reaches: on the real Van Buren ledger the
        # strongest cluster's anemometer warning printed as "...where
        # something was measuring: thi". So the sentence comes out of the
        # paragraph and gets a bullet of its own, above the detail.
        if flags:
            lines.append(f"  - Reporting checks: {flags}")
        if detail:
            lines.append(f"  - {truncate(detail, 1200)}")
    if not lines:
        return ""
    return "\n".join(["**The significant clusters**", "", *lines])


def _render_scan(rows: list[dict[str, Any]], ctx: _Ctx) -> list[str]:
    pairs = _scan_clusters(rows)
    keyed = {id(r) for r, _ in pairs}
    other = [r for r in rows if id(r) not in keyed]
    pairs.sort(key=_cluster_sort_key)
    out = []
    if pairs:
        n_sig = sum(1 for r, _ in pairs if _significant(r))
        out.append(f"{_plural(len(pairs), 'cluster')} reported, {n_sig} at q <= {SIGNIFICANT_Q:g}.")
        out += ["### Clusters", _scan_cluster_table(pairs, ctx)]
        notes = _scan_significant_notes(pairs, ctx)
        if notes:
            out.append(notes)
    return out + _generic_sections(other)


# --------------------------------------------------------------------------- tracks


TRACKS_LEGEND = (
    "Days is the test's unit: separate storm days on which a tornado track of that rating "
    "passed within the radius, each storm counted once however many tornadoes it laid down "
    "there. Tracks is the number of distinct SPC tracks in the same circle. Expected is the "
    "days the regional background predicts (Model bg), or that background times a population "
    "term fitted to the tracks, each tornado set against the census of its own decade (Model "
    "pop), so a hotspot on a town is judged against the extra tornadoes a town gets rated "
    "anyway. p is ranked against the largest excess (or deficit) anywhere in the sweep, so "
    "searching every centre, radius and rating is already paid for."
)


def _tracks_kind(ev: dict[str, Any]) -> str:
    return str(ev.get("kind") or "")


def _tracks_model(ev: dict[str, Any]) -> str:
    """'bg' (regional background) or 'pop' (background and population)."""
    return str(ev.get("model") or "")


def _tracks_expected(ev: dict[str, Any]) -> float | None:
    key = "expected_population" if ev.get("model") == "pop" else "expected_background"
    return _num(_pick(ev, key, "expected"))


def _tracks_where(ev: dict[str, Any], r: dict[str, Any], ctx: _Ctx) -> str:
    if _tracks_kind(ev) == "local":
        return _escape_cell(str(r.get("subject") or ctx.label))
    return _cluster_place(ev, ctx, []) or _escape_cell(str(r.get("subject") or ""))


def _tracks_depends(ev: dict[str, Any]) -> str:
    d = ev.get("depends_on_population")
    if d is True:
        return "yes"
    if d is False:
        return "no"
    return ""


def _tracks_test_table(pairs: list[tuple[dict[str, Any], dict[str, Any]]], ctx: _Ctx) -> str:
    header = [
        "Window",
        "Model",
        "Where",
        "Radius km",
        "Rating",
        "Years",
        "Days",
        "Tracks",
        "Expected",
        "O/E",
        "p",
        "q",
        "Depends on population",
        "Holdout",
    ]
    body = []
    for r, ev in pairs[:MAX_CLUSTER_ROWS]:
        obs = _num(ev.get("observed"))
        exp = _tracks_expected(ev)
        direction = "excess" if ev.get("direction") == "high" else "deficit"
        kind = "named point" if _tracks_kind(ev) == "local" else f"sweep {direction}"
        body.append(
            [
                kind,
                _tracks_model(ev),
                _tracks_where(ev, r, ctx),
                _radius_text(ev),
                _stratum_text(ev),
                _window(r, ev),
                "" if obs is None else f"{obs:g}",
                fmt_value(ev.get("tracks_within")) if ev.get("tracks_within") is not None else "",
                "" if exp is None else f"{exp:.1f}",
                "" if obs is None or not exp else f"{obs / exp:.2f}",
                fmt_q(_num(ev.get("p_value", r.get("p_value")))),
                fmt_q(r.get("q_value")),
                _tracks_depends(ev),
                r.get("holdout") or "",
            ]
        )
    out = _md_table(header, body)
    if len(pairs) > MAX_CLUSTER_ROWS:
        out += f"\n\n... {len(pairs) - MAX_CLUSTER_ROWS} more window(s), in findings.csv"
    return out + "\n\n" + TRACKS_LEGEND


def _tracks_notes(pairs: list[tuple[dict[str, Any], dict[str, Any]]], ctx: _Ctx) -> str:
    """Every tested window's detail, significant ones first. There are at most six, so
    none is cut: the population comparison and the holdout live in these paragraphs."""
    lines: list[str] = []
    for r, ev in sorted(pairs, key=lambda pr: (not _significant(pr[0]), *_q_key(pr[0]))):
        head = _title(r)
        mark = " (significant)" if _significant(r) else ""
        lines.append(f"- **{head}**{mark}")
        sec = ev.get("secondary_clusters")
        if isinstance(sec, list) and sec:
            parts = []
            for w in sec[:MAX_TABLE_ROWS]:
                if not isinstance(w, dict):
                    continue
                parts.append(
                    f"{fmt_value(w.get('observed'))} days against {fmt_value(w.get('expected'))} "
                    f"within {fmt_value(w.get('radius_km'))} km of "
                    f"{_escape_cell(str(w.get('centre_label') or ''))} (p "
                    f"{fmt_value(w.get('p_value'))})"
                )
            if parts:
                lines.append("  - Secondary windows, not separate tests: " + "; ".join(parts))
        detail = " ".join(str(r.get("detail") or "").split())
        if detail:
            lines.append(f"  - {truncate(detail, 2400)}")
    return "\n".join(["**The tested windows**", "", *lines]) if lines else ""


def _tracks_place_rows(
    rows: list[dict[str, Any]], ctx: _Ctx
) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    """(place name, count table, row) for the named point and each county centroid."""
    out: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    seen: set[str] = set()
    for r in rows:
        ev = _ev(r)
        table = ev.get("counts_here")
        if not isinstance(table, dict):
            continue
        kind = _tracks_kind(ev)
        if kind == "local":
            name = str(r.get("subject") or ctx.label)
        elif kind == "centroid":
            f = _fips(ev.get("county_fips") or r.get("subject"))
            name = _county_label(f, ctx, ev.get("centre_label")) if f else str(r.get("subject"))
        else:
            continue
        if name in seen:
            continue
        seen.add(name)
        out.append((name, table, r))
    return out


def _seq(v: Any, fmt: str = "{}") -> str:
    if not isinstance(v, list | tuple):
        return ""
    return "/".join(fmt.format(x) if _is_scalar(x) and x is not None else "" for x in v)


def _tracks_place_table(rows: list[dict[str, Any]], ctx: _Ctx) -> str:
    places = _tracks_place_rows(rows, ctx)
    if not places:
        return ""
    radii = ""
    for _, table, _ in places:
        radii = _seq(table.get("radii_km"), "{:g}")
        if radii:
            break
    header = [
        "Place",
        f"F1/EF1+ tracks within {radii} km, all years",
        "days",
        "track percentile",
        "since 1996",
        "days",
        "Expected days (bg), all years",
    ]
    body = []
    for name, table, _ in places[: MAX_TABLE_ROWS * 4]:
        a = (
            table.get("F1/EF1+ all years")
            if isinstance(table.get("F1/EF1+ all years"), dict)
            else {}
        )
        b = table.get("F1/EF1+ 1996+") if isinstance(table.get("F1/EF1+ 1996+"), dict) else {}
        body.append(
            [
                _escape_cell(name),
                _seq(a.get("tracks")),
                _seq(a.get("storm_days")),
                _seq(a.get("track_percentile"), "{:.0f}"),
                _seq(b.get("tracks")),
                _seq(b.get("storm_days")),
                _seq(a.get("expected_background"), "{:.1f}"),
            ]
        )
    return "\n\n".join(
        [
            "### How many times a tornado passed each named place",
            _md_table(header, body),
            "Every radius of the ladder, every place the selection names. The percentile is "
            "where the place's track count falls among every centre of the area's lattice; "
            "whether it is unusual is the test's answer in the windows above and in each "
            "row's own title, not its rank.",
        ]
    )


def _render_tracks(rows: list[dict[str, Any]], ctx: _Ctx) -> list[str]:
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    keyed: set[int] = set()
    for r in rows:
        ev = _ev(r)
        if _is_tested(r) and _tracks_kind(ev) in ("cluster", "local"):
            pairs.append((r, ev))
            keyed.add(id(r))
    pairs.sort(key=lambda pr: (*_q_key(pr[0]), str(pr[0].get("title") or "")))
    out: list[str] = []
    if pairs:
        n_sig = sum(1 for r, _ in pairs if _significant(r))
        out.append(f"{_plural(len(pairs), 'tested window')}, {n_sig} at q <= {SIGNIFICANT_Q:g}.")
        out += ["### Tested windows", _tracks_test_table(pairs, ctx)]
        notes = _tracks_notes(pairs, ctx)
        if notes:
            out.append(notes)
    place = _tracks_place_table(rows, ctx)
    if place:
        out.append(place)
        keyed |= {id(r) for _, _, r in _tracks_place_rows(rows, ctx)}
    other = [r for r in rows if id(r) not in keyed]
    return out + _capped_generic(other)


# --------------------------------------------------------------------------- motifs


def _as_date(x: Any) -> date | None:
    if isinstance(x, datetime):
        return x.date()
    if isinstance(x, date):
        return x
    m = re.match(r"\s*(\d{4})-(\d{2})-(\d{2})", str(x or ""))
    if not m:
        return None
    try:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None


def _span_text(d: Any) -> str:
    """One dated window as 'begin to end', or the single date it carries."""
    if not isinstance(d, dict):
        return fmt_date(_as_date(d)) or fmt_value(d)
    b = _pick(d, "begin_date", "start_date", "start", "date", "from")
    e = _pick(d, "end_date", "stop_date", "end", "to")
    bt, et = fmt_date(_as_date(b) or b), fmt_date(_as_date(e) or e)
    if bt and et and bt != et:
        return f"{bt} to {et}"
    return bt or et


def _item_date(d: Any) -> date | None:
    if not isinstance(d, dict):
        return _as_date(d)
    return _as_date(_pick(d, "begin_date", "start_date", "start", "date", "from"))


def _motif_items(ev: dict[str, Any], *keys: str) -> list[dict[str, Any]]:
    """The discords or motifs a finding carries, as a flat list of dicts.

    Accepts a list, an element-keyed dict of lists, or a finding that IS one
    item (an engine that writes one finding per discord)."""
    raw = _pick(ev, *keys)
    out: list[dict[str, Any]] = []
    if isinstance(raw, list):
        out = [x if isinstance(x, dict) else {"date": x} for x in raw]
    elif isinstance(raw, dict):
        for k, v in raw.items():
            if isinstance(v, list):
                out += [{"element": k, **x} for x in v if isinstance(x, dict)]
            elif isinstance(v, dict):
                out.append({"element": k, **v})
    return out[: MAX_MOTIF_ROWS * 4]


def _motif_pair(d: dict[str, Any]) -> tuple[Any, Any]:
    """The two halves of a motif, whichever way the engine spelled them.

    first_begin/second_begin are checked before 'first'/'second': motifs.py
    uses both, and its 'first' is the window's values (mean, min, max), not
    its dates, so a plain _pick on the shorter name reads the wrong thing."""
    if d.get("first_begin") is not None or d.get("second_begin") is not None:
        return (
            {"begin_date": d.get("first_begin"), "end_date": d.get("first_end")},
            {"begin_date": d.get("second_begin"), "end_date": d.get("second_end")},
        )
    a = _pick(d, "a", "left", "occurrence_a", "first")
    b = _pick(d, "b", "right", "occurrence_b", "second")
    if not isinstance(a, dict | str) or not isinstance(b, dict | str):
        a = _pick(d, "date_a", "begin_a", "start_a", "date")
        b = _pick(d, "date_b", "begin_b", "start_b", "match_date", "neighbour_date")
    if a is None and b is None:
        pair = _pick(d, "dates", "pair", "occurrences")
        if isinstance(pair, list | tuple) and len(pair) >= 2:
            a, b = pair[0], pair[1]
    return a, b


def _years_apart(d: dict[str, Any], a: Any, b: Any) -> str:
    given = _num(_pick(d, "gap_years", "years_apart", "apart_years"))
    if given is not None:
        return f"{given:.1f}"
    da, db = _item_date(a), _item_date(b)
    if da is None or db is None:
        return ""
    return f"{abs((db - da).days) / 365.25:.1f}"


def _motif_best(ev: dict[str, Any]) -> dict[str, Any] | None:
    """motifs.py writes one finding per (station, element, kind): the window it
    settled on lives in `best_slot` and the shape itself is that slot's first
    `top` entry. Flattened into one dict, it reads like any other item."""
    slot = ev.get("best_slot")
    if not isinstance(slot, dict):
        return None
    top = slot.get("top")
    item = top[0] if isinstance(top, list) and top and isinstance(top[0], dict) else {}
    merged = {k: v for k, v in slot.items() if k != "top"}
    merged.update(item)
    return merged


def _break_years(sid: str, ctx: _Ctx) -> list[int]:
    """Suspected step years at one station, whatever element they were found in.

    Not filtered to the element of the shape being marked, and deliberately:
    the homogeneity screen only tests TMAX and TMIN (differences between
    stations are too noisy for precipitation), so an element filter would mean
    no snow or rain shape could ever be marked -- and a station that moved in
    1994 moved its snow gauge too. trend.py flags a step against any break at
    the station for the same reason. Drifts are excluded; only a step is sharp
    enough to fake a shape."""
    out = []
    for b in ctx.breaks.get(sid, []):
        if str(b.get("kind") or "step") != "step":
            continue
        y = _int(_pick(b, "break_year", "year"))
        if y is not None:
            out.append(y)
    return sorted(set(out))


def _near_break(when: Any, sid: str, ctx: _Ctx) -> bool:
    d = _item_date(when)
    if d is None:
        return False
    return any(abs(d.year - y) <= 1 for y in _break_years(sid, ctx))


def _motif_break_line(sid: str, ctx: _Ctx) -> str:
    by_el: dict[str, list[str]] = {}
    for b in ctx.breaks.get(sid, []):
        by_el.setdefault(str(b.get("element") or ""), []).append(_break_text(b))
    if not by_el:
        return ""
    parts = [
        f"{el} " + ", ".join(t for t in texts if t)
        for el, texts in sorted(by_el.items(), key=lambda kv: _element_rank(kv[0]))
    ]
    return "Suspected station breaks: " + "; ".join(parts) + "."


def _motif_series_text(r: dict[str, Any], ev: dict[str, Any], d: dict[str, Any]) -> tuple[str, str]:
    element = str(_pick(d, "element", default=_pick(ev, "element", "series", default="")) or "")
    keys = ("effective_window_days", "window_days", "window", "m", "subsequence_days")
    win = _pick(d, *keys)
    if win is None:
        win = _pick(ev, *keys)
    return element, ("" if win is None else f"{fmt_value(win)}d" if _num(win) else fmt_value(win))


def _motif_distance(d: dict[str, Any]) -> str:
    """How far apart the two windows are, or the discord from its neighbour.
    motifs.py calls it `u` (a z-normalised Euclidean distance); other spellings
    are read too, and the correlation rides beside it when it is there."""
    dist = _num(_pick(d, "distance", "dist", "u", "profile", "mp"))
    if dist is None:
        return ""
    corr = _num(d.get("corr"))
    return f"{dist:.3g}" if corr is None else f"{dist:.3g} (r {corr:.2f})"


def _motif_sort(
    items: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]],
) -> list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]:
    """Most significant first, then by element. The block is capped, so the
    order decides which shapes a reader sees at all."""
    return sorted(items, key=lambda t: (*_q_key(t[0]), _element_rank(_motif_series_text(*t)[0])))


def _discord_table(
    items: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]], sid: str, ctx: _Ctx
) -> str:
    header = ["Element", "Window", "When", "Distance", "Effect", "q", "Note"]
    body = []
    for r, ev, d in _motif_sort(items)[:MAX_MOTIF_ROWS]:
        element, win = _motif_series_text(r, ev, d)
        when = _span_text(d)
        if _near_break(d, sid, ctx):
            when += BREAK_MARK
        note = str(_pick(d, "note", "why", "label", default="") or "")
        if not note and r.get("holdout") not in (None, "", "n/a"):
            note = str(r["holdout"])
        body.append(
            [
                element,
                win,
                when,
                _motif_distance(d),
                fmt_effect(_pick(r, "effect_size") or _pick(d, "effect_gumbel_scales", "z")),
                fmt_q(r.get("q_value")),
                _escape_cell(note),
            ]
        )
    out = _md_table(header, body)
    if len(items) > MAX_MOTIF_ROWS:
        out += f"\n\n... {len(items) - MAX_MOTIF_ROWS} more, in findings.csv"
    return out


def _motif_table(
    items: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]], sid: str, ctx: _Ctx
) -> str:
    header = ["Element", "Window", "First", "Second", "Years apart", "Distance", "q"]
    body = []
    for r, ev, d in _motif_sort(items)[:MAX_MOTIF_ROWS]:
        element, win = _motif_series_text(r, ev, d)
        a, b = _motif_pair(d)
        at, bt = _span_text(a), _span_text(b)
        if _near_break(a, sid, ctx):
            at += BREAK_MARK
        if _near_break(b, sid, ctx):
            bt += BREAK_MARK
        apart, dist = _years_apart(d, a, b), _motif_distance(d)
        body.append([element, win, at, bt, apart, dist, fmt_q(r.get("q_value"))])
    out = _md_table(header, body)
    if len(items) > MAX_MOTIF_ROWS:
        out += f"\n\n... {len(items) - MAX_MOTIF_ROWS} more, in findings.csv"
    return out


MOTIF_LEGEND = (
    f"{BREAK_MARK} dated within a year of a suspected station break: a shape that repeats at the "
    "year a station moved or changed instrument is the station, not the weather."
)


def _motifs_station_block(sid: str, bucket: dict[str, list[Any]], ctx: _Ctx) -> str:
    rows = bucket["rows"]
    name = next((n for n in (_name(r) for r in rows) if n), "")
    parts = [f"### {sid} {name}".rstrip()]
    tagged = [r for r in rows if r.get("holdout") == "station-break"]
    head = _motif_break_line(sid, ctx)
    if tagged and head:
        head += f" {_plural(len(tagged), 'finding')} here tagged station-break."
    elif tagged:
        head = f"{_plural(len(tagged), 'finding')} here tagged station-break."
    if head:
        parts.append(head)
    tables = []
    if bucket["discords"]:
        tables += [
            "**Discords** (the least like anything else in the record)",
            _discord_table(bucket["discords"], sid, ctx),
        ]
    if bucket["motifs"]:
        tables += [
            "**Motifs** (the closest repeat of one shape)",
            _motif_table(bucket["motifs"], sid, ctx),
        ]
    parts += tables
    # The legend only when something in the block actually wears the mark: a
    # station with no suspected break should not be told what the mark means.
    if any(BREAK_MARK in t for t in tables):
        parts.append(MOTIF_LEGEND)
    # A motifs engine may write one finding per (element, window) whether or
    # not it found anything, so the fallback is capped: a station with sixty
    # empty windows must not get sixty headings.
    rest = bucket["other"]
    parts.extend(_generic_sections(rest[:MAX_MOTIF_ROWS], level=4))
    if len(rest) > MAX_MOTIF_ROWS:
        parts.append(
            f"... {len(rest) - MAX_MOTIF_ROWS} more finding(s) for this station carry neither "
            "a discord nor a motif; they are in findings.csv."
        )
    return "\n\n".join(p for p in parts if p)


def _render_motifs(rows: list[dict[str, Any]], ctx: _Ctx) -> list[str]:
    by_station: dict[str, dict[str, list[Any]]] = {}
    other = []
    for r in rows:
        ev = _ev(r)
        if _is_regional(r, ctx.label):
            other.append(r)
            continue
        sid = str(r.get("subject") or "")
        bucket = by_station.setdefault(sid, {"rows": [], "discords": [], "motifs": [], "other": []})
        bucket["rows"].append(r)
        discords = _motif_items(ev, "discords", "discord", "anomalies")
        motifs = _motif_items(ev, "motifs", "motif", "pairs", "repeats")
        # motifs.py's own shape: one finding per (station, element, kind),
        # with the window it settled on and the shape it found in `best_slot`.
        best = _motif_best(ev)
        if best is not None:
            if str(ev.get("kind") or "").startswith("motif"):
                motifs.append(best)
            else:
                discords.append(best)
        bucket["discords"] += [(r, ev, d) for d in discords]
        bucket["motifs"] += [(r, ev, d) for d in motifs]
        if not discords and not motifs:
            bucket["other"].append(r)
    out = [_motifs_station_block(sid, by_station[sid], ctx) for sid in sorted(by_station)]
    return out + _generic_sections(other)


# --------------------------------------------------------------------------- sweep


def _sweep_label(r: dict[str, Any], ev: dict[str, Any]) -> str:
    return str(_pick(ev, "label", "series", "quantity", "variable", default="") or "") or _title(r)


def _sweep_window(ev: dict[str, Any]) -> str:
    w = _pick(ev, "window", "window_days", "window_label", "scale", "k_days")
    if w is None:
        return ""
    if isinstance(w, list | tuple) and len(w) >= 2:
        return f"{fmt_value(w[0])}-{fmt_value(w[1])}"
    n = _num(w)
    return f"{n:g}d" if n is not None else _escape_cell(str(w))


def _sweep_interest(r: dict[str, Any], ev: dict[str, Any]) -> float | None:
    v = _num(_pick(ev, "interest", "interest_score", "score", "surprise"))
    if v is not None:
        return v
    # No score of its own: rank by how small the q is, which is the only
    # ordering the engine has already committed to.
    q = _num(r.get("q_value"))
    return None if q is None else -math.log10(max(q, 1e-12))


def _is_series_row(ev: dict[str, Any]) -> bool:
    return any(
        ev.get(k) is not None
        for k in ("element", "series", "label", "window", "window_days", "interest")
    )


def _sweep_census(ev: dict[str, Any]) -> dict[str, dict[str, int]] | None:
    """element -> window -> series tested, from whatever the engine wrote.

    Accepts a nested dict, a flat element -> count dict, or a list of records
    with element/window/n. Returns None when the finding carries no census, so
    the renderer knows to count the rows it has instead."""
    raw = _pick(ev, "census", "series_tested", "tested_series", "search_size", "n_series")
    if raw is None:
        return None
    out: dict[str, dict[str, int]] = {}
    if isinstance(raw, dict):
        for el, v in raw.items():
            if isinstance(v, dict):
                inner = {str(w): _int(n) or 0 for w, n in v.items() if _int(n) is not None}
                if inner:
                    out[str(el)] = inner
            elif _int(v) is not None:
                out.setdefault(str(el), {})["all"] = _int(v) or 0
    elif isinstance(raw, list):
        for x in raw:
            if not isinstance(x, dict):
                continue
            el = str(_pick(x, "element", "series", default="") or "")
            w = _sweep_window(x) or "all"
            n = _int(_pick(x, "n", "n_series", "count", "series"))
            if el and n is not None:
                out.setdefault(el, {})[w] = out.setdefault(el, {}).get(w, 0) + n
    return out or None


def _window_sort_key(w: Any) -> tuple[int, float, str]:
    """Calendar order for a census column, not alphabetical order.

    A sweep's windows are a mix of day counts ('30d'), 'annual', season codes
    and month names, and sorting those as text puts April first and hides
    annual behind December."""
    s = str(w).strip().lower()
    digits = re.sub(r"[^0-9.]", "", s)
    if digits:
        n = _num(digits)
        if n is not None:
            return (0, n, s)
    if "annual" in s or s in ("all", "year", "yearly"):
        return (1, 0.0, s)
    for i, season in enumerate(SEASONS):
        if season.lower() in s:
            return (2, float(i), s)
    for token in re.findall(r"[a-z]+", s):
        if token in _MONTH_INDEX:
            return (3, float(_MONTH_INDEX[token]), s)
    return (4, 0.0, s)


def _census_table(census: dict[str, dict[str, int]]) -> str:
    """Series tested, windows down and elements across.

    Windows are the long axis -- a sweep may try every calendar month, every
    season and several day counts, while the elements are the handful the
    store holds -- so they are the rows. Past MAX_CENSUS_WINDOWS the rest
    collapse into one row, and the totals still add up."""
    elements = sorted(census, key=_element_rank)
    windows: list[str] = []
    for by_window in census.values():
        for w in by_window:
            if w not in windows:
                windows.append(w)
    windows.sort(key=_window_sort_key)
    shown, folded = windows[:MAX_CENSUS_WINDOWS], windows[MAX_CENSUS_WINDOWS:]

    def row(label: str, ws: list[str]) -> list[Any]:
        cells = [sum(census[el].get(w, 0) for w in ws) for el in elements]
        return [label, *cells, sum(cells)]

    body = [row(w, [w]) for w in shown]
    if folded:
        body.append(row(f"{len(folded)} more windows", folded))
    body.append(row("all", windows))
    return _md_table(["Window", *elements, "Series"], body)


def _effective_text(ev: dict[str, Any]) -> str:
    """The engine's own estimate of how many independent series it really had.

    sweep.py writes a dict (`effective_tests`) with two estimates, Li and Ji
    and the participation ratio; a simpler engine writes a bare number. Both
    come out as text for one sentence."""
    v = _pick(
        ev,
        "effective_series",
        "n_effective",
        "effective_independent_series",
        "n_eff",
        "effective_tests",
    )
    if isinstance(v, dict):
        n = _int(_pick(v, "m_eff_li_ji", "m_eff", "n_effective", "effective"))
        pr = _int(v.get("m_eff_participation_ratio"))
        if n is None:
            return "" if pr is None else str(pr)
        return f"{n} (or {pr} by the participation ratio)" if pr is not None else str(n)
    n = _int(v)
    return "" if n is None else str(n)


def _effective_note(ev: dict[str, Any]) -> str:
    """Why the engine could not estimate one, when it says so. sweep.py writes
    a note instead of a number when it has too few series to correlate."""
    v = _pick(ev, "effective_tests", "effective_series")
    if not isinstance(v, dict):
        return ""
    note = v.get("note")
    return _escape_cell(str(note)) if note else ""


def _sweep_totals(ev: dict[str, Any]) -> str:
    """The engine's own count of what it enumerated and what it tested.

    A census counted from the ledger says how many series arrived; this says
    how many were generated, which is the number the reader needs to see that
    the search was mechanical and not curated."""
    tested = _int(_pick(ev, "tested", "n_tested"))
    enumerated = _int(_pick(ev, "enumerated", "n_enumerated"))
    if tested is None and enumerated is None:
        return ""
    parts = []
    if tested is not None and enumerated is not None:
        parts.append(f"{tested:,} of {enumerated:,} enumerated series were tested")
    else:
        n = tested if tested is not None else enumerated
        parts.append(f"{n:,} series")
    collapsed = _int(_pick(ev, "collapsed_duplicates", "collapsed"))
    if collapsed:
        parts.append(f"{collapsed:,} collapsed as duplicates of another series")
    skipped = ev.get("skipped")
    if isinstance(skipped, dict):
        named = ", ".join(f"{k} {_int(v) or 0:,}" for k, v in skipped.items() if _int(v))
        if named:
            parts.append(f"skipped: {named}")
    return "; ".join(parts)


def _sweep_size_block(
    rows: list[dict[str, Any]], series: list[dict[str, Any]], census_rows: list[dict[str, Any]]
) -> str:
    """How wide the search was: series per element and window, what the engine
    enumerated to get there, and the effective-independent-series count when
    it estimated one.

    Neighbouring stations see the same weather and a 30-day window overlaps a
    90-day one, so the raw count of series is not the number of independent
    tests. When the engine says how many it thinks there really were, that
    number is what a reader should divide by."""
    census: dict[str, dict[str, int]] = {}
    effective = totals = why = ""
    for r in census_rows:
        ev = _ev(r)
        got = _sweep_census(ev)
        if got:
            for el, by_window in got.items():
                for w, n in by_window.items():
                    census.setdefault(el, {})[w] = max(census.setdefault(el, {}).get(w, 0), n)
        effective = effective or _effective_text(ev)
        totals = totals or _sweep_totals(ev)
        why = why or _effective_note(ev)
    counted = False
    if not census:
        counted = True
        for r in series:
            ev = _ev(r)
            el = str(_pick(ev, "element", "series", default="") or "?")
            w = _sweep_window(ev) or "all"
            census.setdefault(el, {})[w] = census.setdefault(el, {}).get(w, 0) + 1
    if not census:
        return ""
    parts = ["### The size of the search", _census_table(census)]
    if counted:
        parts.append(
            "Counted from the series that reached the ledger, because the engine published no "
            "census of its own; the search was at least this wide."
        )
    tail = []
    if totals:
        tail.append(totals)
    n_tests = max((_int(r.get("n_tests")) or 0 for r in rows), default=0)
    if n_tests:
        tail.append(f"{n_tests:,} tests entered the FDR step")
    if effective:
        tail.append(f"the engine puts the effective number of independent series at {effective}")
    elif why:
        tail.append(f"the engine could not estimate an effective series count ({why})")
    else:
        tail.append(
            "the engine reported no effective-independent-series figure, so neighbouring "
            "stations and overlapping windows are counted here as if they were independent"
        )
    text = "; ".join(tail)
    # Not .capitalize(): that would lowercase the rest of the sentence and
    # 'FDR' with it.
    parts.append(text[:1].upper() + text[1:] + ".")
    for r in census_rows:
        detail = " ".join((r.get("detail") or "").split())
        if detail:
            parts.append(detail)
    return "\n\n".join(parts)


SWEEP_LEGEND = (
    "Every row is a composite over the stations that hold the series, not one station. Effect is "
    "the composite slope per decade in the series' own unit; Stations agree and Windows agree are "
    "the coherence counts (how many stations trend the composite's way, and how many refitted "
    "start years keep its sign); Coherent is the engine's verdict on whether a direction may be "
    "named at all. Interest is the engine's own ranking score, not a probability -- q is the only "
    "column that says anything about chance."
)


def _sweep_table(rows: list[dict[str, Any]], label: str) -> str:
    header = [
        "Series",
        "Element",
        "Window",
        "Effect",
        "Stations agree",
        "Windows agree",
        "Interest",
        "q",
        "Coherent",
        "Holdout",
    ]
    body = []
    show_where = any(not _is_regional(r, label) for r in rows)
    if show_where:
        header.insert(1, "Where")
    for r in rows:
        ev = _ev(r)
        interest = _sweep_interest(r, ev)
        cells = [
            _sweep_label(r, ev),
            _pick(ev, "element", default=""),
            _sweep_window(ev),
            _trend_slope_text(r, ev),
            _agree_text(ev),
            _windows_text(ev),
            "" if interest is None else f"{interest:.3g}",
            fmt_q(r.get("q_value")),
            _coherent_text(ev),
            r.get("holdout") or "",
        ]
        if show_where:
            cells.insert(1, _where(r, label))
        body.append(cells)
    return _md_table(header, body) + "\n\n" + SWEEP_LEGEND


def _sweep_rank(r: dict[str, Any]) -> tuple:
    interest = _sweep_interest(r, _ev(r))
    return (-(interest if interest is not None else -1e18), *_q_key(r), str(r.get("title") or ""))


def _sweep_shown(sig: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """(rows to print, how many were pulled back in by q).

    The engine's interest score decides the order, which is the point of an
    unled search -- but interest and q are different axes, and a cut by
    interest alone can drop the single most significant series in the run.
    Measured before this reserve existed: a series at q 1e-10, the smallest in
    a 300-series sweep, vanished from this section behind 40 rows at q 1e-6
    that scored higher on interest. So the last SWEEP_Q_RESERVE slots are held
    for the smallest q values the interest cut would have lost, and the line
    under the table says the cut was by interest.

    The row is never lost outright either way -- the Summary is ordered by q
    and shows each detector's twenty best -- but a section that ranks by its
    own score should not be the one place the best evidence is missing."""
    by_interest = sig[:MAX_SWEEP_ROWS]
    if len(sig) <= MAX_SWEEP_ROWS:
        return by_interest, 0
    have = {id(r) for r in by_interest}
    by_q = [r for r in sorted(sig, key=_q_key) if id(r) not in have][:SWEEP_Q_RESERVE]
    if not by_q:
        return by_interest, 0
    kept = by_interest[: MAX_SWEEP_ROWS - len(by_q)] + by_q
    return sorted(kept, key=_sweep_rank), len(by_q)


def _render_sweep(rows: list[dict[str, Any]], ctx: _Ctx) -> list[str]:
    """The widest engine, and the one section that must not print its input.

    Every series it tested is in findings.csv. The markdown gets the
    significant ones ranked by the engine's own interest score, the near
    misses only when nothing cleared the bar, and a census of how many series
    were tested per element and window so the reader can see what the q values
    were corrected for."""
    series, census_rows, other = [], [], []
    for r in rows:
        ev = _ev(r)
        if _sweep_census(ev) is not None or _sweep_totals(ev) or _effective_text(ev):
            # The engine's own summary row. It is rendered by the size block
            # below; letting it fall through to the generic walk as well
            # printed its whole census a second time as raw key-value tables.
            census_rows.append(r)
        elif _is_series_row(ev):
            # Tested or not, and regional or not: sweep's subject is the area
            # itself, because every series is a composite over the stations
            # that hold it. A descriptive series row is still one of the
            # thousands this engine looked at, and walking it generically
            # would put a heading and an evidence table in the markdown for
            # every series in the sweep -- the failure mode this section
            # exists to avoid.
            series.append(r)
        else:
            other.append(r)
    tested = [r for r in series if _is_tested(r)]
    sig = sorted((r for r in tested if _significant(r)), key=_sweep_rank)
    out = []
    quiet = len(series) - len(tested)
    if quiet:
        out.append(
            f"{_plural(quiet, 'series', 'series')} carried no test and are described in "
            "findings.csv only."
        )
    if sig:
        out.append(
            f"{_plural(len(tested), 'tested series', 'tested series')} reached the ledger, "
            f"{len(sig)} at q <= {SIGNIFICANT_Q:g}, ranked by the engine's interest score."
        )
        shown, added = _sweep_shown(sig)
        out += ["### Significant series", _sweep_table(shown, ctx.label)]
        if len(sig) > len(shown):
            tail = (
                f"... {len(sig) - len(shown)} more significant series, in findings.csv. "
                "This table is cut by interest score, not by q"
            )
            if added:
                tail += (
                    f", so the {_plural(added, 'series')} the interest ranking would have cut "
                    f"but that carry the run's smallest q {'is' if added == 1 else 'are'} "
                    "pulled back in"
                )
            out.append(tail + ".")
    elif tested:
        near = sorted(tested, key=_sweep_rank)[:MAX_SWEEP_ROWS]
        out.append(
            f"No series reached q <= {SIGNIFICANT_Q:g} out of "
            f"{_plural(len(tested), 'tested series', 'tested series')} in the ledger. The most "
            "interesting ones are below; none of them is a finding."
        )
        out += ["### Nothing significant: the nearest misses", _sweep_table(near, ctx.label)]
    size = _sweep_size_block(rows, series, census_rows)
    if size:
        out.append(size)
    return out + _generic_sections(other)


# --------------------------------------------------------------------------- markdown


RENDERERS = {
    "records": _render_records,
    "anomaly": _render_anomaly,
    "seasonality": _render_seasonality,
    "trend": _render_trend,
    # snow's findings are trend's regional shape (snow.py builds them with
    # trend._regional_finding); a "no composite" row falls to the regional
    # table's blanks and its detail says why.
    "snow": _render_trend,
    "scan": _render_scan,
    "tracks": _render_tracks,
    "motifs": _render_motifs,
    "sweep": _render_sweep,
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
    """One detector's section, degrading rather than failing.

    The fallback used to be silent, which is two problems. A key renamed in an
    engine would drop that section to a generic walk and nobody would know the
    section had ever been better; and the walk is one heading per finding, so a
    renderer that failed on sweep's 766 rows reproduced the 4.65 MB report the
    per-detector renderers were written to prevent. So the failure is named in
    the document and the walk is capped like every other section."""
    renderer = RENDERERS.get(det, _render_generic)
    try:
        parts = renderer(rows, ctx)
    except Exception as exc:  # noqa: BLE001 -- one bad row must not lose the report
        parts = [
            f"*The {det} renderer failed on this ledger ({type(exc).__name__}: "
            f"{truncate(_one_line(exc), 200)}); the rows are below as raw evidence, and "
            "every one of them is in findings.csv.*",
            *_capped_generic(rows),
        ]
    return [p for p in parts if p]


def render_markdown(
    rows: list[dict[str, Any]],
    *,
    label: str | None = None,
    generated: datetime | None = None,
    breaks: dict[str, list[dict[str, Any]]] | None = None,
    coverage: dict[str, dict[str, Any]] | None = None,
    counties: dict[str, str] | None = None,
    methods: dict[str, str] | None = None,
) -> str:
    """The whole findings.md for one area, from ledger rows as dicts.

    rows are what load_findings returns (or any dicts with the same keys;
    missing keys read as None). label defaults to the rows' area column.
    breaks maps station id to station_breaks rows for the coverage lines;
    coverage is load_coverage's map, which separates a decade a station did
    not observe from one it observed and set no record in; counties maps a
    5-digit FIPS to its name, so a spatial cluster can be named rather than
    printed as a centroid; methods overrides the METHOD text per detector
    (tests, mostly)."""
    rows = _sorted_rows(list(rows))
    if label is None:
        label = next((str(r["area"]) for r in rows if r.get("area")), "findings")
    ctx = _Ctx(
        label=label,
        breaks=dict(breaks or {}),
        coverage=dict(coverage or {}),
        counties=dict(counties or {}),
    )
    when = (generated or utcnow()).strftime("%Y-%m-%d %H:%M:%S UTC")
    n = len(rows)
    n_tested = sum(1 for r in rows if _is_tested(r))
    kinds = {k: set() for k in ("station", "county", "area", "cluster")}
    for r in rows:
        kinds[_subject_kind(r, label)].add(str(r.get("subject") or ""))
    # Clusters only when there are some: an area scanned before scan existed
    # keeps the header line it had.
    counted = (
        f"{_plural(len(kinds['station']), 'station')}, "
        f"{_plural(len(kinds['county']), 'county', 'counties')}"
    )
    if kinds["cluster"]:
        counted += f", {_plural(len(kinds['cluster']), 'cluster')}"
    head = [
        f"# {label}",
        f"generated {when}, {_plural(n, 'finding')}, {n_tested} tested (with q), "
        f"{n - n_tested} descriptive; {counted}",
    ]
    if not rows:
        head.append("No findings recorded for this area. Run `wxledger scan` first.")
        return "\n\n".join([*head, _how_to_read(rows)]) + "\n"

    out = [*head, _how_to_read(rows), "## Summary", _summary_table(rows, label, ctx)]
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


def load_county_names(con: duckdb.DuckDBPyConnection, fips: list[str]) -> dict[str, str]:
    """5-digit FIPS -> 'Crawford County, AR' for the counties a report names.

    The spatial scan reports clusters as a centre and a radius; the reader
    needs the counties. Missing rows are simply absent from the map and the
    renderer falls back to the bare FIPS, which is still checkable."""
    ids = [f for f in dict.fromkeys(str(x) for x in fips if x) if re.fullmatch(r"\d{5}", f)]
    if not ids:
        return {}
    ph = ", ".join("?" for _ in ids)
    try:
        recs = con.execute(
            f"SELECT county_fips, name, state FROM counties WHERE county_fips IN ({ph})", ids
        ).fetchall()
    except duckdb.Error:
        return {}
    return {str(f): (f"{n}, {s}" if s else str(n)) for f, n, s in recs}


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
    counties = load_county_names(
        con,
        [str(r.get("subject") or "") for r in rows if _subject_kind(r, area.label) == "county"]
        + _county_fips_in(rows),
    )
    md_path = out_dir / "findings.md"
    # newline="\n": the CSV next to it comes out of DuckDB with LF, and a report
    # that is byte-identical across platforms diffs cleanly.
    md_path.write_text(
        render_markdown(
            rows, label=area.label, breaks=breaks, coverage=coverage, counties=counties
        ),
        encoding="utf-8",
        newline="\n",
    )
    csv_path = write_csv(con, area.label, out_dir / "findings.csv")
    return [md_path, csv_path]
