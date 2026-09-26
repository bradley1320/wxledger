"""Command line entry point.

    wxledger fetch  --place "Van Buren, AR" --radius 50mi
    wxledger fetch  --county 05033 | --county "Crawford, AR" | --state AR
    wxledger scan   <same area flags> [--detectors all | records,scan,sweep]
    wxledger scan   <same area flags> --detectors stated --ask SERIES:REGION:SEASON:SIGN
    wxledger report <same area flags> [--out out]
    wxledger status

Heavy modules are imported inside each command so `--help` stays instant and
`import wxledger.cli` pulls nothing but argparse.

`--detectors` defaults to every detector, the three wide engines included.
That is a decision, not an oversight: `scan`, `motifs` and `sweep` enumerate
their own hypotheses, and a default that left them out would mean a person had
to know to ask for them -- which is the one thing this project is trying not to
make anybody do. It is not free. Measured on the 39-station Van Buren area
(2026-09-05, read-only, one engine at a time): scan 242 s, motifs 466 s
(stumpy, after the numba JIT), sweep 50 s, against the 47 s STATE.md records
for all four of the older detectors together -- about 13 minutes against the
3-minute budget those four were written to. So every detector's elapsed time is
printed, and the four cheap ones are one flag away (`--detectors
records,anomaly,seasonality,trend`) when a run has to be quick. Making the wide
engines opt-in instead was rejected: an engine you have to ask for only ever
answers questions you already had, and the minutes belong to the engines to
shorten, not to this file to hide.

A detector that cannot run is one line on stderr and a continue, never a
traceback and never a reason to lose the detectors that can: `motifs` needs the
`motifs` extra (stumpy), and an engine still being written has no module at
all. Both are skips; the scan fails only when nothing at all could run.

A detector that CRASHES is different, and is not silenced: its traceback goes
to stderr, the scan carries on with the detectors behind it, and the command
exits 1. Before that, one exception anywhere in one engine ended the whole
scan -- including a duplicate finding_id from write_findings, which sweep can
reach because it keys hundreds of series on one subject -- and the detectors
queued behind it were simply never run. A wide unled engine meets rows nobody
chose, so this is the ordinary case, not the exotic one.

Findings are keyed on the RESOLVED area label (sel.area.label), never on the
parsed one: `--county 05033` and `--county "Crawford, AR"` both resolve to
'Crawford County, AR', and the detectors stamp that same label on every
Finding. Keying on the raw flag text made a second county scan collide on
finding_id and left the county report empty.

That label is not the whole selection, though. It carries no --min-years at
all, and for a place it carries the radius only as far as area._radius_mi
prints it (two decimal miles today, whole miles until 2026-09-05), so radii a
few metres apart still share one key. So `scan` records the selection
parameters beside the rows (findings.scan_params) and refuses to replace
candidates written under different ones unless --overwrite is given, and
`report` warns when the ledger it renders was written under parameters other
than its own. Without that, `scan --state AR --min-years 60` after a scan at
30 replaced the narrower detector's rows and the next report mixed two scans
in one document with an exit code of 0 and nothing on stderr.

The provenance is per (detector, area), not per row, so a report can still
mix selections silently once a detector is re-scanned: see
report.load_findings in contract_changes_needed.

`stated` is the exception to "every detector by default". It asks only the
questions given to it with --ask, each written down before the area's data were
looked at, and it runs alone and only when named. In `all`, a later exploratory
scan of the same area would replace its rows -- erasing the one kind of result a
search cannot produce -- so it is not there, and its questions are recorded with
the scan's parameters: asking the same area a different set is refused without
--overwrite.
"""

from __future__ import annotations

import argparse
import sys

PROG = "wxledger"
# Run order, and the order `--detectors all` expands to. The question-led
# detectors first (snow is trend's machinery on snow series), then the engines
# that generate their own questions; an engine
# that dies mid-development therefore costs the reader nothing that already
# worked. `tracks` is the fourth engine and runs by default like the others: it
# is the one that asks which place gets more tornadoes than its region, counted
# as whole SPC tracks, which none of the other three can ask at all.
DETECTORS = (
    "records",
    "anomaly",
    "seasonality",
    "trend",
    "snow",
    "scan",
    "tracks",
    "motifs",
    "sweep",
    "ocean",
)
# Run only when named, alone, and never by `all`: see the module docstring.
ON_REQUEST = ("stated",)
ALL = "all"
# Detector -> the pyproject extra it needs. Named so the skip line can tell a
# person what to install instead of just what failed.
DETECTOR_EXTRA = {"motifs": "motifs"}
NCEI_HOST = "ncei.noaa.gov"

# DuckDB takes one writer at a time and no reader beside it. Its refusal is an
# IOException whose text differs per platform; these substrings cover Windows
# ("File is already open in ... (PID n)") and POSIX ("Could not set lock ...").
_LOCK_MARKERS = ("already open", "could not set lock", "conflicting lock", "another process")


def _add_area_flags(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("area (exactly one of --place, --county, --state)")
    g.add_argument("--place", help='city and state, e.g. "Van Buren, AR"')
    g.add_argument("--radius", default="50mi", help="around --place; 50mi or 80km (default 50mi)")
    g.add_argument("--county", help='5-digit FIPS (05033) or "Crawford, AR"')
    g.add_argument("--state", help="2-letter code, e.g. AR")
    p.add_argument("--data-dir", default="data", help="store and raw cache (default data)")
    p.add_argument(
        "--min-years",
        type=int,
        default=30,
        help="stations need this many years of TMAX or PRCP; detectors use it too (30)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=PROG, description="Weather event log and scanner.")
    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser("fetch", help="download and load station history and storm events")
    _add_area_flags(p)
    p.add_argument("--all-states", action="store_true", help="load Storm Events for every state")
    # Off by default: the full ERSST record is 173 files and about 200 MB, far
    # more than the other national sources, so it is opted into rather than
    # arriving unannounced on a first fetch.
    p.add_argument(
        "--sst",
        nargs="?",
        type=int,
        const=1854,
        default=None,
        metavar="FIRST_YEAR",
        help="also load ERSST v5 sea surface temperature, from FIRST_YEAR (default 1854)",
    )
    p.add_argument("--force", action="store_true", help="re-download even if the cache is fresh")

    p = sub.add_parser("scan", help="run detectors over an area, write candidates to the ledger")
    _add_area_flags(p)
    p.add_argument(
        "--detectors",
        default=ALL,
        help=(
            f"comma list from {', '.join(DETECTORS)}, or '{ALL}' (the default, every one of "
            "them). scan, motifs and sweep are wide unled searches: they take minutes rather "
            "than seconds, and they are in the default anyway because an engine you have to "
            "ask for is an engine that only answers questions you already had. Drop them by "
            "name (--detectors records,anomaly,seasonality,trend) when a run has to be quick; "
            "each detector's elapsed time is printed either way. motifs needs the 'motifs' "
            "extra (uv sync --extra motifs); without it that one detector says so in one line "
            "and the rest of the scan runs"
        ),
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="replace candidates written under different --min-years, --radius or --ask",
    )
    p.add_argument(
        "--ask",
        action="append",
        metavar="SERIES:REGION:SEASON[-1]:SIGN",
        help=(
            "a question stated beforehand, for --detectors stated, which runs alone and never "
            "under 'all': e.g. tmin_mean_SON:gulf_of_mexico:SON:+ asks whether autumn nights "
            "rise with the Gulf's autumn in the same year (SON-1 would be the year before). "
            "Repeat it for several; the questions asked together are one family"
        ),
    )

    p = sub.add_parser("report", help="write the area's findings as markdown and CSV")
    _add_area_flags(p)
    p.add_argument("--out", default="out", help="output root (default out)")

    p = sub.add_parser("status", help="row counts and ingest log")
    p.add_argument("--data-dir", default="data")
    return parser


def _resolve(con, args):
    """Gazetteer and station index first (no-ops when loaded and fresh), then
    the area. Every command needs the same three steps."""
    from wxledger import area

    spec = area.parse_area(args)
    area.ensure_gazetteer(con, args.data_dir)
    area.ensure_station_index(con, args.data_dir)
    sel = area.resolve(con, spec, min_years=args.min_years)
    for note in sel.notes:
        print(f"note: {note}")
    return sel


def _selection_params(sel, args) -> dict[str, object]:
    """The parameters that decide WHICH data a scan sees, for the ledger.

    Only the two the area label loses: --min-years (never in the label at all)
    and the exact radius. The label prints the radius through area._radius_mi,
    which rounds; the band that rounding hides was 1.6 km wide when it rounded
    to whole miles (--radius 80km and 81km both read 'Van Buren, AR (50 mi)'
    over 38 and 40 stations) and is ~16 m wide now that it prints two
    decimals, so the rounded text is still not the selection. Deliberately
    NOT the resolved station list: fetching more history legitimately adds
    stations under the same parameters, and that is an update, not a clash.
    """
    radius = getattr(sel.area, "radius_km", None)
    return {
        "min_years": args.min_years,
        "radius_km": None if radius is None else round(float(radius), 3),
    }


def _describe_selection(sel, params: dict[str, object]) -> str:
    radius = params.get("radius_km")
    text = f"min_years={params['min_years']}"
    if radius is not None:
        text += f", radius={radius:g} km"  # exact: the label prints a rounded mile
    return f"{sel.area.label} [{text}]"


def cmd_fetch(args: argparse.Namespace) -> int:
    from wxledger import ghcn, store, storm_events

    con = store.connect(args.data_dir)
    sel = _resolve(con, args)
    print(
        f"{sel.area.label}: {len(sel.stations)} station(s), {len(sel.counties)} county(ies), "
        f"states {', '.join(sel.states)}"
    )
    if not sel.stations:
        print("  no station meets --min-years here; lower it or widen --radius", file=sys.stderr)
    for r in ghcn.fetch_stations(con, sel.stations, args.data_dir, force=args.force):
        if "error" in r:
            print(f"  {r['station_id']}: ERROR {r['error']}", file=sys.stderr)
        elif r.get("skipped"):
            print(f"  {r['station_id']}: cached")
        else:
            mirror = NCEI_HOST not in (r.get("url") or NCEI_HOST)
            src = "  [S3 mirror: stale copy]" if mirror else ""
            n, d = r["rows_loaded"], r["rows_dropped"]
            print(f"  {r['station_id']}: {n:,} rows, {d:,} dropped{src}")
    storm_events.ensure_zone_counties(con, args.data_dir, force=args.force)
    states = None if args.all_states else sel.states
    loaded = skipped = 0
    for r in storm_events.fetch_events(con, states, args.data_dir, force=args.force):
        if "error" in r:
            print(f"  storm events {r['year']}: ERROR {r['error']}", file=sys.stderr)
        elif r.get("skipped"):
            skipped += 1
        else:
            loaded += 1
            print(f"  storm events {r['year']}: {r['rows_loaded']:,} rows")
    print(f"  storm events: {loaded} year(s) loaded, {skipped} already current")
    # National and small (73k tracks, 85k tracts), so loaded whole whatever the
    # area, like the gazetteer. Tornadoes are counted from SPC's whole tracks,
    # never from Storm Events' county pieces; see spc.py.
    from wxledger import population, spc

    t = spc.ensure_tracks(con, args.data_dir, force=args.force)
    how = "already current" if t["skipped"] else "loaded"
    print(f"  tornado tracks ({t['file']}): {t['rows_loaded']:,} {how}")
    # One tract map per census from 1990; 1990's comes in each state's summary file
    # (830 MB in all, fetched once and kept in raw/census/1990).
    for vintage in sorted(population.VINTAGES):
        p = population.ensure_population(con, args.data_dir, vintage=vintage, force=args.force)
        how = "already current" if p["skipped"] else "loaded"
        print(f"  tract population ({vintage}): {p['rows_loaded']:,} {how}")
    c = population.ensure_county_population(con, args.data_dir, force=args.force)
    how = "already current" if c["skipped"] else "loaded"
    print(f"  county population (1900-2020): {c['rows_loaded']:,} {how}")
    h = population.ensure_housing(con, args.data_dir, force=args.force)
    how = "already current" if h["skipped"] else "loaded"
    print(f"  housing age ({h['acs_year']} ACS): {h['tracts']:,} tracts {how}")
    if getattr(args, "sst", None) is not None:
        from wxledger import ersst

        s = ersst.ensure_sst(con, args.data_dir, first_year=args.sst, force=args.force)
        years = s["years_loaded"]
        span = f"{years[0]}-{years[-1]}" if years else "none"
        print(f"  sea surface temperature ({span}): {s['rows_loaded']:,} cells loaded")
        if s["not_published"]:
            print(f"    {s['not_published']} not published yet")
    return 0


# Per-detector keyword for the station-years floor. records counts records per
# calendar date and anomaly pools climatology per day of year; both accept the
# same floor the area resolver used to pick stations, so a station that
# qualified for fetch is not silently skipped at scan. motifs and sweep are
# station-series engines and take the same floor under its plain name; `scan`
# and `tracks` are spatial -- their units are storm reports and tornado tracks,
# not station records -- so --min-years says nothing about them and none is
# routed.
_MIN_YEARS_KWARG = {
    "records": "min_years_per_date",
    "anomaly": "min_years",
    "trend": "min_years",
    "snow": "min_years",
    "motifs": "min_years",
    "sweep": "min_years",
    "ocean": "min_years",
    "stated": "min_years",
}


def _wanted_detectors(text: str) -> tuple[list[str], list[str]]:
    """(detectors to run, unknown names). 'all' expands to DETECTORS -- never
    to ON_REQUEST -- and a list is de-duplicated while keeping the order the
    user typed."""
    names = [d.strip() for d in text.split(",") if d.strip()]
    out: list[str] = []
    for name in names:
        for d in DETECTORS if name == ALL else [name]:
            if d not in out:
                out.append(d)
    return out, sorted(set(out) - set(DETECTORS) - set(ON_REQUEST))


def _stated_questions(args: argparse.Namespace, wanted: list[str]) -> tuple[tuple, int]:
    """(the parsed --ask questions, exit code). `stated` runs alone and only
    with questions, and --ask means nothing to any other detector. Checked
    before the area resolves, so a typo costs nothing."""
    asks = list(getattr(args, "ask", None) or [])
    if "stated" not in wanted:
        if asks:
            print(f"{PROG}: --ask is for --detectors stated", file=sys.stderr)
            return (), 2
        return (), 0
    if wanted != ["stated"]:
        print(
            f"{PROG}: stated runs alone; a stated question is its own scan, never part of another",
            file=sys.stderr,
        )
        return (), 2
    if not asks:
        print(f"{PROG}: --detectors stated needs at least one --ask", file=sys.stderr)
        return (), 2
    from wxledger import stated

    try:
        return stated.parse_questions(asks), 0
    except ValueError as exc:
        print(f"{PROG}: {exc}", file=sys.stderr)
        return (), 2


def _accepted_kwargs(fn, kwargs: dict[str, object]) -> dict[str, object]:
    """Only the keywords this run() actually names.

    The contract is run(con, sel, **kwargs), but a detector is free to declare
    its parameters explicitly and every one in this tree does -- scan's are
    n_sim, max_frac, seed, min_events, baseline and there is no min_years
    among them. Passing --min-years to an engine that never asked for it is a
    TypeError that would take down the whole scan, so the signature decides; a
    run() that really does take **kwargs gets everything.
    """
    import inspect

    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):  # a callable with no introspectable signature
        return dict(kwargs)
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
        return dict(kwargs)
    named = {
        p.name
        for p in params
        if p.kind in (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    }
    return {k: v for k, v in kwargs.items() if k in named}


def _skip_reason(name: str, exc: ModuleNotFoundError) -> str | None:
    """One line saying why this detector cannot run, or None when the missing
    module is not the detector's own problem to explain.

    Two skips are legitimate: the engine's module does not exist yet (they are
    written in parallel with this file), and the engine needs an optional
    dependency that is not installed. Anything else -- a wxledger module the
    engine imports and that is genuinely broken -- is a bug, and a bug that
    prints one tidy line and continues is a bug nobody finds.
    """
    missing = (exc.name or "").split(".")[0]
    if (exc.name or "") in (f"wxledger.{name}", name):
        return f"{name}: no such engine in this build (src/wxledger/{name}.py); skipping"
    if missing == "wxledger":
        return None
    extra = DETECTOR_EXTRA.get(name)
    how = f"uv sync --extra {extra}" if extra else f"install {missing}"
    return f"{name}: needs {missing!r}, which is not installed ({how}); skipping"


def _check_scan_params(con, sel, wanted: list[str], params: dict[str, object], args) -> int:
    """Guard the ledger before any detector runs. 0 to go ahead, 2 to stop.

    A conflict is a detector that already holds candidates for this area from
    a selection other than this one. Rows written before parameters were
    recorded (`stored` None) cannot be compared, so they are a warning; a
    genuine mismatch stops the scan, because the alternative is what the audit
    found: the narrower run replaces the wider one, the console reads
    'trend: 2 candidate(s), 2 written', and the next report mixes both.
    """
    from wxledger import findings

    conflicts = findings.parameter_conflicts(
        con, area=sel.area.label, detectors=wanted, params=params
    )
    unrecorded = [c for c in conflicts if c["stored"] is None]
    mismatched = [c for c in conflicts if c["stored"] is not None]
    for c in unrecorded:
        print(
            f"warning: replacing {c['rows']} {c['detector']} candidate(s) for "
            f"{sel.area.label} written before wxledger recorded scan parameters",
            file=sys.stderr,
        )
    if mismatched and not args.overwrite:
        total = sum(c["rows"] for c in mismatched)
        print(
            f"{PROG}: refusing to replace {total} finding(s) for {sel.area.label} written "
            "under different selection parameters:",
            file=sys.stderr,
        )
        for c in mismatched:
            print(f"  {c['detector']}: {c['rows']} row(s) from {c['stored']}", file=sys.stderr)
        print(
            f"  this scan is {findings.params_key(params)}\n"
            "  re-run with the stored parameters, or pass --overwrite to replace them",
            file=sys.stderr,
        )
        return 2
    for c in mismatched:
        print(
            f"warning: --overwrite replaces {c['rows']} {c['detector']} candidate(s) "
            f"written under {c['stored']}",
            file=sys.stderr,
        )
    return 0


def cmd_scan(args: argparse.Namespace) -> int:
    import importlib
    import time

    from wxledger import fdr, findings, store

    con = store.connect(args.data_dir)
    wanted, unknown = _wanted_detectors(args.detectors)
    if unknown:
        print(f"unknown detector(s): {', '.join(unknown)}", file=sys.stderr)
        return 2
    questions, rc = _stated_questions(args, wanted)
    if rc:
        return rc
    sel = _resolve(con, args)
    params = _selection_params(sel, args)
    if questions:
        # Part of the selection: the same area asked something else is a
        # different scan, and must not quietly replace this one's answers.
        params["ask"] = [q.spec for q in questions]
    print(
        f"{_describe_selection(sel, params)}: {len(sel.stations)} station(s), "
        f"{len(sel.counties)} county(ies)"
    )
    rc = _check_scan_params(con, sel, wanted, params, args)
    if rc:
        return rc
    # Station breaks first: records, anomaly and trend all read station_breaks
    # to tag findings that straddle a suspected move or instrument change.
    from wxledger import homogeneity

    n_breaks = homogeneity.ensure_breaks(con, sel, min_years=args.min_years)
    print(f"homogeneity: {n_breaks} suspected station break(s) on file for this area")
    ran = 0
    failed: list[str] = []
    for name in wanted:
        started = time.perf_counter()
        wants = {_MIN_YEARS_KWARG[name]: args.min_years} if name in _MIN_YEARS_KWARG else {}
        if name == "stated":
            wants["questions"] = questions
        try:
            mod = importlib.import_module(f"wxledger.{name}")
            run = getattr(mod, "run", None)
            if not callable(run):
                print(f"{name}: engine has no run(con, sel); skipping", file=sys.stderr)
                continue
            # `or []`: an engine that found nothing may return None, and that
            # is a quiet detector, not a failed scan.
            # Each detector names its own FDR procedure (fdr.py): BH for the
            # question-led ones, BY where the family is negatively dependent.
            found = fdr.apply_fdr(
                list(run(con, sel, **_accepted_kwargs(run, wants)) or []),
                method=getattr(mod, "FDR", "bh"),
            )
            # overwrite=True: _check_scan_params already vetted every detector
            # in this list, with a better message than the library backstop
            # gives. Inside the try because write_findings raises too -- a
            # duplicate finding_id (two series that hash the same
            # detector|area|subject|title) is a RuntimeError, and sweep keys
            # 766 rows on one subject, so that collision is a live risk.
            n = findings.write_findings(
                con, found, detector=name, area=sel.area.label, params=params, overwrite=True
            )
        except ModuleNotFoundError as exc:
            # The import above, and the heavy import every engine does inside
            # run() (stumpy lives there so `import wxledger` stays light).
            reason = _skip_reason(name, exc)
            if reason is None:
                failed.append(name)
                _report_engine_failure(name, exc)
                continue
            print(reason, file=sys.stderr)
            continue
        except Exception as exc:  # noqa: BLE001 -- see _report_engine_failure
            failed.append(name)
            _report_engine_failure(name, exc)
            continue
        ran += 1
        tested = sum(1 for f in found if f.p_value is not None)
        secs = time.perf_counter() - started
        print(f"{name}: {len(found)} candidate(s) ({tested} tested), {n} written, {secs:.1f}s")
    if wanted and not ran:
        print(f"{PROG}: no detector could run; nothing was written", file=sys.stderr)
        return 1
    if failed:
        print(
            f"{PROG}: {len(failed)} detector(s) failed and wrote nothing: {', '.join(failed)}; "
            "the rest of this scan is on file",
            file=sys.stderr,
        )
        return 1
    return 0


def _report_engine_failure(name: str, exc: BaseException) -> None:
    """A detector that raised: the whole traceback, then one summary line.

    Not a skip and not silence. The three wide engines enumerate their own
    hypotheses over every station and every window in an area, so the row that
    breaks one of them is a row nobody chose and nobody can predict -- and
    before this, one such row took down every detector queued behind it,
    including the twelve minutes of engine time already spent on the ones that
    had not been written yet. The traceback goes to stderr because a bug that
    prints one tidy line is a bug nobody finds, and `scan` exits non-zero so
    the failure is not a green run with a quieter report.
    """
    import traceback

    traceback.print_exception(type(exc), exc, exc.__traceback__, file=sys.stderr)
    print(
        f"{name}: {type(exc).__name__}: {_one_line(exc)}; skipping this detector", file=sys.stderr
    )


def _report(args: argparse.Namespace, con) -> int:
    from wxledger import findings, report

    sel = _resolve(con, args)
    params = _selection_params(sel, args)
    print(f"{_describe_selection(sel, params)}: {len(sel.stations)} station(s)")
    # The ledger key is the label alone, so rows from another --min-years or
    # another exact radius render here as if they were this selection's. Say so
    # rather than letting the header's station count stand for all of them.
    # candidates_only=False: a report renders reviewed rows too, and those are
    # exactly the ones a re-scan leaves behind from an older selection.
    for c in findings.parameter_conflicts(
        con,
        area=sel.area.label,
        detectors=list(DETECTORS),
        params=params,
        candidates_only=False,
    ):
        stored = c["stored"] or "parameters that were not recorded"
        print(
            f"warning: {c['rows']} {c['detector']} finding(s) in this report were written "
            f"under {stored}, not {findings.params_key(params)}",
            file=sys.stderr,
        )
    for p in report.write_report(con, sel.area, out_root=args.out):
        print(p)
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    return _run_read_only(args, _report)


def _status(args: argparse.Namespace, con) -> int:
    from wxledger import store

    for name, n in store.table_counts(con).items():
        print(f"{name:20s} {n:>12,d}")
    rows = con.execute(
        "SELECT source, count(*), max(fetched_at) FROM ingest_log GROUP BY source ORDER BY source"
    ).fetchall()
    for source, n, last in rows:
        print(f"ingest {source:14s} {n:>5d} key(s), last {last:%Y-%m-%d %H:%M} UTC")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    return _run_read_only(args, _status)


def _run_read_only(args: argparse.Namespace, body) -> int:
    """Run a command that only reads, on a read-only connection where possible.

    This buys concurrent READERS, not reading during a scan: DuckDB's writer
    lock excludes readers too, so `status` beside a running `scan` fails either
    way (measured). What it fixes is two readers colliding for no reason.

    A read-only handle cannot apply store.SCHEMA, and _resolve may need to
    refresh the gazetteer or the station index, so anything DuckDB refuses
    because the database is read-only reopens read-write and runs again. Those
    refusals happen before a command prints, so nothing is printed twice.
    """
    from pathlib import Path

    import duckdb

    from wxledger import store

    path = Path(args.data_dir) / store.DB_NAME
    con = None
    if path.exists():
        try:
            # store.connect, not duckdb.connect: it also applies the memory
            # cap, without which DuckDB reaches for 80 percent of physical RAM
            # and the OS kills the process on a busy machine.
            con = store.connect(args.data_dir, read_only=True)
        except duckdb.Error:
            con = None  # locked, or this process already holds a read-write handle
    if con is not None:
        try:
            return body(args, con)
        except duckdb.Error as exc:
            if "read-only" not in str(exc):
                raise
            con.close()  # a second handle needs the read-only one gone first
            print(f"{PROG}: the store needs a write; reopening read-write", file=sys.stderr)
    return body(args, store.connect(args.data_dir))


COMMANDS = {"fetch": cmd_fetch, "scan": cmd_scan, "report": cmd_report, "status": cmd_status}


def _one_line(exc: BaseException) -> str:
    """First non-empty line of a message. DuckDB's run to several lines."""
    for line in str(exc).splitlines():
        if line.strip():
            return line.strip()
    return exc.__class__.__name__


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 0
    try:
        return COMMANDS[args.command](args)
    except Exception as exc:  # operational failures: one line, not a traceback
        import re

        import duckdb
        import httpx

        if isinstance(exc, duckdb.IOException) and any(
            m in str(exc).lower() for m in _LOCK_MARKERS
        ):
            pid = re.search(r"PID (\d+)", str(exc))
            who = f" (PID {pid.group(1)})" if pid else ""
            print(
                f"{PROG}: the store is open in another process{who}; "
                "wxledger takes one writer at a time and no reader beside it",
                file=sys.stderr,
            )
            return 1
        if isinstance(exc, httpx.HTTPError | RuntimeError | duckdb.Error):
            print(f"{PROG}: {_one_line(exc)}", file=sys.stderr)
            return 1
        raise


if __name__ == "__main__":
    raise SystemExit(main())
