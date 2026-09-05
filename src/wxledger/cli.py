"""Command line entry point.

    wxledger fetch  --place "Van Buren, AR" --radius 50mi
    wxledger fetch  --county 05033 | --county "Crawford, AR" | --state AR
    wxledger scan   <same area flags> [--detectors records,anomaly,seasonality]
    wxledger report <same area flags> [--out out]
    wxledger status

Heavy modules are imported inside each command so `--help` stays instant and
`import wxledger.cli` pulls nothing but argparse.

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
"""

from __future__ import annotations

import argparse
import sys

PROG = "wxledger"
DETECTORS = ("records", "anomaly", "seasonality", "trend")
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
    p.add_argument("--force", action="store_true", help="re-download even if the cache is fresh")

    p = sub.add_parser("scan", help="run detectors over an area, write candidates to the ledger")
    _add_area_flags(p)
    p.add_argument("--detectors", default=",".join(DETECTORS), help=f"from {', '.join(DETECTORS)}")
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="replace candidates written under different --min-years or --radius",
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
    return 0


# Per-detector keyword for the station-years floor. records counts records per
# calendar date and anomaly pools climatology per day of year; both accept the
# same floor the area resolver used to pick stations, so a station that
# qualified for fetch is not silently skipped at scan.
_MIN_YEARS_KWARG = {"records": "min_years_per_date", "anomaly": "min_years", "trend": "min_years"}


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

    from wxledger import fdr, findings, store

    con = store.connect(args.data_dir)
    wanted = [d.strip() for d in args.detectors.split(",") if d.strip()]
    unknown = sorted(set(wanted) - set(DETECTORS))
    if unknown:
        print(f"unknown detector(s): {', '.join(unknown)}", file=sys.stderr)
        return 2
    sel = _resolve(con, args)
    params = _selection_params(sel, args)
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
    for name in wanted:
        mod = importlib.import_module(f"wxledger.{name}")
        kwargs = {}
        if name in _MIN_YEARS_KWARG:
            kwargs[_MIN_YEARS_KWARG[name]] = args.min_years
        found = fdr.apply_fdr(mod.run(con, sel, **kwargs))
        # overwrite=True: _check_scan_params already vetted every detector in
        # this list, with a better message than the library backstop gives.
        n = findings.write_findings(
            con, found, detector=name, area=sel.area.label, params=params, overwrite=True
        )
        tested = sum(1 for f in found if f.p_value is not None)
        print(f"{name}: {len(found)} candidate(s) ({tested} tested), {n} written")
    return 0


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
