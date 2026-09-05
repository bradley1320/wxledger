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
"""

from __future__ import annotations

import argparse
import sys

PROG = "wxledger"
DETECTORS = ("records", "anomaly", "seasonality", "trend")
NCEI_HOST = "ncei.noaa.gov"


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
    print(f"{sel.area.label}: {len(sel.stations)} station(s), {len(sel.counties)} county(ies)")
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
        n = findings.write_findings(con, found, detector=name, area=sel.area.label)
        tested = sum(1 for f in found if f.p_value is not None)
        print(f"{name}: {len(found)} candidate(s) ({tested} tested), {n} written")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from wxledger import report, store

    con = store.connect(args.data_dir)
    sel = _resolve(con, args)
    for p in report.write_report(con, sel.area, out_root=args.out):
        print(p)
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    from wxledger import store

    con = store.connect(args.data_dir)
    for name, n in store.table_counts(con).items():
        print(f"{name:20s} {n:>12,d}")
    rows = con.execute(
        "SELECT source, count(*), max(fetched_at) FROM ingest_log GROUP BY source ORDER BY source"
    ).fetchall()
    for source, n, last in rows:
        print(f"ingest {source:14s} {n:>5d} key(s), last {last:%Y-%m-%d %H:%M} UTC")
    return 0


COMMANDS = {"fetch": cmd_fetch, "scan": cmd_scan, "report": cmd_report, "status": cmd_status}


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 0
    try:
        return COMMANDS[args.command](args)
    except Exception as exc:  # network and parse failures: one line, not a traceback
        import httpx

        if isinstance(exc, httpx.HTTPError | RuntimeError):
            print(f"{PROG}: {exc}", file=sys.stderr)
            return 1
        raise


if __name__ == "__main__":
    raise SystemExit(main())
