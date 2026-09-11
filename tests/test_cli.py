"""CLI surface and the ledger writer. Mirrors src/wxledger/cli.py and
src/wxledger/findings.py.

Offline by construction: the store is a scratch DuckDB seeded with one county,
one place and two stations, and area's two ensure_* loaders are patched to
no-ops, so nothing here touches the network. The two concurrency tests hold
the store from a real second process, because DuckDB's lock is per process:
a second connect() inside one process shares the instance instead of failing.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import duckdb
import pytest

from wxledger import cli, findings, store
from wxledger.cli import build_parser, main
from wxledger.findings import Finding

# Van Buren city and two AR stations from the real ghcnd-stations.txt. Fort
# Smith airport is 13.1 km from Van Buren, Ozark 48.8 km, so both are inside
# every radius these tests use; the radius tests are about the ledger key, not
# about which stations fall in the circle.
STATIONS = [
    ("USW00013964", 35.3333, -94.3653, 136.6, "AR", "FT SMITH RGNL AP", None, None, "72344"),
    ("USC00035508", 35.4833, -93.8167, 118.9, "AR", "OZARK", None, None, None),
]
INVENTORY = [
    ("USW00013964", "TMAX", 1945, 2026),
    ("USW00013964", "PRCP", 1945, 2026),
    ("USC00035508", "TMAX", 1990, 2026),
]


def _seed(tmp_path: Path) -> duckdb.DuckDBPyConnection:
    """A store with just enough reference data to resolve AR and Van Buren."""
    con = store.connect(tmp_path)
    con.execute(
        "INSERT INTO counties VALUES "
        "('05033', 'AR', 'Crawford County', 35.582959, -94.236193, 1547)"
    )
    con.execute("INSERT INTO places VALUES ('0571730', 'AR', 'Van Buren city', 35.451176, -94.354)")
    con.executemany("INSERT INTO stations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", STATIONS)
    con.executemany("INSERT INTO station_inventory VALUES (?, ?, ?, ?)", INVENTORY)
    return con


@pytest.fixture
def offline(monkeypatch):
    """The gazetteer and station index are already seeded; never fetch them."""
    from wxledger import area

    monkeypatch.setattr(area, "ensure_gazetteer", lambda *a, **k: None)
    monkeypatch.setattr(area, "ensure_station_index", lambda *a, **k: None)


def _finding(
    subject: str, *, detector: str = "trend", title: str = "Annual trends", area: str = "AR"
) -> Finding:
    return Finding(detector=detector, area=area, subject=subject, title=title, evidence={"n": 1})


def _ledger(con, detector: str = "trend") -> list[tuple[str, str]]:
    return con.execute(
        "SELECT subject, status FROM findings WHERE detector = ? ORDER BY subject", [detector]
    ).fetchall()


def _provenance(con) -> list[tuple[str, str, str]]:
    return con.execute(
        "SELECT detector, area, params FROM scan_params ORDER BY detector"
    ).fetchall()


def _hold_store(tmp_path: Path, db: Path, *, read_only: bool) -> subprocess.Popen:
    """Hold the store open in a second process until stdin closes."""
    script = tmp_path / "holder.py"
    script.write_text(
        textwrap.dedent(
            f"""
            import sys, duckdb
            con = duckdb.connect(sys.argv[1], read_only={read_only})
            print("ready", flush=True)
            sys.stdin.readline()
            """
        )
    )
    proc = subprocess.Popen(
        [sys.executable, str(script), str(db)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout.readline().strip() == "ready"
    return proc


def _release(proc: subprocess.Popen) -> None:
    proc.stdin.write("\n")
    proc.stdin.flush()
    proc.wait(timeout=30)


# --------------------------------------------------------------------------- #
# Parser
# --------------------------------------------------------------------------- #


def test_parser_accepts_no_args():
    build_parser().parse_args([])


def test_main_returns_zero_and_names_itself(capsys):
    assert main([]) == 0
    assert "wxledger" in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# write_findings is one transaction (P3)
# --------------------------------------------------------------------------- #


def test_write_findings_rolls_back_when_a_row_cannot_be_serialised(tmp_path):
    con = _seed(tmp_path)
    findings.write_findings(con, [_finding("S1"), _finding("S2")], detector="trend", area="AR")
    bad = _finding("S9")
    bad.evidence = {("tuple", "key"): 1}  # json.dumps raises inside the batch
    with pytest.raises(TypeError):
        findings.write_findings(con, [bad], detector="trend", area="AR")
    # The DELETE used to commit on its own, so this read came back empty.
    assert _ledger(con) == [("S1", "candidate"), ("S2", "candidate")]


def test_write_findings_names_a_duplicate_id_instead_of_wiping(tmp_path):
    con = _seed(tmp_path)
    findings.write_findings(con, [_finding("S1")], detector="trend", area="AR")
    dup = [_finding("S9"), _finding("S9"), _finding("S8")]
    with pytest.raises(RuntimeError, match=dup[0].finding_id):
        findings.write_findings(con, dup, detector="trend", area="AR")
    assert _ledger(con) == [("S1", "candidate")]


class _InterruptOnInsert:
    """Connection proxy that raises where a Ctrl-C during a scan lands: after
    the DELETE, before anything is written back. KeyboardInterrupt is a
    BaseException, so `except Exception` would not have rolled it back."""

    def __init__(self, con):
        self._con = con

    def __getattr__(self, name):
        return getattr(self._con, name)

    def executemany(self, *args, **kwargs):
        raise KeyboardInterrupt


def test_write_findings_rolls_back_an_interrupt(tmp_path):
    con = _seed(tmp_path)
    findings.write_findings(con, [_finding("S1"), _finding("S2")], detector="trend", area="AR")
    with pytest.raises(KeyboardInterrupt):
        findings.write_findings(
            _InterruptOnInsert(con), [_finding("S9")], detector="trend", area="AR"
        )
    assert _ledger(con) == [("S1", "candidate"), ("S2", "candidate")]


def test_write_findings_keeps_reviewed_rows_and_replaces_candidates(tmp_path):
    con = _seed(tmp_path)
    findings.write_findings(con, [_finding("S1"), _finding("S2")], detector="trend", area="AR")
    con.execute("UPDATE findings SET status = 'confirmed' WHERE subject = 'S1'")
    assert findings.write_findings(con, [_finding("S3")], detector="trend", area="AR") == 1
    assert _ledger(con) == [("S1", "confirmed"), ("S3", "candidate")]


# --------------------------------------------------------------------------- #
# The ledger key is the area label alone, so the selection is recorded (P1, P5)
# --------------------------------------------------------------------------- #


def test_write_findings_refuses_a_different_selection_unless_told(tmp_path):
    con = _seed(tmp_path)
    wide = {"min_years": 30, "radius_km": None}
    narrow = {"min_years": 60, "radius_km": None}
    findings.write_findings(con, [_finding("S1")], detector="trend", area="AR", params=wide)
    with pytest.raises(findings.ParameterMismatch, match="min_years"):
        findings.write_findings(con, [_finding("S2")], detector="trend", area="AR", params=narrow)
    assert _ledger(con) == [("S1", "candidate")]
    findings.write_findings(
        con, [_finding("S2")], detector="trend", area="AR", params=narrow, overwrite=True
    )
    assert _ledger(con) == [("S2", "candidate")]
    assert _provenance(con) == [("trend", "AR", findings.params_key(narrow))]


def test_write_findings_without_params_drops_stale_provenance(tmp_path):
    con = _seed(tmp_path)
    params = {"min_years": 30, "radius_km": None}
    findings.write_findings(con, [_finding("S1")], detector="trend", area="AR", params=params)
    findings.write_findings(con, [_finding("S2")], detector="trend", area="AR")
    assert _provenance(con) == []
    stored, n = findings.stored_params(con, detector="trend", area="AR")
    assert (stored, n) == (None, 1)


def test_parameter_conflicts_ignores_detectors_with_nothing_to_lose(tmp_path):
    con = _seed(tmp_path)
    params = {"min_years": 30, "radius_km": None}
    findings.write_findings(con, [_finding("S1")], detector="trend", area="AR", params=params)
    same = findings.parameter_conflicts(
        con, area="AR", detectors=["trend", "records"], params=params
    )
    assert same == []
    other = findings.parameter_conflicts(
        con, area="AR", detectors=["trend", "records"], params={"min_years": 90, "radius_km": None}
    )
    assert [c["detector"] for c in other] == ["trend"]  # records has no rows to lose
    assert other[0]["rows"] == 1


def test_scan_refuses_a_narrower_min_years_and_keeps_the_ledger(tmp_path, offline, capsys):
    con = _seed(tmp_path)
    params = {"min_years": 30, "radius_km": None}
    for detector in ("trend", "records"):
        findings.write_findings(
            con,
            [_finding("S1", detector=detector), _finding("S2", detector=detector)],
            detector=detector,
            area="AR",
            params=params,
        )
    con.close()  # one writer at a time, even inside one process

    args = ["scan", "--state", "AR", "--data-dir", str(tmp_path), "--detectors", "trend"]
    assert main([*args, "--min-years", "60"]) == 2
    err = capsys.readouterr().err
    assert "refusing to replace 2 finding(s)" in err and "--overwrite" in err

    con = duckdb.connect(str(tmp_path / store.DB_NAME), read_only=True)
    assert _ledger(con) == [("S1", "candidate"), ("S2", "candidate")]
    assert _ledger(con, "records") == [("S1", "candidate"), ("S2", "candidate")]
    con.close()

    # Same parameters: an ordinary re-scan, no flag needed.
    assert main([*args, "--min-years", "30"]) == 0
    assert "refusing" not in capsys.readouterr().err


def test_scan_overwrite_replaces_and_records_the_new_parameters(tmp_path, offline, capsys):
    con = _seed(tmp_path)
    findings.write_findings(
        con,
        [_finding("S1")],
        detector="trend",
        area="AR",
        params={"min_years": 30, "radius_km": None},
    )
    con.close()
    args = ["scan", "--state", "AR", "--data-dir", str(tmp_path), "--detectors", "trend"]
    assert main([*args, "--min-years", "60", "--overwrite"]) == 0
    err = capsys.readouterr().err
    assert "--overwrite replaces 1 trend candidate(s)" in err
    con = duckdb.connect(str(tmp_path / store.DB_NAME), read_only=True)
    assert _ledger(con) == []  # no obs in the store, so the rescan finds nothing
    assert json.loads(_provenance(con)[0][2])["min_years"] == 60
    con.close()


def test_scan_warns_when_stored_rows_predate_provenance(tmp_path, offline, capsys):
    con = _seed(tmp_path)
    findings.write_findings(con, [_finding("S1")], detector="trend", area="AR")  # legacy ledger
    con.close()
    rc = main(["scan", "--state", "AR", "--data-dir", str(tmp_path), "--detectors", "trend"])
    err = capsys.readouterr().err
    assert rc == 0
    assert "before wxledger recorded scan parameters" in err


def test_write_findings_notices_a_radius_the_label_hides(tmp_path):
    """The label is a rounded display of the radius, whatever the rounding is;
    the recorded radius is the one the resolver actually selected on (P5), so
    two radii that share a label are still two selections."""
    con = _seed(tmp_path)
    from wxledger import area

    label = area.Area("place", "Van Buren, AR", 80.467).label
    fifty = {"min_years": 30, "radius_km": 80.467}
    a_bit_more = {"min_years": 30, "radius_km": 80.47}
    findings.write_findings(
        con, [_finding("S1", area=label)], detector="trend", area=label, params=fifty
    )
    with pytest.raises(findings.ParameterMismatch, match="radius_km"):
        findings.write_findings(
            con, [_finding("S2", area=label)], detector="trend", area=label, params=a_bit_more
        )
    assert _ledger(con) == [("S1", "candidate")]


def test_scan_records_the_exact_radius_not_the_labels_rounding(tmp_path, offline, capsys):
    con = _seed(tmp_path)
    con.close()
    place = [
        "scan",
        "--place",
        "Van Buren, AR",
        "--data-dir",
        str(tmp_path),
        "--detectors",
        "trend",
    ]
    assert main([*place, "--radius", "81km"]) == 0
    assert "radius=81 km" in capsys.readouterr().out  # the label may round; this does not
    con = duckdb.connect(str(tmp_path / store.DB_NAME), read_only=True)
    stored = con.execute("SELECT params FROM scan_params").fetchone()[0]
    con.close()
    assert json.loads(stored)["radius_km"] == 81.0


def test_report_warns_when_the_ledger_was_written_under_other_parameters(tmp_path, offline, capsys):
    con = _seed(tmp_path)
    findings.write_findings(
        con,
        [_finding("S1")],
        detector="trend",
        area="AR",
        params={"min_years": 30, "radius_km": None},
    )
    con.close()
    out = tmp_path / "out"
    common = ["report", "--state", "AR", "--data-dir", str(tmp_path), "--out", str(out)]
    assert main([*common, "--min-years", "30"]) == 0
    assert "were written under" not in capsys.readouterr().err
    assert main([*common, "--min-years", "60"]) == 0
    err = capsys.readouterr().err
    assert "1 trend finding(s) in this report were written under" in err
    assert (out / "state-ar" / "findings.md").exists()


# --------------------------------------------------------------------------- #
# Error paths: one line and a non-zero exit, never a traceback (P4)
# --------------------------------------------------------------------------- #


def test_unknown_detector_name_exits_two(tmp_path, offline, capsys):
    # `offline` is not decoration: the check has to come before _resolve, and
    # without the patch a regression that moved it after would download the
    # gazetteer instead of failing.
    rc = main(["scan", "--state", "AR", "--data-dir", str(tmp_path), "--detectors", "trend,bogus"])
    assert rc == 2
    assert "unknown detector(s): bogus" in capsys.readouterr().err


def test_unknown_place_exits_two_with_near_misses(tmp_path, offline, capsys):
    _seed(tmp_path).close()
    with pytest.raises(SystemExit) as e:
        main(["scan", "--place", "Buren, AR", "--data-dir", str(tmp_path)])
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert "not found" in err and "Van Buren city" in err


def test_unknown_state_exits_two(tmp_path, offline, capsys):
    _seed(tmp_path).close()
    with pytest.raises(SystemExit) as e:
        main(["report", "--state", "ZZ", "--data-dir", str(tmp_path)])
    assert e.value.code == 2
    assert "no counties in the gazetteer" in capsys.readouterr().err


def test_locked_store_is_one_line_not_a_traceback(tmp_path, offline, capsys):
    _seed(tmp_path).close()
    db = tmp_path / store.DB_NAME
    holder = _hold_store(tmp_path, db, read_only=False)
    try:
        for argv in (
            ["status", "--data-dir", str(tmp_path)],
            ["scan", "--state", "AR", "--data-dir", str(tmp_path)],
            ["report", "--state", "AR", "--data-dir", str(tmp_path)],
        ):
            assert main(argv) == 1, argv
            err = capsys.readouterr().err.strip()
            assert len(err.splitlines()) == 1, err
            assert "open in another process" in err and "Traceback" not in err
    finally:
        _release(holder)


def test_read_only_commands_share_the_store_with_another_reader(tmp_path, offline, capsys):
    """A read-only handle does not let status run beside a scan -- DuckDB's
    writer lock excludes readers too -- but it does let two readers coexist."""
    _seed(tmp_path).close()
    holder = _hold_store(tmp_path, tmp_path / store.DB_NAME, read_only=True)
    try:
        assert main(["status", "--data-dir", str(tmp_path)]) == 0
        assert "stations" in capsys.readouterr().out
    finally:
        _release(holder)


def test_a_store_that_is_not_a_database_is_one_line_not_a_traceback(tmp_path, capsys):
    """Not every refusal from the store is a lock. A corrupt or truncated file
    is the other one a user meets, and it reaches main as a duckdb.Error that
    matches none of the lock markers -- so the isinstance tuple, not the lock
    branch, is what has to catch it."""
    (tmp_path / store.DB_NAME).write_text("findings, but saved as a text file\n" * 40)
    assert main(["status", "--data-dir", str(tmp_path)]) == 1
    err = capsys.readouterr().err.strip()
    assert len(err.splitlines()) == 1, err
    assert "not a valid DuckDB database file" in err and "Traceback" not in err


def test_report_reopens_read_write_when_the_reference_tables_need_a_refresh(
    tmp_path, monkeypatch, capsys
):
    """_run_read_only opens read-only, but _resolve still calls the gazetteer
    and station-index loaders, and a month-old cache makes them write. DuckDB
    refuses that on a read-only handle, so the command has to reopen
    read-write and finish rather than dying with the refusal."""
    from wxledger import area

    calls = []

    def refresh(con, data_dir, **kw):
        calls.append(1)
        con.execute("INSERT INTO places VALUES ('0500001', 'AR', 'Refreshed', 35.4, -94.3)")

    _seed(tmp_path).close()
    monkeypatch.setattr(area, "ensure_gazetteer", refresh)
    monkeypatch.setattr(area, "ensure_station_index", lambda *a, **k: None)
    out = tmp_path / "out"
    rc = main(["report", "--state", "AR", "--data-dir", str(tmp_path), "--out", str(out)])
    assert rc == 0
    assert len(calls) == 2  # refused on the read-only handle, then done for real
    assert "reopening read-write" in capsys.readouterr().err
    con = duckdb.connect(str(tmp_path / store.DB_NAME), read_only=True)
    assert con.execute("SELECT count(*) FROM places WHERE name = 'Refreshed'").fetchone()[0] == 1
    con.close()


def test_report_warns_about_a_reviewed_row_from_another_selection(tmp_path, offline, capsys):
    """A promoted row is precisely what a re-scan does NOT delete, so it is the
    row most likely to be left over from an older selection -- and counting
    candidates alone made the report render it without a word."""
    con = _seed(tmp_path)
    findings.write_findings(
        con,
        [_finding("S1")],
        detector="trend",
        area="AR",
        params={"min_years": 30, "radius_km": None},
    )
    con.execute("UPDATE findings SET status = 'confirmed'")
    con.close()
    out = tmp_path / "out"
    rc = main(
        [
            "report",
            "--state",
            "AR",
            "--data-dir",
            str(tmp_path),
            "--out",
            str(out),
            "--min-years",
            "60",
        ]
    )
    assert rc == 0
    assert "1 trend finding(s) in this report were written under" in capsys.readouterr().err


def test_status_on_a_fresh_directory_creates_the_store(tmp_path, capsys):
    assert main(["status", "--data-dir", str(tmp_path / "new")]) == 0
    assert "findings" in capsys.readouterr().out
    assert (tmp_path / "new" / store.DB_NAME).exists()


def test_one_line_trims_a_multi_line_duckdb_message():
    exc = duckdb.IOException("IO Error: Cannot open file\n\nFile is already open in x.exe (PID 7)")
    assert cli._one_line(exc) == "IO Error: Cannot open file"


# --------------------------------------------------------------------------- #
# The three wide engines: scan, motifs and sweep
#
# They are written in parallel with this file, so nothing here imports them.
# Stubs go into sys.modules under their names instead, which is also what makes
# these tests stable whether or not the real engine exists yet: importlib
# returns what sys.modules holds.
# --------------------------------------------------------------------------- #


def _engine(fn) -> types.ModuleType:
    mod = types.ModuleType("stub_engine")
    mod.run = fn
    return mod


def _install(monkeypatch, name: str, fn) -> None:
    monkeypatch.setitem(sys.modules, f"wxledger.{name}", _engine(fn))


def _scan_argv(tmp_path: Path, detectors: str) -> list[str]:
    return ["scan", "--state", "AR", "--data-dir", str(tmp_path), "--detectors", detectors]


def test_the_three_engines_are_detectors_and_all_expands_to_every_one():
    assert set(cli.DETECTORS) >= {"scan", "motifs", "sweep"}
    assert cli._wanted_detectors("all") == (list(cli.DETECTORS), [])
    assert cli._wanted_detectors("sweep,sweep,trend") == (["sweep", "trend"], [])
    assert cli._wanted_detectors("all,bogus")[1] == ["bogus"]
    # the default is every detector, the expensive ones included
    args = build_parser().parse_args(["scan", "--state", "AR"])
    assert cli._wanted_detectors(args.detectors)[0] == list(cli.DETECTORS)


def test_scan_help_justifies_the_default_and_names_the_extra(capsys):
    with pytest.raises(SystemExit):
        main(["scan", "--help"])
    out = " ".join(capsys.readouterr().out.split())
    assert "scan, motifs and sweep are wide unled searches" in out
    assert "uv sync --extra motifs" in out


def test_engine_kwargs_are_filtered_to_the_signature():
    def named(con, sel, *, min_years=30):
        return []

    def bare(con, sel):
        return []

    def anything(con, sel, **kwargs):
        return []

    assert cli._accepted_kwargs(named, {"min_years": 60}) == {"min_years": 60}
    assert cli._accepted_kwargs(bare, {"min_years": 60}) == {}
    assert cli._accepted_kwargs(anything, {"min_years": 60}) == {"min_years": 60}
    # a callable whose signature cannot be read gets the keywords anyway:
    # refusing to pass them would silently change what the engine ran on
    assert cli._accepted_kwargs(object(), {"min_years": 60}) == {"min_years": 60}


def test_skip_reason_separates_a_missing_engine_from_a_missing_extra():
    absent = ModuleNotFoundError("No module named 'wxledger.motifs'", name="wxledger.motifs")
    assert "no such engine" in cli._skip_reason("motifs", absent)
    extra = ModuleNotFoundError("No module named 'stumpy'", name="stumpy")
    reason = cli._skip_reason("motifs", extra)
    assert "'stumpy'" in reason and "uv sync --extra motifs" in reason
    other = ModuleNotFoundError("No module named 'scipy'", name="scipy")
    assert "install scipy" in cli._skip_reason("sweep", other)
    # a wxledger module the engine itself imports and cannot find is a bug,
    # not a skip: None means "re-raise, do not tidy this away"
    bug = ModuleNotFoundError("No module named 'wxledger.series'", name="wxledger.series")
    assert cli._skip_reason("sweep", bug) is None


def test_scan_routes_min_years_by_signature_and_never_to_the_spatial_scan(
    tmp_path, offline, monkeypatch, capsys
):
    seen = {}

    def sweep(con, sel, *, min_years=30):
        seen["sweep"] = min_years
        return [Finding(detector="sweep", area=sel.area.label, subject="S1", title="swept")]

    def spatial(con, sel, **kwargs):
        seen["scan"] = dict(kwargs)
        return []

    def motifs(con, sel):  # declares no keywords at all
        seen["motifs"] = True
        return None  # an engine that found nothing may say so with None

    _seed(tmp_path).close()
    _install(monkeypatch, "sweep", sweep)
    _install(monkeypatch, "scan", spatial)
    _install(monkeypatch, "motifs", motifs)
    rc = main([*_scan_argv(tmp_path, "sweep,scan,motifs"), "--min-years", "45"])
    out = capsys.readouterr().out
    assert rc == 0
    assert seen == {"sweep": 45, "scan": {}, "motifs": True}
    assert "sweep: 1 candidate(s) (0 tested), 1 written" in out
    assert "motifs: 0 candidate(s) (0 tested), 0 written" in out
    con = duckdb.connect(str(tmp_path / store.DB_NAME), read_only=True)
    assert _ledger(con, "sweep") == [("S1", "candidate")]
    con.close()


def test_scan_prints_what_each_detector_cost(tmp_path, offline, monkeypatch, capsys):
    _seed(tmp_path).close()
    _install(monkeypatch, "sweep", lambda con, sel, **kw: [])
    assert main(_scan_argv(tmp_path, "sweep")) == 0
    line = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("sweep:")][0]
    assert re.search(r", \d+\.\ds$", line), line


def test_a_missing_extra_is_one_line_and_the_other_detectors_still_run(
    tmp_path, offline, monkeypatch, capsys
):
    """stumpy is imported inside run(), so the failure arrives when the engine
    runs, not when it is imported -- and it must not take the scan with it."""

    def needs_stumpy(con, sel, **kwargs):
        raise ModuleNotFoundError("No module named 'stumpy'", name="stumpy")

    _seed(tmp_path).close()
    _install(monkeypatch, "motifs", needs_stumpy)
    _install(monkeypatch, "sweep", lambda con, sel, **kw: [])
    rc = main(_scan_argv(tmp_path, "motifs,sweep"))
    captured = capsys.readouterr()
    assert rc == 0
    err = [ln for ln in captured.err.splitlines() if ln.startswith("motifs:")]
    assert len(err) == 1 and "uv sync --extra motifs" in err[0]
    assert "Traceback" not in captured.err
    assert "sweep: 0 candidate(s)" in captured.out


def test_scan_exits_one_when_no_detector_could_run(tmp_path, offline, monkeypatch, capsys):
    def needs_stumpy(con, sel, **kwargs):
        raise ModuleNotFoundError("No module named 'stumpy'", name="stumpy")

    _seed(tmp_path).close()
    _install(monkeypatch, "motifs", needs_stumpy)
    assert main(_scan_argv(tmp_path, "motifs")) == 1
    assert "no detector could run" in capsys.readouterr().err


def test_an_engine_without_a_run_is_a_skip_not_a_crash(tmp_path, offline, monkeypatch, capsys):
    _seed(tmp_path).close()
    monkeypatch.setitem(sys.modules, "wxledger.scan", types.ModuleType("half_written"))
    _install(monkeypatch, "sweep", lambda con, sel, **kw: [])
    assert main(_scan_argv(tmp_path, "scan,sweep")) == 0
    assert "scan: engine has no run(con, sel); skipping" in capsys.readouterr().err


def test_an_engine_error_is_loud_but_does_not_lose_the_other_detectors(
    tmp_path, offline, monkeypatch, capsys
):
    """A broken engine is not a skip and is not silence.

    It used to be neither: the exception left cmd_scan entirely, so every
    detector queued behind the broken one was simply never run -- twelve
    minutes of engine time on a Van Buren scan, thrown away because one wide
    engine met one row nobody chose. It prints its whole traceback (a bug that
    prints one tidy line is a bug nobody finds), the rest of the scan runs and
    is written, and the command exits 1 so it is not a green run."""

    def broken(con, sel, **kwargs):
        raise ValueError("half-written")

    _seed(tmp_path).close()
    _install(monkeypatch, "sweep", broken)
    _install(monkeypatch, "trend", lambda con, sel, **kw: [_finding("S9", title="kept")])
    rc = main(_scan_argv(tmp_path, "sweep,trend"))
    captured = capsys.readouterr()
    assert rc == 1
    assert "Traceback" in captured.err and "half-written" in captured.err
    assert "sweep: ValueError: half-written; skipping this detector" in captured.err
    assert "1 detector(s) failed and wrote nothing: sweep" in captured.err
    assert "trend: 1 candidate(s)" in captured.out
    con = duckdb.connect(str(tmp_path / store.DB_NAME), read_only=True)
    assert _ledger(con, "trend") == [("S9", "candidate")]
    assert _ledger(con, "sweep") == []
    con.close()


def test_a_duplicate_finding_id_loses_one_engine_not_the_scan(
    tmp_path, offline, monkeypatch, capsys
):
    """sweep keys hundreds of series on one subject (the area label), so two
    series that hash the same detector|area|subject|title is a live risk, and
    write_findings raises RuntimeError on it. Before, main() caught that as an
    operational error and returned 1 with every later detector unrun."""

    def collides(con, sel, **kwargs):
        return [
            Finding(detector="sweep", area=sel.area.label, subject=sel.area.label, title="same"),
            Finding(detector="sweep", area=sel.area.label, subject=sel.area.label, title="same"),
        ]

    _seed(tmp_path).close()
    _install(monkeypatch, "sweep", collides)
    _install(monkeypatch, "trend", lambda con, sel, **kw: [_finding("S9", title="kept")])
    rc = main(_scan_argv(tmp_path, "sweep,trend"))
    captured = capsys.readouterr()
    assert rc == 1
    assert "duplicate finding_id" in captured.err
    assert "trend: 1 candidate(s)" in captured.out
