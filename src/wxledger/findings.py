"""The candidate ledger: what a detector returns and how it is written.

A Finding is a claim with its evidence attached. Detectors return lists of
them; the scan command applies FDR per detector and writes them. Nothing here
decides whether a finding is real; that is the review layer's job.

Two rules the writer enforces, both learned the hard way:

- **One transaction.** The DELETE that clears a detector's old candidates and
  the INSERT that writes the new ones are one unit. Autocommitted separately,
  a duplicate finding_id, a Ctrl-C, or an unserialisable value in `evidence`
  left the detector's candidates deleted and nothing written back.
- **Rows remember the selection that produced them.** `area` is the only key
  the ledger has, and Area.label carries neither --min-years nor the exact
  radius (it prints the radius rounded, see area._radius_mi), so two scans
  that saw different stations collide on one key and the second silently
  replaces the first. Each write records its selection parameters in
  `scan_params`; a write under different parameters has to say
  `overwrite=True`, and the report warns when the ledger it is rendering was
  written under parameters other than its own.

`scan_params` holds one row per (detector, area), not per finding, so it says
what the LAST write to that pair used. It cannot describe a ledger whose rows
came from two selections; per-row provenance needs a column on `findings`,
which lives in store.SCHEMA.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import duckdb

from wxledger.store import utcnow

# Provenance for the candidate rows: which selection parameters were in force
# when this (detector, area) was last written. Created here rather than in
# store.SCHEMA so an existing store picks it up on the next write; it belongs
# in store.SCHEMA once that file can be edited.
SCAN_PARAMS_DDL = """
CREATE TABLE IF NOT EXISTS scan_params (
    detector   VARCHAR   NOT NULL,
    area       VARCHAR   NOT NULL,   -- Area.label, the ledger key
    params     VARCHAR   NOT NULL,   -- canonical JSON, see cli._selection_params
    n_rows     BIGINT    NOT NULL,   -- candidates written under them
    written_at TIMESTAMP NOT NULL,
    PRIMARY KEY (detector, area)
)
"""


class ParameterMismatch(RuntimeError):
    """A write would replace candidates produced by a different selection.

    RuntimeError so the CLI reports it as one line, not a traceback.
    """


@dataclass
class Finding:
    detector: str
    area: str  # Area.label of the scan
    subject: str  # station id or 5-digit county fips
    title: str  # one line, specific; the numbers belong in evidence
    detail: str = ""  # markdown; the reader's context
    effect_size: float | None = None
    p_value: float | None = None
    q_value: float | None = None
    return_period_years: float | None = None
    begin_date: date | None = None
    end_date: date | None = None
    n_tests: int | None = None
    # 'confirmed' | 'unconfirmed' | 'n/a' | 'station-break'. The last means a
    # suspected station change (see homogeneity.py) sits inside the period the
    # finding compares across, so the number is right but the cause is likely
    # the instrument, not the weather.
    holdout: str = "n/a"
    evidence: dict[str, Any] = field(default_factory=dict)

    @property
    def finding_id(self) -> str:
        key = "|".join([self.detector, self.area, self.subject, self.title])
        return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def params_key(params: dict[str, Any]) -> str:
    """Canonical JSON for a selection, so two dicts compare as strings."""
    return json.dumps(params, sort_keys=True, default=str)


def _ensure_scan_params(con: duckdb.DuckDBPyConnection) -> bool:
    """Create scan_params if this connection may write. False on a read-only
    handle (the reader then treats a missing table as 'nothing recorded')."""
    try:
        con.execute(SCAN_PARAMS_DDL)
    except duckdb.Error:
        return False
    return True


def stored_params(
    con: duckdb.DuckDBPyConnection, *, detector: str, area: str, candidates_only: bool = True
) -> tuple[str | None, int]:
    """(params JSON, row count) last written for this (detector, area).

    (None, n) means rows exist whose parameters were never recorded: a ledger
    written before scan_params existed, or by a caller that passed none.

    `candidates_only` picks which rows n counts. A scan only ever deletes
    candidates, so what it risks losing is that count; a report renders every
    status, so a row promoted under one selection is part of what it shows
    even though no scan will ever touch it again.
    """
    status = " AND status = 'candidate'" if candidates_only else ""
    n = con.execute(
        f"SELECT count(*) FROM findings WHERE detector = ? AND area = ?{status}",
        [detector, area],
    ).fetchone()[0]
    try:
        row = con.execute(
            "SELECT params FROM scan_params WHERE detector = ? AND area = ?", [detector, area]
        ).fetchone()
    except duckdb.Error:  # table not created yet: no provenance on file
        return None, n
    return (row[0] if row else None), n


def parameter_conflicts(
    con: duckdb.DuckDBPyConnection,
    *,
    area: str,
    detectors: list[str],
    params: dict[str, Any],
    candidates_only: bool = True,
) -> list[dict[str, Any]]:
    """Which of these detectors hold rows from a different selection.

    One dict per detector that has rows on file whose parameters are not this
    scan's, with `stored` None when nothing was recorded for them. Detectors
    with no rows are never a conflict: there is nothing to lose. Callers
    decide what to do -- scan refuses, report warns -- and pass
    `candidates_only=False` when what matters is every row they will render,
    not just the ones a write would delete.
    """
    want = params_key(params)
    out = []
    for detector in detectors:
        stored, n = stored_params(
            con, detector=detector, area=area, candidates_only=candidates_only
        )
        if n and stored != want:
            out.append({"detector": detector, "stored": stored, "wanted": want, "rows": n})
    return out


def write_findings(
    con: duckdb.DuckDBPyConnection,
    findings: list[Finding],
    *,
    detector: str,
    area: str,
    params: dict[str, Any] | None = None,
    overwrite: bool = False,
) -> int:
    """Replace this (detector, area)'s candidates with the new list, atomically.

    Rows already promoted past 'candidate' by the review layer are kept, so a
    re-scan does not erase review work; their ids are stable across runs.

    `params` is the selection that produced these findings (see
    cli._selection_params). When it differs from the one on file for this
    (detector, area) and candidates would be lost, the write raises
    ParameterMismatch unless `overwrite=True`. Passing None writes as before
    and drops any recorded provenance, since it can no longer be vouched for.

    The DELETE, the INSERT and the provenance update are one transaction: a
    failure anywhere in the body (a duplicate id, an interrupt, a value
    `evidence` cannot serialise) leaves the previous rows exactly as they were.
    """
    have_params_table = _ensure_scan_params(con)
    if params is not None and not overwrite:
        stored, n = stored_params(con, detector=detector, area=area)
        want = params_key(params)
        if n and stored != want:
            raise ParameterMismatch(
                f"{detector}/{area}: {n} candidate(s) on file were written under "
                f"{stored or 'unrecorded parameters'}, not {want}; "
                "re-run with those parameters or pass overwrite=True"
            )

    seen: dict[str, int] = {}
    for i, f in enumerate(findings):
        if f.finding_id in seen:
            first = findings[seen[f.finding_id]]
            raise RuntimeError(
                f"duplicate finding_id {f.finding_id} in {detector}/{area}: "
                f"{first.subject} {first.title!r} and {f.subject} {f.title!r} "
                "hash the same detector|area|subject|title"
            )
        seen[f.finding_id] = i

    con.begin()
    try:
        con.execute(
            "DELETE FROM findings WHERE detector = ? AND area = ? AND status = 'candidate'",
            [detector, area],
        )
        kept = {
            r[0]
            for r in con.execute(
                "SELECT finding_id FROM findings WHERE detector = ? AND area = ?", [detector, area]
            ).fetchall()
        }
        now = utcnow()
        rows = [
            [
                f.finding_id,
                f.detector,
                f.area,
                f.subject,
                f.title,
                f.detail,
                f.effect_size,
                f.p_value,
                f.q_value,
                f.return_period_years,
                f.begin_date,
                f.end_date,
                f.n_tests,
                f.holdout,
                "candidate",
                json.dumps(f.evidence, default=str),
                now,
            ]
            for f in findings
            if f.finding_id not in kept
        ]
        if rows:
            con.executemany(
                "INSERT INTO findings VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
        if have_params_table:
            con.execute("DELETE FROM scan_params WHERE detector = ? AND area = ?", [detector, area])
            if params is not None:
                con.execute(
                    "INSERT INTO scan_params VALUES (?, ?, ?, ?, ?)",
                    [detector, area, params_key(params), len(rows), now],
                )
        con.commit()
    except BaseException:
        con.rollback()
        raise
    return len(rows)
