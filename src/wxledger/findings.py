"""The candidate ledger: what a detector returns and how it is written.

A Finding is a claim with its evidence attached. Detectors return lists of
them; the scan command applies FDR per detector and writes them. Nothing here
decides whether a finding is real; that is the review layer's job.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import duckdb

from wxledger.store import utcnow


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


def write_findings(
    con: duckdb.DuckDBPyConnection,
    findings: list[Finding],
    *,
    detector: str,
    area: str,
) -> int:
    """Replace this (detector, area)'s candidates with the new list.

    Rows already promoted past 'candidate' by the review layer are kept, so a
    re-scan does not erase review work; their ids are stable across runs.
    """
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
            "INSERT INTO findings VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows
        )
    return len(rows)
