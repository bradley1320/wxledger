"""Stated questions: an ocean link asked once, as it was written down beforehand.

ocean enumerates its own questions -- every series against every basin at every
lag -- and pays for all of them with Benjamini-Yekutieli. What it names is a
candidate from a search. The honest way to turn a candidate into evidence is to
ask it again as ONE question, stated before the data that will answer it have
been looked at, somewhere the search never went. Narrowing the question on an
area already scanned would not do: the narrowing is chosen by what the scan
showed.

This module asks exactly the questions it is given and nothing else. Each is a
local series, a basin, ONE lag and a sign: no lag search, so no search to pay
for, and a one-sided test in the stated direction. The machinery is ocean's --
the same station members, the same balanced composite, the same detrending,
the same phase-randomised null -- so an answer here differs from ocean's only in
what was asked. The questions asked together are one family.

Run alone and only when named: `scan --detectors stated --ask ...`. It is not
in `--detectors all`, whose later exploratory scans would otherwise replace its
rows, and the questions are recorded with the scan's parameters, so a different
set asked of the same area is refused without --overwrite.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import duckdb

from wxledger import ersst, fdr, ocean, trend
from wxledger.findings import Finding

DETECTOR = "stated"
FDR = "by"
CONFIRM_Q = 0.05
# Far from ocean's own seeds and from its day-night check's, so no answer here
# reuses surrogates drawn for another question.
_SEED = 9_000_000

METHOD = """\
**What this asks.** Only the questions it is given, each written down before the
data that answer it were looked at: a local series, an ocean basin, one lag and
the sign expected. The questions come from elsewhere -- a link the ocean engine
named in another area -- and this is the test that can turn such a candidate
into evidence, because nothing about this area's data chose it.

**How.** Exactly as the ocean engine builds its series and its null, so an
answer here differs from one there only in what was asked: the same stations and
break screen, the same balanced-window composite, both series detrended over the
tested window, and the same phase-randomised surrogates of the ocean index,
drawn adaptively from 2,000 up to 512,000. Two things differ, both because the
question was fixed in advance. There is ONE lag, so no search to pay for. And the
test is one-sided, in the stated direction: a correlation the other way is a
failure to confirm, never a finding in reverse.

**The family.** The questions asked in one run are one family, corrected with
Benjamini-Yekutieli as the ocean engine's are. A question is confirmed when its q
is 0.05 or less in the stated direction. A question the area cannot answer --
too few stations or years for the series, or an ocean record that does not reach
them -- is reported as not asked, with the reason; it is never dropped.

**Measured.** 1,200 draws with no link planted, through this test exactly --
the ocean harness's basin and local series, one lag, one-sided, escalation
included: **54 rejections at p < 0.05, 0.0450 [0.0347, 0.0583]**, mean p 0.5121,
and 0.057, 0.050, 0.030 and 0.043 by the local series' lag-1 memory of 0, 0.3,
0.6 and 0.85. With a link planted, the share found at p < 0.05 is **0.533** at a
median r of 0.23, **0.833** at 0.33 and **0.967** at 0.45, where the ocean
engine's search finds 0.217, 0.550 and 0.850 -- the price of searching, paid
back by asking once. Two questions asked together need p below 0.017 for one
alone, or 0.033 for both, and the same draws give 0.32, 0.70 and 0.93 alone.

**Beside a temperature question** the day-night check runs as it does beside a
named ocean link: the stations reporting both highs and lows, on one panel, in
degrees. It is description and never part of the family.

**What confirmation does and does not mean.** A stated link that holds in a
second place is a pattern that reaches that place, not a mechanism. And the
ledger cannot check when a question was written down: a result here carries
weight only if that record is kept somewhere it can be checked, from before the
data were fetched.
"""


@dataclass(frozen=True)
class Question:
    """One stated question. `offset` 0 is the season in the local year, 1 the
    same season a year earlier; `sign` is the direction stated beforehand."""

    series: str
    region: str
    season: str
    offset: int
    sign: int

    @property
    def lag_label(self) -> str:
        return f"{self.season} {'same year' if self.offset == 0 else 'previous year'}"

    @property
    def spec(self) -> str:
        """The form it is asked in on the command line, and recorded in."""
        back = "-1" if self.offset else ""
        return f"{self.series}:{self.region}:{self.season}{back}:{'+' if self.sign > 0 else '-'}"


def _series_names() -> list[str]:
    return list(trend.SERIES) + [f"{b}_{s}" for b in ocean.SEASONAL_BASE for s in ocean.SEASONS]


def parse_question(spec: str) -> Question:
    """SERIES:REGION:SEASON[-1]:SIGN, e.g. 'tmin_mean_SON:gulf_of_mexico:SON:+'.
    ValueError names what was wrong and what would have been right."""
    parts = [p.strip() for p in spec.split(":")]
    if len(parts) != 4:
        raise ValueError(
            f"{spec!r}: expected SERIES:REGION:SEASON[-1]:SIGN, "
            "e.g. tmin_mean_SON:gulf_of_mexico:SON:+"
        )
    series, region, lag, sign = parts
    names = _series_names()
    if series not in names:
        raise ValueError(f"{spec!r}: unknown series {series!r}; one of {', '.join(names)}")
    if region not in ersst.REGIONS:
        raise ValueError(f"{spec!r}: unknown basin {region!r}; one of {', '.join(ersst.REGIONS)}")
    season, dash, back = lag.partition("-")
    if season not in ocean.SEASONS or (dash and back != "1"):
        raise ValueError(
            f"{spec!r}: the lag is an ocean season (DJF, MAM, JJA or SON), with -1 for the "
            f"year before; got {lag!r}"
        )
    if sign not in ("+", "-"):
        raise ValueError(f"{spec!r}: the sign stated beforehand is + or -, not {sign!r}")
    return Question(series, region, season, 1 if dash else 0, 1 if sign == "+" else -1)


def parse_questions(specs: Iterable[str]) -> tuple[Question, ...]:
    """Every spec parsed; the same series, basin and lag asked twice is an
    error, since the second copy would only double its own weight."""
    out: list[Question] = []
    for spec in specs:
        q = parse_question(spec)
        if any((q.series, q.region, q.lag_label) == (o.series, o.region, o.lag_label) for o in out):
            raise ValueError(f"{spec!r} asks the same series, basin and lag twice")
        out.append(q)
    return tuple(out)


def _answer(
    q: Question,
    loc: dict[str, Any] | None,
    index: dict[str, Any] | None,
    *,
    area: str,
    n_sur: int,
    n_sur_max: int,
    seed: int,
) -> Finding:
    """One question put to the data: a tested Finding, or an untested one
    saying why the area could not answer it."""
    ev: dict[str, Any] = {
        "question": q.spec,
        "series": q.series,
        "region": q.region,
        "lag_label": q.lag_label,
        "stated_sign": q.sign,
        "asked": False,
    }

    def unasked(reason: str) -> Finding:
        ev["reason"] = reason
        return Finding(detector=DETECTOR, area=area, subject=area, title=q.spec, evidence=ev)

    if loc is None:
        return unasked(
            f"this area's stations cannot build the {ocean._label(q.series)} over "
            f"{ocean.MIN_OVERLAP} or more years"
        )
    if index is None:
        return unasked(
            f"no {ocean.REGION_NAME.get(q.region, q.region)} index with a complete baseline "
            "is loaded (fetch --sst)"
        )
    cand = ocean.build_candidates(index, loc["years"])
    if cand is None or q.lag_label not in cand.labels:
        return unasked("the ocean record does not reach this series' years at this lag")
    one = cand.only(cand.labels.index(q.lag_label))
    years = loc["years"][cand.local_keep]
    values = loc["values"][cand.local_keep]
    local_z = ocean._z(ocean._detrend(values))
    if local_z is None:
        return unasked("the composite does not vary once its trend is removed")
    basin = ocean._row_z(ocean._row_detrend(one.cut(one.channels)))
    r = float((basin @ local_z / local_z.size)[0])
    p, draws = ocean._null_p(
        local_z, one, r, n_start=n_sur, n_max=n_sur_max, seed=seed, direction=q.sign
    )
    trends = ocean._co_trend(values, one.cut(one.raw)[0])
    ev.update(
        {
            "asked": True,
            "r": ocean._fmt(r),
            "p_value": ocean._fmt(p, 8),
            "n_surrogates": int(draws),
            "n_years": int(years.size),
            "first_year": int(years.min()),
            "last_year": int(years.max()),
            "n_stations": loc["n_stations"],
            "window": loc["window"],
            **{k: ocean._fmt(v) for k, v in trends.items()},
        }
    )
    return Finding(
        detector=DETECTOR,
        area=area,
        subject=area,
        title=q.spec,  # replaced once the family's q is known
        p_value=float(p),
        effect_size=float(r),
        evidence=ev,
    )


def _title(ev: dict[str, Any]) -> str:
    label = ocean._label(ev["series"])
    region = ocean.REGION_NAME.get(ev["region"], ev["region"])
    lag = ev["lag_label"]
    if not ev["asked"]:
        return (
            f"Stated beforehand, could not be asked: {label} against {region} sea surface "
            f"temperature ({lag})"
        )
    if ev["confirmed"]:
        way = "rises" if ev["r"] > 0 else "falls"
        return (
            f"Stated beforehand and confirmed: {label} {way} with {region} sea surface "
            f"temperature ({lag}), r {ev['r']:+.2f} after both trends are removed"
        )
    return (
        f"Stated beforehand, not confirmed: {label} against {region} sea surface temperature "
        f"({lag}), r {ev['r']:+.2f}"
    )


def _detail(ev: dict[str, Any]) -> str:
    label = ocean._label(ev["series"])
    region = ocean.REGION_NAME.get(ev["region"], ev["region"])
    expect = "rise" if ev["stated_sign"] > 0 else "fall"
    lines = [
        f"Stated before this area's data were looked at: the {label} would {expect} with "
        f"{region} sea surface temperature at {ev['lag_label']} (`{ev['question']}`).",
        "",
    ]
    if not ev["asked"]:
        lines.append(
            f"- Not asked: {ev['reason']}. A question the data cannot answer is reported, "
            "never dropped."
        )
        return "\n".join(lines)
    verdict = "Confirmed" if ev["confirmed"] else "Not confirmed"
    lines += [
        f"- Area composite {ev['first_year']}-{ev['last_year']} ({ev['n_years']} years, "
        f"{ev['n_stations']} stations), at that one lag: no lag search, so none to pay for.",
        f"- r = {ev['r']:+.3f} after both series' linear trends are removed.",
        f"- One-sided p = {ev['p_value']} in the stated direction, from "
        f"{ev['n_surrogates']:,} phase-randomised surrogates of the ocean index: the ocean "
        "engine's null, at one lag.",
        f"- {FDR.upper()} across the {ev['n_within_run']} question(s) asked together: "
        f"q = {ev['q_within_run']:.2g}. {verdict}; the bar is q {CONFIRM_Q} in the stated "
        "direction.",
    ]
    if ev["stated_sign"] * ev["r"] < 0:
        lines.append(
            "- The correlation runs the other way from the one stated. That is a failure to "
            "confirm, not a finding in reverse: the reverse was never the question."
        )
    lines.append(
        f"- Undetrended, the local composite moves {ev['local_slope_sd_per_decade']:+.3f} "
        f"station standard deviations per decade and the ocean index "
        f"{ev['index_slope_c_per_decade']:+.3f} C per decade; two warming series co-trend "
        "whether or not anything connects them, which is why that is not the test."
    )
    early = ocean._early_sst_text(ev["first_year"])
    if early:
        lines.append(early)
    if ev.get("day_night") is not None:
        lines.append(
            ocean._day_night_text(
                ev, ev["day_night"], region, lag_origin="the one stated beforehand"
            )
        )
    lines += [
        "",
        "A confirmed question held where nothing about this area's data chose it. It "
        "still says two things move together, not why.",
    ]
    return "\n".join(lines)


def run(
    con: duckdb.DuckDBPyConnection,
    sel: Any,
    *,
    min_years: int = 30,
    questions: Iterable[Question | str] = (),
    n_sur: int = ocean.N_SUR_START,
    n_sur_max: int = ocean.N_SUR_MAX,
    baseline: tuple[int, int] = ocean.BASELINE,
    seed: int = 0,
) -> list[Finding]:
    """One finding per stated question, answered or not. sel is duck-typed
    (stations, area.label); questions are Question objects or their specs."""
    asked = tuple(q if isinstance(q, Question) else parse_question(q) for q in questions)
    if not asked:
        return []
    area = sel.area.label
    members = ocean._station_members(
        con, sel, min_years=min_years, current_year=dt.date.today().year
    )
    locals_ = ocean._composites(members, min_years=min_years)
    indices: dict[str, Any] = {}
    for region in sorted({q.region for q in asked}):
        try:
            indices[region] = ocean.seasonal_index(con, region, baseline=baseline)
        except ersst.RaggedBaseline:
            raise  # a mis-set baseline, not a fact about the ocean; see ocean.run
        except ValueError:
            continue  # reported per question, as not asked
    seeds = [seed + _SEED + k for k in range(len(asked))]
    found = [
        _answer(
            q,
            locals_.get(q.series),
            indices.get(q.region),
            area=area,
            n_sur=n_sur,
            n_sur_max=n_sur_max,
            seed=s,
        )
        for q, s in zip(asked, seeds, strict=True)
    ]
    tested = [(f, s) for f, s in zip(found, seeds, strict=True) if f.p_value is not None]
    qs = fdr.adjust([f.p_value for f, _s in tested], FDR) if tested else []
    for (f, s), q_value in zip(tested, qs, strict=True):
        ev = f.evidence
        ev["q_within_run"] = ocean._fmt(q_value, 8)
        ev["n_within_run"] = len(tested)
        # The unrounded q decides; a rounded one could carry 0.05004 over the bar.
        ev["confirmed"] = bool(q_value <= CONFIRM_Q and ev["stated_sign"] * ev["r"] > 0)
        if ocean._series_parts(ev["series"])[0] in ocean.DAY_NIGHT_BASES:
            ev["day_night"] = ocean._day_night(
                members, ev, indices[ev["region"]], min_years=min_years, seed=s
            )
    for f in found:
        f.title = _title(f.evidence)
        f.detail = _detail(f.evidence)
    return found
