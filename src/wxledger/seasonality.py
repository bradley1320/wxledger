"""Seasonality detector: does a county's storm calendar differ from its region's?

Every Arkansas county peaks in May, so "Crawford County peaks in May" is not a
finding (CLAUDE.md). The question asked here is whether the day-of-year
distribution of one event type in a county differs from the same type in the
rest of its state(s). Both samples become circular kernel densities on a
365-day grid and are compared with D = max |f_county - f_baseline|; the null
is calibrated by permuting the county/baseline labels within the pooled
sample, so nothing is assumed about the shape of either curve.

Reporting-bias eras (CLAUDE.md): tornado counts are trustworthy for F1/EF1
and stronger across the whole 1950- record; every other type is used from
1996, when Storm Events became one database with all 48 event types and
Doppler-era reporting. Every finding states the era it was computed on.

The baseline for a county is every in-era event of the same type that touches
some other county of the selected states and does NOT touch the target county.
Zone events fan out to several counties through event_counties, so a plain
"other county" filter would put the same winter storm in both samples.
"""

from __future__ import annotations

import calendar
import hashlib
from datetime import date, timedelta
from typing import Any

import duckdb
import numpy as np

from wxledger.findings import Finding

DETECTOR = "seasonality"
SOURCE = "ncei_storm_events"
GRID = 365
MODERN_START = 1996
TORNADO_SPLIT_YEAR = 2000
MIN_HALF = 10  # county events a holdout half needs before its sign counts
RATED_TORNADO = ("F1", "F2", "F3", "F4", "F5", "EF1", "EF2", "EF3", "EF4", "EF5")

# One expression shared by every query, so the county sample, the baseline and
# the descriptive calendar agree on what "in-era" means.
_ERA_SQL = (
    "((e.event_type = 'Tornado' AND e.tor_f_scale IN ({scales})) "
    "OR (e.event_type <> 'Tornado' AND year(e.begin_ts) >= {start}))"
).format(scales=", ".join(f"'{s}'" for s in RATED_TORNADO), start=MODERN_START)
_IN_ERA = f"e.source = '{SOURCE}' AND e.begin_ts IS NOT NULL AND {_ERA_SQL}"

_COUNTY_CALENDAR_SQL = f"""
SELECT e.event_type, month(e.begin_ts), count(*), min(year(e.begin_ts)), max(year(e.begin_ts))
FROM events e
JOIN event_counties ec ON ec.source = e.source AND ec.source_id = e.source_id
WHERE {_IN_ERA} AND ec.county_fips = ?
GROUP BY 1, 2
"""
_COUNTY_DATES_SQL = f"""
SELECT CAST(e.begin_ts AS DATE) AS d
FROM events e
JOIN event_counties ec ON ec.source = e.source AND ec.source_id = e.source_id
WHERE {_IN_ERA} AND ec.county_fips = ? AND e.event_type = ?
"""
_BASELINE_DATES_SQL = f"""
SELECT CAST(e.begin_ts AS DATE) AS d
FROM events e
WHERE {_IN_ERA} AND e.event_type = ?
  AND EXISTS (
      SELECT 1 FROM event_counties ec
      JOIN counties c ON c.county_fips = ec.county_fips
      WHERE ec.source = e.source AND ec.source_id = e.source_id
        AND c.state IN ({{states}}) AND c.county_fips <> ?)
  AND NOT EXISTS (
      SELECT 1 FROM event_counties ec
      WHERE ec.source = e.source AND ec.source_id = e.source_id AND ec.county_fips = ?)
"""


def era_description(event_type: str) -> str:
    """The reporting-bias rule applied to one type, worded for a finding's detail."""
    if event_type == "Tornado":
        return (
            "Tornado rated F1/EF1 or stronger, all years (F0, EF0, EFU and unrated rows dropped: "
            "weak-tornado reporting rose severalfold with radar and spotter networks)"
        )
    return (
        f"{MODERN_START} onward (Storm Events carries all event types only from {MODERN_START}; "
        "earlier hail and wind counts track reporting, not weather)"
    )


def doy365(dates: np.ndarray) -> np.ndarray:
    """Day of year on a fixed 365-day grid, 1..365.

    Feb 29 maps to 59 and every later day of a leap year shifts back one, so
    Mar 1 is always 60 and Dec 31 always 365. Without this a leap year puts
    every summer storm one grid cell late.
    """
    d = np.asarray(dates, dtype="datetime64[D]")
    years = d.astype("datetime64[Y]")
    doy = (d - years).astype(np.int64) + 1
    y = years.astype(np.int64) + 1970
    leap = (y % 4 == 0) & ((y % 100 != 0) | (y % 400 == 0))
    return np.where(leap & (doy >= 60), doy - 1, doy)


def years_of(dates: np.ndarray) -> np.ndarray:
    return np.asarray(dates, dtype="datetime64[D]").astype("datetime64[Y]").astype(np.int64) + 1970


def months_of(dates: np.ndarray) -> np.ndarray:
    """Month 1..12 of each date."""
    d = np.asarray(dates, dtype="datetime64[D]")
    return (d.astype("datetime64[M]") - d.astype("datetime64[Y]")).astype(np.int64) + 1


def kernel_matrix(bandwidth_days: float, n: int = GRID) -> np.ndarray:
    """n x n circular gaussian kernel.

    Row i is the mass one event on grid day i spreads over the year, wrapped by
    summing the shifts -n, 0, +n (enough for sd << n) and normalised to sum 1,
    so counts @ K / counts.sum() is already a probability mass over the grid.
    Built once per run: a density is then a bincount and one matrix product.
    """
    i = np.arange(n)
    delta = (i[None, :] - i[:, None]).astype(float)
    k = np.zeros((n, n))
    for shift in (-n, 0, n):
        k += np.exp(-0.5 * ((delta + shift) / bandwidth_days) ** 2)
    return k / k.sum(axis=1, keepdims=True)


def density(doys: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    counts = np.bincount(np.asarray(doys) - 1, minlength=kernel.shape[0]).astype(float)
    return (counts @ kernel) / counts.sum()


def circular_days(a: int, b: int, n: int = GRID) -> int:
    """Signed shortest distance a - b around a year of n days, in (-n/2, n/2]."""
    d = (int(a) - int(b)) % n
    return d - n if d > n // 2 else d


def doy_label(doy: int) -> str:
    """'May 5' for grid day 125, using a non-leap year so the grid matches the calendar."""
    d = date(2001, 1, 1) + timedelta(days=int(doy) - 1)
    return f"{d:%b} {d.day}"


def permutation_test(
    county: np.ndarray,
    baseline: np.ndarray,
    kernel: np.ndarray,
    *,
    n_perm: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """(D, p) for D = max |f_county - f_baseline| under label permutation.

    The pooled sample is relabelled n_perm times keeping both sizes; p carries
    the +1 correction so it is never 0. D depends on the samples only through
    their per-grid-day counts, and under a uniform relabelling the county's
    count vector is exactly multivariate hypergeometric (colours = pooled
    counts per day, draw = county_n). Drawing that directly is the same null
    as shuffling the pooled labels but costs O(N) in C per relabelling with no
    (n_perm x N) array, so a 20,000-event state baseline runs in tens of
    milliseconds instead of a second. The n_perm draws then need one
    (n_perm x 365) @ (365 x 365) product.
    """
    n_c, n_b = int(county.size), int(baseline.size)
    n = kernel.shape[0]
    total = np.bincount(np.concatenate([county, baseline]).astype(np.int64) - 1, minlength=n)
    observed = float(np.abs(density(county, kernel) - density(baseline, kernel)).max())
    cc = rng.multivariate_hypergeometric(total, n_c, size=n_perm, method="count").astype(float)
    diff = (cc / n_c - (total - cc) / n_b) @ kernel
    exceed = int((np.abs(diff).max(axis=1) >= observed - 1e-12).sum())
    return observed, (1 + exceed) / (n_perm + 1)


def departure_window(diff: np.ndarray) -> dict[str, Any]:
    """The contiguous circular run around the largest |difference| where the
    difference keeps that sign and exceeds half its size.

    The sign is reported because a deficit is as much a departure as an
    excess: both densities sum to 1, so a county short of events in one window
    has them somewhere else, and the deficit may be the sharper feature.
    """
    n = diff.size
    pos, neg = int(diff.argmax()), int(diff.argmin())
    # Prefer the excess when excess and deficit tie to within rounding. A pure
    # shift of the season produces both with equal size; argmax over |diff|
    # then picks a side by floating-point noise, and the side differed between
    # Windows and Linux in CI.
    scale = max(abs(diff[pos]), abs(diff[neg]), 1e-300)
    if diff[pos] >= -diff[neg] - 1e-9 * scale:
        peak, sign = pos, 1
    else:
        peak, sign = neg, -1
    above = sign * diff > abs(diff[peak]) / 2
    lo = hi = peak
    while above[(lo - 1) % n] and hi - lo < n - 1:
        lo -= 1
    while above[(hi + 1) % n] and hi - lo < n - 1:
        hi += 1
    centre = int(round((lo + hi) / 2)) % n
    return {
        "peak_doy": peak + 1,
        "sign": "excess" if sign > 0 else "deficit",
        "begin_doy": lo % n + 1,
        "end_doy": hi % n + 1,
        "centre_doy": centre + 1,
        "width_days": hi - lo + 1,
        "begin": doy_label(lo % n + 1),
        "end": doy_label(hi % n + 1),
        "centre": doy_label(centre + 1),
    }


def holdout_check(
    c_doys: np.ndarray,
    c_years: np.ndarray,
    b_doys: np.ndarray,
    b_years: np.ndarray,
    kernel: np.ndarray,
    *,
    peak_idx: int,
    sign: int,
    split_year: int,
) -> dict[str, Any]:
    """Confirmed when both year-halves have >= MIN_HALF county events and the
    sign of (county - baseline) at the full-sample peak grid day matches in
    both. The baseline is split by the same year so a reporting trend that
    both samples share cannot manufacture agreement."""
    halves: dict[str, Any] = {}
    ok = True
    for label, cm, bm in (
        ("first", c_years <= split_year, b_years <= split_year),
        ("second", c_years > split_year, b_years > split_year),
    ):
        nc, nb = int(cm.sum()), int(bm.sum())
        half_sign = None
        if nc >= MIN_HALF and nb > 0:
            d = density(c_doys[cm], kernel) - density(b_doys[bm], kernel)
            half_sign = 1 if d[peak_idx] >= 0 else -1
        halves[label] = {"county_n": nc, "baseline_n": nb, "sign": half_sign}
        ok = ok and half_sign == sign
    return {
        "split_year": int(split_year),
        "rule": f"years <= {split_year} vs > {split_year}; each half needs >= {MIN_HALF} county "
        "events and the same sign of (county - baseline) at the full-sample peak",
        "peak_doy": peak_idx + 1,
        "result": "confirmed" if ok else "unconfirmed",
        **halves,
    }


def _rng(seed: int, fips: str, event_type: str) -> np.random.Generator:
    """One stream per (county, type) so adding a type does not reseed the others."""
    h = int.from_bytes(hashlib.sha1(f"{fips}|{event_type}".encode()).digest()[:4], "big")
    return np.random.default_rng([int(seed), int(fips), h])


def _fetch_dates(con: duckdb.DuckDBPyConnection, sql: str, params: list[Any]) -> np.ndarray:
    return con.execute(sql, params).fetchnumpy()["d"].astype("datetime64[D]")


def _month_counts(dates: np.ndarray) -> dict[str, int]:
    counts = np.bincount(months_of(dates) - 1, minlength=12) if dates.size else np.zeros(12, int)
    return {calendar.month_abbr[m + 1]: int(c) for m, c in enumerate(counts)}


def _county_info(
    con: duckdb.DuckDBPyConnection, fips: str, states: list[str]
) -> tuple[str, str, str]:
    """(short name, full name, state). Falls back to the fips when the gazetteer
    row is missing so a scan never dies on a county it merely cannot name."""
    row = con.execute("SELECT name, state FROM counties WHERE county_fips = ?", [fips]).fetchone()
    if row is None:
        return fips, fips, (states[0] if states else "??")
    full, st = row
    short = full[: -len(" County")] if full.endswith(" County") else full
    return short, full, st


def _county_calendar(con: duckdb.DuckDBPyConnection, fips: str) -> dict[str, dict[str, Any]]:
    """{type: {'n', 'first', 'last', 'months': {Jan: n, ...}}} over in-era county events."""
    out: dict[str, dict[str, Any]] = {}
    for etype, month, n, first, last in con.execute(_COUNTY_CALENDAR_SQL, [fips]).fetchall():
        rec = out.setdefault(
            etype,
            {
                "n": 0,
                "first": first,
                "last": last,
                "months": dict.fromkeys(calendar.month_abbr[1:], 0),
            },
        )
        rec["n"] += int(n)
        rec["first"] = min(rec["first"], first)
        rec["last"] = max(rec["last"], last)
        rec["months"][calendar.month_abbr[int(month)]] += int(n)
    return out


def compare_calendars(
    county_dates: np.ndarray,
    baseline_dates: np.ndarray,
    kernel: np.ndarray,
    *,
    event_type: str,
    n_perm: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Everything the finding reports about one (county, type) pair, as plain
    Python values ready for the evidence JSON."""
    c_doys, b_doys = doy365(county_dates), doy365(baseline_dates)
    c_years, b_years = years_of(county_dates), years_of(baseline_dates)
    f_c, f_b = density(c_doys, kernel), density(b_doys, kernel)
    diff = f_c - f_b
    d_obs, p = permutation_test(c_doys, b_doys, kernel, n_perm=n_perm, rng=rng)
    peak_c, peak_b = int(f_c.argmax()) + 1, int(f_b.argmax()) + 1
    window = departure_window(diff)
    peak_idx = window["peak_doy"] - 1
    sign = 1 if window["sign"] == "excess" else -1
    split = TORNADO_SPLIT_YEAR if event_type == "Tornado" else int(np.median(c_years))
    holdout = holdout_check(
        c_doys, c_years, b_doys, b_years, kernel, peak_idx=peak_idx, sign=sign, split_year=split
    )
    return {
        "county_n": int(c_doys.size),
        "baseline_n": int(b_doys.size),
        "D": float(d_obs),
        "p_value": float(p),
        "peak_doy_county": peak_c,
        "peak_doy_baseline": peak_b,
        "peak_county": doy_label(peak_c),
        "peak_baseline": doy_label(peak_b),
        "peak_shift_days": circular_days(peak_c, peak_b),
        "window": window,
        "monthly_counts": {
            "county": _month_counts(county_dates),
            "baseline": _month_counts(baseline_dates),
        },
        "years_county": [int(c_years.min()), int(c_years.max())],
        "years_baseline": [int(b_years.min()), int(b_years.max())],
        "holdout": holdout,
        "kde_county": [round(float(v), 7) for v in f_c],
        "kde_baseline": [round(float(v), 7) for v in f_b],
    }


def _test_finding(
    *,
    area: str,
    fips: str,
    short: str,
    full: str,
    st: str,
    region: str,
    event_type: str,
    res: dict[str, Any],
    n_perm: int,
    seed: int,
    bandwidth_days: float,
) -> Finding:
    shift = res["peak_shift_days"]
    direction = "earlier" if shift < 0 else "later"
    w = res["window"]
    if abs(shift) >= 7:
        title = (
            f"{event_type} in {short}, {st} peaks {abs(shift)} days {direction} "
            f"than the rest of {region}"
        )
    else:
        title = (
            f"{event_type} in {short}, {st}: seasonal pattern differs from the rest of "
            f"{region} around {w['centre']}"
        )
    h = res["holdout"]
    era = era_description(event_type)

    def sgn(v: int | None) -> str:
        return "n/a" if v is None else ("+" if v > 0 else "-")

    # The gazetteer's own name here, not short + " County": Louisiana has
    # parishes, Alaska boroughs, Virginia independent cities, and the fallback
    # name is a bare FIPS.
    detail = "\n".join(
        [
            f"**{event_type} in {full}, {st}** against the same type in the rest of "
            f"{region}. Era: {era}.",
            f"County sample {res['county_n']} events ({res['years_county'][0]}-"
            f"{res['years_county'][1]}); baseline {res['baseline_n']} events "
            f"({res['years_baseline'][0]}-{res['years_baseline'][1]}) that touch another "
            f"{region} county and not this one.",
            f"Circular gaussian KDE, sd {bandwidth_days:g} days on a 365-day grid. "
            f"D = max|f_county - f_baseline| = {res['D']:.4f}; permutation p = "
            f"{res['p_value']:.4f} from {n_perm} relabelings (seed {seed}). FDR q is set "
            "by the scan.",
            f"County peaks {res['peak_county']}, baseline peaks {res['peak_baseline']} "
            f"({abs(shift)} days {direction}). Largest departure is a county {w['sign']} "
            f"from {w['begin']} to {w['end']} (centre {w['centre']}, {w['width_days']} days).",
            f"Holdout (years <= {h['split_year']} vs later): first half "
            f"n={h['first']['county_n']} sign {sgn(h['first']['sign'])}, second half "
            f"n={h['second']['county_n']} sign {sgn(h['second']['sign'])}; full-sample sign "
            f"{sgn(1 if w['sign'] == 'excess' else -1)} at {doy_label(h['peak_doy'])}: "
            f"**{h['result']}**.",
            "Caveat: reporting artifacts stop at county and NWS office lines. Check the "
            "neighbouring counties and the WFO before believing this.",
        ]
    )
    evidence = {
        "county_fips": fips,
        "county_name": short,
        "state": st,
        "baseline_region": region,
        "event_type": event_type,
        "era": era,
        "n_perm": int(n_perm),
        "seed": int(seed),
        "bandwidth_days": float(bandwidth_days),
        **res,
    }
    return Finding(
        detector=DETECTOR,
        area=area,
        subject=fips,
        title=title,
        detail=detail,
        effect_size=res["D"],
        p_value=res["p_value"],
        begin_date=None,
        end_date=None,
        holdout=h["result"],
        evidence=evidence,
    )


def _calendar_finding(
    *,
    area: str,
    fips: str,
    short: str,
    full: str,
    st: str,
    cal: dict[str, dict[str, Any]],
    notes: list[str],
    tested: list[str],
    min_events: int,
    min_baseline: int,
) -> Finding:
    shown = {t: rec for t, rec in sorted(cal.items()) if rec["n"] >= 5}
    years = [
        min((r["first"] for r in cal.values()), default=None),
        max((r["last"] for r in cal.values()), default=None),
    ]
    total = sum(r["n"] for r in cal.values())
    span = f"{years[0]}-{years[1]}, {total} in total" if total else "none"
    lines = [
        f"**{full}, {st}: event calendar.** In-era events {span}; types with fewer than 5 omitted.",
        f"Eras: Tornado F1/EF1 and stronger, all years; every other type {MODERN_START} onward.",
        "",
        "| Type | n | years | peak month |",
        "|---|---:|---|---|",
    ]
    for t, rec in shown.items():
        peak_month = max(rec["months"], key=rec["months"].get)
        lines.append(f"| {t} | {rec['n']} | {rec['first']}-{rec['last']} | {peak_month} |")
    if tested:
        lines += [
            "",
            f"Tested against the rest of the region (>= {min_events} events): {', '.join(tested)}.",
        ]
    if notes:
        lines += ["", "Notes:"] + [f"- {n}" for n in notes]
    return Finding(
        detector=DETECTOR,
        area=area,
        subject=fips,
        title=f"{short}, {st}: event calendar",
        detail="\n".join(lines),
        holdout="n/a",
        evidence={
            "county_fips": fips,
            "county_name": short,
            "state": st,
            "years_covered": years,
            "calendar": {t: rec["months"] for t, rec in shown.items()},
            "counts": {t: rec["n"] for t, rec in shown.items()},
            "years": {t: [rec["first"], rec["last"]] for t, rec in shown.items()},
            "eras": {t: era_description(t) for t in shown},
            "tested": tested,
            "notes": notes,
            "min_events": int(min_events),
            "min_baseline": int(min_baseline),
        },
    )


def run(
    con: duckdb.DuckDBPyConnection,
    sel: Any,
    *,
    min_events: int = 30,
    min_baseline: int = 200,
    n_perm: int = 2000,
    bandwidth_days: float = 15,
    seed: int = 0,
) -> list[Finding]:
    """One calendar finding per county plus one tested finding per (county,
    type) with enough events on both sides. p_values are raw; the scan applies
    FDR. sel is duck-typed: .counties, .states, .area.label."""
    area = sel.area.label
    states = list(dict.fromkeys(sel.states))
    kernel = kernel_matrix(bandwidth_days)
    out: list[Finding] = []
    for fips in dict.fromkeys(sel.counties):
        short, full, st = _county_info(con, fips, states)
        region = st if states == [st] else ", ".join(states) or st
        cal = _county_calendar(con, fips)
        notes: list[str] = []
        tested: list[str] = []
        found: list[Finding] = []
        for etype in sorted(t for t, rec in cal.items() if rec["n"] >= min_events):
            county_dates = _fetch_dates(con, _COUNTY_DATES_SQL, [fips, etype])
            if states:
                sql = _BASELINE_DATES_SQL.format(states=", ".join("?" * len(states)))
                baseline_dates = _fetch_dates(con, sql, [etype, *states, fips, fips])
            else:
                baseline_dates = np.array([], dtype="datetime64[D]")
            if baseline_dates.size < min_baseline:
                notes.append(
                    f"{etype}: {county_dates.size} county events but only {baseline_dates.size} "
                    f"in the rest of {region} (< {min_baseline}); not tested."
                )
                continue
            res = compare_calendars(
                county_dates,
                baseline_dates,
                kernel,
                event_type=etype,
                n_perm=n_perm,
                rng=_rng(seed, fips, etype),
            )
            found.append(
                _test_finding(
                    area=area,
                    fips=fips,
                    short=short,
                    full=full,
                    st=st,
                    region=region,
                    event_type=etype,
                    res=res,
                    n_perm=n_perm,
                    seed=seed,
                    bandwidth_days=bandwidth_days,
                )
            )
            tested.append(etype)
        out.append(
            _calendar_finding(
                area=area,
                fips=fips,
                short=short,
                full=full,
                st=st,
                cal=cal,
                notes=notes,
                tested=tested,
                min_events=min_events,
                min_baseline=min_baseline,
            )
        )
        out.extend(found)
    return out
