"""Motif and discord discovery: the shapes a station's own record repeats, and
the ones it never repeats, with nobody naming a shape.

The four question-led detectors each answer something a person chose in
advance -- a record, a standardized anomaly, a seasonal window, a slope. This
one chooses nothing but the axes. It sweeps every station in the selection,
every element that station reports often enough, and every window length the
caller passes, computes the matrix profile of that series, and reads two
things off it: the subsequence whose nearest neighbour anywhere in the record
is furthest away (the *discord*, an anomaly with no template), and the pair of
subsequences that match each other most closely (the *motif*, a shape the
record repeats). "This February looks like nothing else in 124 years" and
"this 92-day shape happened in 1934 and again in 2012" fall out of the
enumeration; neither was asked for.

The trap this module exists to avoid is that **a discord score means nothing on
its own**. Every series has a most-unusual window and every series has a
closest-matching pair; printing them is descriptive, not evidence. So each
score is referred to a surrogate null -- amplitude-adjusted Fourier transform
surrogates, which keep the series' marginal distribution, its power spectrum
(so its seasonal cycle and its autocorrelation) and its exact pattern of
missing days, and destroy everything else -- and the p-value is the fitted
upper-tail probability of the surrogate ensemble. METHOD gives the measured
calibration; `calibrate()` and `power_probe()` in this module reproduce it.

stumpy is an optional extra (`uv sync --extra motifs`) and numba is slow to
import, so the import is inside `run` and `tests/test_import_surface.py` stays
green. Without stumpy `run` prints one line and returns no findings.
"""

from __future__ import annotations

import datetime as dt
import math
import sys
import warnings
import zlib
from typing import Any

import duckdb
import numpy as np

from wxledger import homogeneity
from wxledger.fdr import benjamini_hochberg
from wxledger.findings import Finding

DETECTOR = "motifs"

# --------------------------------------------------------------------------- #
# Enumeration limits. None of these names a question; they bound the sweep.
# --------------------------------------------------------------------------- #

MIN_OBS = 3650  # valid daily values an (element, station) series needs at all
MIN_SUBSEQ = 200  # finite matrix-profile entries a window slot needs
MIN_DISTINCT = 10  # distinct finite values, so a flag series is not profiled
MAX_POINTS = 6000  # points the analysed array may hold; sets the resolution
L_TARGET = 20  # points a window aims to span, which sets the decimation step
L_MIN = 6  # points a window must span, whatever the step
MAX_EFF_FACTOR = 3.0  # a slot is skipped when the step forces it this far past
#                       the window the caller asked for
MIN_DRAWS = 40  # surrogate draws the pooled fit needs before it may carry a p
MIN_GROUP_DRAWS = 24  # draws one element needs for its own location and scale
TITLE_Q = 0.05  # within-run BH q at or below which a title may make a claim
P_FLOOR = 1e-9  # the fitted Gumbel tail is not read below this
EULER = 0.5772156649015329

METHOD = """\
**What is enumerated.** Every station in the selection, crossed with every
element that station reports at least 3,650 times (ten years of daily values)
over at least `min_years` distinct calendar years and with at least ten
distinct values, crossed with every window length in `windows` (7, 30, 90 and
365 days by default). Nothing here knows what an element means: on the Van
Buren area that admits seventeen of them -- PRCP, SNOW, SNWD, TMAX, TMIN and
TOBS at most stations, and evaporation, wind movement, peak gust, sunshine
minutes and cloud cover where the airport reports them -- and they all enter on
the same footing. No threshold in this module is a human number; the only
constants are the shape of the sweep.

**Resolution, and why a window is not always the length it was asked for.** A
matrix profile is a self-join and its cost grows with the square of the series
length; the longest record here is 49,777 days. Each (series, window) slot is
therefore analysed on block means, with a step of
`s = max(round(m / 20), ceil(n_days / 6000))` days, so a window of `m` days
spans `L = max(6, round(m / s))` points and the array never exceeds 6,000
points. A block holding fewer than half its days is missing, not averaged. Two
requested windows landing on the same `(s, L)` are one slot, not two. A slot
whose realised window `L * s` exceeds three times the requested `m` is dropped
rather than quietly relabelled -- which is why the shortest windows vanish on
the longest records: at 9-day steps there is no such thing as a 7-day shape.
Every finding carries `step_days`, `window_points` and `effective_window_days`
per slot, so what was measured is never in doubt. Cost is the reason for the
cap, but the smoothing is not only a cost dodge: a z-normalised 7-point shape
in daily precipitation is mostly gauge noise and matching it means nothing.

**The dither, and the ties it removes.** GHCN values are rounded to the gauge's
increment -- 0.254 mm for a co-op rain gauge reading hundredths of an inch,
25.4 mm for snow depth, 0.1 C for temperature -- and that rounding is fatal
here. Snow depth is zero for most of the year, so thousands of windows are
*identically* zero: two of them match at distance exactly zero, so every SNOW
and SNWD series' closest pair was a pair of summers. Worse, stumpy scores a
constant subsequence at distance sqrt(L) from every non-constant one, which
caps the discord statistic: measured on the real store, 35 snow-depth series
and every all-dry precipitation window piled up on exactly u = 0.7071, and 37
precipitation motifs came back with p below 1e-8 for no reason but the ties. So
each series is dithered by uniform noise half a recording increment wide, with
the increment read off the series' own smallest gap between distinct values.
The dither never leaves the rounding interval, no reported value uses it --
findings quote the raw daily series -- and the surrogates are built from the
dithered array, so both sides carry it.

The dither removes the ties but would create a different artefact if left
alone: a rainless month becomes a window of pure rounding noise, which matches
nothing, so the top precipitation discord at half the stations became a stretch
reading `mean 0.0, min 0.0, max 0.0` -- a dry spell dressed as a pattern. A
window whose *recorded* values are all identical has no shape, so such
positions are excluded from both statistics and from the counted-position
total, on the observed series and on every surrogate alike (the surrogate's
undithered twin rides through the same permutation, so the rule applies
identically). They stay in the array as candidate neighbours, where the dither
keeps them from tying. Dry spells belong to `records`, `anomaly` and `trend`,
which measure them properly.

**The two statistics.** stumpy's `stump` gives, for every subsequence, the
z-normalised Euclidean distance to its nearest non-trivial neighbour anywhere
in the record. Distance is rescaled to `u = d / sqrt(2L)`, which is
`sqrt(1 - r)` for the Pearson correlation `r` of the two z-normalised windows,
so it is comparable across window lengths and across elements: `u = 0` is a
perfect match, `u = 1` an uncorrelated one. The **discord** statistic is
`max u`, the subsequence whose best match anywhere is worst. The **motif**
statistic is `min u`, the closest-matching pair in the record. Subsequences
covering a missing day are excluded by stumpy (their profile entry is
infinite); a slot needs 200 counted positions to be profiled at all. Because
the windows are z-normalised this is a search for *shape*, not for size: a heat
wave tracing the same curve as an ordinary summer is not a discord however hot
it was. Magnitude is what `records` and `anomaly` already do, and the power
figures below say plainly where each kind of plant is and is not found.

**The null.** Both statistics are extremes over thousands of positions, so both
are large in *any* series with structure; the score alone is worth nothing.
Each is referred to an ensemble of amplitude-adjusted Fourier transform (AAFT)
surrogates. An AAFT surrogate keeps the series' marginal distribution exactly
(so precipitation stays zero-inflated and skewed), keeps the power spectrum of
its Gaussianised rank order (so the annual cycle keeps its amplitude and the
day-to-day memory its strength), randomises every Fourier phase, and has the
observed series' missing-day mask stamped back on it, so it offers the same
number of profileable positions as the series it stands for. What it destroys
is the calendar alignment of the cycle and every nonlinear structure -- which
is what a shape claim is made of.

**Sharing the null, and why.** A surrogate costs what the series it imitates
costs, so a per-series ensemble is out of reach: 199 draws for each of the 184
series a 39-station area produces would be about six hours. `n_sim` draws are
shared out across elements in proportion to the (station, slot) pairs each
contributes, with a floor of 24 draws per element so a single-station element
is not judged against three surrogates -- which means the total exceeds `n_sim`
when an area brings many elements (Van Buren: 470 draws from `n_sim=199` across
seventeen). The draws differ in their counted-position total `n` and their
window length `L`, so the null is fitted rather than ranked:
`u_max = a_e + b*log n + c*log L + Gumbel(0, beta_e)` for the discord and
`log u_min = a'_e + b'*log n + c'*log L + reversed-Gumbel(0, beta'_e)` for the
motif, by least squares plus a moment estimate of the scale on the residuals.
The slopes `b` and `c` are shared across elements: they describe how an extreme
over more positions and longer windows grows, which is a property of the
statistic. The location `a_e` and the scale `beta_e` are each element's own,
because measurement says they must be -- on the real store the discord scale
runs from 0.011 for peak wind gust to 0.108 for daily minimum temperature, a
factor of ten, far outside what 24 to 41 draws could produce by chance, and a
pooled 0.044 would have been four times too wide for the narrow elements and
too narrow for the wide ones.

**Why a fitted tail and not a rank.** The p is the fitted Gumbel tail
probability at the observed `(u, n, L)`, not
`(1 + #{surrogate >= observed}) / (n_sim + 1)`. With several hundred tests
under Benjamini-Hochberg a rank p from 199 draws could never reach q = 0.05,
and a gate that cannot be passed is a bug this project has already shipped
once. The price is that the p relies on the Gumbel tail holding beyond the
ensemble, which is why the calibration below is measured at three levels rather
than one, and why the rank p is published beside the fitted one on every
finding (`p_empirical`) so the two can be compared. Nothing is read below 1e-9.

**Windows are combined, not cherry-picked.** A series is one finding per kind,
not one per window: the p that enters FDR is the Sidak combination
`1 - (1 - p_min)^k` over that series' `k` slots. The slots are positively
dependent, so the combination is conservative. Every slot's own p is in the
evidence.

**Calibration, measured** (2026-09-10, `motifs.calibrate`, seed 0: 25 areas of
20 synthetic series with a seasonal cycle, AR(1) memory and three marginals,
no anomaly planted, `n_sim` 199, Wilson 95 percent intervals). Discord
rejections at 0.05: 3 of 500, 0.006 [0.002, 0.018]; at 0.02 and 0.01: 1 of
500, 0.002 [0.0004, 0.011]. Motif rejections at 0.05: 14 of 500, 0.028
[0.017, 0.046]; at 0.02 and 0.01: 0 of 500, 0 [0, 0.008]. Mean p is 0.56 for
both kinds, not 0.5. **Every interval sits below the nominal level: the test
is conservative, and it will not manufacture findings.** It is conservative
for a reason that matters more than the calibration, which the power
measurement shows.

**Power, measured, and it is poor** (`motifs.power_probe`, seed 0, 32 draws
per row). A 5-day spike is detected in 1 of 32 draws at 4 standard
deviations, 1 of 32 at 6 and 2 of 32 at 8: 0.03 to 0.06, barely above the
null rate, and flat in the size of the spike. A 60-day depression is found in
0 of 32 at 1 standard deviation, 2 at 2 and 8 at 3 (0.25 [0.13, 0.42]). A
seasonal shift of 20 or of 40 days is found in 1 of 32 either way.

Two parts of the design are the likely cause, and both are known rather than
fixed. **Downsampling:** a record is thinned to `max_points` (6,000) before
the profile is computed, so a 5-day spike in a 44,000-day record becomes less
than one sample and is averaged away. **z-normalisation:** stumpy compares
every window after subtracting its mean and dividing by its spread, which
erases amplitude; an 8-sigma spike and a 4-sigma one become the same shape,
which is exactly why detection does not rise with the spike's size. So this
engine finds shapes that recur or break pattern, weakly, and it does not find
large values: that is what `anomaly` is for.

**Read a silence from this detector as nothing at all.** "No discord found"
does not mean the record held no anomaly; it means this engine, at this
resolution, could not tell one from a surrogate. A named discord or motif is
still worth reading, because the test is conservative and what does clear it
cleared a high bar. Raising the power is future work: profile at full
resolution for the short windows, and add stumpy's non-normalised mode so
amplitude counts.

**Station history is not weather.** Every station's suspected steps from the
homogeneity screen are read, and a finding whose leading occurrence falls
within a year of one is tagged `station-break` and says so in the detail. A
shape that begins the year the station moved is the instrument.

**Regime changes** are available from stumpy's FLUSS on the arc curve, as a
date and nothing else, and are **off by default** (`regimes=True` turns them
on). They are not cheap -- 0.99 s per call measured on a 2,765-point profile,
3.3 times what the matrix profile itself cost, which took the Van Buren scan
from 78 s to 280 s -- and they carry no null, no p-value and no claim.

**Cost.** The Van Buren area (39 stations, 184 profiled series, 627 window
slots, 470 surrogate draws) runs in 110 to 160 s wall clock, of which about
25 s is numba compiling stumpy on the first call in the process, which it does
in every process because nothing is cached to disk. `max_points`, `n_sim` and
`windows` are the knobs; cost is roughly linear in the number of matrix
profiles and in `max_points`.

**What this cannot say.** A motif is a shape the record repeats, not a cause: a
90-day match between 1968 and 2021 is a statement about two stretches of one
series and no more. The surrogate null asks only whether a *linear-Gaussian*
process with this spectrum and this marginal would produce a match this close;
it does not ask whether the two stretches are physically the same thing, and a
station whose weather is genuinely nonlinear will look significant to it.
Neighbouring stations share weather, so a shape that is real at one is usually
real at several and their p-values are not independent -- the FDR step treats
them as if they were, which makes q optimistic wherever one shape lights up
across an area. The same redundancy costs power in the other direction: 360
tests over 184 series means a finding needs a slot p near 1e-4 to survive, so
this engine stays quiet unless a shape is very unusual indeed.
"""


# ------------------------------------------------------------- small helpers


def _num(x: Any, nd: int = 4) -> float | None:
    """A JSON-safe float, or None. Evidence must not carry numpy scalars,
    NaN or inf: findings.write_findings serialises it with json.dumps."""
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if math.isfinite(v) else None


def _pv(x: Any) -> float | None:
    """A p-value, never rounded to zero. `_num(1e-9, 8)` is 0.0, and a p of
    exactly zero is not a probability -- it is a rounding artefact that would
    walk straight through the FDR step."""
    if x is None:
        return None
    v = float(x)
    return min(1.0, max(P_FLOOR, v)) if math.isfinite(v) else None


def _iso(d: dt.date | None) -> str | None:
    return d.isoformat() if d is not None else None


def _wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for a proportion. The normal-approximation
    interval is useless at the rates this module has to report."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def _names(con: duckdb.DuckDBPyConnection, stations: list[str]) -> dict[str, str | None]:
    if not stations:
        return {}
    marks = ", ".join("?" for _ in stations)
    rows = con.execute(
        f"SELECT station_id, name FROM stations WHERE station_id IN ({marks})", stations
    ).fetchall()
    return {r[0]: r[1] for r in rows}


# ---------------------------------------------------------------- the series


def _inventory(
    con: duckdb.DuckDBPyConnection, stations: list[str], *, min_obs: int, min_years: int
) -> list[tuple[str, str]]:
    """(station, element) pairs with enough loaded data to profile, in a
    deterministic order. One query, because daily_obs is clustered by station
    and 190 separate scans of a 56M-row table is not a plan."""
    if not stations:
        return []
    marks = ", ".join("?" for _ in stations)
    rows = con.execute(
        f"SELECT station_id, element FROM daily_obs WHERE station_id IN ({marks}) "
        "AND NOT isnan(value) GROUP BY station_id, element "
        "HAVING count(*) >= ? AND count(DISTINCT year(date)) >= ? "
        "ORDER BY station_id, element",
        [*stations, min_obs, min_years],
    ).fetchall()
    return [(r[0], r[1]) for r in rows]


def _load_station(con: duckdb.DuckDBPyConnection, station_id: str) -> dict[str, Any]:
    """Every element of one station in one query: 0.07 s against the real
    store, where one query per element would rescan the table each time.
    Duplicate (date, element) rows are averaged, as series.load_series does."""
    res = con.execute(
        "SELECT element, date, avg(value) AS value FROM daily_obs "
        "WHERE station_id = ? AND NOT isnan(value) "
        "GROUP BY element, date ORDER BY element, date",
        [station_id],
    ).fetchnumpy()
    return res


def _daily_grid(dates: np.ndarray, values: np.ndarray) -> tuple[dt.date, np.ndarray]:
    """A regular daily array over [first, last] with NaN for missing days.

    The matrix profile needs a regular index. Leaving the gaps out instead
    would silently glue 1931 to 1946 and make a shape out of the join."""
    d = np.asarray(dates).astype("datetime64[D]")
    v = np.asarray(np.ma.filled(values, np.nan), dtype=np.float64)
    first, last = d[0], d[-1]
    n = int((last - first).astype("timedelta64[D]").astype(int)) + 1
    arr = np.full(n, np.nan, dtype=np.float64)
    arr[(d - first).astype("timedelta64[D]").astype(int)] = v
    return first.astype(object), arr


def _resolution(daily: np.ndarray) -> float:
    """The series' own recording increment: the smallest gap between two
    distinct values it ever reports. 0.254 mm for a co-op rain gauge reading
    hundredths of an inch, 0.1 C for GHCN temperatures, 25.4 mm for snow
    depth. Derived from the data, never assumed."""
    v = np.unique(daily[np.isfinite(daily)])
    if v.size < 2:
        return 0.0
    gaps = np.diff(v)
    gaps = gaps[gaps > max(1e-12, (v[-1] - v[0]) * 1e-9)]
    return float(gaps.min()) if gaps.size else 0.0


def _dither(daily: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Undo the rounding the gauge did, by adding uniform noise half a
    recording increment wide.

    Without this the engine is useless on exactly the elements it was built
    for. Snow depth is zero for most of the year, so thousands of windows are
    identically zero: two of them match at distance zero, which makes every
    SNOW and SNWD series' motif a pair of summers and every one of them
    "significant". Worse, a constant subsequence sits at distance sqrt(L) from
    every non-constant one by stumpy's convention, which caps the discord
    statistic at u = 0.7071 -- measured on the real store, 35 SNWD series and
    every all-dry PRCP window piled up on exactly that value, and 37 PRCP
    motifs came back with p below 1e-8 for no reason but the ties. Dithering
    inside the recording increment restores the variation rounding removed,
    changes no reported value (the raw daily series is what findings quote),
    and is applied to the surrogates too, since they are built from the same
    dithered array.
    """
    delta = _resolution(daily)
    if delta <= 0:
        return daily
    out = daily.copy()
    good = np.isfinite(out)
    out[good] += rng.uniform(-delta / 2.0, delta / 2.0, int(good.sum()))
    return out


def _decimate(arr: np.ndarray, step: int) -> np.ndarray:
    """Block means over `step` consecutive days; a block with fewer than half
    its days present is NaN. step=1 returns the daily array unchanged."""
    if step <= 1:
        return arr
    n = arr.size // step * step
    block = arr[:n].reshape(-1, step)
    good = np.isfinite(block)
    count = good.sum(axis=1)
    total = np.where(good, block, 0.0).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = total / count
    out[count * 2 < step] = np.nan
    return out


def _slot(spec: dict[str, Any], arr: np.ndarray, raw: np.ndarray) -> dict[str, Any]:
    """One window slot's arrays: the dithered array stumpy profiles, the
    undithered twin `_varies` reads, and that twin sorted by the dithered
    order so a surrogate's permutation can be applied to it."""
    filled = _fill(arr)
    raw_filled = _fill(raw)
    if filled is None or raw_filled is None:
        raw_sorted = None
    else:
        raw_sorted = raw_filled[np.argsort(filled, kind="stable")]
    return {
        **spec,
        "arr": arr,
        "raw": raw if raw_filled is None else raw_filled,
        "filled": filled,
        "raw_sorted": raw_sorted,
        "mask": ~np.isfinite(arr),
    }


def _slots(n_days: int, windows: tuple[int, ...], *, max_points: int) -> list[dict[str, Any]]:
    """The (step, window-in-points) pairs this record supports, deduplicated.

    Each entry records which requested windows landed on it, so a finding can
    say that its "30-day" slot is really the 66-day one the record's length
    forced. See METHOD; the rule is mechanical and the same for every series.
    """
    out: dict[tuple[int, int], dict[str, Any]] = {}
    for m in sorted({int(w) for w in windows if int(w) > 0}):
        s_win = max(1, int(round(m / L_TARGET)))
        s_cap = max(1, math.ceil(n_days / max_points))
        step = max(s_win, s_cap)
        length = max(L_MIN, int(round(m / step)))
        eff = length * step
        if eff > MAX_EFF_FACTOR * m:
            continue
        key = (step, length)
        if key in out:
            out[key]["windows"].append(m)
            continue
        out[key] = {
            "step_days": step,
            "window_points": length,
            "effective_window_days": eff,
            "windows": [m],
        }
    return sorted(out.values(), key=lambda r: r["effective_window_days"])


# -------------------------------------------------------- the matrix profile


def _varies(raw: np.ndarray, length: int) -> np.ndarray:
    """Which window positions hold more than one recorded value.

    A window whose readings are all identical -- a rainless month, a summer of
    zero snow depth -- has no shape. After the dither its wiggle is the gauge's
    rounding and nothing else, so on the real store the top precipitation
    discord at half the stations was a stretch reading `mean 0.0, min 0.0, max
    0.0`: a dry spell dressed up as a pattern. Such positions are dropped from
    both statistics and from the subsequence count, on the observed series and
    on every surrogate alike. They stay in the array as candidate neighbours,
    where the dither keeps them from tying at distance zero.
    """
    if raw.size < length:
        return np.zeros(0, dtype=bool)
    view = np.lib.stride_tricks.sliding_window_view(raw, length)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(np.ptp(view, axis=1) > 0)


def _profile(
    stumpy: Any, arr: np.ndarray, length: int, raw: np.ndarray | None = None
) -> dict[str, Any] | None:
    """u (rescaled nearest-neighbour distance), the neighbour index, and the
    mask of positions that count. None when the slot cannot be profiled."""
    if arr.size < max(MIN_SUBSEQ + length, 4 * length):
        return None
    if int(np.isfinite(arr).sum()) < MIN_SUBSEQ:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mp = stumpy.stump(arr, length)
    d = np.asarray(mp[:, 0], dtype=np.float64)
    nn = np.asarray(mp[:, 1], dtype=np.int64)
    finite = np.isfinite(d)
    if raw is not None:
        finite &= _varies(raw, length)
    if int(finite.sum()) < MIN_SUBSEQ:
        return None
    u = d / math.sqrt(2.0 * length)
    return {"u": u, "nn": nn, "finite": finite, "n_sub": int(finite.sum()), "length": length}


def _pick(u: np.ndarray, finite: np.ndarray, *, k: int, largest: bool, exclude: int) -> list[int]:
    """Top-k positions, greedily, keeping `exclude` points between them so one
    anomaly is not reported five times with its index shifted by one."""
    idx = np.flatnonzero(finite)
    if idx.size == 0:
        return []
    order = idx[np.argsort(u[idx], kind="stable")]
    if largest:
        order = order[::-1]
    chosen: list[int] = []
    for i in order:
        if all(abs(int(i) - c) >= exclude for c in chosen):
            chosen.append(int(i))
        if len(chosen) >= k:
            break
    return chosen


def _pairs(
    u: np.ndarray, nn: np.ndarray, finite: np.ndarray, *, k: int, exclude: int
) -> list[tuple[int, int, int]]:
    """The k closest-matching pairs as (earlier, later, query), each pair
    counted once and no position reused within `exclude` points of one already
    taken. The query index is carried because the pair's distance is that
    position's profile entry: nearest-neighbour is not symmetric, so the other
    half of the pair may have a closer neighbour of its own."""
    idx = np.flatnonzero(finite)
    if idx.size == 0:
        return []
    order = idx[np.argsort(u[idx], kind="stable")]
    taken: list[int] = []
    out: list[tuple[int, int, int]] = []
    for i in order:
        j = int(nn[i])
        if j < 0 or j >= u.size:
            continue
        a, b = (int(i), j) if i < j else (j, int(i))
        if any(abs(a - t) < exclude or abs(b - t) < exclude for t in taken):
            continue
        taken.extend([a, b])
        out.append((a, b, int(i)))
        if len(out) >= k:
            break
    return out


# ----------------------------------------------------------- the surrogates


def _fill(arr: np.ndarray) -> np.ndarray | None:
    """Linear interpolation across gaps, nearest value at the edges. The
    surrogate is built on the filled array and the gaps are stamped back
    afterwards, so the surrogate has the series' exact missing-day pattern."""
    good = np.isfinite(arr)
    if int(good.sum()) < 8:
        return None
    idx = np.arange(arr.size, dtype=np.float64)
    return np.interp(idx, idx[good], arr[good])


def _aaft(filled: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One amplitude-adjusted Fourier transform surrogate: the values of
    `filled`, reordered by `_aaft_ranks`."""
    return np.sort(filled)[_aaft_ranks(filled, rng)]


def _aaft_ranks(filled: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The rank permutation behind one AAFT surrogate.

    Rank-map to a Gaussian, randomise every Fourier phase (keeping the DC and
    Nyquist terms real, or the inverse transform is not a real series), then
    rank-map back onto the original values. The result has the input's
    marginal distribution exactly and its autocovariance approximately, and
    no phase relationship at all -- so it keeps the annual cycle's amplitude
    and the day-to-day memory while destroying every shape.
    """
    n = filled.size
    order = np.argsort(filled, kind="stable")
    ranks = np.empty(n, dtype=np.int64)
    ranks[order] = np.arange(n)
    gauss = np.sort(rng.standard_normal(n))[ranks]
    spec = np.fft.rfft(gauss)
    phases = rng.uniform(0.0, 2.0 * math.pi, spec.size)
    new = np.abs(spec) * np.exp(1j * phases)
    new[0] = spec[0].real
    if n % 2 == 0:
        new[-1] = abs(spec[-1]) * (1.0 if rng.random() < 0.5 else -1.0)
    shaped = np.fft.irfft(new, n)
    order2 = np.argsort(shaped, kind="stable")
    ranks2 = np.empty(n, dtype=np.int64)
    ranks2[order2] = np.arange(n)
    return ranks2


def _surrogate(
    slot: dict[str, Any], rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray] | None:
    """(surrogate array, its undithered twin). The second is the same
    permutation applied to the raw values, so `_varies` can decide which of
    the surrogate's windows hold more than one reading exactly as it does for
    the observed series."""
    filled = slot.get("filled")
    if filled is None or slot.get("raw_sorted") is None:
        return None
    ranks = _aaft_ranks(filled, rng)
    out = np.sort(filled)[ranks]
    out[slot["mask"]] = np.nan
    raw = slot["raw_sorted"][ranks]
    return out, raw


# ------------------------------------------------------------- the null fit


def _design(rows: list[dict[str, Any]], elements: list[str]) -> tuple[np.ndarray, list[str]]:
    """One indicator column per element (no shared intercept, so every element
    carries its own location) plus log n and log L, each dropped when it does
    not vary: a rank-deficient fit is worse than a smaller one."""
    n = np.array([r["n_sub"] for r in rows], dtype=np.float64)
    length = np.array([r["length"] for r in rows], dtype=np.float64)
    who = [r["element"] for r in rows]
    cols = [np.array([1.0 if w == e else 0.0 for w in who]) for e in elements]
    names = [f"element:{e}" for e in elements]
    for name, col in (("log_n", np.log(n)), ("log_L", np.log(length))):
        if col.std() > 1e-9:
            cols.append(col)
            names.append(name)
    return np.column_stack(cols), names


def _fit(rows: list[dict[str, Any]], key: str, *, log: bool) -> dict[str, Any] | None:
    """Least squares for the location plus a moment estimate of the Gumbel
    scale on the residuals. Returns None when the ensemble is too small or
    degenerate to fit.

    The *slopes* in log n and log L are shared across elements: they describe
    how an extreme over more positions and longer windows grows, which is a
    property of the statistic rather than of the weather. The *location* and
    the *scale* are each element's own, because measurement says they have to
    be. On the real store the discord scale runs from 0.011 for peak wind gust
    to 0.108 for daily minimum temperature -- a factor of ten, far outside what
    24 to 40 draws could produce by sampling noise -- so a pooled scale of
    0.044 would have been four times too wide for the narrow elements and
    silenced them, and too narrow for the wide ones. An element with fewer than
    MIN_GROUP_DRAWS draws falls back to the pooled scale and is named in the
    evidence.
    """
    good = [r for r in rows if r.get(key) is not None and math.isfinite(r[key]) and r[key] > 0]
    counts: dict[str, int] = {}
    for r in good:
        counts[r["element"]] = counts.get(r["element"], 0) + 1
    elements = sorted(e for e, c in counts.items() if c >= MIN_GROUP_DRAWS)
    good = [r for r in good if r["element"] in elements]
    if len(good) < MIN_DRAWS or not elements:
        return None
    y = np.array([r[key] for r in good], dtype=np.float64)
    if log:
        y = np.log(y)
    x, names = _design(good, elements)
    if x.shape[0] <= x.shape[1] + 2:
        return None
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ coef
    dof = max(1, resid.size - x.shape[1])
    sd = float(math.sqrt(float(resid @ resid) / dof))
    if not math.isfinite(sd) or sd <= 0:
        return None
    scale = sd * math.sqrt(6.0) / math.pi
    who = np.array([r["element"] for r in good])
    by_element: dict[str, dict[str, Any]] = {}
    for e in elements:
        take = who == e
        own = float(resid[take].std(ddof=1)) * math.sqrt(6.0) / math.pi
        usable = int(take.sum()) >= MIN_GROUP_DRAWS and math.isfinite(own) and own > 0
        by_element[e] = {
            "beta": own if usable else scale,
            "beta_own": own,
            "n_draws": int(take.sum()),
            "resid": resid[take],
        }
    return {
        "coef": [float(c) for c in coef],
        "names": names,
        "beta": scale,
        "elements": elements,
        "by_element": by_element,
        "n_draws": int(resid.size),
        "log": log,
    }


def _fitted(model: dict[str, Any], element: str, n_sub: int, length: int) -> float:
    parts = {
        "log_n": math.log(max(n_sub, 2)),
        "log_L": math.log(max(length, 2)),
        f"element:{element}": 1.0,
    }
    pairs = zip(model["coef"], model["names"], strict=True)
    return float(sum(c * parts.get(name, 0.0) for c, name in pairs))


def _tail(
    model: dict[str, Any], element: str, value: float, n_sub: int, length: int, *, upper: bool
) -> dict | None:
    """The fitted Gumbel tail probability, the residual in Gumbel scales, and
    the rank of the observation among that element's own draws."""
    group = model["by_element"].get(element)
    if group is None:
        return None
    y = math.log(value) if model["log"] else value
    r = y - _fitted(model, element, n_sub, length)
    beta = group["beta"]
    resid = group["resid"]
    if upper:  # P(max >= observed); residuals have mean 0, so location = -gamma*beta
        z = (r + EULER * beta) / beta
        p = -math.expm1(-math.exp(-min(max(z, -50.0), 50.0)))
        rank = int(np.count_nonzero(resid >= r))
    else:  # P(min <= observed) for the reversed Gumbel; location = +gamma*beta
        z = (r - EULER * beta) / beta
        p = -math.expm1(-math.exp(min(max(z, -50.0), 50.0)))
        rank = int(np.count_nonzero(resid <= r))
    return {
        "p": min(1.0, max(P_FLOOR, p)),
        "effect": r / beta,
        "p_empirical": (1 + rank) / (resid.size + 1),
    }


def _sidak(p_values: list[float]) -> float:
    """Family p over a series' window slots. Positively dependent slots make
    this conservative, which is the direction to be wrong in."""
    ps = [p for p in p_values if p is not None]
    if not ps:
        return 1.0
    return float(min(1.0, -math.expm1(len(ps) * math.log1p(-min(min(ps), 1.0 - 1e-15)))))


# ------------------------------------------------------------- the findings


def _span(slot: dict[str, Any], i: int, extra: int = 0) -> tuple[dt.date, dt.date]:
    step, length, start = slot["step_days"], slot["window_points"], slot["start"]
    a = start + dt.timedelta(days=int(i) * step)
    b = start + dt.timedelta(days=(int(i) + length + extra) * step - 1)
    return a, b


def _values(slot: dict[str, Any], i: int) -> dict[str, Any]:
    """Real-unit summary of the raw daily values under a subsequence."""
    step, length = slot["step_days"], slot["window_points"]
    daily = slot["daily"]
    lo, hi = int(i) * step, min(daily.size, (int(i) + length) * step)
    chunk = daily[lo:hi]
    chunk = chunk[np.isfinite(chunk)]
    if chunk.size == 0:
        return {"n_days": 0, "mean": None, "min": None, "max": None}
    return {
        "n_days": int(chunk.size),
        "mean": _num(chunk.mean(), 2),
        "min": _num(chunk.min(), 2),
        "max": _num(chunk.max(), 2),
    }


def _occurrence(slot: dict[str, Any], i: int, u: np.ndarray) -> dict[str, Any]:
    a, b = _span(slot, i)
    return {
        "begin_date": _iso(a),
        "end_date": _iso(b),
        "u": _num(u[i]),
        "corr": _num(1.0 - u[i] ** 2),
        **_values(slot, i),
    }


def _pair_row(slot: dict[str, Any], a: int, b: int, q: int, u: np.ndarray) -> dict[str, Any]:
    a0, a1 = _span(slot, a)
    b0, b1 = _span(slot, b)
    return {
        "first_begin": _iso(a0),
        "first_end": _iso(a1),
        "second_begin": _iso(b0),
        "second_end": _iso(b1),
        "gap_years": _num((b0 - a0).days / 365.25, 1),
        "u": _num(u[q]),
        "corr": _num(1.0 - u[q] ** 2),
        "first": _values(slot, a),
        "second": _values(slot, b),
    }


def _break_tag(breaks: list[dict[str, Any]], year: int | None) -> list[dict[str, Any]]:
    if year is None:
        return []
    return [b for b in breaks if abs(int(b["break_year"]) - year) <= 1]


def _slot_row(slot: dict[str, Any], kind: str) -> dict[str, Any]:
    res = slot["result"][kind]
    return {
        "requested_windows": slot["windows"],
        "step_days": slot["step_days"],
        "window_points": slot["window_points"],
        "effective_window_days": slot["effective_window_days"],
        "n_subsequences": slot["n_sub"],
        "u": _num(res["u"]),
        "corr": _num(1.0 - res["u"] ** 2),
        "p": _pv(res.get("p")),
        "p_empirical": _num(res.get("p_empirical"), 4),
        "effect_gumbel_scales": _num(res.get("effect"), 2),
        "top": res["top"],
    }


def _title(
    *, station: str, element: str, kind: str, best: dict[str, Any], years: float, claim: bool
) -> str:
    eff = best["effective_window_days"]
    top = best["top"][0] if best["top"] else {}
    if kind == "discord":
        when = (top.get("begin_date") or "?")[:10]
        if claim:
            return (
                f"{station} {element}: the {eff}-day stretch from {when} is less like the rest "
                f"of {years:.0f} years than surrogates reach"
            )
        return (
            f"{station} {element}: most unusual {eff}-day stretch begins {when}, "
            "inside the surrogate range"
        )
    a = (top.get("first_begin") or "?")[:4]
    b = (top.get("second_begin") or "?")[:4]
    if claim:
        return (
            f"{station} {element}: a {eff}-day shape recurs in {a} and {b}, closer than "
            "surrogates reach"
        )
    return (
        f"{station} {element}: closest {eff}-day repeat is {a} and {b}, inside the surrogate range"
    )


def _detail(ev: dict[str, Any], kind: str, claim: bool) -> str:
    rec = ev["record"]
    best = ev["best_slot"]
    lines = [
        f"**{ev['station']} {ev.get('station_name') or ''} -- {ev['element']}**, "
        f"{rec['first_date']} to {rec['last_date']} "
        f"({rec['n_obs']:,} values over {rec['n_days']:,} days).",
        "",
        f"Slots profiled: {', '.join(str(s['effective_window_days']) + 'd' for s in ev['slots'])}"
        f" (requested {', '.join(str(w) for w in ev['requested_windows'])} d)."
        f" Reported slot: {best['effective_window_days']} days"
        f" = {best['window_points']} points of {best['step_days']} day(s),"
        f" {best['n_subsequences']:,} profileable positions.",
        "",
    ]
    if kind == "discord":
        lines.append("Least-like-anything windows, worst first:")
        for t in best["top"]:
            lines.append(
                f"- {t['begin_date']} to {t['end_date']}: best match anywhere correlates "
                f"{t['corr']}, mean {t['mean']} (min {t['min']}, max {t['max']})"
            )
    else:
        lines.append("Closest-matching pairs, closest first:")
        for t in best["top"]:
            lines.append(
                f"- {t['first_begin']} and {t['second_begin']} "
                f"({t['gap_years']} years apart): correlation {t['corr']}, "
                f"means {t['first']['mean']} and {t['second']['mean']}"
            )
    lines.append("")
    null = ev["null"]
    if best.get("p") is None:
        lines.append(
            f"No p-value: the surrogate ensemble held {null.get('n_draws') or 0} usable draws "
            f"and {null.get('n_draws_group') or 0} of them for {ev['element']}, short of the "
            f"{MIN_DRAWS} the pooled fit needs or the {MIN_GROUP_DRAWS} an element needs for its "
            "own location. Descriptive only."
        )
    else:
        lines.append(
            f"Against {null['n_draws']} AAFT surrogates ({null['n_draws_group']} of them "
            f"{ev['element']}), this slot's statistic sits {best['effect_gumbel_scales']} Gumbel "
            f"scales from the fitted null location (fitted p {best['p']}, rank p among "
            f"{ev['element']}'s own draws {best['p_empirical']}, Gumbel scale "
            f"{null['gumbel_scale']}). The reported p_value is the Sidak combination over the "
            f"{len(ev['slots'])} slot(s) profiled for this series."
        )
        if not claim:
            lines.append(
                "The within-run q does not reach 0.05, so the title claims nothing: this is "
                "the most extreme window the series has, not evidence that it is extreme."
            )
    if ev.get("station_breaks_near"):
        years = ", ".join(str(b["break_year"]) for b in ev["station_breaks_near"])
        lines += [
            "",
            f"**Tagged station-break.** The homogeneity screen puts a step at {years} at this "
            "station, within a year of the window reported above. A shape that starts when the "
            "instrument changed is the instrument (CLAUDE.md).",
        ]
    if ev.get("regime_change"):
        lines += [
            "",
            f"FLUSS puts a regime change near {ev['regime_change']['date']} on the "
            f"{ev['regime_change']['effective_window_days']}-day slot. That is uncalibrated: no "
            "surrogate null was run for it and it carries no claim.",
        ]
    return "\n".join(lines)


# -------------------------------------------------------------------- run


def _prepare(
    con: duckdb.DuckDBPyConnection,
    stations: list[str],
    *,
    windows: tuple[int, ...],
    min_obs: int,
    min_years: int,
    max_points: int,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Every (station, element) series with its window slots, arrays built."""
    pairs = _inventory(con, stations, min_obs=min_obs, min_years=min_years)
    wanted: dict[str, list[str]] = {}
    for sid, element in pairs:
        wanted.setdefault(sid, []).append(element)
    series: list[dict[str, Any]] = []
    for sid, elements in wanted.items():
        res = _load_station(con, sid)
        if res is None or len(res.get("element", [])) == 0:
            continue
        col = np.asarray(res["element"])
        for element in elements:
            sel = col == element
            if not sel.any():
                continue
            start, daily = _daily_grid(res["date"][sel], res["value"][sel])
            n_obs = int(np.isfinite(daily).sum())
            if np.unique(daily[np.isfinite(daily)]).size < MIN_DISTINCT:
                continue  # a flag or a near-constant series has no shape
            rng = np.random.default_rng([seed, zlib.crc32(f"{sid}|{element}".encode())])
            shaped = _dither(daily, rng)
            slots = []
            for spec in _slots(daily.size, windows, max_points=max_points):
                arr = _decimate(shaped, spec["step_days"])
                slot = _slot(spec, arr, _decimate(daily, spec["step_days"]))
                slot.update({"daily": daily, "start": start})
                slots.append(slot)
            if not slots:
                continue
            series.append(
                {
                    "station_id": sid,
                    "element": element,
                    "start": start,
                    "daily": daily,
                    "n_obs": n_obs,
                    "slots": slots,
                }
            )
    return series


def _observe(stumpy: Any, series: list[dict[str, Any]], *, top_k: int) -> None:
    """Fill each slot's matrix profile, discord and motif rows in place."""
    for s in series:
        keep = []
        for slot in s["slots"]:
            prof = _profile(stumpy, slot["arr"], slot["window_points"], slot["raw"])
            if prof is None:
                continue
            u, nn, finite = prof["u"], prof["nn"], prof["finite"]
            length = slot["window_points"]
            discords = _pick(u, finite, k=top_k, largest=True, exclude=length)
            motifs = _pairs(u, nn, finite, k=top_k, exclude=length)
            slot["n_sub"] = prof["n_sub"]
            slot["profile"] = prof
            slot["result"] = {
                "discord": {
                    "u": float(u[finite].max()) if discords else float("nan"),
                    "top": [_occurrence(slot, i, u) for i in discords],
                    "index": discords[0] if discords else None,
                },
                "motif": {
                    "u": float(u[finite].min()) if motifs else float("nan"),
                    "top": [_pair_row(slot, a, b, q, u) for a, b, q in motifs],
                    "index": motifs[0][0] if motifs else None,
                },
            }
            if discords and motifs:
                keep.append(slot)
        s["slots"] = keep


def _allocate(groups: dict[str, list], n_sim: int) -> dict[str, int]:
    """Draws per element: `n_sim` shared out in proportion to the (station,
    slot) pairs that element contributes, with a floor of MIN_GROUP_DRAWS.

    The floor is why the total can exceed `n_sim`. A real area brings far more
    elements than the mandatory six -- Van Buren has 18 once every element with
    ten years of data is admitted, twelve of them at a single station -- and
    splitting a fixed budget evenly across all of them left every element below
    the floor and the whole run untested. `n_sim` therefore sizes the shared
    pool and the floor guarantees the tail elements a usable one.
    """
    keys = sorted(groups)
    if not keys:
        return {}
    total = sum(len(groups[e]) for e in keys) or 1
    return {e: max(MIN_GROUP_DRAWS, int(round(n_sim * len(groups[e]) / total))) for e in keys}


def _null(
    stumpy: Any,
    series: list[dict[str, Any]],
    *,
    n_sim: int,
    seed: int,
) -> dict[str, Any]:
    """One surrogate ensemble for the whole run, and the two fits made from it.

    A surrogate costs what the series it imitates costs, so an ensemble per
    series is out of reach and even one per element is expensive; see METHOD.
    The draws are spread over every element, and the fit gives each element its
    own location while sharing the slope in log n and log L and (as a floor)
    the Gumbel scale.
    """
    groups: dict[str, list[dict[str, Any]]] = {}
    for s in series:
        for slot in s["slots"]:
            groups.setdefault(s["element"], []).append(slot)
    rows: list[dict[str, Any]] = []
    budget = _allocate(groups, int(n_sim))
    for element, members in sorted(groups.items()):
        rng = np.random.default_rng([seed, zlib.crc32(element.encode())])
        for _ in range(budget.get(element, 0)):
            slot = members[int(rng.integers(len(members)))]
            drawn = _surrogate(slot, rng)
            if drawn is None:
                continue
            prof = _profile(stumpy, drawn[0], slot["window_points"], drawn[1])
            if prof is None:
                continue
            u = prof["u"][prof["finite"]]
            rows.append(
                {
                    "element": element,
                    "n_sub": prof["n_sub"],
                    "length": slot["window_points"],
                    "u_max": float(u.max()),
                    "u_min": float(u.min()),
                }
            )
    return {
        "n_draws": len(rows),
        "draws_by_element": {e: sum(1 for r in rows if r["element"] == e) for e in sorted(groups)},
        "discord": _fit(rows, "u_max", log=False),
        "motif": _fit(rows, "u_min", log=True),
    }


def _regime(stumpy: Any, slot: dict[str, Any]) -> dict[str, Any] | None:
    """FLUSS on the arc curve, best effort. Descriptive: no null, no claim.

    Off by default because it is not cheap: measured at 0.99 s per call on a
    2,765-point profile, which is 3.3 times what the matrix profile itself
    cost and would have taken the Van Buren scan from 78 s to 280 s on its
    own. Pass `regimes=True` when the pointer is worth that.
    """
    prof = slot.get("profile")
    if prof is None:
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, locations = stumpy.fluss(
                prof["nn"], L=slot["window_points"], n_regimes=2, excl_factor=1
            )
    except Exception:  # noqa: BLE001 - a diagnostic extra must never fail a scan
        return None
    if locations is None or len(locations) == 0:
        return None
    at, _ = _span(slot, int(locations[0]))
    return {
        "date": _iso(at),
        "effective_window_days": slot["effective_window_days"],
        "index": int(locations[0]),
    }


def run(
    con: duckdb.DuckDBPyConnection,
    sel: Any,
    *,
    windows: tuple[int, ...] = (7, 30, 90, 365),
    top_k: int = 5,
    n_sim: int = 199,
    seed: int = 0,
    min_years: int = 20,
    max_points: int = MAX_POINTS,
    regimes: bool = False,
) -> list[Finding]:
    """Two findings per (station, element): its discord and its motif.

    See METHOD for the enumeration, the surrogate null and the measured
    calibration. `sel` is duck-typed: only `.stations` and `.area.label` are
    read. `min_years` is the station-years floor the CLI routes here; it is a
    coverage gate, not a question.
    """
    try:
        import stumpy  # noqa: PLC0415 - numba is slow to import; see the module docstring
    except ImportError:
        print(
            f"{DETECTOR}: needs 'stumpy', which is not installed "
            "(uv sync --extra motifs); no findings",
            file=sys.stderr,
        )
        return []

    area = sel.area.label
    stations = list(dict.fromkeys(sel.stations))
    if not stations:
        return []
    series = _prepare(
        con,
        stations,
        windows=tuple(windows),
        min_obs=MIN_OBS,
        min_years=int(min_years),
        max_points=int(max_points),
        seed=int(seed),
    )
    if not series:
        return []
    _observe(stumpy, series, top_k=int(top_k))
    series = [s for s in series if s["slots"]]
    null = _null(stumpy, series, n_sim=int(n_sim), seed=int(seed))
    names = _names(con, stations)

    findings: list[Finding] = []
    for s in series:
        breaks = homogeneity.breaks_for(con, s["station_id"])
        regime = _regime(stumpy, s["slots"][-1]) if regimes else None
        for kind in ("discord", "motif"):
            model = null.get(kind)
            for slot in s["slots"]:
                res = slot["result"][kind]
                tail = (
                    None
                    if model is None
                    else _tail(
                        model,
                        s["element"],
                        max(res["u"], 1e-12),
                        slot["n_sub"],
                        slot["window_points"],
                        upper=(kind == "discord"),
                    )
                )
                if tail is None:
                    res["p"] = res["p_empirical"] = res["effect"] = None
                    continue
                res.update(tail)
            findings.append(
                _build(s, kind, area=area, null=null, breaks=breaks, regime=regime, names=names)
            )

    tested = [f for f in findings if f.p_value is not None]
    qs = benjamini_hochberg([f.p_value for f in tested])
    for f, q in zip(tested, qs, strict=True):
        if q <= TITLE_Q:
            continue
        f.title = f.evidence["titles"]["plain"]
        f.detail = f.evidence["titles"]["detail_plain"]
    for f in findings:
        f.evidence.pop("titles", None)
    return findings


def _null_evidence(null: dict[str, Any], kind: str, element: str) -> dict[str, Any]:
    """What the finding publishes about the ensemble it was judged against."""
    model = null.get(kind) or {}
    group = (model.get("by_element") or {}).get(element) or {}
    return {
        "kind": "aaft",
        "group": element,
        "n_draws": null.get("n_draws", 0),
        "n_draws_group": group.get("n_draws", (null.get("draws_by_element") or {}).get(element, 0)),
        "draws_by_element": null.get("draws_by_element"),
        "gumbel_scale": _num(group.get("beta"), 5),
        "gumbel_scale_pooled": _num(model.get("beta"), 5),
        "gumbel_scale_group": _num(group.get("beta_own"), 5),
        "coef": {
            name: _num(c, 5)
            for name, c in zip(model.get("names", []), model.get("coef", []), strict=False)
            if not name.startswith("element:") or name == f"element:{element}"
        },
    }


def _build(
    s: dict[str, Any],
    kind: str,
    *,
    area: str,
    null: dict[str, Any],
    breaks: list[dict[str, Any]],
    regime: dict[str, Any] | None,
    names: dict[str, str | None],
) -> Finding:
    slots = [_slot_row(slot, kind) for slot in s["slots"]]
    scored = [r for r in slots if r["p"] is not None]
    if scored:
        best_row = min(scored, key=lambda r: r["p"])
        p_value = _sidak([r["p"] for r in scored])
    else:
        best_row = min(slots, key=lambda r: -r["u"] if kind == "discord" else r["u"])
        p_value = None
    daily = s["daily"]
    first = s["start"]
    last = first + dt.timedelta(days=int(daily.size) - 1)
    years = daily.size / 365.25
    top = best_row["top"][0] if best_row["top"] else {}
    key = "begin_date" if kind == "discord" else "first_begin"
    lead = top.get(key)
    near = _break_tag(breaks, int(lead[:4]) if lead else None)
    ev: dict[str, Any] = {
        "station": s["station_id"],
        "station_name": names.get(s["station_id"]),
        "element": s["element"],
        "kind": kind,
        "record": {
            "first_date": _iso(first),
            "last_date": _iso(last),
            "n_obs": s["n_obs"],
            "n_days": int(daily.size),
            "years": _num(years, 1),
        },
        "requested_windows": sorted({w for slot in s["slots"] for w in slot["windows"]}),
        "slots": slots,
        "best_slot": best_row,
        "null": _null_evidence(null, kind, s["element"]),
        "station_breaks_near": [
            {"element": b["element"], "break_year": int(b["break_year"]), "shift": _num(b["shift"])}
            for b in near
        ],
        "regime_change": regime,
    }
    claim_title = _title(
        station=s["station_id"],
        element=s["element"],
        kind=kind,
        best=best_row,
        years=years,
        claim=True,
    )
    plain_title = _title(
        station=s["station_id"],
        element=s["element"],
        kind=kind,
        best=best_row,
        years=years,
        claim=False,
    )
    ev["titles"] = {
        "plain": plain_title,
        "detail_plain": _detail(ev, kind, claim=False),
    }
    begin = top.get("begin_date") if kind == "discord" else top.get("first_begin")
    end = top.get("end_date") if kind == "discord" else top.get("second_end")
    return Finding(
        detector=DETECTOR,
        area=area,
        subject=s["station_id"],
        title=claim_title if p_value is not None else plain_title,
        detail=_detail(ev, kind, claim=p_value is not None),
        effect_size=_num(best_row["effect_gumbel_scales"], 3),
        p_value=_pv(p_value),
        return_period_years=(
            _num(min(1e6, years / p_value), 1) if (p_value and kind == "discord") else None
        ),
        begin_date=dt.date.fromisoformat(begin) if begin else None,
        end_date=dt.date.fromisoformat(end) if end else None,
        holdout="station-break" if near else "n/a",
        evidence=ev,
    )


# ------------------------------------------------------- calibration probes


def _synthetic(
    rng: np.random.Generator, n_days: int, *, phi: float, amp: float, sd: float = 1.0
) -> np.ndarray:
    """A seasonal cycle plus AR(1) noise and nothing else: the explicit null."""
    doy = np.arange(n_days) % 365.25
    cycle = amp * np.sin(2.0 * math.pi * doy / 365.25)
    noise = np.empty(n_days)
    noise[0] = rng.normal(0.0, sd / math.sqrt(max(1e-6, 1.0 - phi * phi)))
    innov = rng.normal(0.0, sd, n_days)
    for i in range(1, n_days):
        noise[i] = phi * noise[i - 1] + innov[i]
    return cycle + noise


# The synthetic elements the probes sweep. Each is a monotone transform of the
# same seasonal-plus-AR(1) latent process, so the null is still "seasonal cycle
# plus AR(1) noise and nothing else" while the marginals differ as widely as
# TMAX differs from PRCP and SNWD -- which is what the pooled fit has to
# survive. AAFT is exactly the null for a static monotone transform of a linear
# Gaussian process, so this is a fair test of it rather than a soft one.
MARGINALS: tuple[tuple[str, Any], ...] = (
    ("GAUSS", lambda z: z),
    ("WET", lambda z: np.where(z > 0.5, np.expm1(np.clip(z - 0.5, 0.0, 6.0)) * 5.0, 0.0)),
    ("DEPTH", lambda z: np.clip(z, 0.0, None) ** 2),
)


def _transform(element: str, z: np.ndarray) -> np.ndarray:
    for name, fn in MARGINALS:
        if name == element:
            return np.asarray(fn(z), dtype=np.float64)
    return z


def _probe_round(
    stumpy: Any,
    rng: np.random.Generator,
    *,
    n_series: int,
    lengths: tuple[int, ...],
    windows: tuple[int, ...],
    n_sim: int,
    max_points: int,
    plant: Any = None,
) -> list[dict[str, Any]]:
    """One self-contained area: n_series null series, one shared ensemble.

    Runs exactly the machinery `run` runs -- the same slot rule, the same
    surrogates, the same pooled fit -- on synthetic arrays, so what it
    measures is the engine and not a simplified stand-in.
    """
    series: list[dict[str, Any]] = []
    truth: list[tuple[int, int] | None] = []
    for i in range(n_series):
        n_days = int(lengths[i % len(lengths)])
        element = MARGINALS[i % len(MARGINALS)][0] if plant is None else "GAUSS"
        arr = _transform(
            element,
            _synthetic(
                rng, n_days, phi=float(rng.uniform(0.1, 0.8)), amp=float(rng.uniform(0.5, 4.0))
            ),
        )
        window = None
        if plant is not None and i % 3 == 0:
            arr, window = plant(arr, rng)
        # Measure at a finite increment and dither it back, exactly as `run`
        # does: without it the WET marginal's dry spells tie at distance zero
        # and the probe would be measuring a degeneracy real data does not have.
        grain = max(1e-12, float(np.nanstd(arr)) / 50.0)
        raw = np.round(arr / grain) * grain
        arr = _dither(raw, rng)
        slots = []
        for spec in _slots(n_days, windows, max_points=max_points):
            slot = _slot(spec, _decimate(arr, spec["step_days"]), _decimate(raw, spec["step_days"]))
            slot.update({"daily": arr, "start": dt.date(1900, 1, 1)})
            slots.append(slot)
        if slots:
            series.append(
                {
                    "station_id": f"S{i}",
                    "element": element,
                    "start": dt.date(1900, 1, 1),
                    "daily": arr,
                    "n_obs": int(np.isfinite(arr).sum()),
                    "slots": slots,
                }
            )
            truth.append(window)
    _observe(stumpy, series, top_k=1)
    keep = [(s, w) for s, w in zip(series, truth, strict=True) if s["slots"]]
    series = [s for s, _ in keep]
    truth = [w for _, w in keep]
    null = _null(stumpy, series, n_sim=n_sim, seed=int(rng.integers(2**31)))
    out = []
    for s, window in zip(series, truth, strict=True):
        for kind in ("discord", "motif"):
            model = null.get(kind)
            if model is None:
                continue
            ps: list[float] = []
            hit = False
            for slot in s["slots"]:
                res = slot["result"][kind]
                tail = _tail(
                    model,
                    s["element"],
                    max(res["u"], 1e-12),
                    slot["n_sub"],
                    slot["window_points"],
                    upper=(kind == "discord"),
                )
                if tail is None:
                    continue
                ps.append(tail["p"])
                if window is not None and kind == "discord" and res["index"] is not None:
                    step, length = slot["step_days"], slot["window_points"]
                    lo = res["index"] * step
                    hi = lo + length * step
                    if lo < window[1] and window[0] < hi and tail["p"] <= 0.05:
                        hit = True
            if not ps:
                continue
            out.append(
                {
                    "kind": kind,
                    "element": s["element"],
                    "p": _sidak(ps),
                    "p_min": min(ps),
                    "hit": hit,
                    "planted": window is not None,
                }
            )
    return out


def calibrate(
    *,
    n_rounds: int = 25,
    n_series: int = 20,
    n_sim: int = 199,
    windows: tuple[int, ...] = (7, 30, 90, 365),
    lengths: tuple[int, ...] = (11000, 22000, 44000),
    max_points: int = MAX_POINTS,
    alphas: tuple[float, ...] = (0.05, 0.02, 0.01),
    seed: int = 0,
) -> dict[str, Any]:
    """False-positive rate of the engine on series with no planted anomaly.

    `n_rounds` independent areas of `n_series` series each, so the pooled null,
    the per-element location and scale, the Sidak combination over slots and
    the three synthetic marginals are all exercised exactly as they are in a
    scan. Returns the rejection rate at each `alpha` with a Wilson interval,
    per kind.

    More than one alpha because the FDR step reads the fitted Gumbel tail well
    below 0.05 -- with 360 tests a finding needs p near 1e-4 -- and a rate that
    is right at 0.05 says nothing about a tail the ensemble never reached. The
    smallest alpha here is as deep as 500 draws can see.
    """
    import stumpy  # noqa: PLC0415

    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for _ in range(int(n_rounds)):
        rows += _probe_round(
            stumpy,
            rng,
            n_series=n_series,
            lengths=lengths,
            windows=windows,
            n_sim=n_sim,
            max_points=max_points,
        )
    out: dict[str, Any] = {
        "n_sim": n_sim,
        "windows": list(windows),
        "lengths": list(lengths),
        "max_points": max_points,
    }
    for kind in ("discord", "motif"):
        take = [r for r in rows if r["kind"] == kind]
        ps = [r["p"] for r in take]
        block: dict[str, Any] = {
            "n": len(ps),
            "mean_p": round(float(np.mean(ps)), 4) if ps else None,
            "median_p": round(float(np.median(ps)), 4) if ps else None,
            "min_p": float(np.min(ps)) if ps else None,
        }
        # Two rates: the p the ledger sees (Sidak over the series' slots) and
        # the best single slot's p before that combination, so the engine's
        # conservatism can be split between the surrogate fit and the
        # combination rather than blamed on one of them.
        for label, key in (("rates", "p"), ("rates_best_slot", "p_min")):
            rates = {}
            for alpha in alphas:
                vals = [r[key] for r in take]
                k = sum(1 for v in vals if v <= alpha)
                lo, hi = _wilson(k, len(vals))
                rates[str(alpha)] = {
                    "rejections": k,
                    "rate": round(k / len(vals), 4) if vals else None,
                    "wilson95": [round(lo, 4), round(hi, 4)],
                }
            block[label] = rates
        out[kind] = block
    return out


def _plant_spike(size: float, days: int = 5):
    def plant(arr: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, tuple[int, int]]:
        sd = float(np.nanstd(arr))
        at = int(rng.integers(days, arr.size - days))
        out = arr.copy()
        out[at : at + days] += size * sd
        return out, (at, at + days)

    return plant


def _plant_depression(size: float, days: int = 60):
    def plant(arr: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, tuple[int, int]]:
        sd = float(np.nanstd(arr))
        at = int(rng.integers(days, arr.size - days))
        out = arr.copy()
        out[at : at + days] -= size * sd
        return out, (at, at + days)

    return plant


def _plant_shift(days: int, span: int = 365):
    def plant(arr: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, tuple[int, int]]:
        at = int(rng.integers(span, arr.size - 2 * span))
        out = arr.copy()
        out[at : at + span] = arr[at + days : at + days + span]
        return out, (at, at + span)

    return plant


def power_probe(
    *,
    n_rounds: int = 8,
    n_series: int = 12,
    n_sim: int = 99,
    windows: tuple[int, ...] = (7, 30, 90, 365),
    lengths: tuple[int, ...] = (11000, 22000),
    max_points: int = MAX_POINTS,
    seed: int = 1,
) -> dict[str, Any]:
    """Detection rate for planted anomalies of known size.

    A plant counts as detected when the discord finding's own slot p is at or
    below 0.05 *and* the reported window overlaps the plant, so finding the
    right thing for the wrong reason does not count.
    """
    import stumpy  # noqa: PLC0415

    plants: dict[str, Any] = {}
    for size in (4.0, 6.0, 8.0):
        plants[f"spike_5d_{size:g}sd"] = _plant_spike(size, 5)
    for size in (1.0, 2.0, 3.0):
        plants[f"depression_60d_{size:g}sd"] = _plant_depression(size, 60)
    for days in (20, 40):
        plants[f"season_shift_{days}d"] = _plant_shift(days)
    out: dict[str, Any] = {}
    for name, plant in plants.items():
        rng = np.random.default_rng(seed)
        rows: list[dict[str, Any]] = []
        for _ in range(int(n_rounds)):
            rows += _probe_round(
                stumpy,
                rng,
                n_series=n_series,
                lengths=lengths,
                windows=windows,
                n_sim=n_sim,
                max_points=max_points,
                plant=plant,
            )
        hits = [r for r in rows if r["kind"] == "discord" and r["planted"]]
        k = sum(1 for r in hits if r["hit"])
        lo, hi = _wilson(k, len(hits))
        out[name] = {
            "n": len(hits),
            "detected": k,
            "rate": round(k / len(hits), 4) if hits else None,
            "wilson95": [round(lo, 4), round(hi, 4)],
        }
    return out
