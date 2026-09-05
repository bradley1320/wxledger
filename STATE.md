# State

*Keep this current. A stale state block is worse than none, because the agent
believes it.*

## What's done
- 2026-09-04: Scaffolded from the house template: uv + ruff + pytest + CI + pre-commit.
- 2026-09-04: The pipeline works end to end for one area. `store.py` (DuckDB
  schema), `area.py` (place/county/state to stations and counties via the
  Census gazetteer and the GHCN inventory), `ghcn.py` (per-station files to
  `daily_obs`, tenths converted, QFLAG dropped), `storm_events.py` (yearly
  NCEI files to `events` and `event_counties`, zone rows fanned out through the
  NWS correlation file), three detectors (`records`, `anomaly`,
  `seasonality`), `fdr.py`, `findings.py`, `report.py`, and the CLI.
- First run, Van Buren AR at 50 mi: 39 stations, 11 counties (AR and OK),
  4.3 M daily observations, 129 k events since 1950, 599 candidate findings of
  which 83 carry a q-value. Fetch 55 s with a warm cache, scan 30 s.
- 123 tests, offline by default; four live-network tests behind WXLEDGER_NET.

## What's next
1. Review pass over the first ledger: which candidates are artifacts (station
   moves, closed stations, reporting bias, the pooled AR+OK baseline) and which
   are worth a closer look. Promote or reject in `findings.status`.
2. Seasonality baseline: compare a county with its neighbours within a radius,
   not with the rest of two pooled states. Most "peaks earlier" findings in the
   first run read as the Arkansas-versus-Oklahoma seasonal gradient, not as
   anything about one county.
3. Report: the 459 anomaly findings make `findings.md` 1.3 MB. Render anomaly
   as one compact table per station, and add plots (matplotlib as an extra).
4. Records: a station that closed in 1994 gets a 1985 to 1994 window; say so
   in the title (done) and consider excluding stations closed before 2000 from
   the recent-records comparison.
5. More sources: SPC reports with lat/lon, IEM Local Storm Reports and the
   VTEC warning archive for the near-real-time side.
6. County polygons instead of centroid radii; Connecticut counties and Puerto
   Rico in the gazetteer; retired NWS zones via CZ_NAME matching.

## What's blocked
Nothing.

## Decisions worth remembering
<!-- Append-only, newest first, dated. Record what you REJECTED and why -- that
     is the part that stops an idea being silently retried in six months. -->
- 2026-09-04: **Station homogeneity screen before trusting a step.** The
  first review found the strongest records finding (Ozark 101 lows to 6
  highs, 1985 to 1994) was a 2 C TMIN step after a nine-month gap in 1984,
  Drake Field's 110 to 21 was a 1 C TMAX step around 2020, and Subiaco 2001,
  Sallisaw 2009 to 2014, Wister 2015 and Webbers Falls 2002 all carry steps
  against their neighbours. `homogeneity.py` compares each station with its
  nearest long-record neighbours and writes `station_breaks`; findings whose
  window straddles a break are tagged, not counted. Rejected relying on the
  Fort Smith caveat text alone.
- 2026-09-04: **Seasonality baseline is a neighbour ring, on distinct storm
  days.** Other counties whose centroid lies within 200 km, limited to the
  states already loaded, and events collapsed to one row per county and day.
  Rejected the pooled two-state baseline: Oklahoma supplied 69 percent of it
  and its later hail season made every Arkansas county "peak earlier".
  Rejected raw rows: one Sebastian County flood logged eleven times produced a
  q of 0.0075.
- 2026-09-04: **Seasonality holdout is sign agreement plus a second-half
  permutation p below 0.1.** Rejected sign-only: it agrees under the null half
  the time, and 78 percent of findings with q above 0.1 were "confirmed".
- 2026-09-04: **Records are tested on episodes, not days.** Consecutive record
  days from one spell count once in the binomial; day counts stay as the
  effect size. The years-before-candidate count must reach the minimum, not
  the total years on the date. One pooled regional finding per window with a
  season split; a station whose window ended more than five years before the
  area's latest year is descriptive only. Rejected per-station tests for
  closed stations: they reproduce the regional decade curve.
- 2026-09-04: **Anomaly lead events pass a neighbour-gap screen** (5 C against
  at least three stations the same day), multi-day return periods count
  distinct years, ranking is by return period then absolute anomaly, and the
  absolute extremes are listed beside the standardized ones. Rejected z-only
  ranking: "coldest days" came out as rainy July afternoons.
- 2026-09-04: **New trend detector.** Annual precipitation, mean temperature
  and threshold-day counts with Theil-Sen slope, Mann-Kendall p, a two-segment
  changepoint and a neighbour-coherence count. The area is about 19 percent
  wetter since 1990 at four stations and the ledger could not say so.
- 2026-09-04: **Report renders per detector; the summary lists tested findings
  only.** Rejected the generic JSON walker: 64 percent of 1.3 MB was 420
  identical anomaly blocks.
- 2026-09-04: **DuckDB reads the raw gz files directly; no Parquet
  intermediate.** The plan said Parquet partitioned by station and year.
  DuckDB's read_csv takes the .csv.gz straight from the cache, so a second
  copy buys nothing at this scale. Revisit when nationwide, where Parquet
  partitions make backfills resumable.
- 2026-09-04: **daily_obs has no primary key; events does.** A key index on
  two billion observation rows would not fit in RAM, so loaders delete a
  station's rows and re-insert in one transaction. Events are two million
  rows and keep (source, source_id) with INSERT OR REPLACE.
- 2026-09-04: **Holdout split is 1900 to 2000 against 2001 onward.** GHCN-Daily
  has no Fort Smith data before October 1900; the June 1882 start belongs to
  the ACIS threaded record, which is not a planned source yet. Rejected 1882
  as the split start.
- 2026-09-04: **Area-scoped loading.** `fetch` takes a city plus radius, a
  county, or a state and loads only that; the store accumulates across areas.
  Rejected nationwide-first: two billion station rows before the first scan
  is days of download for no gain, and GHCN ships per-station files so area
  loads are cheap. Storm Events ships as nationwide yearly CSVs, so events
  get cached nationwide anyway and filtered at load time.
- 2026-09-04: **Two-half design.** The program generates candidates; a separate
  review pass, agents each trying to refute a candidate, decides what is real.
  Rejected "let the scanner decide": with thousands of tests its raw output is
  mostly noise.
- 2026-09-04: **DuckDB over pandas.** Eventual target is every US event and
  every US station, roughly 2 billion daily rows, on a 32 GB machine. Rejected
  pandas-in-memory: fine for one station, a rewrite at nationwide.
- 2026-09-04: **Unified event table from the first commit.** Rejected one table
  per source: the point is cross-source queries at a point, and the same event
  arrives from up to three sources.
- 2026-09-04: **Location is a parameter.** Rejected hardcoding Fort Smith or
  Crawford County anywhere, even for the first pass.
- 2026-09-04: **Python 3.12.** The template's middle choice, kept as the
  floor. Not forced by any dependency: the lock shows numba and llvmlite ship
  identical wheels for 3.12 and 3.13, and xclim and stumpy are pure Python.
  3.13 is viable; move if a reason appears. Not installed locally; uv
  downloads its own managed build.
