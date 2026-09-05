# State

*Keep this current. A stale state block is worse than none, because the agent
believes it.*

## What's done
- 2026-09-04: Scaffolded from the house template: uv + ruff + pytest + CI + pre-commit.
- 2026-09-04: Pipeline end to end. `store.py` (DuckDB schema), `area.py`
  (place/county/state to stations and counties), `ghcn.py`, `storm_events.py`,
  `fdr.py`, `findings.py`, `report.py`, CLI.
- 2026-09-05: First ledger reviewed by 44 agents, and the review rewrote the
  science. `homogeneity.py` screens each station against its twelve nearest
  long-record neighbours and separates steps from drift. `trend.py` is new.
  `records`, `anomaly` and `seasonality` were rebuilt to the review's findings.
  `report.py` renders per detector.
- 2026-09-05 second run, Van Buren AR at 50 mi: 614 findings, 57 tested,
  report 124 KB (was 1.3 MB). Scan 47 s. 196 tests, CI green.

## What survived, and what did not
*Numbers below are after the 2026-09-05 audit recalibrated trend and seasonality.
Several claims from before it did not survive; they are listed so the change is
visible rather than quietly overwritten.*

- **Nights are warming, and it is the most durable result here.** Arkansas annual
  mean daily low rose 0.2 C per decade, q 0.003, 44 of 50 start-year windows
  agreeing, holdout confirmed. Van Buren agrees at q 0.003 with 8 of 8 windows.
  This has now survived a wrong composite window, an anti-conservative bootstrap,
  a coherence-denominator bug and a full recalibration.
- **Precipitation is up locally but not provably statewide.** Van Buren annual
  precipitation rose about 17 percent (1990 onward against before), q 0.019, 27 of
  28 stations agreeing; 1-inch rain days rose 0.7 per decade, q 0.019; frost days
  fell 2.1 per decade, q 0.029. Statewide Arkansas lands at q 0.0525 for both
  precipitation and 1-inch rain days: all 60 of 60 windows agree on the direction,
  so the sign is solid, but the significance was resting on the bootstrap the audit
  corrected. Oklahoma reaches nothing significant on trend at all, though 59 of 64
  windows agree precipitation is rising there too.
- **One county-level storm-timing finding is real.** Woodruff County, Arkansas gets
  fewer flood days than its neighbours within 200 km in early April, q 0.010,
  holdout confirmed. It was suppressed until the audit: the title gate required
  q <= 0.05, but at 2000 permutations the p floor capped the best attainable q at
  0.054 over 216 tests, so no seasonality finding could ever be named.
- **Everything else in seasonality is nothing.** 227 Oklahoma tests and 216
  Arkansas tests produce one named finding between them. A power probe confirms the
  detector finds a planted 15-day shift reliably, so this is an answer, not a
  failure to look.
- **Daytime highs and 100 F days show no coherent direction anywhere.** Nights warm
  while afternoons do not, which is the documented Southeast warming hole, reached
  from raw station files without being told to look for it.

## What's next
1. Review the second ledger. It is smaller and the obvious artifacts are gone,
   so the question now is whether the survivors hold and what the anomaly
   section (still 459 descriptive findings) is worth.
2. Anomaly is still descriptive only and the largest part of the report.
   Decide whether it earns its space or should collapse to a per-station table.
3. The `station-break` tag fires on a break anywhere in the record, which is
   right for a record comparison but blunt. Distinguish a break inside the
   recent window from one decades earlier.
4. More sources: SPC reports with lat/lon, IEM Local Storm Reports and the
   VTEC warning archive for the near-real-time side.
5. County polygons instead of centroid radii; Connecticut counties and Puerto
   Rico in the gazetteer; retired NWS zones via CZ_NAME matching.
6. A second area, to see what the pipeline does somewhere it was not tuned.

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
