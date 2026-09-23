# wxledger: working notes for Claude

Read `README.md` for what this is and `STATE.md` for where it is. This file is
only what is not obvious from the code. Keep it under 200 lines: past that,
adherence measurably drops.

## Environment
- Windows 11, PowerShell 5.1. `&&` is a parser error; use `;`.
- **uv only.** `uv run`, `uv add`, `uv sync`. Never bare `pip` or `python`.
- 32 GB RAM is the bottleneck, not disk (2 TB) or GPU. Nothing here needs the GPU.
- Python is native Windows: pass `C:/Users/...` paths, never `/c/Users/...`.

## Traps
<!-- The only comment category that reliably helps an agent: why the OBVIOUS
     approach fails. Write it the moment you lose the hour. -->

### Data
- **GHCN-Daily values are tenths.** TMAX and TMIN are tenths of a degree C,
  PRCP is tenths of a mm. A TMAX of 350 is 35.0 C. Convert once at ingest and
  store real units.
- **GHCN QFLAG is not optional.** A non-blank quality flag means the value
  failed a check. Drop the value. Keep MFLAG and SFLAG for provenance.
- **Storm Events has two location types.** `CZ_TYPE = 'C'` rows carry a county
  FIPS. `CZ_TYPE = 'Z'` rows (winter storm, heat, cold, drought, wind chill)
  carry an NWS forecast zone, not a county. A plain county join silently drops
  every winter storm. Map zones to counties with the NWS zone-county
  correlation file.
- **Storm Events is three databases stitched together.** 1950 to 1954 is
  tornadoes only. 1955 to 1995 is tornado, hail, and wind only. All 48 event
  types start in 1996. Any "X events began appearing in 1996" is the schema.
- **Storm Events damage is a string.** `DAMAGE_PROPERTY` looks like `25K`,
  `1.5M`, `0`, or blank. Parse the suffix.
- **Storm Events runs about 75 days behind.** Near-real-time comes from IEM
  Local Storm Reports and the VTEC warning archive; Storm Events backfills the
  official version later. The same event can arrive from three sources. Upsert
  on `(source, source_id)` and let the review layer reconcile, never dedupe at
  ingest.

- **Storm Events legacy times.** BEGIN_TIME can be 2400 or carry minute 75 in
  1950s and 1960s rows while the date is fine. Fall back to midnight, never
  drop the row; the 1950s tornado sample is thin already. BEGIN_DATE_TIME has
  two-digit years: never parse it, build timestamps from YEARMONTH, DAY, TIME.
- **The 2024 gazetteer has no Connecticut counties** (planning regions since
  2022) and keys Puerto Rico as 72 where Storm Events uses 99. CT events land
  in event_counties with no matching county row; PR events get state NULL.
  Fix in area.ensure_gazetteer when either place matters.
- **Retired NWS zones map to nothing, and Arkansas is the worst case here.**
  Eleven AR zones were retired before either cached correlation file, losing
  1,416 zone-type rows (1996 to 2021) that reached no county at all; eleven
  counties showed no drought and no heat rows while the data held them. The
  CZ_NAME fallback is built and records via='zone_name', and unmapped rows are
  now counted into ingest_log rows_dropped, so the loss can never be silent
  again. `via` carries four values, not two.
- **GHCN inventory years are a span, not a count.** last_year minus first_year
  counts gaps as coverage: 1900 to 1910 plus 2000 to 2026 reads as 127 years.
  The area resolver uses the span to pick stations; detectors recheck on the
  loaded series and skip what is really short.
- **A grid cell is not a sample; weight it by cos(lat).** ERSST cells are 2
  degrees, so a polar cell covers a fraction of an equatorial one while
  counting the same in an unweighted mean. Global January 2020 comes out
  14.07 C unweighted against 18.52 C weighted. Every aggregate over sst_grid
  weights, and anything gridded added later has to as well.
- **sst_grid holds absolute SST, not anomalies.** The file is hundredths of a
  degree C; the baseline belongs to the question, so it is applied in
  `ersst.regional_series` and always named. Its anomaly is per cell against
  that cell's own mean for that calendar month, never the box mean minus one
  box-wide number, which mixes the seasonal cycle into the departure.
- **ERSST before about 1950 is interpolation over sparse ship reports.** The
  field is complete because it is filled, not because it was measured, and the
  bucket corrections are larger than any single year's signal. Treat the early
  decades as a trend only; say so on any finding whose window opens there.
- **ERSST's land/ice mask is constant** (10,988 ocean cells every month, 1854
  to 2026, verified). That is what makes a mean over cells comparable across
  time. If a future source has a mask that moves, the membership change will
  read as a temperature change; re-verify before averaging.
- **Our global SST is not NOAA's published global ocean figure, and must never
  be quoted as it.** Against NOAAGlobalTemp v6's aravg ocean series: r 0.9978
  over 2,064 months, but ours runs +0.083 C high, and the offset shrinks with
  time (+0.090 in 1880-1919 to +0.063 in 2000-2025) so our century trend is
  +0.404 C against NOAA's +0.432. Cause: NOAAGlobalTemp masks sea ice and
  regrids to 5 degrees; the ice cells it drops are net cold-anomaly here.
  Trend, structure and regional comparison agree with NOAA; the level does
  not. August 2026 is +1.172 here, +1.08 at NCEI. Note also that aravg is
  based on 1971-2000, so it is not level-comparable to a 20th-century baseline
  without converting first.

### Analysis
- **Fort Smith station history is not climate.** GHCN-Daily has two ids:
  USC00032580 (downtown, 1900-10-01 to 1945-09-26) and USW00013964 (airport,
  1945-09-27 onward). Fetching the airport id alone gets 1945 onward, not
  1900, and nothing in GHCN-Daily covers 1882 to 1900; that stretch exists
  only in the ACIS threaded record (sid FSMthr). In mid-1994 the airport
  site moved half a mile (HOMR relocation 1994-07-01) and the observing
  system changed (GHCN wind and cloud elements switch to the ASOS set on
  1994-08-01). A detector that finds a step change at 1945 or 1994 has
  found the station, not the weather. Check HOMR before believing a
  changepoint, anywhere.
- **Storm report counts rose severalfold after about 1990** from Doppler
  radar, spotter networks, and population, not from more storms. Never trend
  raw hail or wind counts. Tornadoes rated F1/EF1 and up are the least biased
  series.
- **Compare against the regional curve, not against zero.** Every Arkansas
  county peaks in May. "Crawford County peaks in May" is not a finding.
  "Crawford County has a second window its neighbors lack" might be. The SPC
  severe weather climatology is the baseline.
- **Multiple comparisons is the core problem, not a footnote.** Nationwide is
  3,000 counties times dozens of tests. Every detector reports an effect size
  and an FDR-adjusted q-value, never a raw p. Anything found on 1900 to 2000
  must reproduce on 2001 onward or it is tagged unconfirmed.
- **A real signal is spatially coherent.** Reporting artifacts stop at the
  county line or the NWS office boundary. Carry the WFO on every event row so
  the review layer can check neighbors.

- **A change of observation time looks like a station move.** Ozark switched
  from afternoon to 07:00 readings across a nine-month gap in 1984 and its
  TMIN stepped 2 C colder against every neighbour: the strongest finding in the
  first ledger, and pure bookkeeping. Diagnose with TOBS: (TOBS - TMIN) /
  (TMAX - TMIN) sits near 0.6 for afternoon observers and near 0.2 for morning
  ones, and a morning observer's TMAX tracks the neighbours' previous day.
- **Zone-type Storm Events rows are bookkeeping, not onsets.** Drought,
  Excessive Heat, Winter Storm and the other zone types are one row per
  forecast zone per episode or month, so a county's sample is a copy of its
  neighbours' (Crawford and Franklin share 39 of 41 drought episodes). Never
  run a county-versus-region test on them.
- **Storm reports cluster; storm days do not.** 239 Crawford hail reports fall
  on 137 days, 11 of them on 1999-03-05. Any test that treats reports as
  independent draws finds significance that vanishes at one row per county-day.
- **Benjamini-Hochberg needs positive dependence, and two-tailed families do
  not have it.** "Days above the 90th percentile" and "days below the 10th" of
  one element move in opposite directions. Over the sweep's family BH rejected
  something in 0.106 of null draws against a nominal 0.05, and with no signal
  that figure IS the false-discovery rate. A detector whose family mixes tails
  declares `FDR = "by"` (Benjamini-Yekutieli, valid under any dependence), and
  any within-run title gate must call `fdr.adjust` with that same constant. Do
  not accept "false discoveries clump, so a family-wise reading must expect
  more": under a global null FDR and the chance of any rejection are equal.
- **Completeness of a fetched year is measured in MONTHS, never in years.**
  NOAA publishes a month early in the month AFTER it, so December of year Y
  arrives in January of Y+1 -- by which time Y is not the current year. A
  staleness guard keyed on `year >= today.year` therefore froze EVERY year at
  eleven months, permanently, and as an interior hole in the record rather than
  a short tail. `SELECT DISTINCT year` cannot tell one month from twelve.
- **A reachability claim uses `fdr.best_case_floor_factor`, not
  `floor_factor`.** BH and BY minimise `m * p_(j) / j` over ranks, and the
  minimum is at j = m (every test at the floor together), giving `c(m) * floor`
  for BY. `floor_factor` is the rank-1 case, one lone significant test among m,
  which is m times larger. Quoting it as "the smallest q this family could
  reach" overstates by m and can print "nothing here could have been
  significant" over a run whose own q-values clear the bar. **sweep.py still
  does this** -- it is pre-existing and unfixed.
- **An index's years are not contiguous, so bound by membership not by range.**
  A year short of one month loses its whole season; a partially published year
  leaves a hole in the middle. `ocean.build_candidates` bounded local years by
  min/max, admitted a year whose shifted partner was absent, and raised
  KeyError -- which the CLI reports as the entire detector having failed.
- **Composite on the restricted panel, not merely the chosen window.**
  `trend._balanced_window` picks a window by counting only stations that cover
  90 percent of it; compositing every station that overlaps rebuilds exactly
  the roster churn it was picked to remove. Follow it with `trend._restrict`.
  And publish the panel's SIZE, not `counts.max()`, which is the one lucky year
  everybody reported and reads as the whole span.
- **A composite of z-scores has no physical unit.** Its slope is station
  standard deviations per decade. Printed bare beside an ocean index's degrees
  C it reads as degrees and overstates the local trend by the station spread.
- **`str.capitalize()` lowercases every letter after the first.** A published
  ocean title read "Summer (jja) mean daily low ... gulf of mexico". Uppercase
  the first character by hand, and name regions from a table.
- **Land and ocean must name a winter the same way.** Both put December in the
  FOLLOWING year's DJF. If one side ever used the calendar year, every winter
  lag candidate would align a year off: the lag reads backwards and the output
  stays perfectly plausible. `test_land_and_ocean_name_a_winter_the_same_way`
  pins it; do not delete it.
- **Two reachability figures, not one.** Rank-m (`best_case_floor_factor`) says
  whether ANY finding could be named, and gates the title. Rank-1
  (`floor_factor`) says whether a LONE genuine link could be, which is the
  realistic case. A family of 96 at 6,000 fixed draws passed the first and
  failed the second: "reachable", yet no single real signal could ever be
  named. An adaptive null -- discard and redraw, never top up -- fixes it.
- **Van Buren cannot build a daytime-high composite of 40 years.** TMAX has 16
  stations after the break screen, but the balanced window lands on 1993-2025
  with a panel of 3, so `tmax_mean` is dropped. That is the one series that
  could separate "Gulf moisture keeps nights warm" from "one warm air mass heats
  everything", so no ocean result for this area can make that distinction. Do
  not lower MIN_OVERLAP to get it back; use a larger area.
- **A night-temperature link to the ocean is not a humidity mechanism until the
  day-night range says so.** Humidity lifts nights far more than afternoons;
  one warm air mass lifts both. On one Oklahoma panel autumn lows track Gulf
  SST at r +0.46 and highs at +0.36, which reads as "nights respond more" --
  but the diurnal range correlates at +0.015, p 0.93. The lows' higher r is
  lower noise, not a larger response in degrees. Compare through the range, in
  raw units, on identical stations and years, before calling any
  temperature-ocean link moisture. `ocean._day_night` does this beside every
  named link and stays outside the family; never promote it into the family.
- **A stated question counts only if it was committed before its area's data
  were fetched.** `stated` cannot check that; git can. Commit the questions,
  the rule and the exact command first, run nothing else on that area until
  the answer is recorded, and never re-ask a scanned area to narrow its search.
- **Adding an ocean box moves every q.** A box enlarges every area's BY family,
  and q scales with m * c(m): six boxes to seven raised q by about 20 percent at
  unchanged p. Predicted and then measured on 2026-09-14 -- Van Buren summer
  nights 0.039 to 0.047, Oklahoma autumn nights 0.035 to 0.043, both still named
  but only just. Say so in the commit, re-run every area already reported, and
  never read a finding that drops out after a box is added as evidence against
  it. Adding a box also re-seeds any box that sorts after it.
- **Two warming series always co-trend, and that is not a finding.** Arkansas
  nights and the Gulf of Mexico correlate at nearly one because the century
  warmed: one fact counted twice, wearing the costume of a mechanism. Anything
  correlating two series here detrends both first and tests the departures.
  The shared trend is reported as a description and never carries a p-value.
- **Detrend over the window being TESTED, not the series' full span.** ocean's
  basin channels run from 1880 and a local composite from 1942; a channel
  detrended over 1880-2026 and then cut to 1942-2025 still trends across the
  window under test, while the local side does not. That asymmetry measured
  0.0708 [0.0576, 0.0868] against a nominal 0.05, and cost 0.010 of false
  positives to fix.
- **A maximum over correlated candidates needs a null that keeps them
  correlated.** ocean scores the best of eight lag candidates cut from one
  basin. Drawing an independent surrogate per candidate makes the null's
  maximum a max over eight INDEPENDENT draws, far above a max over eight
  correlated ones, so the test goes conservative: mean p 0.60 where a
  calibrated null gives 0.50. One Fourier phase screen shared across all
  channels preserves every cross-spectrum and fixes it (surrogate.py).
- **Linear detrending eats a swing as long as the record.** Two or more cycles
  inside the window keep 92 percent of their amplitude or more; a swing whose
  period IS the record keeps as little as 63 percent, because over part of its
  phase it is very nearly a line. The Atlantic's 60-70 year swing against
  records of 66-84 years is exactly that case, so ocean damps a real AMO-shaped
  signal and reports a floor, not an estimate.
- **A calibrated detector can be calibrated because it is deaf.** motifs fires
  at 0.006 under the null and detects an 8-sigma 5-day spike 6 percent of the
  time, flat in the spike's size. Downsampling to 6,000 points averages a short
  anomaly away, and z-normalised matrix-profile distance erases amplitude.
  Always measure power beside the null, and never let a builder self-certify
  either: the one engine whose skeptic never ran shipped both problems.
- **A spatial excess in Storm Events is usually a map of how it is recorded.**
  On the first real scan all six significant clusters were bookkeeping.
  "Measured" wind piles up at anemometers (19 of 20 Fort Smith airport rows are
  the ASOS itself; the Oklahoma Mesonet does the same, and `_wind_stations` only
  sees GHCN stations). "Flood" is a river gauge crossing flood stage, so a place
  with no gauge shows "no floods". A tornado is filed once per county it crosses
  and each piece starts on the line, so a three-county corner collects double
  units: count distinct tracks, not rows.
- **The scan's all-reports baseline is not neutral for tornadoes.** Reports
  follow people; within one storm, empty cells carry about 1.8 times their share
  of F1+ tornadoes and busy town cells about 0.4. So a named tornado excess lands
  in open country and a deficit on a town, for reasons unrelated to weather. Its
  titles also quote a naive share ratio about three times the tested effect:
  read observed over expected, not the "11x".
- **The break screen misses observation-time changes that do not move the
  mean.** An evening-to-morning switch cuts TMIN's day-to-day variability without
  a step in its level, and it became the sweep's top result by p. BY is what kept
  it from being titled: under BH, 17 series would have been, led by the artifact.

### Code
- **Never `.to_pandas()`, `.pl()`, or `.fetchall()` a nationwide table.**
  DuckDB is the store because it works out of core; pulling a whole table into
  memory throws that away. Aggregate in SQL, pull the result.
- **pandas is in the heavy set on purpose** (tests/test_import_surface.py).
  polars for frames. xclim drags pandas in through xarray; that is why it is
  an extra.
- **Location is a parameter.** No station id, county FIPS, or place name is a
  module-level constant. The first pass passes Fort Smith and Crawford County
  in from the CLI.

- **DuckDB to polars needs pyarrow, which is not a dependency.** `con.register(df)`,
  `rel.pl()` and `df.to_arrow()` all raise without it. Pull results with
  `fetchnumpy()` (series.py); push frames in with `store.ArrowStream`, the
  PyCapsule adapter. Do not add pyarrow casually; the extras split is
  deliberate.
- **Python UDFs in DuckDB cost about 1.5 ms per row.** parse_damage as a UDF
  made one nationwide Storm Events year take 213 s. Express row logic in SQL
  and keep the Python twin for tests.
- **Key findings on the resolved area label.** `--county 05033` and
  `--county "Crawford, AR"` both resolve to 'Crawford County, AR'; detectors
  stamp that label. Keying on the raw flag text collided on finding_id at the
  second scan and left the county report empty.

## Conventions
- Heavy deps are extras, imported inside the function that needs them.
- No versioned files or directories. No `_v2`, no `thing_final.py`. Edit the
  file; git has the history.
- `data/` is the local cache and the DuckDB file: gitignored, rebuildable from
  sources, tens of GB nationwide. `out/` is reports and plots.
