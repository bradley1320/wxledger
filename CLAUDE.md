# wxledger: working notes for Claude

Read `README.md` for what this is and `STATE.md` for where it is. This file is
only what is not obvious from the code. Keep it under 200 lines: past that,
adherence measurably drops. A trap here is the rule and one line of why; the
numbers and the story belong in STATE.md and the commit that found them.

## Environment
- **uv only**: `uv run`, `uv add`, `uv sync --extra motifs` (stumpy). Machine
  facts -- Windows, PowerShell 5.1, path forms -- are in the global CLAUDE.md.
- RAM (32 GB) is the constraint, not disk or GPU; nothing here needs the GPU.
- **The commit hook runs four test files; the rest runs only in CI**, on Linux,
  and CI is advisory. Run the full file for anything you touch and watch CI
  after a push: a Linux-only failure once stayed red for twelve days.

## Traps
<!-- The only comment category that reliably helps an agent: why the OBVIOUS
     approach fails. Write it the moment you lose the hour. -->

### Data
- **GHCN-Daily values are tenths** of a degree C and of a mm (TMAX 350 is
  35.0 C). Convert once at ingest and store real units.
- **A non-blank GHCN QFLAG means the value failed a check.** Drop the value;
  keep MFLAG and SFLAG for provenance.
- **GHCN inventory years are a span, not a count**: gaps count as coverage.
  The resolver picks stations on the span; detectors recheck the loaded series.
- **Storm Events has two location types.** `CZ_TYPE = 'C'` carries a county
  FIPS; `'Z'` (winter storm, heat, cold, drought, wind chill) carries an NWS
  forecast zone. A plain county join silently drops every winter storm; map
  zones through the NWS zone-county correlation file.
- **Retired NWS zones map to nothing.** The CZ_NAME fallback recovers them
  (`via = 'zone_name'`, so `via` has four values, not two) and unmapped rows
  count into ingest_log rows_dropped, so the loss is never silent.
- **Storm Events is three databases stitched together**: 1950-54 tornadoes
  only, 1955-95 tornado, hail and wind, all 48 types from 1996. "X began
  appearing in 1996" is the schema.
- **Storm Events fields lie.** DAMAGE_PROPERTY is a string (`25K`, `1.5M`);
  old BEGIN_TIMEs can be 2400 or carry minute 75 (fall back to midnight, never
  drop the row); BEGIN_DATE_TIME has two-digit years, so build timestamps from
  YEARMONTH, DAY and TIME.
- **Storm Events runs about 75 days behind**; near-real-time comes from IEM
  Local Storm Reports and VTEC, so one event can arrive three times. Upsert on
  `(source, source_id)` and let review reconcile; never dedupe at ingest.
- **The 2024 gazetteer has no Connecticut counties** (planning regions since
  2022) and keys Puerto Rico 72 where Storm Events uses 99. Fix in
  area.ensure_gazetteer when either place matters.
- **Weight every sst_grid aggregate by cos(lat).** Polar cells are the most
  numerous and the smallest; unweighted, the global mean is 4.5 C wrong.
- **sst_grid holds absolute SST.** The baseline belongs to the question and is
  named in `ersst.regional_series`; an anomaly is per cell against that cell's
  own calendar month, never a box mean minus one box-wide number.
- **ERSST before about 1950 is interpolation over sparse ship reports.** Read
  the early decades as trend only; a finding whose window opens there says so
  (`ocean._early_sst_text`).
- **ERSST's land/ice mask is constant**, which is what makes a mean over cells
  comparable across time. A source whose mask moves turns membership change
  into temperature change; re-verify before averaging.
- **Never quote our global SST level as NOAA's.** It tracks NOAAGlobalTemp at
  r 0.998 but runs about 0.08 C high (NOAA masks sea ice and regrids to 5
  degrees), and NOAA's aravg is on 1971-2000. Trend and structure agree; the
  level does not.
- **A presumed-zero snow day is a zero; a blank one is not.** MFLAG P marks
  days that really were snow-free; a day with no snow row is 25-45 times
  likelier than a reported zero to have been snowy, and blanks grew from 7
  percent to a third of winter days after 2010. Count P as zero, never guess a
  blank, and check a snow trend with no missing day allowed (snow.py).
- **Completeness of a fetched year is measured in months.** NOAA publishes a
  month in the month after it, so a guard keyed on `year >= today.year` froze
  every year at eleven months. `SELECT DISTINCT year` cannot tell 1 from 12.

### Analysis
- **Fort Smith's station history is not climate.** GHCN has two ids,
  USC00032580 (downtown, to 1945-09-26) and USW00013964 (airport, after);
  1882-1900 exists only in ACIS (sid FSMthr); the airport moved and went ASOS
  in mid-1994. A step at 1945 or 1994 is the station. Check HOMR before
  believing any changepoint, anywhere.
- **A change of observation time looks like a station move.** Ozark's 1984
  switch to 07:00 readings stepped TMIN 2 C colder against every neighbour.
  Diagnose with TOBS: (TOBS - TMIN) / (TMAX - TMIN) sits near 0.6 for
  afternoon observers and 0.2 for morning ones, whose TMAX tracks the
  neighbours' previous day.
- **The break screen misses observation-time changes that do not move the
  mean**: an evening-to-morning switch cuts TMIN's variability without a step.
  One topped sweep by p; only BY kept it untitled.
- **Storm report counts rose severalfold after about 1990** from radar,
  spotters and population. Never trend raw hail or wind counts; F1/EF1-and-up
  tornadoes are the least biased series.
- **Compare against the regional curve, not against zero.** Every Arkansas
  county peaks in May; a second window its neighbours lack might be a finding.
  The SPC severe weather climatology is the baseline.
- **Multiple comparisons is the core problem.** Every detector reports an
  effect size and an FDR q, never a bare p, and a finding on 1900-2000 must
  reproduce on 2001 onward or it is tagged unconfirmed.
- **A real signal is spatially coherent**; reporting artifacts stop at a county
  line or an NWS office boundary. Carry the WFO on every event row.
- **Zone-type Storm Events rows are bookkeeping, not onsets**: one row per zone
  per episode or month, so a county's sample copies its neighbours'. Never test
  a county against its region on them.
- **Storm reports cluster; storm days do not.** Test at one row per county-day,
  or one storm filed many times reads as significance.
- **A spatial excess in Storm Events is usually a map of how it is recorded.**
  "Measured" wind piles up at anemometers (Fort Smith's ASOS; the Oklahoma
  Mesonet, which `_wind_stations` cannot see); "no floods" is a place with no
  river gauge; a tornado is filed once per county it crosses, so a corner
  collects double. Count distinct tracks, not rows.
- **The scan's all-reports baseline is not neutral for tornadoes.** Reports
  follow people, so a tornado excess lands in open country and a deficit on a
  town. A share of units inside against outside is not a relative risk: it ran
  three times the tested effect until 2026-09-24, and lives on as share_ratio.
- **Benjamini-Hochberg needs positive dependence; two-tailed families lack it.**
  A detector whose family mixes tails declares `FDR = "by"`, and a within-run
  title gate calls `fdr.adjust` with that same constant. Under a global null
  FDR equals the chance of any rejection; "false discoveries clump" is no
  defence.
- **Two reachability figures, not one.** Rank-m (`fdr.best_case_floor_factor`,
  c(m) times the floor) says whether ANY finding could be named and gates
  titles; rank-1 (`floor_factor`, m times larger) says whether a LONE real link
  could be. Never quote floor_factor as "the smallest reachable q"; sweep,
  ocean, scan and tracks publish both. A null that discards and redraws, never
  tops up, makes a lone link nameable.
- **A calibrated detector can be calibrated because it is deaf.** Measure power
  beside every null, and never let a builder self-certify either: motifs
  shipped both problems when its skeptic never ran.
- **A Monte Carlo p within its own error of the cut decides nothing.** At 999
  relocations a true p of 0.009 draws anywhere from about 0.005 to 0.016; run
  a knife-edge test deeper before naming or dismissing it (tracks' Keo).
- **A county's growth is not everywhere in the county.** Scaling today's map
  back by county counts emptied Keo's farmland because Lonoke's growth was
  Cabot's, and made a hotspot. Use each census's own tracts, and housing age
  before 1990 (`population.census_maps`).

### Ocean
- **Two warming series always co-trend, and that is not a finding.** Detrend
  both and test the departures; the shared trend is description, never a p.
- **Detrend over the window being TESTED**, not the series' full span: a
  channel detrended over 1880-2026 and cut to 1942-2025 still trends inside the
  window, and the false-positive rate rises.
- **Linear detrending eats a swing as long as the record** (down to 63 percent
  of its amplitude), so an AMO-shaped link is a floor, not an estimate.
- **A maximum over correlated candidates needs a null that keeps them
  correlated**: one Fourier phase screen shared across a basin's channels
  (surrogate.py). Independent draws per candidate make the test conservative.
- **An index's years are not contiguous.** Bound local years by membership,
  never by min and max, or one missing season raises KeyError and kills the
  detector.
- **Land and ocean put December in the FOLLOWING year's DJF.** If they ever
  disagree, every winter lag reads a year off and still looks plausible;
  `test_land_and_ocean_name_a_winter_the_same_way` pins it, so keep it.
- **Composite on the restricted panel** (`trend._restrict` after
  `_balanced_window`), and publish the panel's size, never `counts.max()`.
- **A composite of z-scores has no unit**: its slope is station standard
  deviations per decade and must never print as degrees.
- **A night-temperature link is not moisture until the day-night range says
  so.** Humidity lifts nights more than days, one air mass lifts both, and lows
  score the higher r only by being quieter. `ocean._day_night` shows it in
  degrees beside every named link, and stays outside the family.
- **Van Buren cannot build 40 years of daytime highs** (its best TMAX panel is
  3 stations, 1993-2025), so it cannot tell moisture from an air mass. Use a
  larger area; never lower MIN_OVERLAP to get it back.
- **Adding an ocean box moves every q** (six to seven raised q about 20 percent
  at unchanged p) and re-seeds any box that sorts after it. Say so, re-run
  every reported area, and never read a finding that drops out as evidence
  against it.
- **A stated question counts only if it was committed before its area's data
  were fetched.** `stated` cannot check that; git can. Commit the questions,
  the rule and the exact command first, run nothing else on that area until
  the answer is recorded, and never re-ask a scanned area to narrow its search.

### Code
- **Never `.to_pandas()`, `.pl()` or `.fetchall()` a nationwide table.** DuckDB
  works out of core; aggregate in SQL and pull the result.
- **DuckDB to polars needs pyarrow, which is not a dependency**:
  `con.register(df)`, `rel.pl()` and `df.to_arrow()` all raise without it. Pull
  with `fetchnumpy()` (series.py), push with `store.register_frame`. Do not add
  pyarrow casually; the extras split is deliberate.
- **DuckDB 2.0 keeps a `fetchone()` result open** until a fetch comes back
  empty, and `register()` / `create_function()` raise ResourceInUseException
  while one is. Register frames through `store.register_frame`, which calls
  `con.complete()` first; never read a result row by row across a register.
- **DuckDB's `list_distinct` promises no order**: it reversed a list on Linux
  that Windows kept. Order explicitly, or keep first appearances with
  `list_filter` over `list_position`.
- **Python UDFs in DuckDB cost about 1.5 ms per row.** Express row logic in
  SQL and keep a Python twin for tests.
- **pandas is in the heavy set on purpose** (tests/test_import_surface.py);
  polars for frames. xclim drags pandas in through xarray, hence the extra.
- **Location is a parameter.** No station id, county FIPS or place name is a
  module-level constant.
- **Never add a series to `trend.SERIES` for another detector.** ocean builds
  its family from it; snow.py passes its own spec to `trend._regional_finding`.
- **Key findings on the resolved area label.** `--county 05033` and
  `--county "Crawford, AR"` both resolve to 'Crawford County, AR'; keying on
  the raw flag text collided on finding_id.
- **`str.capitalize()` lowercases everything after the first letter**; a
  published title read "Summer (jja) ... gulf of mexico". Use `ocean._sentence`.

## Conventions
- Heavy deps are extras, imported inside the function that needs them.
- No versioned files or directories; edit the file, git has the history.
- `data/` is the local cache and the DuckDB file: gitignored, rebuildable from
  sources, tens of GB nationwide. `out/` is reports and plots.
