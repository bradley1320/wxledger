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

## Conventions
- Heavy deps are extras, imported inside the function that needs them.
- No versioned files or directories. No `_v2`, no `thing_final.py`. Edit the
  file; git has the history.
- `data/` is the local cache and the DuckDB file: gitignored, rebuildable from
  sources, tens of GB nationwide. `out/` is reports and plots.
