# wxledger

Nationwide weather event log and anomaly scanner. Ingests NOAA station history and storm reports, finds what's unusual.

![Bar chart from a wxledger run: daily record highs against record lows each year at Fort Smith, Arkansas, 2017 to 2026. Highs outnumber lows 69 to 13.](docs/fort-smith-records.png)

## Sample output

Abridged from the report for Van Buren, Arkansas at 50 miles: 1,886 candidate findings, 1,304 of them tested. Every row is a candidate, not a conclusion.

| Detector | Where | Finding | q | Holdout |
|---|---|---|---|---|
| records | Fort Smith Regional Airport | Record highs outnumber record lows 69 to 13 in 2017 to 2026 | <0.001 | n/a |
| records | Fayetteville Drake Field | Record highs outnumber record lows 110 to 21 in 2017 to 2026 | <0.001 | station-break |
| trend | area | Annual mean daily low rose 0.2 C per decade across 13 stations, 8 agree | 0.003 | confirmed |
| ocean | area | Autumn mean daily low rises with Gulf of Mexico sea surface temperature, r +0.55 after both trends are removed | 0.012 | n/a |
| scan | Sebastian County, AR | Measured thunderstorm wind reports run 3.81x the local reporting rate in one 0.1 degree cell, 1996-2026 | 0.016 | confirmed |
| trend | area | 1-inch rain days rose 0.7 days per decade across 28 stations, 24 agree | 0.019 | confirmed |

**q** is the false-discovery rate within one detector's run. **station-break** means a suspected instrument or site change falls inside the period, so the count may be the thermometer rather than the weather. **confirmed** means the other half of the record, or of the stations, agrees.

The tornado rows show why every candidate gets reviewed before anyone believes it. F1-and-up tornadoes passed within 10 km of Van Buren on 19 separate days from 1950 to 2025, against 6.2 expected from the regional background: q 0.022. But a tornado is rated by what it damaged, so the detector also controls for how many people lived there. On that model 9.4 were expected, and the result is not significant: q 0.256. The report prints both and says the finding depends on the population correction.

## Quick start

```bash
uv sync --extra motifs   # without it the motifs detector is skipped, with a note saying so
uv run wxledger fetch  --place "Van Buren, AR" --radius 50mi   # ~1 min with a warm cache
uv run wxledger scan   --place "Van Buren, AR" --radius 50mi   # ~6 min for all ten detectors
uv run wxledger report --place "Van Buren, AR" --radius 50mi   # out/van-buren-ar-50mi/findings.md and .csv
uv run wxledger status
```

`--county 05033`, `--county "Crawford, AR"` and `--state AR` work in place of `--place`. Raw downloads and the DuckDB file live under `data/`; delete it to start over. Areas share one store, so a detector that compares a county with its neighbours sees whatever neighbours have been loaded: the Van Buren numbers above come from a store that also holds seven states' storm events, Arkansas and Oklahoma among them.

**State:** fetch, scan and report run end to end for a place, county or state, and seven states have been loaded statewide. Van Buren at 50 miles covers 39 stations and 11 counties. See [STATE.md](STATE.md) for what survived review.

## What it does

Two halves, kept separate on purpose:

1. **The program** pulls station history and storm events for a place, works out what is normal for each day of the year, runs a battery of detectors, and writes a ranked ledger of candidate findings.
2. **Review** takes that ledger and tries to kill every candidate: station move, reporting change, known climate signal, or chance given how many tests ran. Only survivors get written up.

The second half is not optional. A scanner that runs 500 tests finds 25 "significant" things by luck.

## Data sources

| Source | What | Since |
|---|---|---|
| GHCN-Daily (NCEI) | Daily station observations: temperature, precipitation, snow | 1880s |
| Storm Events (NCEI) | Official log of tornado, hail, wind, flood, winter, heat events by county or zone | 1950 |
| SPC reports | Tornado, hail, and wind reports with lat/lon | 1950 tornado, 1955 hail and wind |
| Census (tracts, county counts) and ACS (housing by year built) | Where people lived in each decade, so a tornado rated for its damage is judged against what was there to damage | 1900 county, 1990 tract |
| ERSST v5 (NCEI) | Monthly sea surface temperature on a 2-degree grid, so the ocean detector can ask whether local weather tracks a basin | 1854 |

Not yet wired in: NWS Local Storm Reports via IEM, a near-real-time feed to cover the roughly 75 days Storm Events runs behind. The event table already has a source value reserved for it.

## Design

- **DuckDB is the store.** Works out of core, so a nationwide station load fits a 32 GB machine. Lives under `data/`, gitignored and rebuildable.
- **One event table.** Every source maps to the same shape: source, source id, type, start, end, county code, lat/lon, magnitude, narrative, reporting office, ingested-at. Anomalies the scanner derives from station data land there too, tagged with provenance.
- **Load by area, not all at once.** Pick a city and radius, a county, or a state. The fetcher resolves that to a station list and a county list, pulls just those, and adds them to the store. Areas accumulate, so nationwide is what the store grows into, not a prerequisite. A full backfill stays available as a batch job for the detectors that need every county as a reference population.
- **Location is a parameter.** Van Buren is the first value passed in, never a constant in the code.
- **Detectors.** Ten run by default. Four answer questions a person chose:
  - `records`: record highs against record lows, tested on episodes.
  - `anomaly`: empirical return periods against a day-of-year pool, screened against neighbours.
  - `seasonality`: a county's storm calendar against a ring of neighbours, on distinct storm days.
  - `trend` and `snow`: Theil-Sen and Mann-Kendall on annual series.

  Five enumerate their own questions, so their tests are corrected for false discoveries over everything they tried, and the report prints how many that was:
  - `scan`: a Kulldorff space-time scan of storm reports against each area's own reporting rate.
  - `tracks`: whole SPC tornado paths, counted as distinct storm days, against a regional and population background.
  - `motifs`: a matrix profile over each station's record, tested against surrogate series.
  - `sweep`: every element, statistic, threshold and window.
  - `ocean`: every local series against every named sea-surface basin at every plausible lag.

  `stated` runs only when named: it re-asks one ocean link, written down in advance, somewhere the search never looked. `homogeneity` screens every station against its neighbours first, so a thermometer change is not read as weather.

## Layout

```
src/wxledger/   flat modules, one per stage or external system
tests/          pytest, mirrors src
data/           local cache and the DuckDB file (gitignored)
out/            reports, one folder per area (gitignored)
```
