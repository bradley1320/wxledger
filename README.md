# wxledger

Nationwide weather event log and anomaly scanner. Ingests NOAA station history and storm reports, finds what's unusual.

```bash
uv sync
uv run wxledger
```

**State:** scaffolded, no features yet. First target is Van Buren, Arkansas: the Fort Smith station across the river (continuous since June 1882 as a threaded record; GHCN-Daily carries it from October 1900 under two station ids) and Crawford County storm events. See [STATE.md](STATE.md).

## What it will do

Two halves, kept separate on purpose:

1. **The program** pulls station history and storm events for a place, works out what is normal for each day of the year, runs a battery of detectors, and writes a ranked ledger of candidate findings with plots.
2. **Review** takes that ledger and tries to kill every candidate: station move, reporting change, known climate signal, or chance given how many tests ran. Only survivors get written up.

The second half is not optional. A scanner that runs 500 tests finds 25 "significant" things by luck.

## Data sources

| Source | What | Since |
|---|---|---|
| GHCN-Daily (NCEI) | Daily station observations: temperature, precipitation, snow | 1880s |
| Storm Events (NCEI) | Official log of tornado, hail, wind, flood, winter, heat events by county or zone | 1950 |
| SPC reports | Tornado, hail, and wind reports with lat/lon | 1950 tornado, 1955 hail and wind |
| NWS warnings and Local Storm Reports (IEM) | Near-real-time feed; Storm Events publishes about 75 days behind | 2002 |

## Design

- **DuckDB is the store.** Works out of core, so a nationwide station load fits a 32 GB machine. Lives under `data/`, gitignored and rebuildable.
- **One event table.** Every source maps to the same shape: source, source id, type, start, end, county code, lat/lon, magnitude, narrative, reporting office, ingested-at. Anomalies the scanner derives from station data land there too, tagged with provenance.
- **Load by area, not all at once.** Pick a city and radius, a county, or a state. The fetcher resolves that to a station list and a county list, pulls just those, and adds them to the store. Areas accumulate, so nationwide is what the store grows into, not a prerequisite. A full backfill stays available as a batch job for the detectors that need every county as a reference population.
- **Location is a parameter.** Van Buren is the first value passed in, never a constant in the code.
- **Detectors planned:** records and top-N for the calendar date, anomaly against a smoothed day-of-year climatology with return periods, matrix profile discords and motifs, trend and changepoint on annual climate indices, seasonal clustering of storm events tested against the SPC regional curve, and holdout confirmation (anything found on 1900 to 2000 must hold on 2001 onward).

## Layout

```
src/wxledger/   flat modules, one per stage or external system
tests/          pytest, mirrors src
data/           local cache and the DuckDB file (gitignored)
out/            reports and plots
```
