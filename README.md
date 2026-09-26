# wxledger

Nationwide weather event log and anomaly scanner. Ingests NOAA station history and storm reports, finds what's unusual.

```bash
uv sync
uv run wxledger fetch  --place "Van Buren, AR" --radius 50mi   # ~1 min with a warm cache
uv run wxledger scan   --place "Van Buren, AR" --radius 50mi   # ~30 s, writes the ledger
uv run wxledger report --place "Van Buren, AR" --radius 50mi   # out/van-buren-ar-50mi/findings.md
uv run wxledger status
```

`--county 05033`, `--county "Crawford, AR"` and `--state AR` work in place of `--place`. Raw downloads and the DuckDB file live under `data/`; delete it to start over.

**State:** fetch, scan and report run end to end, and the first ledger has been through an adversarial review that rewrote three detectors and added two more. Van Buren, Arkansas at 50 miles: 39 stations, 11 counties, 614 candidates of which 57 are tested. See [STATE.md](STATE.md) for what survived.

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
| Census (tracts, county counts) and ACS (housing by year built) | Where people lived in each decade, so a tornado rated for its damage is judged against what was there to damage | 1900 county, 1990 tract |
| NWS warnings and Local Storm Reports (IEM) | Near-real-time feed; Storm Events publishes about 75 days behind | 2002 |

## Design

- **DuckDB is the store.** Works out of core, so a nationwide station load fits a 32 GB machine. Lives under `data/`, gitignored and rebuildable.
- **One event table.** Every source maps to the same shape: source, source id, type, start, end, county code, lat/lon, magnitude, narrative, reporting office, ingested-at. Anomalies the scanner derives from station data land there too, tagged with provenance.
- **Load by area, not all at once.** Pick a city and radius, a county, or a state. The fetcher resolves that to a station list and a county list, pulls just those, and adds them to the store. Areas accumulate, so nationwide is what the store grows into, not a prerequisite. A full backfill stays available as a batch job for the detectors that need every county as a reference population.
- **Location is a parameter.** Van Buren is the first value passed in, never a constant in the code.
- **Detectors:** `records` (record highs against lows, tested on episodes), `anomaly` (empirical return periods against a day-of-year pool, neighbour-screened), `seasonality` (a county's storm calendar against a neighbour ring, on distinct storm days), `trend` (Theil-Sen and Mann-Kendall on annual series). `homogeneity` screens every station against its neighbours first, so a thermometer change is not read as weather.

## Layout

```
src/wxledger/   flat modules, one per stage or external system
tests/          pytest, mirrors src
data/           local cache and the DuckDB file (gitignored)
out/            reports and plots
```
