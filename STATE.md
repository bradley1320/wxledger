# State

*Keep this current. A stale state block is worse than none, because the agent
believes it.*

## What's done
- 2026-09-04: Scaffolded from the house template: uv + ruff + pytest + CI + pre-commit.
- Core deps declared and locked: duckdb, polars, httpx. Extras declared:
  `climate` (xclim) and `motifs` (stumpy). Nothing imports any of them yet.

## What's next
1. `store.py`: open the DuckDB file under `data/`, create the unified `events`
   table and a `daily_obs` table, idempotent upsert keyed on `(source, source_id)`.
2. `ghcn.py`: resolve an area (city plus radius, county, or state) to a
   station list using `ghcnd-stations.txt` and `ghcnd-inventory.txt`, prefer
   long records, fetch those stations' per-station files (first area: Van
   Buren AR, which picks up both Fort Smith ids: USC00032580 downtown 1900 to
   1945 and USW00013964 airport 1945 onward), drop QFLAG rows, convert
   tenths to real units, write Parquet partitioned by station and year.
3. `storm_events.py`: fetch NCEI Storm Events yearly CSVs, filter to a county
   list (first: Crawford County AR, FIPS 05033, plus neighbors), keep
   `CZ_TYPE` and `WFO`, load into `events`.
4. First detectors on Fort Smith: records for the date, day-of-year anomaly
   with return period, seasonal clustering of Crawford County events by type.
5. Run it and look at the ledger together before adding more detectors.

## What's blocked
Nothing.

## Decisions worth remembering
<!-- Append-only, newest first, dated. Record what you REJECTED and why -- that
     is the part that stops an idea being silently retried in six months. -->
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
