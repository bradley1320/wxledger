"""Census tract populations -> tract_population, for the tornado detector's
exposure correction.

A tornado is rated by the damage it does, and F1 needs something to damage,
so the rated-tornado record follows structures as well as weather: the first
real scan's review found that within one storm, cells with few reports carry
about 1.8 times their share of F1+ tornadoes and busy town cells about 0.4.
Any "this place gets more tornadoes" claim has to say how much of the excess
people explain. Census publishes every tract's population at its
population-weighted centroid, which is fine enough to tell a town from the
country around it at the scale the detector works (a few km).

The national file is about 85,000 tracts and 3.6 MB, so it is loaded whole.
Its first column name carries a UTF-8 byte-order mark, so the header is
skipped and the columns are named explicitly rather than trusted.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import httpx

from wxledger.store import log_ingest, raw_dir
from wxledger.storm_events import download_file

SOURCE = "census_pop"
VINTAGES = {
    2020: "https://www2.census.gov/geo/docs/reference/cenpop2020/tract/CenPop2020_Mean_TR.txt",
    2010: "https://www2.census.gov/geo/docs/reference/cenpop2010/tract/CenPop2010_Mean_TR.txt",
}

_LOAD = """
INSERT OR REPLACE INTO tract_population
SELECT ?, statefp || countyfp || tractce, population, latitude, longitude
FROM read_csv(?, header = false, skip = 1, columns = {
    'statefp': 'VARCHAR', 'countyfp': 'VARCHAR', 'tractce': 'VARCHAR',
    'population': 'INTEGER', 'latitude': 'DOUBLE', 'longitude': 'DOUBLE'})
WHERE latitude IS NOT NULL AND longitude IS NOT NULL
"""


def load_file(con: duckdb.DuckDBPyConnection, path: Path | str, vintage: int) -> int:
    """Replace one vintage's tracts with the file's rows; returns rows loaded."""
    con.begin()
    try:
        con.execute("DELETE FROM tract_population WHERE vintage = ?", [vintage])
        con.execute(_LOAD, [vintage, Path(path).as_posix()])
        con.commit()
    except Exception:
        con.rollback()
        raise
    return con.execute(
        "SELECT count(*) FROM tract_population WHERE vintage = ?", [vintage]
    ).fetchone()[0]


def ensure_population(
    con: duckdb.DuckDBPyConnection,
    data_dir: Path | str,
    *,
    vintage: int = 2020,
    force: bool = False,
    client: httpx.Client | None = None,
) -> dict[str, object]:
    """Load one census vintage, skipping when it is already loaded."""
    if vintage not in VINTAGES:
        raise ValueError(f"no tract population file known for {vintage}; have {sorted(VINTAGES)}")
    have = con.execute(
        "SELECT count(*) FROM tract_population WHERE vintage = ?", [vintage]
    ).fetchone()[0]
    if have and not force:
        return {"vintage": vintage, "rows_loaded": have, "skipped": True}
    url = VINTAGES[vintage]
    dest = raw_dir(data_dir, "census") / url.rsplit("/", 1)[-1]
    if force or not dest.exists():
        download_file(url, dest, client=client)
    n = load_file(con, dest, vintage)
    log_ingest(con, SOURCE, f"tracts:{vintage}", url=url, rows_loaded=n)
    return {"vintage": vintage, "rows_loaded": n, "skipped": False}
