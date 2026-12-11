"""Extract and load: download each source's files, then load them into the raw schema."""

from collections.abc import Iterable
from enum import StrEnum

import duckdb

from bayes_football.config import (
    ALL_SEASONS,
    CURRENT_SEASON,
    RAW_DIR,
    TEAM_MAP_SEED,
    WAREHOUSE_PATH,
)
from bayes_football.ingest import football_data_co_uk, football_data_org, thesportsdb
from bayes_football.ingest.http import make_client
from bayes_football.ingest.load import load_csv_files, load_json_records


class Source(StrEnum):
    """The data sources the pipeline ingests."""

    FDCO = "fdco"  # football-data.co.uk: results, match statistics, odds
    FDORG = "fdorg"  # football-data.org: fixtures and the official table
    TSDB = "tsdb"  # TheSportsDB: badges, kits, colours


FDCO_DIR = RAW_DIR / "football_data_co_uk"
FDORG_DIR = RAW_DIR / "football_data_org"
TSDB_DIR = RAW_DIR / "thesportsdb"


def ingest(sources: Iterable[Source]) -> dict[str, int]:
    """Download and load the chosen sources. Returns rows loaded per raw table."""
    chosen = set(sources)
    api_key = football_data_org.api_key_from_env() if Source.FDORG in chosen else ""

    with make_client() as client:
        if Source.FDCO in chosen:
            football_data_co_uk.download(client, ALL_SEASONS, CURRENT_SEASON, FDCO_DIR)
        if Source.FDORG in chosen:
            football_data_org.download(client, CURRENT_SEASON, api_key, FDORG_DIR)
        if Source.TSDB in chosen:
            thesportsdb.download(client, thesportsdb.team_ids_from_seed(TEAM_MAP_SEED), TSDB_DIR)

    WAREHOUSE_PATH.parent.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    with duckdb.connect(WAREHOUSE_PATH) as con:
        if Source.FDCO in chosen:
            counts["fdco_matches"] = load_csv_files(con, "fdco_matches", FDCO_DIR / "E1_*.csv")
        if Source.FDORG in chosen:
            counts["fdorg_matches"] = load_json_records(
                con, "fdorg_matches", FDORG_DIR / "*_matches.json", "$.matches"
            )
            counts["fdorg_standings"] = load_json_records(
                con, "fdorg_standings", FDORG_DIR / "*_standings.json", "$.standings"
            )
        if Source.TSDB in chosen:
            counts["tsdb_teams"] = load_json_records(
                con, "tsdb_teams", TSDB_DIR / "team_*.json", "$.teams"
            )
    return counts
