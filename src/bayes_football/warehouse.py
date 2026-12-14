"""Read the tables the models need from the DuckDB warehouse that dbt builds."""

from pathlib import Path

import duckdb
import polars as pl

from bayes_football.config import WAREHOUSE_PATH


class MissingWarehouseError(RuntimeError):
    """Raised when the warehouse hasn't been built yet."""


def connect(path: Path = WAREHOUSE_PATH) -> duckdb.DuckDBPyConnection:
    """Open the warehouse read-only, so a model run can never change it."""
    if not path.exists():
        raise MissingWarehouseError(
            f"No warehouse at {path}. Build it first with `uv run just pipeline`."
        )
    return duckdb.connect(str(path), read_only=True)


def _query(con: duckdb.DuckDBPyConnection, sql: str) -> pl.DataFrame:
    """Run a query and return the result as a polars DataFrame."""
    frame: pl.DataFrame = con.sql(sql).pl()
    return frame


def played_matches(con: duckdb.DuckDBPyConnection) -> pl.DataFrame:
    """Every played match with its score, from `marts.fct_matches`."""
    return _query(
        con,
        """
        select season, match_id, match_date, home_team_id, away_team_id, home_goals, away_goals
        from marts.fct_matches
        order by season, match_date, match_id
        """,
    )


def remaining_fixtures(con: duckdb.DuckDBPyConnection) -> pl.DataFrame:
    """The current season's matches still to play, from `marts.fct_fixtures_remaining`."""
    return _query(
        con,
        """
        select season, match_id, match_date, home_team_id, away_team_id
        from marts.fct_fixtures_remaining
        order by match_date, match_id
        """,
    )


def closing_probabilities(con: duckdb.DuckDBPyConnection) -> pl.DataFrame:
    """Market-average closing odds with the margin removed, from `marts.fct_match_odds`."""
    return _query(
        con,
        """
        select match_id, closing_prob_home, closing_prob_draw, closing_prob_away
        from marts.fct_match_odds
        where closing_prob_home is not null
        """,
    )


def points_deductions(con: duckdb.DuckDBPyConnection) -> pl.DataFrame:
    """Points deductions with the date each took effect, from the `points_deductions` seed."""
    return _query(
        con, "select season, team_id, points_deducted, effective_date from seeds.points_deductions"
    )


def current_clubs(con: duckdb.DuckDBPyConnection) -> pl.DataFrame:
    """This season's clubs with their names and main colour, from `marts.dim_teams`."""
    return _query(
        con,
        """
        select team_id, team_name, short_name, team_code, colour_primary
        from marts.dim_teams
        where is_current_season
        order by team_id
        """,
    )


def team_names(con: duckdb.DuckDBPyConnection) -> pl.DataFrame:
    """Every club in the team map with its full and short names, from `marts.dim_teams`."""
    return _query(
        con,
        """
        select team_id, team_name, short_name
        from marts.dim_teams
        order by team_id
        """,
    )


def standings(con: duckdb.DuckDBPyConnection) -> pl.DataFrame:
    """Each season's league table so far, deductions applied, from `marts.fct_standings`."""
    return _query(
        con,
        """
        select season, team_id, league_position, played, points, goal_difference
        from marts.fct_standings
        order by season, league_position
        """,
    )


def season_zones(con: duckdb.DuckDBPyConnection) -> pl.DataFrame:
    """Each season's table zones (promotion, play-offs, relegation), from `season_zones`."""
    return _query(
        con,
        """
        select season, zone, zone_label, first_position, last_position
        from seeds.season_zones
        order by season, first_position, last_position desc
        """,
    )
