"""M1's ratings and forecast as they stood after each matchday of the current season.

The club pages chart how each club's ratings and zone chances have moved. A reading refits M1
to the results up to a date and simulates the rest of the season from there. Readings are
taken after every matchday, defined as in the backtest by match count (the date of the
season's 12th, 24th, ... match), and after the latest result.
"""

from collections.abc import Callable
from datetime import date

import numpy as np
import polars as pl

from bayes_football.backtest import MATCHES_PER_MATCHDAY, cutoff_dates
from bayes_football.forecast import forecast_state
from bayes_football.models import m1
from bayes_football.simulate import build_state

# The columns that identify a reading. A stored reading is reused only if all of them match,
# so a reading taken before more matches were played on its date is taken again.
READING_KEYS = ["season", "as_of", "matches_played"]
RATING_COLUMNS = [*READING_KEYS, "team_id", "parameter", "mean", "q05", "q95"]
ZONE_COLUMNS = [*READING_KEYS, "team_id", "zone", "probability"]

# Takes the reading for a date: (ratings, zones) with RATING_COLUMNS and ZONE_COLUMNS.
TakeReading = Callable[[date], tuple[pl.DataFrame, pl.DataFrame]]


def reading_dates(
    match_dates: pl.Series, matches_per_matchday: int = MATCHES_PER_MATCHDAY
) -> list[date]:
    """The date of each reading: the end of every complete matchday, then the latest result.

    `match_dates` holds the season's played match dates in order. A date appears once, so a
    matchday ending on the date of the latest result gives one reading.
    """
    if match_dates.is_empty():
        return []
    matchdays = tuple(range(1, match_dates.len() // matches_per_matchday + 1))
    dates = [*cutoff_dates(match_dates, matchdays, matches_per_matchday), match_dates[-1]]
    return list(dict.fromkeys(dates))


def wanted_readings(season: str, played: pl.DataFrame) -> pl.DataFrame:
    """The readings this season's results call for: season, as_of and matches_played.

    `played` holds the season's played matches; matches_played counts those on or before
    as_of, since every match on a reading's date counts as played.
    """
    dates = played["match_date"].sort()
    as_of = reading_dates(dates)
    return pl.DataFrame(
        {
            "season": [season] * len(as_of),
            "as_of": as_of,
            "matches_played": [int((dates <= day).sum()) for day in as_of],
        },
        schema={"season": pl.String, "as_of": pl.Date, "matches_played": pl.Int64},
    )


def take_reading(
    season: str,
    as_of: date,
    played: pl.DataFrame,
    remaining: pl.DataFrame,
    deductions: pl.DataFrame,
    zones: pl.DataFrame,
    n_simulations: int,
    seed: int,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Refit M1 to the results up to `as_of` and forecast the rest of the season from there.

    `played` and `remaining` hold the season's played matches and unplayed fixtures; matches
    played after `as_of` count as unplayed. Returns the attack and defence ratings and the
    zone chances. The fit enforces the diagnostics gate. With the same seed and data as the
    `fit` and `simulate` commands, the latest reading reproduces the published forecast.
    """
    so_far = played.filter(pl.col("match_date") <= as_of)
    later = pl.concat(
        [played.filter(pl.col("match_date") > as_of).select(remaining.columns), remaining]
    )
    state = build_state(season, as_of, so_far, later, deductions)
    draws, _ = m1.fit(
        len(state.clubs),
        state.played_home,
        state.played_away,
        state.played_home_goals,
        state.played_away_goals,
        m1.PRIORS,
        seed,
    )
    model = m1.PoissonRatings(draws, "m1")
    forecast = forecast_state(state, model, zones, n_simulations, np.random.default_rng(seed))
    keys = [
        pl.lit(season).alias("season"),
        pl.lit(as_of).alias("as_of"),
        pl.lit(so_far.height, dtype=pl.Int64).alias("matches_played"),
    ]
    ratings = (
        m1.summarise(draws, state.clubs)
        .filter(pl.col("parameter").is_in(["attack", "defence"]))
        .with_columns(keys)
        .select(RATING_COLUMNS)
    )
    return ratings, forecast.zones.with_columns(keys).select(ZONE_COLUMNS)


def update_history(
    wanted: pl.DataFrame,
    ratings: pl.DataFrame | None,
    zones: pl.DataFrame | None,
    take: TakeReading,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The rating and zone history for the `wanted` readings.

    `ratings` and `zones` are the stored history, or None to take every reading afresh. A
    stored reading is reused if both hold it; the rest are taken with `take`. Stored readings
    that aren't wanted, such as an earlier latest result or another season, are dropped.
    """
    if ratings is None or zones is None:
        stored = wanted.clear()
    else:
        stored = (
            ratings.select(READING_KEYS)
            .unique()
            .join(zones.select(READING_KEYS).unique(), on=READING_KEYS)
        )
    reused = wanted.join(stored, on=READING_KEYS, how="semi")
    taken = [
        take(row["as_of"])
        for row in wanted.join(stored, on=READING_KEYS, how="anti").iter_rows(named=True)
    ]
    rating_parts = [part for part, _ in taken]
    zone_parts = [part for _, part in taken]
    if ratings is not None and zones is not None:
        rating_parts.append(ratings.join(reused, on=READING_KEYS, how="semi"))
        zone_parts.append(zones.join(reused, on=READING_KEYS, how="semi"))
    empty_ratings = pl.DataFrame(schema=dict.fromkeys(RATING_COLUMNS))
    empty_zones = pl.DataFrame(schema=dict.fromkeys(ZONE_COLUMNS))
    return (
        pl.concat([part.select(RATING_COLUMNS) for part in rating_parts] or [empty_ratings]).sort(
            "as_of", "parameter", "team_id"
        ),
        pl.concat([part.select(ZONE_COLUMNS) for part in zone_parts] or [empty_zones]).sort(
            "as_of", "zone", "team_id"
        ),
    )
