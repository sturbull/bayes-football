"""The models as they stood after each matchday of the current season, and how they've scored.

The club pages chart how each club's ratings and zone chances have moved, and the model log
scores the models' match forecasts as the season goes. A reading refits M0, M1 and M2 to
the results up to a date, simulates the rest of the season from there with M1, and records
each model's chances for every match two clubs could still play. Readings are taken after every
matchday, defined as in the backtest by match count (the date of the season's 12th, 24th, ...
match), and after the latest result.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields
from datetime import date

import numpy as np
import polars as pl

from bayes_football.backtest import MATCHES_PER_MATCHDAY, ODDS_MODEL, cutoff_dates, outcome_index
from bayes_football.forecast import fit_m0, forecast_state, m2_fitter
from bayes_football.models import OUTCOMES, MatchModel, m1, m2
from bayes_football.scoring import log_loss, ranked_probability_score
from bayes_football.simulate import SeasonState, build_state

# The columns that identify a reading. A stored reading is reused only if all of them match,
# so a reading taken before more matches were played on its date is taken again.
READING_KEYS = ["season", "as_of", "matches_played"]
RATING_COLUMNS = [*READING_KEYS, "team_id", "parameter", "mean", "q05", "q95"]
ZONE_COLUMNS = [*READING_KEYS, "team_id", "zone", "probability"]
MATCH_COLUMNS = [
    *READING_KEYS,
    "model",
    "home_team_id",
    "away_team_id",
    "p_home",
    "p_draw",
    "p_away",
]
LIVE_COLUMNS = [
    "season",
    "match_id",
    "match_date",
    "forecast_as_of",
    "model",
    "p_home",
    "p_draw",
    "p_away",
    "outcome",
    "rps",
    "log_loss",
]


@dataclass(frozen=True)
class History:
    """Readings after each matchday, as long tables keyed by READING_KEYS.

    - ratings: M1's attack and defence ratings per club (RATING_COLUMNS).
    - zones: M1's zone chances per club (ZONE_COLUMNS).
    - matches: each model's home win, draw and away win chances for every ordered pair of
      clubs (MATCH_COLUMNS), so any match played after the reading can be scored, whenever
      it ends up being played.
    """

    ratings: pl.DataFrame
    zones: pl.DataFrame
    matches: pl.DataFrame


HISTORY_COLUMNS = {"ratings": RATING_COLUMNS, "zones": ZONE_COLUMNS, "matches": MATCH_COLUMNS}
HISTORY_ORDER = {
    "ratings": ["as_of", "parameter", "team_id"],
    "zones": ["as_of", "zone", "team_id"],
    "matches": ["as_of", "model", "home_team_id", "away_team_id"],
}
# Where `history` writes each table in outputs/latest/, and the scored match forecasts.
HISTORY_FILES = {
    "ratings": "m1_rating_history.parquet",
    "zones": "m1_zone_history.parquet",
    "matches": "match_chance_history.parquet",
}
LIVE_FILE = "live_match_forecasts.parquet"
# The models whose match chances each reading records, for the model log's live scores.
CHANCE_MODELS = ("m0", "m1", "m2")

# Takes the reading for a date.
TakeReading = Callable[[date], History]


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
) -> History:
    """Refit M0, M1 and M2 to the results up to `as_of` and forecast the rest of the season
    with M1, the headline model.

    `played` and `remaining` hold the season's played matches and unplayed fixtures; matches
    played after `as_of` count as unplayed. The M1 and M2 fits enforce the diagnostics gate.
    With the same seed and data as the `fit` and `simulate` commands, the latest reading
    reproduces the published forecast.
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
    chances = pl.concat(
        pair_chances(state, model).with_columns(keys)
        for model in (fit_m0(state, seed), model, m2_fitter("m2", m2.PRIORS)(state, seed))
    )
    return History(
        ratings=ratings,
        zones=forecast.zones.with_columns(keys).select(ZONE_COLUMNS),
        matches=chances.select(MATCH_COLUMNS),
    )


def pair_chances(state: SeasonState, model: MatchModel) -> pl.DataFrame:
    """A model's home win, draw and away win chances for every ordered pair of clubs."""
    n_clubs = len(state.clubs)
    home, away = (index.ravel() for index in np.indices((n_clubs, n_clubs)))
    pairs = home != away
    home, away = home[pairs], away[pairs]
    chances = model.outcome_probabilities(home, away)
    clubs = np.array(state.clubs)
    return pl.DataFrame(
        {
            "model": model.name,
            "home_team_id": clubs[home],
            "away_team_id": clubs[away],
            "p_home": chances[:, 0],
            "p_draw": chances[:, 1],
            "p_away": chances[:, 2],
        }
    )


def update_history(
    wanted: pl.DataFrame,
    stored: History | None,
    take: TakeReading,
    models: Sequence[str] = CHANCE_MODELS,
) -> History:
    """The history for the `wanted` readings.

    `stored` is the stored history, or None to take every reading afresh. A stored reading is
    reused if every table holds it and its match chances cover each of `models`, so adding a
    model retakes the readings without it; the rest are taken with `take`. Stored readings
    that aren't wanted, such as an earlier latest result or another season, are dropped.
    """
    names = [field.name for field in fields(History)]
    held = wanted.clear()
    if stored is not None:
        held = wanted.select(READING_KEYS)
        for name in names:
            held = held.join(getattr(stored, name), on=READING_KEYS, how="semi")
        for model in models:
            held = held.join(stored.matches.filter(model=model), on=READING_KEYS, how="semi")
    taken = [
        take(row["as_of"])
        for row in wanted.join(held, on=READING_KEYS, how="anti").iter_rows(named=True)
    ]
    tables = {}
    for name in names:
        columns = HISTORY_COLUMNS[name]
        parts = [getattr(reading, name).select(columns) for reading in taken]
        if stored is not None:
            parts.append(getattr(stored, name).join(held, on=READING_KEYS, how="semi"))
        tables[name] = pl.concat(
            [part.select(columns) for part in parts]
            or [pl.DataFrame(schema=dict.fromkeys(columns))]
        ).sort(HISTORY_ORDER[name])
    return History(**tables)


def live_match_forecasts(
    chances: pl.DataFrame, played: pl.DataFrame, odds: pl.DataFrame
) -> pl.DataFrame:
    """Score each model's forecast of every match played since the first reading.

    `chances` is a history's matches table for one season, `played` that season's played
    matches and `odds` the closing odds. A match is forecast from the latest reading before
    its date, so the forecast uses only results the model could have seen beforehand. Matches
    without closing odds are left out, so every model is scored on the same matches. Returns
    one row per match and model (LIVE_COLUMNS), with the closing odds as model ODDS_MODEL.
    """
    readings = chances.select("as_of").unique().sort("as_of")
    matches = (
        played.join(odds, on="match_id")
        .sort("match_date")
        .join_asof(
            readings.rename({"as_of": "forecast_as_of"}),
            left_on="match_date",
            right_on="forecast_as_of",
            strategy="backward",
            allow_exact_matches=False,
        )
        .drop_nulls("forecast_as_of")
    )
    model_rows = matches.join(
        chances.rename({"as_of": "forecast_as_of"}),
        on=["forecast_as_of", "home_team_id", "away_team_id"],
    )
    odds_rows = matches.with_columns(
        pl.lit(ODDS_MODEL).alias("model"),
        pl.col("closing_prob_home").alias("p_home"),
        pl.col("closing_prob_draw").alias("p_draw"),
        pl.col("closing_prob_away").alias("p_away"),
    )
    columns = [
        "season",
        "match_id",
        "match_date",
        "forecast_as_of",
        "model",
        "p_home",
        "p_draw",
        "p_away",
        "home_goals",
        "away_goals",
    ]
    rows = pl.concat([model_rows.select(columns), odds_rows.select(columns)]).sort(
        "match_date", "match_id", "model"
    )
    probabilities = rows.select("p_home", "p_draw", "p_away").to_numpy()
    outcomes = outcome_index(
        rows["home_goals"].to_numpy().astype(np.int64),
        rows["away_goals"].to_numpy().astype(np.int64),
    )
    return rows.with_columns(
        pl.Series("outcome", np.array(OUTCOMES)[outcomes]),
        pl.Series("rps", ranked_probability_score(probabilities, outcomes)),
        pl.Series("log_loss", log_loss(probabilities, outcomes)),
    ).select(LIVE_COLUMNS)
