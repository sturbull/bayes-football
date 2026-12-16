"""Forecast a season's final table and shape the results for `outputs/`."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl
from numpy.typing import NDArray

from bayes_football.models import MatchModel, m1, m2
from bayes_football.models.m0 import EqualStrength
from bayes_football.simulate import (
    SeasonState,
    build_state,
    position_probabilities,
    simulate_positions,
    zone_probabilities,
)

# Fits a model to a season state (the matches played so far), given a seed for any sampling.
ModelFitter = Callable[[SeasonState, int], MatchModel]


def fit_m0(state: SeasonState, seed: int) -> MatchModel:
    """M0 fitted to the matches played so far (it needs no seed)."""
    return EqualStrength.fit(state.played_home_goals, state.played_away_goals)


def m1_fitter(name: str, priors: m1.Priors) -> ModelFitter:
    """A fitter for M1 with these priors; each fit must pass the diagnostics gate."""

    def fit(state: SeasonState, seed: int) -> MatchModel:
        draws, _ = m1.fit(
            len(state.clubs),
            state.played_home,
            state.played_away,
            state.played_home_goals,
            state.played_away_goals,
            priors,
            seed,
        )
        return m1.PoissonRatings(draws, name)

    return fit


def m2_fitter(name: str, priors: m2.Priors) -> ModelFitter:
    """A fitter for M2 with these priors; each fit must pass the diagnostics gate. M2's
    draws forecast exactly as M1's do."""

    def fit(state: SeasonState, seed: int) -> MatchModel:
        draws, _, _ = m2.fit(
            len(state.clubs),
            state.played_home,
            state.played_away,
            state.played_home_goals,
            state.played_away_goals,
            priors,
            seed,
        )
        return m1.PoissonRatings(draws, name)

    return fit


# The models forecasting the current season.
LIVE_MODELS: tuple[ModelFitter, ...] = (
    fit_m0,
    m1_fitter("m1", m1.PRIORS),
    m2_fitter("m2", m2.PRIORS),
)


@dataclass(frozen=True)
class Forecast:
    """A season forecast: the position probability matrix and the same as long tables.

    `probabilities` has one row per club (in `SeasonState.clubs` order) and one column per
    position. `positions` and `zones` are long tables labelled with model, season and as_of.
    """

    probabilities: NDArray[np.float64]
    positions: pl.DataFrame
    zones: pl.DataFrame


def position_frame(clubs: tuple[str, ...], probabilities: NDArray[np.float64]) -> pl.DataFrame:
    """One row per club and position: team_id, position, probability."""
    n_clubs = len(clubs)
    return pl.DataFrame(
        {
            "team_id": np.repeat(clubs, n_clubs),
            "position": np.tile(np.arange(1, n_clubs + 1), n_clubs),
            "probability": probabilities.ravel(),
        }
    )


def zone_frame(
    clubs: tuple[str, ...], zones: pl.DataFrame, probabilities: NDArray[np.float64]
) -> pl.DataFrame:
    """One row per club and zone: team_id, zone, zone_label, probability."""
    n_zones = zones.height
    return pl.DataFrame(
        {
            "team_id": np.repeat(clubs, n_zones),
            "zone": np.tile(zones["zone"].to_numpy(), len(clubs)),
            "zone_label": np.tile(zones["zone_label"].to_numpy(), len(clubs)),
            "probability": zone_probabilities(probabilities, zones).ravel(),
        }
    )


def forecast_state(
    state: SeasonState,
    model: MatchModel,
    zones: pl.DataFrame,
    n_simulations: int,
    rng: np.random.Generator,
) -> Forecast:
    """Simulate the rest of the season with `model` and summarise the finishing positions.

    `zones` holds this season's rows from the `season_zones` seed.
    """
    probabilities = position_probabilities(simulate_positions(state, model, n_simulations, rng))
    labels = [
        pl.lit(model.name).alias("model"),
        pl.lit(state.season).alias("season"),
        pl.lit(state.as_of).alias("as_of"),
    ]
    return Forecast(
        probabilities=probabilities,
        positions=position_frame(state.clubs, probabilities).with_columns(labels),
        zones=zone_frame(state.clubs, zones, probabilities).with_columns(labels),
    )


def current_state(
    season: str, matches: pl.DataFrame, fixtures: pl.DataFrame, deductions: pl.DataFrame
) -> SeasonState:
    """`season` as it stands after its last played match."""
    played = matches.filter(pl.col("season") == season)
    as_of = played["match_date"].max()
    if not isinstance(as_of, date):
        raise ValueError(f"No matches played in {season} yet, so there is nothing to fit")
    return build_state(
        season, as_of, played, fixtures.filter(pl.col("season") == season), deductions
    )


def current_forecast(
    state: SeasonState,
    fitter: ModelFitter,
    zones: pl.DataFrame,
    n_simulations: int,
    seed: int,
) -> Forecast:
    """Fit a model to the season so far and forecast the final table.

    The forecast is dated to the last played match, and the fit and simulations use a fixed
    seed, so rerunning it on the same data gives the same output.
    """
    return forecast_state(
        state,
        fitter(state, seed),
        zones.filter(pl.col("season") == state.season),
        n_simulations,
        np.random.default_rng(seed),
    )
