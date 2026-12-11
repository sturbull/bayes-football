"""Simulate the rest of a season many times and turn the finishing positions into probabilities.

Each simulation draws a score for every remaining fixture from a match model, adds those
results to the ones already played, applies points deductions and ranks the clubs with the
EFL's rules. A club's probability of finishing in a position is the share of simulations in
which it finished there.
"""

from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl
from numpy.typing import NDArray

from bayes_football.models import MatchModel
from bayes_football.table import IntArray, SeasonResults, finishing_positions

DEFAULT_SIMULATIONS = 10_000
DEFAULT_SEED = 2026


@dataclass(frozen=True)
class SeasonState:
    """A season as it stood on one date: results so far, fixtures to come, deductions in force.

    Clubs are numbered by their position in `clubs` (sorted team_ids) throughout.
    """

    season: str
    as_of: date
    clubs: tuple[str, ...]
    played_home: IntArray
    played_away: IntArray
    played_home_goals: IntArray
    played_away_goals: IntArray
    remaining_home: IntArray
    remaining_away: IntArray
    deductions: IntArray


def build_state(
    season: str,
    as_of: date,
    played: pl.DataFrame,
    remaining: pl.DataFrame,
    deductions: pl.DataFrame,
) -> SeasonState:
    """Assemble a `SeasonState` from one season's played and remaining matches.

    `played` needs home_team_id, away_team_id, home_goals and away_goals; `remaining` needs
    home_team_id and away_team_id. Only deductions for this season that took effect on or
    before `as_of` are applied, so a backtest doesn't use a deduction nobody knew about yet.
    """
    clubs = tuple(
        sorted(
            set(played["home_team_id"])
            | set(played["away_team_id"])
            | set(remaining["home_team_id"])
            | set(remaining["away_team_id"])
        )
    )
    index = {club: i for i, club in enumerate(clubs)}

    def indices(column: pl.Series) -> IntArray:
        return np.array([index[club] for club in column], dtype=np.int64)

    in_force = deductions.filter((pl.col("season") == season) & (pl.col("effective_date") <= as_of))
    deducted = np.zeros(len(clubs), dtype=np.int64)
    for club, points in in_force.select("team_id", "points_deducted").iter_rows():
        deducted[index[club]] += points

    return SeasonState(
        season=season,
        as_of=as_of,
        clubs=clubs,
        played_home=indices(played["home_team_id"]),
        played_away=indices(played["away_team_id"]),
        played_home_goals=played["home_goals"].to_numpy().astype(np.int64),
        played_away_goals=played["away_goals"].to_numpy().astype(np.int64),
        remaining_home=indices(remaining["home_team_id"]),
        remaining_away=indices(remaining["away_team_id"]),
        deductions=deducted,
    )


def simulate_positions(
    state: SeasonState, model: MatchModel, n_simulations: int, rng: np.random.Generator
) -> IntArray:
    """Each club's finishing position in each simulated season (shape: simulations x clubs)."""
    home_goals, away_goals = model.sample_goals(
        state.remaining_home, state.remaining_away, n_simulations, rng
    )
    shape = (n_simulations, state.played_home.size)
    results = SeasonResults(
        n_clubs=len(state.clubs),
        home=np.concatenate((state.played_home, state.remaining_home)),
        away=np.concatenate((state.played_away, state.remaining_away)),
        home_goals=np.concatenate(
            (np.broadcast_to(state.played_home_goals, shape), home_goals), axis=1
        ),
        away_goals=np.concatenate(
            (np.broadcast_to(state.played_away_goals, shape), away_goals), axis=1
        ),
    )
    return finishing_positions(results, state.deductions, rng)


def position_probabilities(positions: IntArray) -> NDArray[np.float64]:
    """Share of simulations each club finished in each position (shape: clubs x positions)."""
    n_simulations, n_clubs = positions.shape
    counts = np.zeros((n_clubs, n_clubs))
    for club in range(n_clubs):
        counts[club] = np.bincount(positions[:, club] - 1, minlength=n_clubs)
    probabilities: NDArray[np.float64] = counts / n_simulations
    return probabilities


def zone_probabilities(
    probabilities: NDArray[np.float64], zones: pl.DataFrame
) -> NDArray[np.float64]:
    """Each club's probability of finishing in each zone (shape: clubs x zones).

    `zones` holds one season's rows from the `season_zones` seed, with first_position and
    last_position. A zone's probability is the sum over the positions it covers.
    """
    columns = [
        probabilities[:, first - 1 : last].sum(axis=1)
        for first, last in zones.select("first_position", "last_position").iter_rows()
    ]
    stacked: NDArray[np.float64] = np.column_stack(columns).astype(np.float64)
    return stacked
