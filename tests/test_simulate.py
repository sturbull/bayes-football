from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl
import pytest
from numpy.typing import NDArray

from bayes_football.simulate import (
    build_state,
    position_probabilities,
    simulate_positions,
    zone_probabilities,
)


@dataclass(frozen=True)
class FixedScore:
    """Test model: every remaining match ends with the same score."""

    home_goals: int
    away_goals: int
    name: str = "fixed"

    def outcome_probabilities(
        self, home: NDArray[np.int64], away: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        return np.tile([1.0, 0.0, 0.0], (home.size, 1))

    def sample_goals(
        self,
        home: NDArray[np.int64],
        away: NDArray[np.int64],
        n_simulations: int,
        rng: np.random.Generator,
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        shape = (n_simulations, home.size)
        return np.full(shape, self.home_goals), np.full(shape, self.away_goals)


PLAYED = pl.DataFrame(
    {
        "home_team_id": ["alpha", "beta"],
        "away_team_id": ["beta", "gamma"],
        "home_goals": [2, 1],
        "away_goals": [0, 1],
    }
)
REMAINING = pl.DataFrame({"home_team_id": ["gamma"], "away_team_id": ["alpha"]})
DEDUCTIONS = pl.DataFrame(
    {
        "season": ["2030-31", "2030-31", "2029-30"],
        "team_id": ["beta", "gamma", "alpha"],
        "points_deducted": [3, 6, 9],
        "effective_date": [date(2030, 9, 1), date(2031, 2, 1), date(2029, 9, 1)],
    }
)


def test_state_numbers_clubs_alphabetically_and_applies_deductions_in_force() -> None:
    state = build_state("2030-31", date(2030, 12, 1), PLAYED, REMAINING, DEDUCTIONS)

    assert state.clubs == ("alpha", "beta", "gamma")
    assert state.played_home.tolist() == [0, 1]
    assert state.remaining_home.tolist() == [2]
    # Gamma's deduction comes later and alpha's belongs to another season.
    assert state.deductions.tolist() == [0, 3, 0]


def test_simulated_results_are_added_to_played_ones() -> None:
    state = build_state("2030-31", date(2030, 12, 1), PLAYED, REMAINING, DEDUCTIONS)

    # Gamma beats alpha 3-0: alpha 3 points (+2 -3), beta 1 - 3 deducted, gamma 4.
    positions = simulate_positions(state, FixedScore(3, 0), 5, np.random.default_rng(0))

    assert positions.shape == (5, 3)
    assert positions[0].tolist() == [2, 3, 1]


def test_position_probabilities_count_finishing_positions() -> None:
    positions = np.array([[1, 2], [2, 1], [1, 2], [1, 2]])

    probabilities = position_probabilities(positions)

    assert probabilities.tolist() == [[0.75, 0.25], [0.25, 0.75]]


def test_zone_probabilities_add_up_the_positions_in_each_zone() -> None:
    probabilities = np.array([[0.5, 0.3, 0.2], [0.3, 0.3, 0.4], [0.2, 0.4, 0.4]])
    zones = pl.DataFrame({"first_position": [1, 1, 3], "last_position": [1, 2, 3]})

    result = zone_probabilities(probabilities, zones)

    assert result.ravel().tolist() == pytest.approx([0.5, 0.8, 0.2, 0.3, 0.6, 0.4, 0.2, 0.6, 0.4])
