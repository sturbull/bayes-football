"""Tests for M1's data preparation and draws (no Stan sampling)."""

import numpy as np
import pytest

from bayes_football.models.m1 import Draws, Priors, stan_data

PRIORS = Priors(0.1, 0.2, 0.3, 0.4, 0.5, 0.6)


def test_stan_data_uses_one_based_clubs_and_includes_priors() -> None:
    home = np.array([0, 2], dtype=np.int64)
    away = np.array([1, 0], dtype=np.int64)
    goals = np.array([3, 1], dtype=np.int64)
    data = stan_data(3, home, away, goals, goals[::-1], PRIORS)
    assert data["N_clubs"] == 3
    assert data["N_matches"] == 2
    assert data["home_club"] == [1, 3]
    assert data["away_club"] == [2, 1]
    assert data["home_goals"] == [3, 1]
    assert data["away_goals"] == [1, 3]
    assert data["attack_scale"] == 0.5
    assert data["defence_scale"] == 0.6


def test_stan_data_accepts_no_matches() -> None:
    empty = np.zeros(0, dtype=np.int64)
    data = stan_data(4, empty, empty, empty, empty, PRIORS)
    assert data["N_matches"] == 0
    assert data["home_club"] == []


def test_log_rates_combine_intercept_home_attack_and_defence() -> None:
    draws = Draws(
        intercept=np.array([0.1, 0.2]),
        home=np.array([0.3, 0.0]),
        attack=np.array([[0.5, -0.5], [0.0, 0.0]]),
        defence=np.array([[0.2, -0.2], [0.1, -0.1]]),
    )
    home_rate, away_rate = draws.log_rates(np.array([0]), np.array([1]))
    # Draw 1: home side 0.1 + 0.3 + 0.5 - (-0.2); away side 0.1 + (-0.5) - 0.2.
    assert home_rate[:, 0] == pytest.approx([1.1, 0.3])
    assert away_rate[:, 0] == pytest.approx([-0.6, 0.1])
    assert draws.n_draws == 2
