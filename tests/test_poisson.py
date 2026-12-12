"""Tests for Poisson outcome probabilities."""

import numpy as np
import pytest

from bayes_football.models.poisson import outcome_probabilities


def test_outcomes_sum_to_one_and_keep_the_input_shape() -> None:
    rates = np.random.default_rng(0).uniform(0.2, 3.0, size=(5, 7))
    probabilities = outcome_probabilities(rates, rates[::-1])
    assert probabilities.shape == (5, 7, 3)
    assert probabilities.sum(axis=-1) == pytest.approx(np.ones((5, 7)))


def test_equal_rates_give_equal_win_chances() -> None:
    home, draw, away = outcome_probabilities(np.array(1.3), np.array(1.3))
    assert home == pytest.approx(away)
    assert draw == pytest.approx(np.exp(-2.6) * np.i0(2 * 1.3))


def test_a_side_that_cannot_score_never_wins() -> None:
    home, draw, away = outcome_probabilities(np.array(1e-12), np.array(1.0))
    assert home == pytest.approx(0.0, abs=1e-9)
    assert draw == pytest.approx(np.exp(-1.0))
    assert away == pytest.approx(1 - np.exp(-1.0))
