import numpy as np
import pytest

from bayes_football.models.m0 import EqualStrength


def test_rates_are_average_home_and_away_goals() -> None:
    model = EqualStrength.fit(np.array([2, 1, 0, 1]), np.array([0, 1, 1, 2]))

    assert model.home_rate == pytest.approx(1.0)
    assert model.away_rate == pytest.approx(1.0)


def test_fitting_needs_played_matches() -> None:
    with pytest.raises(ValueError, match="at least one played match"):
        EqualStrength.fit(np.array([], dtype=np.int64), np.array([], dtype=np.int64))


def test_outcome_probabilities_sum_to_one_and_are_the_same_for_every_fixture() -> None:
    model = EqualStrength(home_rate=1.5, away_rate=1.1)

    probabilities = model.outcome_probabilities(np.array([0, 2, 4]), np.array([1, 3, 5]))

    assert probabilities.shape == (3, 3)
    assert probabilities.sum(axis=1) == pytest.approx([1.0, 1.0, 1.0])
    assert (probabilities == probabilities[0]).all()
    assert probabilities[0, 0] > probabilities[0, 2]


def test_equal_rates_give_equal_home_and_away_win_chances() -> None:
    # With both rates 1, P(draw) is the sum over k of (e^-1 / k!)^2 = e^-2 * I0(2) = 0.3085.
    probabilities = EqualStrength(1.0, 1.0).outcome_probabilities(np.array([0]), np.array([1]))
    home, draw, away = probabilities[0]

    assert home == pytest.approx(away)
    assert draw == pytest.approx(0.30851, abs=1e-5)


def test_sampled_goals_average_the_rates() -> None:
    model = EqualStrength(home_rate=1.5, away_rate=1.1)

    home_goals, away_goals = model.sample_goals(
        np.array([0, 1]), np.array([1, 0]), 20_000, np.random.default_rng(0)
    )

    assert home_goals.shape == away_goals.shape == (20_000, 2)
    assert home_goals.mean() == pytest.approx(1.5, abs=0.03)
    assert away_goals.mean() == pytest.approx(1.1, abs=0.03)
