import math

import numpy as np
import pytest

from bayes_football.scoring import (
    brier_score,
    calibration_table,
    log_loss,
    ranked_probability_score,
)


def test_rps_is_zero_for_a_certain_correct_forecast_and_one_for_the_furthest_miss() -> None:
    certain_home = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])

    scores = ranked_probability_score(certain_home, np.array([0, 2]))

    assert scores.tolist() == [0.0, 1.0]


def test_rps_charges_less_for_a_near_miss() -> None:
    # All probability on a home win: a draw is one step away, an away win two.
    certain_home = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])

    draw, away = ranked_probability_score(certain_home, np.array([1, 2]))

    assert draw == pytest.approx(0.5)
    assert away == pytest.approx(1.0)


def test_rps_of_a_mixed_forecast() -> None:
    # Cumulative forecast (0.5, 0.8) against a draw (0, 1): (0.25 + 0.04) / 2.
    score = ranked_probability_score(np.array([[0.5, 0.3, 0.2]]), np.array([1]))

    assert score[0] == pytest.approx(0.145)


def test_log_loss_uses_the_probability_of_what_happened() -> None:
    forecast = np.array([[0.5, 0.3, 0.2]])

    assert log_loss(forecast, np.array([2]))[0] == pytest.approx(-math.log(0.2))


def test_brier_score_is_the_squared_gap() -> None:
    scores = brier_score(np.array([0.7, 0.7]), np.array([True, False]))

    assert scores == pytest.approx([0.09, 0.49])


def test_calibration_table_groups_forecasts_into_bins() -> None:
    probability = np.array([0.05, 0.15, 0.12, 0.95, 1.0])
    occurred = np.array([False, True, False, True, True])

    table = calibration_table(probability, occurred, n_bins=10)

    assert table["bin_lower"].to_list() == pytest.approx([0.0, 0.1, 0.9])
    assert table["n"].to_list() == [1, 2, 2]
    assert table["mean_forecast"].to_list() == pytest.approx([0.05, 0.135, 0.975])
    assert table["observed_rate"].to_list() == pytest.approx([0.0, 0.5, 1.0])
