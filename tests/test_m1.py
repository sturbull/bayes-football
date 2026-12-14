"""Tests for M1's data preparation and draws (no Stan sampling)."""

import math

import numpy as np
import pytest

from bayes_football.models import m1
from bayes_football.models.m1 import (
    Diagnostics,
    DiagnosticsError,
    Draws,
    PoissonRatings,
    Priors,
    stan_data,
    summarise,
)
from bayes_football.models.poisson import outcome_probabilities as poisson_outcomes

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


def _draws() -> Draws:
    """Two draws of a 2-club model."""
    return Draws(
        intercept=np.array([0.1, 0.3]),
        home=np.array([0.2, 0.2]),
        attack=np.array([[0.5, -0.5], [0.3, -0.3]]),
        defence=np.array([[-0.1, 0.1], [0.1, -0.1]]),
    )


def test_summarise_has_one_row_per_parameter() -> None:
    table = summarise(_draws(), ("club-a", "club-b"))
    assert table["parameter"].to_list() == [
        "intercept",
        "home",
        "attack",
        "attack",
        "defence",
        "defence",
    ]
    assert table["team_id"].to_list() == [None, None, "club-a", "club-b", "club-a", "club-b"]
    assert table["mean"].to_list() == pytest.approx([0.2, 0.2, 0.4, -0.4, 0.0, 0.0])
    assert table["q05"][0] < table["q50"][0] < table["q95"][0]


def test_draws_frame_round_trips_at_float32_precision() -> None:
    frame = m1.draws_frame(_draws(), ("club-a", "club-b"))
    assert frame.columns == [
        "intercept",
        "home",
        "attack:club-a",
        "attack:club-b",
        "defence:club-a",
        "defence:club-b",
    ]
    draws, clubs = m1.draws_from_frame(frame)
    assert clubs == ("club-a", "club-b")
    for name in ("intercept", "home", "attack", "defence"):
        np.testing.assert_allclose(getattr(draws, name), getattr(_draws(), name), rtol=1e-7)


@pytest.mark.parametrize("passed", [True, False])
def test_fit_enforces_the_diagnostics_gate(monkeypatch: pytest.MonkeyPatch, passed: bool) -> None:
    diagnostics = Diagnostics(1.001 if passed else 1.05, 5000, 5000, 0)
    monkeypatch.setattr(m1, "sample", lambda data, **settings: (_draws(), None))
    monkeypatch.setattr(m1, "diagnose", lambda fit: diagnostics)
    empty = np.zeros(0, dtype=np.int64)
    if passed:
        draws, checks = m1.fit(2, empty, empty, empty, empty, PRIORS, seed=1)
        assert checks == diagnostics
        assert draws.n_draws == 2
    else:
        with pytest.raises(DiagnosticsError, match="diagnostics gate"):
            m1.fit(2, empty, empty, empty, empty, PRIORS, seed=1)


def test_poisson_ratings_average_outcomes_over_draws() -> None:
    # Draw 1 makes club 0 much stronger, draw 2 makes the clubs equal.
    draws = Draws(
        intercept=np.zeros(2),
        home=np.zeros(2),
        attack=np.array([[1.0, -1.0], [0.0, 0.0]]),
        defence=np.zeros((2, 2)),
    )
    model = PoissonRatings(draws, "m1_test")
    home, away = np.array([0]), np.array([1])
    strong = poisson_outcomes(np.array(np.e), np.array(1 / np.e))
    equal = poisson_outcomes(np.array(1.0), np.array(1.0))
    assert model.outcome_probabilities(home, away)[0] == pytest.approx((strong + equal) / 2)


def test_poisson_ratings_simulate_season_s_from_draw_s() -> None:
    # Draw 0 scores almost nothing and draw 1 scores a lot, so the rows show which was used.
    draws = Draws(np.array([-20.0, 3.0]), np.zeros(2), np.zeros((2, 2)), np.zeros((2, 2)))
    model = PoissonRatings(draws, "m1_test")
    home_goals, away_goals = model.sample_goals(
        np.array([0, 1]), np.array([1, 0]), 4, np.random.default_rng(0)
    )
    assert home_goals.shape == (4, 2)
    assert (home_goals[[0, 2]] == 0).all()
    assert (home_goals[[1, 3]] > 5).all()
    assert (away_goals[[0, 2]] == 0).all()
    assert (away_goals[[1, 3]] > 5).all()


def test_every_keeps_every_nth_draw() -> None:
    draws = Draws(np.arange(6.0), np.arange(6.0), np.arange(12.0).reshape(6, 2), np.zeros((6, 2)))
    thinned = draws.every(2)
    assert thinned.intercept.tolist() == [0.0, 2.0, 4.0]
    assert thinned.attack.tolist() == [[0.0, 1.0], [4.0, 5.0], [8.0, 9.0]]
    assert thinned.n_draws == 3


def test_scoring_rate_prior_matches_the_attack_priors_spread() -> None:
    priors = m1.Priors(0.0, 0.5, 0.2, 0.2, 0.25, 0.25)
    shape, rate = m1.scoring_rate_prior(1.3, priors)
    # Mean at the league rate; coefficient of variation 1/sqrt(shape) equals the lognormal's.
    assert shape / rate == pytest.approx(1.3)
    assert 1 / math.sqrt(shape) == pytest.approx(math.sqrt(math.exp(0.25**2) - 1))
    # A spread of 0.25 on the log scale is worth about 12 games at 1.3 goals a game.
    assert rate == pytest.approx(11.93, abs=0.01)
