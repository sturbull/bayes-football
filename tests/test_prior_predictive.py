"""Tests for the prior predictive check, on synthetic leagues."""

import itertools

import numpy as np
import polars as pl
import pytest

from bayes_football.models.m1 import Draws
from bayes_football.prior_predictive import (
    METRICS,
    N_CLUBS,
    compare,
    real_seasons,
    round_robin,
    season_metrics,
    simulate_seasons,
)
from bayes_football.table import SeasonResults


def test_round_robin_has_every_ordered_pair_once() -> None:
    home, away = round_robin(4)
    pairs = list(zip(home.tolist(), away.tolist(), strict=True))
    assert len(pairs) == 12
    assert set(pairs) == set(itertools.permutations(range(4), 2))


def test_season_metrics_on_a_known_season() -> None:
    # Three clubs, six matches. Club 0 wins all four of its matches 2-0; the two matches
    # between clubs 1 and 2 are 1-1 and 5-0.
    home, away = round_robin(3)
    scores = {(0, 1): (2, 0), (0, 2): (2, 0), (1, 0): (0, 2), (1, 2): (1, 1), (2, 0): (0, 2)}
    scores[(2, 1)] = (5, 0)
    home_goals = np.array([[scores[(h, a)][0] for h, a in zip(home, away, strict=True)]])
    away_goals = np.array([[scores[(h, a)][1] for h, a in zip(home, away, strict=True)]])
    metrics = season_metrics(SeasonResults(3, home, away, home_goals, away_goals))
    assert metrics["goals_per_match"][0] == pytest.approx(15 / 6)
    assert metrics["home_win"][0] == pytest.approx(3 / 6)
    assert metrics["draw"][0] == pytest.approx(1 / 6)
    assert metrics["home_away_goal_ratio"][0] == pytest.approx(10 / 5)
    assert metrics["share_side_5plus"][0] == pytest.approx(1 / 6)
    assert metrics["share_10plus"][0] == 0
    assert metrics["max_side_goals"][0] == 5
    assert metrics["top_points"][0] == 12
    # Club 1: a draw and a 5-0 defeat; club 2: the same draw and the 5-0 win.
    assert metrics["bottom_points"][0] == 1
    assert metrics["best_attack"][0] == pytest.approx(8 / 4)
    assert metrics["worst_attack"][0] == pytest.approx(1 / 4)


def test_share_10plus_counts_both_sides_goals() -> None:
    home, away = round_robin(2)
    results = SeasonResults(2, home, away, np.array([[6, 9]]), np.array([[4, 0]]))
    # 6-4 has ten goals; 9-0 has nine.
    assert season_metrics(results)["share_10plus"][0] == pytest.approx(1 / 2)


def test_simulate_seasons_follows_the_rates() -> None:
    # Two clubs with strong opposite ratings: club 0 scores about e^1 per match, club 1 about
    # e^-1, whichever side is at home (no home advantage).
    n = 4000
    draws = Draws(
        intercept=np.zeros(n),
        home=np.zeros(n),
        attack=np.tile([0.5, -0.5], (n, 1)),
        defence=np.tile([0.5, -0.5], (n, 1)),
    )
    results = simulate_seasons(draws, np.random.default_rng(0))
    assert results.home_goals.shape == (n, 2)
    club0_home = results.home == 0
    assert results.home_goals[:, club0_home].mean() == pytest.approx(np.e, rel=0.05)
    assert results.away_goals[:, club0_home].mean() == pytest.approx(1 / np.e, rel=0.05)


def test_real_seasons_place_matches_by_club_pair() -> None:
    clubs = [f"club-{i:02d}" for i in range(N_CLUBS)]
    rows = [
        {"season": "2030-31", "home_team_id": clubs[h], "away_team_id": clubs[a]}
        | {"home_goals": h, "away_goals": a}
        for h, a in itertools.permutations(range(N_CLUBS), 2)
    ]
    played = pl.DataFrame(rows[::-1])
    results = real_seasons(played, ("2030-31",))
    # Each match lands in its pair's slot, so goals equal the club indices.
    assert results.home_goals[0].tolist() == results.home.tolist()
    assert results.away_goals[0].tolist() == results.away.tolist()


def test_real_seasons_rejects_an_incomplete_season() -> None:
    played = pl.DataFrame(
        {"season": ["2030-31"], "home_team_id": ["a"], "away_team_id": ["b"]}
        | {"home_goals": [1], "away_goals": [0]}
    )
    with pytest.raises(ValueError, match="not a complete"):
        real_seasons(played, ("2030-31",))


def test_compare_has_one_row_per_metric_and_one_column_per_prior() -> None:
    values = {metric: np.array([1.0, 2.0, 3.0]) for metric in METRICS}
    table = compare({"a": values, "b": values}, values)
    assert table.columns == ["metric", "real seasons", "a", "b"]
    assert table.height == len(METRICS)
    assert table["real seasons"][0] == "1 to 3"
    assert table["a"][0] == "2 [1.1, 2.9]"
