"""Tests for M1's posterior predictive checks, on synthetic matches."""

from datetime import date

import numpy as np
import pytest

from bayes_football.models.m1 import Draws
from bayes_football.posterior_predictive import (
    Replicates,
    check,
    club_rows,
    dispersion,
    match_rows,
    outcome_rows,
    percentile,
    replicate,
    scoreline_rows,
)
from bayes_football.simulate import SeasonState


def _ints(values: list[int] | list[list[int]]) -> np.ndarray:
    return np.array(values, dtype=np.int64)


def _state() -> SeasonState:
    """Three clubs, three matches: 0 beat 1 2-0, 1 drew with 2 1-1, 2 beat 0 3-1."""
    empty = _ints([])
    return SeasonState(
        season="2030-31",
        as_of=date(2030, 9, 1),
        clubs=("a", "b", "c"),
        played_home=_ints([0, 1, 2]),
        played_away=_ints([1, 2, 0]),
        played_home_goals=_ints([2, 1, 3]),
        played_away_goals=_ints([0, 1, 1]),
        remaining_home=empty,
        remaining_away=empty,
        deductions=_ints([0, 0, 0]),
    )


def test_percentile_counts_ties_as_half() -> None:
    replicated = np.array([1.0, 2.0, 2.0, 3.0])
    assert percentile(2.0, replicated) == pytest.approx(0.5)
    assert percentile(0.0, replicated) == 0.0
    assert percentile(5.0, replicated) == 1.0
    # Per-draw real values are compared with the replicate from the same draw: here the
    # replicate is below, above, below and tied, so 2/4 + half of 1/4.
    assert percentile(np.array([2.0, 1.0, 3.0, 3.0]), replicated) == pytest.approx(0.625)


def test_scoreline_rows_count_each_scoreline_and_big_wins() -> None:
    real_home, real_away = _ints([1, 1, 0, 5]), _ints([1, 1, 0, 0])
    rep_home, rep_away = _ints([[1, 0, 0, 0], [4, 1, 2, 0]]), _ints([[1, 0, 0, 4], [0, 1, 2, 0]])
    rows = {
        row["statistic"]: row for row in scoreline_rows(real_home, real_away, rep_home, rep_away)
    }
    assert len(rows) == 17
    assert rows["1-1"]["observed"] == 2
    assert rows["0-0"]["observed"] == 1
    assert rows["4+"]["observed"] == 1
    # Replicates: 0-0 twice in the first, once in the second.
    assert rows["0-0"]["replicated_median"] == pytest.approx(1.5)


def test_outcome_rows_count_home_wins_draws_and_away_wins() -> None:
    rows = outcome_rows(_ints([2, 1, 0]), _ints([0, 1, 3]), _ints([[1, 1, 1]]), _ints([[0, 0, 0]]))
    assert [row["statistic"] for row in rows] == ["home_wins", "draws", "away_wins"]
    assert [row["observed"] for row in rows] == [1, 1, 1]
    assert [row["replicated_median"] for row in rows] == [3, 0, 0]


def test_dispersion_is_about_one_for_poisson_goals() -> None:
    rate = np.full((1, 200_000), 1.4)
    goals = np.random.default_rng(0).poisson(rate)
    assert dispersion(goals, rate)[0] == pytest.approx(1.0, abs=0.02)
    # Goals that never vary from the rate have no dispersion.
    assert dispersion(np.full((1, 10), 2.0), np.full((1, 10), 2.0))[0] == 0.0


def test_club_rows_compare_each_clubs_real_totals() -> None:
    state = _state()
    # One replicate identical to the real results, one where every match is 0-0.
    rep_home = np.vstack([state.played_home_goals, np.zeros(3, dtype=np.int64)])
    rep_away = np.vstack([state.played_away_goals, np.zeros(3, dtype=np.int64)])
    rows = club_rows(state, rep_home, rep_away)
    points = {row["team_id"]: row for row in rows if row["statistic"] == "points"}
    # Real points: a 3 (won 2-0, lost 3-1), b 1, c 4.
    assert [points[club]["observed"] for club in "abc"] == [3, 1, 4]
    assert points["c"]["replicated_q95"] == pytest.approx(4 - 0.05 * 2)
    assert len(rows) == 9


def test_check_has_a_row_for_every_statistic() -> None:
    n = 50
    draws = Draws(np.zeros(n), np.full(n, 0.2), np.zeros((n, 3)), np.zeros((n, 3)))
    table = check(draws, _state(), np.random.default_rng(1))
    assert table.height == 17 + 3 + 2 + 9
    assert set(table["group"]) == {"scoreline", "outcome", "dispersion", "club"}
    assert table["percentile"].is_between(0, 1).all()


def test_replicates_concat_joins_matches_and_pairs_draws() -> None:
    first = Replicates(
        _ints([1]),
        _ints([0]),
        np.ones((2, 1)),
        np.ones((2, 1)),
        _ints([[1], [2]]),
        _ints([[0], [0]]),
    )
    second = Replicates(
        _ints([2, 2]),
        _ints([2, 1]),
        np.full((2, 2), 2.0),
        np.full((2, 2), 3.0),
        _ints([[5, 6], [7, 8]]),
        _ints([[1, 1], [1, 1]]),
    )
    joined = Replicates.concat([first, second])
    assert joined.home_goals.tolist() == [1, 2, 2]
    # Draw i of the joined replicates is draw i of each part, side by side.
    assert joined.rep_home.tolist() == [[1, 5, 6], [2, 7, 8]]
    assert joined.away_rate.shape == (2, 3)


def test_match_rows_cover_scorelines_outcomes_and_dispersion() -> None:
    n = 40
    draws = Draws(np.zeros(n), np.full(n, 0.2), np.zeros((n, 3)), np.zeros((n, 3)))
    rows = match_rows(replicate(draws, _state(), np.random.default_rng(2)))
    assert len(rows) == 17 + 3 + 2
    assert {row["group"] for row in rows} == {"scoreline", "outcome", "dispersion"}
