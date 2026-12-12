"""Tests for the parameter recovery helpers (no Stan sampling)."""

import itertools

import numpy as np
import polars as pl
import pytest

from bayes_football.models.m1 import Diagnostics, Draws, Priors
from bayes_football.recovery import (
    coverage_summary,
    draw_truth,
    half_season,
    parameter_table,
    simulate_goals,
)

PRIORS = Priors(0.0, 0.5, 0.2, 0.2, 0.3, 0.6)


def test_true_ratings_sum_to_zero_with_the_stated_spread() -> None:
    rng = np.random.default_rng(0)
    truths = [draw_truth(PRIORS, 24, rng) for _ in range(4000)]
    attack = np.vstack([t.attack for t in truths])
    defence = np.vstack([t.defence for t in truths])
    assert np.abs(attack.sum(axis=1)).max() < 1e-12
    # Each club's rating has the prior scale as its standard deviation.
    assert attack.std(axis=0).mean() == pytest.approx(0.3, rel=0.03)
    assert defence.std(axis=0).mean() == pytest.approx(0.6, rel=0.03)


def test_half_season_pairs_every_club_once() -> None:
    home, away = half_season(6, np.random.default_rng(1))
    pairs = {frozenset(pair) for pair in zip(home.tolist(), away.tolist(), strict=True)}
    assert len(home) == 15
    assert pairs == {frozenset(pair) for pair in itertools.combinations(range(6), 2)}
    assert np.bincount(np.concatenate([home, away])).tolist() == [5] * 6


def test_simulate_goals_follows_the_true_rates() -> None:
    truth = Draws(np.array([0.0]), np.array([0.0]), np.array([[1.0, -1.0]]), np.zeros((1, 2)))
    home = np.zeros(20000, dtype=np.int64)
    away = np.ones(20000, dtype=np.int64)
    home_goals, away_goals = simulate_goals(truth, home, away, np.random.default_rng(2))
    assert home_goals.mean() == pytest.approx(np.e, rel=0.03)
    assert away_goals.mean() == pytest.approx(1 / np.e, rel=0.03)


def _known_coverage_table() -> pl.DataFrame:
    """A 2-club model whose posterior draws spread evenly over [-1, 1] for every parameter.

    The 50% intervals are then [-0.5, 0.5] and the 90% intervals [-0.9, 0.9]. The true values
    fall inside both intervals, inside only the 90% one, or outside both.
    """
    spread = np.linspace(-1, 1, 1001)
    pair = np.column_stack([spread, spread])
    posterior = Draws(spread, spread, pair, pair)
    truth = Draws(
        np.array([0.0]), np.array([0.7]), np.array([[0.95, -0.2]]), np.array([[0.2, 1.5]])
    )
    return parameter_table(truth, posterior)


def test_parameter_table_marks_which_intervals_contain_the_truth() -> None:
    table = _known_coverage_table()
    assert table["parameter"].to_list() == [
        "intercept",
        "home",
        "attack",
        "attack",
        "defence",
        "defence",
    ]
    assert table["club"].to_list() == [None, None, 0, 1, 0, 1]
    assert table["covered_50"].to_list() == [True, False, False, True, True, False]
    assert table["covered_90"].to_list() == [True, True, False, True, True, False]


def test_coverage_summary_averages_by_priors_and_parameter() -> None:
    table = _known_coverage_table().with_columns(priors=pl.lit("p"))
    summary = coverage_summary(table)
    attack = summary.row(by_predicate=pl.col("parameter") == "attack", named=True)
    assert attack["checks"] == 2
    assert attack["covered_90"] == 0.5


@pytest.mark.parametrize(
    ("diagnostics", "passed"),
    [
        (Diagnostics(1.005, 1000, 900, 0), True),
        (Diagnostics(1.01, 1000, 900, 0), False),
        (Diagnostics(1.005, 400, 900, 0), False),
        (Diagnostics(1.005, 1000, 399, 0), False),
        (Diagnostics(1.005, 1000, 900, 1), False),
    ],
)
def test_diagnostics_gate(diagnostics: Diagnostics, passed: bool) -> None:
    assert diagnostics.passed is passed
