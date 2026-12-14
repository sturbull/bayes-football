"""The scenario tool's JavaScript simulator (site/assets/js/simulator.js) against Python's.

Each test runs the JavaScript through Node (tests/simulator_harness.mjs) on synthetic leagues
and posterior draws. The two simulators use different random number generators, so rankings
are compared exactly only where no random draw is needed, and simulated chances are compared
within Monte Carlo error.
"""

import json
import math
import subprocess
from datetime import date
from itertools import permutations
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from numpy.typing import NDArray

from bayes_football.models import m1
from bayes_football.models.m1 import Draws, PoissonRatings
from bayes_football.models.poisson import MAX_GOALS, outcome_probabilities
from bayes_football.simulate import SeasonState, position_probabilities
from bayes_football.table import SeasonResults, finishing_positions, season_totals

HARNESS = Path(__file__).parent / "simulator_harness.mjs"
# Differences beyond this many standard errors fail a statistical comparison.
TOLERANCE = 5.0
N_CLUBS = 6
HOME_WIN, DRAW, AWAY_WIN = 0, 1, 2


def run_js(task: dict[str, Any]) -> Any:
    """Run one harness task under Node and return its JSON result."""
    completed = subprocess.run(
        ["node", str(HARNESS)],
        input=json.dumps(task),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(completed.stdout)


def round_robin(n_clubs: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Every ordered pair of clubs once: a full season's home and away sides."""
    pairs = np.array(list(permutations(range(n_clubs), 2)), dtype=np.int64)
    return pairs[:, 0], pairs[:, 1]


def synthetic_draws(n_draws: int, rng: np.random.Generator, spread: float = 0.2) -> Draws:
    """Posterior-like draws: each club has its own centre, and draws vary around it with
    standard deviation `spread`."""
    attack_centre = rng.normal(0, 0.3, N_CLUBS)
    defence_centre = rng.normal(0, 0.3, N_CLUBS)
    return Draws(
        intercept=rng.normal(0.25, 0.03, n_draws),
        home=rng.normal(0.2, 0.05, n_draws),
        attack=attack_centre + rng.normal(0, spread, (n_draws, N_CLUBS)),
        defence=defence_centre + rng.normal(0, spread, (n_draws, N_CLUBS)),
    )


def synthetic_state(rng: np.random.Generator) -> SeasonState:
    """A season half played: the first half of the round robin has results."""
    home, away = round_robin(N_CLUBS)
    order = rng.permutation(home.size)
    played, remaining = order[: home.size // 2], order[home.size // 2 :]
    return SeasonState(
        season="synthetic",
        as_of=date(2026, 12, 1),
        clubs=tuple(f"club{c}" for c in range(N_CLUBS)),
        played_home=home[played],
        played_away=away[played],
        played_home_goals=rng.integers(0, 4, played.size),
        played_away_goals=rng.integers(0, 3, played.size),
        remaining_home=home[remaining],
        remaining_away=away[remaining],
        deductions=np.array([0, 0, 3, 0, 0, 0], dtype=np.int64),
    )


def state_json(state: SeasonState) -> dict[str, Any]:
    return {
        "nClubs": len(state.clubs),
        "playedHome": state.played_home.tolist(),
        "playedAway": state.played_away.tolist(),
        "playedHomeGoals": state.played_home_goals.tolist(),
        "playedAwayGoals": state.played_away_goals.tolist(),
        "fixtureHome": state.remaining_home.tolist(),
        "fixtureAway": state.remaining_away.tolist(),
        "deductions": state.deductions.tolist(),
    }


def draws_json(draws: Draws) -> dict[str, Any]:
    return {
        "intercept": draws.intercept.tolist(),
        "home": draws.home.tolist(),
        "attack": draws.attack.tolist(),
        "defence": draws.defence.tolist(),
    }


def simulate_js(
    state: SeasonState, draws: Draws, fixed: list[int], evidence: bool
) -> dict[str, Any]:
    result: dict[str, Any] = run_js(
        {
            "task": "simulate",
            "state": state_json(state),
            "draws": draws_json(draws),
            "fixed": fixed,
            "seed": 2026,
            "evidence": evidence,
        }
    )
    return result


def simulate_py(
    state: SeasonState, draws: Draws, repeats: int, rng: np.random.Generator
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """Python's simulated seasons, cycling through the draws `repeats` times: positions and
    the remaining fixtures' scores (each shaped seasons x ...)."""
    model = PoissonRatings(draws, "M1")
    n_simulations = repeats * draws.n_draws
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
    return finishing_positions(results, state.deductions, rng), home_goals, away_goals


def outcomes(home_goals: NDArray[np.int64], away_goals: NDArray[np.int64]) -> NDArray[np.int64]:
    draw_or_away = np.where(home_goals == away_goals, DRAW, AWAY_WIN)
    return np.where(home_goals > away_goals, HOME_WIN, draw_or_away)


def poisson_pmf(rate: float) -> NDArray[np.float64]:
    """Poisson probabilities of 0 to MAX_GOALS goals."""
    return np.array([rate**k * math.exp(-rate) / math.factorial(k) for k in range(MAX_GOALS + 1)])


def assert_close(
    js: NDArray[np.float64], py: NDArray[np.float64], js_size: float, py_size: float
) -> None:
    """Every probability agrees within TOLERANCE standard errors of the difference between two
    independent estimates from js_size and py_size effective samples."""
    p = (js + py) / 2
    error = np.sqrt(p * (1 - p) * (1 / js_size + 1 / py_size))
    # A floor keeps probabilities near 0 or 1, where the estimate of p is noisy, from failing
    # on a single season.
    bound = TOLERANCE * np.maximum(error, 1 / min(js_size, py_size))
    worst = np.max(np.abs(js - py) - bound)
    assert worst <= 0, f"largest excess over the bound: {worst:.4f}"


def test_draws_reader_matches_the_file_python_writes(tmp_path: Path) -> None:
    draws = synthetic_draws(300, np.random.default_rng(0))
    clubs = tuple(f"club-{c}" for c in range(N_CLUBS))
    path = tmp_path / "draws.parquet"
    m1.draws_frame(draws, clubs).write_parquet(path, compression="snappy")
    # The page may list clubs in another order; the reader follows the order it is given.
    order = [3, 0, 5, 1, 4, 2]

    js = run_js({"task": "draws", "path": str(path), "clubs": [clubs[c] for c in order]})

    expected, _ = m1.draws_from_frame(pl.read_parquet(path))
    assert js["nDraws"] == draws.n_draws
    np.testing.assert_array_equal(js["intercept"], expected.intercept)
    np.testing.assert_array_equal(js["home"], expected.home)
    np.testing.assert_array_equal(
        np.reshape(js["attack"], (300, N_CLUBS)), expected.attack[:, order]
    )
    np.testing.assert_array_equal(
        np.reshape(js["defence"], (300, N_CLUBS)), expected.defence[:, order]
    )


def test_ranking_matches_python_wherever_no_random_draw_is_needed() -> None:
    rng = np.random.default_rng(1)
    n_clubs, n_seasons = 5, 2000
    home, away = round_robin(n_clubs)
    # Scores of 0 or 1 make clubs level on points, goal difference and goals scored often, so
    # the head-to-head, wins and away goals rules all come into play.
    home_goals = rng.integers(0, 2, (n_seasons, home.size))
    away_goals = rng.integers(0, 2, (n_seasons, home.size))
    deductions = np.array([0, 2, 0, 0, 1], dtype=np.int64)
    results = SeasonResults(n_clubs, home, away, home_goals, away_goals)
    seeds = list(range(1, 7))

    py = np.stack(
        [finishing_positions(results, deductions, np.random.default_rng(s)) for s in seeds]
    )
    seasons = [
        {
            "playedHome": home.tolist(),
            "playedAway": away.tolist(),
            "playedHomeGoals": home_goals[s].tolist(),
            "playedAwayGoals": away_goals[s].tolist(),
            "deductions": deductions.tolist(),
        }
        for s in range(n_seasons)
    ]
    js = np.array(run_js({"task": "rank", "nClubs": n_clubs, "seasons": seasons, "seeds": seeds}))

    # A season's order is settled without the random draw when every seed gives the same one.
    settled = (py == py[0]).all(axis=(0, 2)) & (js == js[0]).all(axis=(0, 2))
    np.testing.assert_array_equal(js[0][settled], py[0][settled])

    # The comparison covers most seasons, and many of them needed the tiebreakers.
    totals = season_totals(results)
    points = totals.points - deductions
    difference = totals.goals_for - totals.goals_against
    level = np.sort((points * 1000 + difference) * 1000 + totals.goals_for, axis=1)
    has_tie = (level[:, 1:] == level[:, :-1]).any(axis=1)
    assert settled.mean() > 0.8
    assert (settled & has_tie).sum() > 100


def test_weights_match_python_outcome_probabilities() -> None:
    rng = np.random.default_rng(2)
    state = synthetic_state(rng)
    draws = synthetic_draws(500, rng)
    fixed = [-1] * state.remaining_home.size
    fixed[0], fixed[3], fixed[7] = AWAY_WIN, DRAW, HOME_WIN

    js = np.array(simulate_js(state, draws, fixed, evidence=True)["weights"])

    home_log_rate, away_log_rate = draws.log_rates(state.remaining_home, state.remaining_away)
    chances = outcome_probabilities(np.exp(home_log_rate), np.exp(away_log_rate))
    set_fixtures = [f for f, outcome in enumerate(fixed) if outcome >= 0]
    log_weights = sum(np.log(chances[:, f, fixed[f]]) for f in set_fixtures)
    py = np.exp(log_weights - np.max(log_weights))
    np.testing.assert_allclose(js, py / py.sum(), rtol=1e-9)


def test_position_chances_match_python() -> None:
    rng = np.random.default_rng(3)
    state = synthetic_state(rng)
    draws = synthetic_draws(4000, rng)

    js = simulate_js(state, draws, [-1] * state.remaining_home.size, evidence=False)
    py_positions, _, _ = simulate_py(state, draws, 1, rng)

    assert js["ess"] == pytest.approx(draws.n_draws)
    js_chances = np.array(js["probabilities"]).reshape(N_CLUBS, N_CLUBS)
    assert_close(js_chances, position_probabilities(py_positions), draws.n_draws, draws.n_draws)


def test_reweighted_chances_match_python_seasons_with_those_results() -> None:
    """Reweighting the draws and drawing scores conditional on the set outcomes should give
    the same chances as keeping only the Python seasons where those outcomes happened.

    Club 0 loses two set fixtures. The draws are spread widely enough that those losses
    change its rating, so the test fails if the weights are left out.
    """
    rng = np.random.default_rng(4)
    state = synthetic_state(rng)
    draws = synthetic_draws(2000, rng, spread=0.5)
    fixed = [-1] * state.remaining_home.size
    club_fixtures = np.flatnonzero((state.remaining_home == 0) | (state.remaining_away == 0))[:2]
    for f in club_fixtures:
        fixed[f] = AWAY_WIN if state.remaining_home[f] == 0 else HOME_WIN

    js = simulate_js(state, draws, fixed, evidence=True)
    py_positions, home_goals, away_goals = simulate_py(state, draws, 50, rng)
    kept = np.ones(home_goals.shape[0], dtype=bool)
    for f in club_fixtures:
        kept &= outcomes(home_goals[:, f], away_goals[:, f]) == fixed[f]

    js_chances = np.array(js["probabilities"]).reshape(N_CLUBS, N_CLUBS)
    py_chances = position_probabilities(py_positions[kept])
    assert_close(js_chances, py_chances, js["ess"], kept.sum())


@pytest.mark.parametrize("outcome", [HOME_WIN, DRAW, AWAY_WIN])
def test_set_result_scores_follow_the_conditional_score_distribution(outcome: int) -> None:
    home_rate, away_rate, n = 1.5, 1.1, 200_000
    counts = run_js(
        {
            "task": "conditional",
            "homeRate": home_rate,
            "awayRate": away_rate,
            "outcome": outcome,
            "seed": 7,
            "n": n,
        }
    )

    goals = np.arange(MAX_GOALS + 1)
    grid = np.outer(poisson_pmf(home_rate), poisson_pmf(away_rate))
    with_outcome = outcomes(goals[:, np.newaxis], goals[np.newaxis, :]) == outcome
    expected = np.where(with_outcome, grid, 0) / grid[with_outcome].sum()

    observed = np.zeros_like(expected)
    for score, count in counts.items():
        h, a = map(int, score.split("-"))
        observed[h, a] = count / n
    assert observed[~with_outcome].sum() == 0
    error = np.sqrt(expected * (1 - expected) / n)
    assert np.all(np.abs(observed - expected) <= TOLERANCE * error + 1 / n)
