"""League tables: club totals from match results, and the EFL's order for ranking clubs.

Arrays have one row per season being ranked (a simulated season, or the one real season) and
one column per club or match. Clubs and matches are identified by their position in the
arrays, not by name, so a whole batch of simulated seasons can be ranked at once.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

IntArray = NDArray[np.int64]
# Goal difference and goals scored never reach these bounds over 46 matches, so packing them
# into one integer sort key below keeps the ranking exact.
_GOAL_DIFFERENCE_OFFSET = 500
_KEY_BASE = 1000


@dataclass(frozen=True)
class SeasonResults:
    """Every match in a season, with goals for one or more versions of the season.

    `home` and `away` hold each match's club indices (shape: matches). `home_goals` and
    `away_goals` hold the scores (shape: seasons x matches), so row s is one complete season.
    """

    n_clubs: int
    home: IntArray
    away: IntArray
    home_goals: IntArray
    away_goals: IntArray


@dataclass(frozen=True)
class Totals:
    """Each club's season totals (shape: seasons x clubs), before any points deduction."""

    points: IntArray
    goals_for: IntArray
    goals_against: IntArray
    wins: IntArray
    away_goals: IntArray


def _one_hot(clubs: IntArray, n_clubs: int) -> NDArray[np.float64]:
    """Matrix with a 1 in row m, column c when club c played in match m (shape: matches x clubs)."""
    matrix = np.zeros((clubs.size, n_clubs))
    matrix[np.arange(clubs.size), clubs] = 1.0
    return matrix


def season_totals(results: SeasonResults) -> Totals:
    """Add up points, goals, wins and away goals for every club in every season.

    Each total is a matrix product of per-match amounts with a one-hot matrix mapping matches to
    clubs. The products run in floating point (much faster than integer products in numpy) and
    are exact, because every value is a small whole number.
    """
    home_clubs = _one_hot(results.home, results.n_clubs)
    away_clubs = _one_hot(results.away, results.n_clubs)
    home_goals = results.home_goals.astype(np.float64)
    away_goals = results.away_goals.astype(np.float64)
    home_win = (home_goals > away_goals).astype(np.float64)
    away_win = (home_goals < away_goals).astype(np.float64)
    draw = (home_goals == away_goals).astype(np.float64)

    def per_club(home_amount: NDArray[np.float64], away_amount: NDArray[np.float64]) -> IntArray:
        total = home_amount @ home_clubs + away_amount @ away_clubs
        return np.rint(total).astype(np.int64)

    zero = np.zeros_like(home_goals)
    return Totals(
        points=per_club(3 * home_win + draw, 3 * away_win + draw),
        goals_for=per_club(home_goals, away_goals),
        goals_against=per_club(away_goals, home_goals),
        wins=per_club(home_win, away_win),
        away_goals=per_club(zero, away_goals),
    )


def finishing_positions(
    results: SeasonResults, deductions: IntArray, rng: np.random.Generator
) -> IntArray:
    """Rank the clubs in every season by EFL Regulations section 3, rule 9.

    Clubs are ordered by points (after `deductions`, one value per club), then goal difference,
    then goals scored. Clubs still level are separated by `_break_tie`. Returns each club's
    finishing position, 1 to n_clubs (shape: seasons x clubs).
    """
    totals = season_totals(results)
    points = totals.points - deductions
    goal_difference = totals.goals_for - totals.goals_against
    key = (
        points * _KEY_BASE + goal_difference + _GOAL_DIFFERENCE_OFFSET
    ) * _KEY_BASE + totals.goals_for
    order = np.argsort(-key, axis=1, kind="stable")
    sorted_key = np.take_along_axis(key, order, axis=1)
    level = sorted_key[:, 1:] == sorted_key[:, :-1]

    for season in np.flatnonzero(level.any(axis=1)):
        start = 0
        while start < results.n_clubs:
            end = start + 1
            while end < results.n_clubs and sorted_key[season, end] == sorted_key[season, start]:
                end += 1
            if end - start > 1:
                order[season, start:end] = _break_tie(
                    order[season, start:end], results, int(season), totals, rng
                )
            start = end

    positions = np.empty_like(order)
    ranks = np.broadcast_to(np.arange(1, results.n_clubs + 1), order.shape)
    np.put_along_axis(positions, order, ranks, axis=1)
    return positions


def _break_tie(
    clubs: IntArray,
    results: SeasonResults,
    season: int,
    totals: Totals,
    rng: np.random.Generator,
) -> IntArray:
    """Order clubs level on points, goal difference and goals scored.

    Following rules 9.2 and 9.3: first the results of matches between these clubs only
    (points, then goal difference, then goals scored), then number of wins, then goals scored
    away from home. The regulations then use disciplinary points and, where promotion or
    relegation depends on it, a play-off match. Neither can be known in advance, so a random
    draw stands in for them.
    """
    between = np.isin(results.home, clubs) & np.isin(results.away, clubs)
    home, away = results.home[between], results.away[between]
    home_goals = results.home_goals[season, between]
    away_goals = results.away_goals[season, between]

    def per_club(home_amount: IntArray, away_amount: IntArray) -> IntArray:
        total = np.bincount(home, home_amount, results.n_clubs) + np.bincount(
            away, away_amount, results.n_clubs
        )
        return np.rint(total[clubs]).astype(np.int64)

    home_points = 3 * (home_goals > away_goals) + (home_goals == away_goals)
    away_points = 3 * (home_goals < away_goals) + (home_goals == away_goals)
    points = per_club(home_points, away_points)
    goals_for = per_club(home_goals, away_goals)
    goal_difference = goals_for - per_club(away_goals, home_goals)

    # np.lexsort sorts on the last key first, and ascending, so the keys are negated and listed
    # from the final tiebreaker back to the first.
    order = np.lexsort(
        (
            -rng.random(clubs.size),
            -totals.away_goals[season, clubs],
            -totals.wins[season, clubs],
            -goals_for,
            -goal_difference,
            -points,
        )
    )
    return clubs[order]
