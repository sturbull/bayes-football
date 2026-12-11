import numpy as np

from bayes_football.table import SeasonResults, finishing_positions, season_totals


def one_season(n_clubs: int, matches: list[tuple[int, int, int, int]]) -> SeasonResults:
    """Results for a single season from (home, away, home goals, away goals) tuples."""
    home, away, home_goals, away_goals = (
        np.array(column, dtype=np.int64) for column in zip(*matches, strict=True)
    )
    return SeasonResults(n_clubs, home, away, home_goals[np.newaxis, :], away_goals[np.newaxis, :])


def ranks(results: SeasonResults, deductions: list[int] | None = None) -> list[int]:
    """Final positions, checked to be the same under ten random seeds.

    The last tiebreaker is a random draw, so a ranking that changes with the seed means the
    rules didn't decide it.
    """
    deducted = np.array(deductions or [0] * results.n_clubs, dtype=np.int64)
    rankings = {
        tuple(finishing_positions(results, deducted, np.random.default_rng(seed))[0].tolist())
        for seed in range(10)
    }
    assert len(rankings) == 1, f"ranking depends on the random draw: {rankings}"
    return list(rankings.pop())


def test_totals_count_points_goals_wins_and_away_goals() -> None:
    results = one_season(3, [(0, 1, 2, 1), (1, 2, 1, 1), (2, 0, 0, 3)])

    totals = season_totals(results)

    assert totals.points[0].tolist() == [6, 1, 1]
    assert totals.goals_for[0].tolist() == [5, 2, 1]
    assert totals.goals_against[0].tolist() == [1, 3, 4]
    assert totals.wins[0].tolist() == [2, 0, 0]
    assert totals.away_goals[0].tolist() == [3, 1, 1]


def test_points_come_before_goal_difference() -> None:
    # Club 0 wins twice 1-0 (6 points, +2); club 1 wins 5-0 and loses 0-1 (3 points, +4).
    results = one_season(4, [(0, 2, 1, 0), (0, 3, 1, 0), (1, 2, 5, 0), (3, 1, 1, 0)])

    assert ranks(results) == [1, 2, 4, 3]


def test_goal_difference_then_goals_scored() -> None:
    # Clubs 0 and 1 each win once by two goals, club 1 with more goals; club 2 by one goal.
    results = one_season(6, [(0, 3, 2, 0), (1, 4, 4, 2), (2, 5, 1, 0)])

    assert ranks(results)[:3] == [2, 1, 3]


def test_head_to_head_separates_clubs_level_on_points_goals_and_goals_scored() -> None:
    # Clubs 0 and 1 both finish on 3 points, scored 1, conceded 1. Club 0 won their meeting.
    results = one_season(4, [(0, 1, 1, 0), (1, 2, 1, 0), (2, 0, 1, 0), (3, 2, 2, 0)])

    assert ranks(results) == [2, 3, 4, 1]


def test_wins_separate_clubs_that_did_not_meet() -> None:
    # Both on 3 points with 2 scored and 2 conceded; club 0 won once, club 1 drew three times.
    results = one_season(6, [(0, 2, 2, 0), (3, 0, 2, 0), (1, 2, 1, 1), (1, 4, 1, 1), (5, 1, 0, 0)])

    positions = ranks(results)

    assert positions[0] < positions[1]


def test_away_goals_separate_clubs_level_on_wins() -> None:
    # Both win once and lose once, 2 scored and 2 conceded; club 0 scored both goals away.
    results = one_season(4, [(2, 0, 1, 2), (0, 3, 0, 1), (1, 2, 2, 1), (3, 1, 1, 0)])

    positions = ranks(results)

    assert positions[0] < positions[1]


def test_deductions_count_against_points() -> None:
    results = one_season(2, [(0, 1, 1, 0)])

    assert ranks(results) == [1, 2]
    assert ranks(results, deductions=[4, 0]) == [2, 1]


def test_clubs_level_on_everything_are_ordered_at_random() -> None:
    # One 0-0 draw leaves both clubs identical on every criterion the EFL lists.
    results = one_season(2, [(0, 1, 0, 0)])
    many = SeasonResults(
        2, results.home, results.away, np.zeros((200, 1), np.int64), np.zeros((200, 1), np.int64)
    )

    positions = finishing_positions(many, np.zeros(2, np.int64), np.random.default_rng(1))

    assert set(positions[:, 0].tolist()) == {1, 2}
    assert (positions.sum(axis=1) == 3).all()


def test_each_simulated_season_is_ranked_separately() -> None:
    results = SeasonResults(
        2,
        np.array([0]),
        np.array([1]),
        home_goals=np.array([[2], [0]]),
        away_goals=np.array([[0], [2]]),
    )

    positions = finishing_positions(results, np.zeros(2, np.int64), np.random.default_rng(0))

    assert positions.tolist() == [[1, 2], [2, 1]]
