from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from bayes_football.backtest import (
    backtest_season,
    choose_model,
    cutoff_dates,
    outcome_index,
)
from bayes_football.forecast import fit_m0
from bayes_football.models import MatchModel
from bayes_football.models.m0 import EqualStrength
from bayes_football.simulate import SeasonState

CLUBS = ["alpha", "beta", "gamma", "delta"]
# A double round robin for four clubs: six matchdays of two matches each.
ROUNDS = [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]


def synthetic_season(season: str, start: date) -> pl.DataFrame:
    """A complete four-club season with random scores, one matchday per week."""
    rng = np.random.default_rng(7)
    rows = []
    for matchday, pairs in enumerate(ROUNDS + [tuple((b, a) for a, b in r) for r in ROUNDS]):
        for home, away in pairs:
            rows.append(
                {
                    "season": season,
                    "match_id": f"{season}_{CLUBS[home]}_{CLUBS[away]}",
                    "match_date": start + timedelta(weeks=matchday),
                    "home_team_id": CLUBS[home],
                    "away_team_id": CLUBS[away],
                    "home_goals": int(rng.poisson(1.4)),
                    "away_goals": int(rng.poisson(1.1)),
                }
            )
    return pl.DataFrame(rows)


def test_cutoff_dates_use_the_date_of_the_last_match_in_the_cutoff() -> None:
    dates = pl.Series([date(2030, 8, day) for day in (1, 1, 2, 3, 3, 3, 9, 9)])

    assert cutoff_dates(dates, (1, 2, 4), matches_per_matchday=2) == [
        date(2030, 8, 1),
        date(2030, 8, 3),
        date(2030, 8, 9),
    ]


def test_outcome_index_orders_home_draw_away() -> None:
    assert outcome_index(np.array([2, 1, 0]), np.array([0, 1, 3])).tolist() == [0, 1, 2]


def test_backtest_season_forecasts_and_scores_each_cutoff() -> None:
    season = "2030-31"
    matches = synthetic_season(season, date(2030, 8, 2))
    odds = matches.select("match_id").with_columns(
        closing_prob_home=pl.lit(0.45),
        closing_prob_draw=pl.lit(0.27),
        closing_prob_away=pl.lit(0.28),
    )
    deductions = pl.DataFrame(
        {
            "season": [season],
            "team_id": ["alpha"],
            "points_deducted": [1],
            "effective_date": [date(2030, 8, 20)],
        }
    )
    zones = pl.DataFrame(
        {
            "season": [season, season],
            "zone": ["champions", "relegation"],
            "zone_label": ["Champions", "Relegation"],
            "first_position": [1, 4],
            "last_position": [1, 4],
        }
    )

    result = backtest_season(
        season,
        matches,
        odds,
        deductions,
        zones,
        500,
        seed=1,
        models=(fit_m0,),
        cutoffs=(2, 4),
        matches_per_matchday=2,
    )

    # Matchdays 3-4 are scored from the first cut-off and 5-6 from the second, for both models.
    match_forecasts = result.match_forecasts
    assert match_forecasts.height == 16
    assert match_forecasts.group_by("model").agg(pl.col("match_id").n_unique())[
        "match_id"
    ].to_list() == [8, 8]
    assert match_forecasts.filter(pl.col("cutoff_matchday") == 2)["match_date"].max() == date(
        2030, 8, 23
    )

    positions = result.position_forecasts
    assert positions.height == 2 * 4 * 4
    totals = positions.group_by("cutoff_matchday", "team_id").agg(pl.col("probability").sum())
    assert totals["probability"].to_list() == pytest.approx([1.0] * 8)
    assert sorted(
        positions.filter(pl.col("position") == 1)["actual_position"].unique().to_list()
    ) == [1, 2, 3, 4]

    zones_out = result.zone_forecasts
    assert zones_out.height == 2 * 4 * 2
    assert zones_out.filter(pl.col("zone") == "champions")["occurred"].sum() == 2

    scores = result.scores
    assert scores.filter(pl.col("metric") == "table_rps").height == 2
    assert scores.filter(pl.col("metric") == "zone_brier").height == 4
    assert scores.filter(pl.col("metric").str.starts_with("match_")).height == 8
    assert set(result.calibration["model"].to_list()) == {"m0", "closing_odds"}


def test_backtest_is_reproducible_with_the_same_seed() -> None:
    season = "2030-31"
    matches = synthetic_season(season, date(2030, 8, 2))
    odds = matches.select("match_id").with_columns(
        closing_prob_home=pl.lit(0.45),
        closing_prob_draw=pl.lit(0.27),
        closing_prob_away=pl.lit(0.28),
    )
    deductions = pl.DataFrame(
        schema={
            "season": pl.String,
            "team_id": pl.String,
            "points_deducted": pl.Int64,
            "effective_date": pl.Date,
        }
    )
    zones = pl.DataFrame(
        {
            "season": [season],
            "zone": ["champions"],
            "zone_label": ["Champions"],
            "first_position": [1],
            "last_position": [1],
        }
    )

    def run() -> pl.DataFrame:
        return backtest_season(
            season,
            matches,
            odds,
            deductions,
            zones,
            200,
            seed=3,
            models=(fit_m0,),
            cutoffs=(2,),
            matches_per_matchday=2,
        ).position_forecasts

    assert run().equals(run())


def test_backtest_scores_every_model_on_the_same_matches() -> None:
    season = "2030-31"
    matches = synthetic_season(season, date(2030, 8, 2))
    odds = matches.select("match_id").with_columns(
        closing_prob_home=pl.lit(0.45),
        closing_prob_draw=pl.lit(0.27),
        closing_prob_away=pl.lit(0.28),
    )
    deductions = pl.DataFrame(
        schema={
            "season": pl.String,
            "team_id": pl.String,
            "points_deducted": pl.Int64,
            "effective_date": pl.Date,
        }
    )
    zones = pl.DataFrame(
        {
            "season": [season],
            "zone": ["champions"],
            "zone_label": ["Champions"],
            "first_position": [1],
            "last_position": [1],
        }
    )

    def fit_high_scoring(state: SeasonState, seed: int) -> MatchModel:
        return EqualStrength(home_rate=3.0, away_rate=2.5, name="high_scoring")

    result = backtest_season(
        season,
        matches,
        odds,
        deductions,
        zones,
        200,
        seed=3,
        models=(fit_m0, fit_high_scoring),
        cutoffs=(2,),
        matches_per_matchday=2,
    )
    per_model = result.match_forecasts.group_by("model").agg(pl.col("match_id").sort())
    match_ids = {row["model"]: row["match_id"] for row in per_model.iter_rows(named=True)}
    assert set(match_ids) == {"m0", "high_scoring", "closing_odds"}
    assert match_ids["m0"] == match_ids["high_scoring"] == match_ids["closing_odds"]
    table = result.scores.filter(pl.col("metric") == "table_rps")
    assert sorted(table["model"].to_list()) == ["high_scoring", "m0"]


def test_choose_model_picks_the_lowest_log_loss_over_the_given_seasons() -> None:
    forecasts = pl.DataFrame(
        {
            "model": ["a", "a", "b", "b", "a", "b", "m0"],
            "season": ["s1", "s2", "s1", "s2", "held_out", "held_out", "s1"],
            "log_loss": [1.0, 1.2, 1.05, 1.05, 9.0, 0.1, 0.5],
        }
    )
    table = choose_model(forecasts, ["a", "b"], ["s1", "s2"])
    # a averages 1.1 and b 1.05; the held-out season and other models don't count.
    assert table["model"].to_list() == ["b", "a"]
    assert table["match_log_loss"].to_list() == pytest.approx([1.05, 1.1])
    assert table["chosen"].to_list() == [True, False]
    assert table["n"].to_list() == [2, 2]
