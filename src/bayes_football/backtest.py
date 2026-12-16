"""Backtest: forecast past seasons from fixed points, as if the rest were still to play.

At each cut-off, results after it are hidden. Each model is fitted to the results before it and
forecasts two things, each scored against what happened:

- the final table, scored with RPS over positions per club and a Brier score per zone;
- every match from this cut-off to the next, scored with RPS and log loss alongside the
  market-average closing odds on the same matches.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl
from numpy.typing import NDArray

from bayes_football.config import Season
from bayes_football.forecast import ModelFitter, fit_m0, forecast_state, m1_fitter, m2_fitter
from bayes_football.models import OUTCOMES, m1, m2
from bayes_football.scoring import (
    brier_score,
    calibration_table,
    log_loss,
    ranked_probability_score,
)
from bayes_football.simulate import SeasonState, build_state, zone_probabilities
from bayes_football.table import IntArray, SeasonResults, finishing_positions

# Forecast after matchdays 5, 10, ..., 45 of each 46-matchday season.
CUTOFF_MATCHDAYS = tuple(range(5, 46, 5))
MATCHES_PER_MATCHDAY = 12
ODDS_MODEL = "closing_odds"
SCORE_SCHEMA = {
    "model": pl.String,
    "season": pl.String,
    "cutoff_matchday": pl.Int64,
    "metric": pl.String,
    "zone": pl.String,
    "value": pl.Float64,
    "n": pl.Int64,
}


# Every model the backtest compares: M0, then M1 and M2 with each of their prior options.
MODELS: tuple[ModelFitter, ...] = (
    fit_m0,
    *(m1_fitter(f"m1_{name}", priors) for name, priors in m1.PRIOR_OPTIONS.items()),
    *(m2_fitter(f"m2_{name}", priors) for name, priors in m2.PRIOR_OPTIONS.items()),
)
# Each model family's prior options, by the name the backtest gives them. The backtest
# chooses one option per family.
FAMILIES = {
    "m1": tuple(f"m1_{name}" for name in m1.PRIOR_OPTIONS),
    "m2": tuple(f"m2_{name}" for name in m2.PRIOR_OPTIONS),
}


@dataclass(frozen=True)
class BacktestResults:
    """Every forecast the backtest made, with its scores.

    - match_forecasts: one row per model and match forecast, with its RPS and log loss.
    - position_forecasts: one row per model, cut-off, club and position.
    - zone_forecasts: one row per model, cut-off, club and zone, with its Brier score.
    - scores: mean score per model, season, cut-off and metric (and zone, for zone_brier).
    - calibration: match outcome forecasts per model, outcome and probability bin, pooled
      over every season in the results.
    """

    match_forecasts: pl.DataFrame
    position_forecasts: pl.DataFrame
    zone_forecasts: pl.DataFrame
    scores: pl.DataFrame
    calibration: pl.DataFrame


def cutoff_dates(
    match_dates: pl.Series, cutoffs: tuple[int, ...], matches_per_matchday: int
) -> list[date]:
    """The date of each cut-off, given a season's match dates in order.

    Rearranged fixtures mean clubs don't play their nth match on the same day, so a cut-off is
    defined by match count: after matchday k means the date of the season's
    (k x matches_per_matchday)-th match. Every match on or before that date counts as played.
    """
    return [match_dates[cutoff * matches_per_matchday - 1] for cutoff in cutoffs]


def outcome_index(home_goals: IntArray, away_goals: IntArray) -> IntArray:
    """Index into `OUTCOMES` of each result: 0 home win, 1 draw, 2 away win."""
    outcomes: IntArray = np.where(
        home_goals > away_goals, 0, np.where(home_goals == away_goals, 1, 2)
    ).astype(np.int64)
    return outcomes


def final_positions(state: SeasonState, rng: np.random.Generator) -> IntArray:
    """The actual final position of each club, from a state with every match played."""
    results = SeasonResults(
        n_clubs=len(state.clubs),
        home=state.played_home,
        away=state.played_away,
        home_goals=state.played_home_goals[np.newaxis, :],
        away_goals=state.played_away_goals[np.newaxis, :],
    )
    positions: IntArray = finishing_positions(results, state.deductions, rng)[0]
    return positions


def _club_indices(state: SeasonState, team_ids: pl.Series) -> IntArray:
    index = {club: i for i, club in enumerate(state.clubs)}
    return np.array([index[club] for club in team_ids], dtype=np.int64)


def _match_rows(
    model_name: str,
    window: pl.DataFrame,
    probabilities: NDArray[np.float64],
    outcomes: IntArray,
) -> pl.DataFrame:
    """One row per match forecast, with the forecast, the outcome and both scores."""
    return window.select("season", "cutoff_matchday", "match_id", "match_date").with_columns(
        pl.lit(model_name).alias("model"),
        pl.Series("p_home", probabilities[:, 0]),
        pl.Series("p_draw", probabilities[:, 1]),
        pl.Series("p_away", probabilities[:, 2]),
        pl.Series("outcome", np.array(OUTCOMES)[outcomes]),
        pl.Series("rps", ranked_probability_score(probabilities, outcomes)),
        pl.Series("log_loss", log_loss(probabilities, outcomes)),
    )


def backtest_season(
    season: str,
    matches: pl.DataFrame,
    odds: pl.DataFrame,
    deductions: pl.DataFrame,
    zones: pl.DataFrame,
    n_simulations: int,
    seed: int,
    models: Sequence[ModelFitter],
    cutoffs: tuple[int, ...] = CUTOFF_MATCHDAYS,
    matches_per_matchday: int = MATCHES_PER_MATCHDAY,
) -> BacktestResults:
    """Backtest each of `models` on one completed season.

    Each model's simulations at a cut-off use their own random stream, seeded from `seed`, the
    season and the cut-off, so any one cut-off can be rerun alone and give the same numbers.
    The same seeds also seed any sampling a model does when it's fitted.
    """
    season_matches = matches.filter(pl.col("season") == season).sort("match_date", "match_id")
    season_zones = zones.filter(pl.col("season") == season)
    zone_bounds = season_zones.select("first_position", "last_position").to_numpy()
    start_year = Season.from_label(season).start_year

    # The real final table uses every deduction, including any imposed after the last match.
    final_state = build_state(season, date.max, season_matches, season_matches.clear(), deductions)
    actual = final_positions(final_state, np.random.default_rng([seed, start_year]))
    # Whether each club (row) finished in each zone (column).
    in_zone = (actual[:, np.newaxis] >= zone_bounds[:, 0]) & (
        actual[:, np.newaxis] <= zone_bounds[:, 1]
    )

    dates = cutoff_dates(season_matches["match_date"], cutoffs, matches_per_matchday)
    match_frames: list[pl.DataFrame] = []
    position_frames: list[pl.DataFrame] = []
    zone_frames: list[pl.DataFrame] = []
    score_rows: list[tuple[str, str, int, str, str | None, float, int]] = []
    for i, (cutoff, cutoff_date) in enumerate(zip(cutoffs, dates, strict=True)):
        played = season_matches.filter(pl.col("match_date") <= cutoff_date)
        hidden = season_matches.filter(pl.col("match_date") > cutoff_date)
        state = build_state(season, cutoff_date, played, hidden, deductions)
        labels = [
            pl.lit(season).alias("season"),
            pl.lit(cutoff, dtype=pl.Int64).alias("cutoff_matchday"),
        ]
        fit_seed = int(np.random.default_rng([seed, start_year, cutoff]).integers(2**31))
        fitted = [fitter(state, fit_seed) for fitter in models]
        for model in fitted:
            rng = np.random.default_rng([seed, start_year, cutoff])
            forecast = forecast_state(state, model, season_zones, n_simulations, rng)
            table_rps = ranked_probability_score(forecast.probabilities, actual - 1)
            zone_brier = brier_score(
                zone_probabilities(forecast.probabilities, season_zones), in_zone
            )
            position_frames.append(
                forecast.positions.drop("season", "as_of")
                .with_columns(labels)
                .join(
                    pl.DataFrame({"team_id": state.clubs, "actual_position": actual}),
                    on="team_id",
                )
            )
            zone_frames.append(
                forecast.zones.drop("season", "as_of").with_columns(
                    *labels,
                    pl.Series("occurred", in_zone.ravel()),
                    pl.Series("brier", zone_brier.ravel()),
                )
            )
            score_rows.append(
                (
                    model.name,
                    season,
                    cutoff,
                    "table_rps",
                    None,
                    float(table_rps.mean()),
                    table_rps.size,
                )
            )
            for zone, brier in zip(season_zones["zone"], zone_brier.T, strict=True):
                score_rows.append(
                    (
                        model.name,
                        season,
                        cutoff,
                        "zone_brier",
                        zone,
                        float(brier.mean()),
                        brier.size,
                    )
                )

        next_date = dates[i + 1] if i + 1 < len(dates) else date.max
        window = (
            hidden.filter(pl.col("match_date") <= next_date)
            .join(odds, on="match_id")
            .with_columns(pl.lit(cutoff, dtype=pl.Int64).alias("cutoff_matchday"))
        )
        outcomes = outcome_index(
            window["home_goals"].to_numpy().astype(np.int64),
            window["away_goals"].to_numpy().astype(np.int64),
        )
        home = _club_indices(state, window["home_team_id"])
        away = _club_indices(state, window["away_team_id"])
        forecasts = {model.name: model.outcome_probabilities(home, away) for model in fitted}
        forecasts[ODDS_MODEL] = window.select(
            "closing_prob_home", "closing_prob_draw", "closing_prob_away"
        ).to_numpy()
        for name, probabilities in forecasts.items():
            rows = _match_rows(name, window, probabilities, outcomes)
            match_frames.append(rows)
            for metric in ("rps", "log_loss"):
                score_rows.append(
                    (
                        name,
                        season,
                        cutoff,
                        f"match_{metric}",
                        None,
                        float(rows[metric].to_numpy().mean()),
                        rows.height,
                    )
                )

    match_forecasts = pl.concat(match_frames)
    return BacktestResults(
        match_forecasts=match_forecasts,
        position_forecasts=pl.concat(position_frames),
        zone_forecasts=pl.concat(zone_frames),
        scores=pl.DataFrame(score_rows, schema=SCORE_SCHEMA, orient="row"),
        calibration=match_calibration(match_forecasts),
    )


def match_calibration(match_forecasts: pl.DataFrame) -> pl.DataFrame:
    """Calibration of each model's match forecasts, for each outcome, pooled over seasons."""
    frames = []
    for model in match_forecasts["model"].unique(maintain_order=True):
        rows = match_forecasts.filter(pl.col("model") == model)
        for outcome in OUTCOMES:
            table = calibration_table(
                rows[f"p_{outcome}"].to_numpy(), (rows["outcome"] == outcome).to_numpy()
            )
            frames.append(
                table.with_columns(pl.lit(model).alias("model"), pl.lit(outcome).alias("outcome"))
            )
    return pl.concat(frames).select(
        "model", "outcome", "bin_lower", "bin_upper", "n", "mean_forecast", "observed_rate"
    )


def run_backtest(
    seasons: tuple[str, ...],
    matches: pl.DataFrame,
    odds: pl.DataFrame,
    deductions: pl.DataFrame,
    zones: pl.DataFrame,
    n_simulations: int,
    seed: int,
    models: Sequence[ModelFitter] = MODELS,
) -> BacktestResults:
    """Backtest `models` on each completed season and combine the forecasts and scores."""
    by_season = [
        backtest_season(season, matches, odds, deductions, zones, n_simulations, seed, models)
        for season in seasons
    ]
    match_forecasts = pl.concat(result.match_forecasts for result in by_season)
    return BacktestResults(
        match_forecasts=match_forecasts,
        position_forecasts=pl.concat(result.position_forecasts for result in by_season),
        zone_forecasts=pl.concat(result.zone_forecasts for result in by_season),
        scores=pl.concat(result.scores for result in by_season),
        calibration=match_calibration(match_forecasts),
    )


def choose_model(
    match_forecasts: pl.DataFrame, candidates: Sequence[str], seasons: Sequence[str]
) -> pl.DataFrame:
    """Mean match log loss of each candidate over `seasons`, every match counted equally.

    One row per candidate, best (lowest) first, with `chosen` true for the best.
    """
    return (
        match_forecasts.filter(
            pl.col("model").is_in(list(candidates)), pl.col("season").is_in(list(seasons))
        )
        .group_by("model")
        .agg(pl.col("log_loss").mean().alias("match_log_loss"), pl.len().alias("n"))
        .sort("match_log_loss", "model")
        .with_columns(chosen=pl.int_range(pl.len()) == 0)
    )
