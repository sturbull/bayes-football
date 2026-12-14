"""Prior predictive check for M1: what kind of football do the priors expect?

Each draw from the prior is a full set of parameters: an intercept, a home advantage, and an
attack and defence rating for each of 24 clubs. Simulating one season from each draw shows
what the priors believe before seeing any data. The same summaries of real completed
seasons say what plausible looks like, so priors that predict 30-goal matches or 130-point
champions stand out.
"""

from collections.abc import Mapping

import numpy as np
import polars as pl
from numpy.typing import NDArray

from bayes_football.models.m1 import PRIOR_OPTIONS, Draws, Priors
from bayes_football.table import SeasonResults, season_totals

IntArray = NDArray[np.int64]
FloatArray = NDArray[np.float64]

N_CLUBS = 24
# Poisson draws need a finite rate; vague priors can put scoring rates near exp(40). Capping
# rates here changes only draws that are already absurd, and the summaries still show them.
_MAX_RATE = 1e6

# Prior sets to compare: the four candidates first checked, from vague to informative, then
# M1's agreed options. All are normal priors on the log scale.
CANDIDATE_PRIORS: dict[str, Priors] = {
    "vague": Priors(0.0, 5.0, 0.0, 5.0, 5.0, 5.0),
    "generic": Priors(0.0, 1.0, 0.0, 1.0, 1.0, 1.0),
    "football_scale": Priors(0.0, 0.5, 0.0, 0.3, 0.5, 0.5),
    "informative": Priors(0.1, 0.1, 0.2, 0.1, 0.25, 0.25),
    **{f"m1_{name}": priors for name, priors in PRIOR_OPTIONS.items()},
}

# Summaries of one season, in display order.
METRICS = {
    "goals_per_match": "Goals per match",
    "home_win": "Home win share",
    "draw": "Draw share",
    "home_away_goal_ratio": "Home goals / away goals",
    "share_side_5plus": "Share of matches where a side scores 5+",
    "share_10plus": "Share of matches with 10+ goals",
    "max_side_goals": "Most goals by one side in a match",
    "top_points": "Champions' points",
    "bottom_points": "Bottom club's points",
    "best_attack": "Best attack, goals per game",
    "worst_attack": "Worst attack, goals per game",
}


def round_robin(n_clubs: int) -> tuple[IntArray, IntArray]:
    """Home and away club indices for a double round robin: every ordered pair once."""
    home, away = np.nonzero(~np.eye(n_clubs, dtype=bool))
    return home.astype(np.int64), away.astype(np.int64)


def simulate_seasons(draws: Draws, rng: np.random.Generator) -> SeasonResults:
    """One simulated double round robin per draw (shape: draws x matches)."""
    home, away = round_robin(draws.attack.shape[1])
    home_log_rate, away_log_rate = draws.log_rates(home, away)
    home_rate = np.minimum(np.exp(home_log_rate), _MAX_RATE)
    away_rate = np.minimum(np.exp(away_log_rate), _MAX_RATE)
    return SeasonResults(
        n_clubs=draws.attack.shape[1],
        home=home,
        away=away,
        home_goals=rng.poisson(home_rate).astype(np.int64),
        away_goals=rng.poisson(away_rate).astype(np.int64),
    )


def season_metrics(results: SeasonResults) -> dict[str, FloatArray]:
    """Each metric in METRICS for every season in `results` (one value per row)."""
    home_goals = results.home_goals.astype(np.float64)
    away_goals = results.away_goals.astype(np.float64)
    totals = season_totals(results)
    games = 2 * (results.n_clubs - 1)
    home_total = home_goals.sum(axis=1)
    away_total = away_goals.sum(axis=1)
    ratio = np.divide(
        home_total, away_total, out=np.full_like(home_total, np.nan), where=away_total > 0
    )
    return {
        "goals_per_match": (home_goals + away_goals).mean(axis=1),
        "home_win": (home_goals > away_goals).mean(axis=1),
        "draw": (home_goals == away_goals).mean(axis=1),
        "home_away_goal_ratio": ratio,
        "share_side_5plus": (np.maximum(home_goals, away_goals) >= 5).mean(axis=1),
        "share_10plus": (home_goals + away_goals >= 10).mean(axis=1),
        "max_side_goals": np.maximum(home_goals, away_goals).max(axis=1),
        "top_points": totals.points.max(axis=1).astype(np.float64),
        "bottom_points": totals.points.min(axis=1).astype(np.float64),
        "best_attack": totals.goals_for.max(axis=1) / games,
        "worst_attack": totals.goals_for.min(axis=1) / games,
    }


def real_seasons(played: pl.DataFrame, seasons: tuple[str, ...]) -> SeasonResults:
    """Completed seasons from `played_matches`, as rows of one SeasonResults.

    Every completed season is a 24-club double round robin, so all seasons share one fixture
    order: each match is placed at the position of its (home, away) pair in `round_robin`.
    Each season's clubs are numbered in alphabetical order of team id.
    """
    home, away = round_robin(N_CLUBS)
    slot = {(int(h), int(a)): i for i, (h, a) in enumerate(zip(home, away, strict=True))}
    home_goals = np.zeros((len(seasons), home.size), dtype=np.int64)
    away_goals = np.zeros_like(home_goals)
    for row, season in enumerate(seasons):
        matches = played.filter(pl.col("season") == season)
        clubs = sorted(set(matches["home_team_id"]) | set(matches["away_team_id"]))
        if len(clubs) != N_CLUBS or matches.height != home.size:
            raise ValueError(f"{season} is not a complete {N_CLUBS}-club season")
        index = {club: i for i, club in enumerate(clubs)}
        for h, a, hg, ag in matches.select(
            "home_team_id", "away_team_id", "home_goals", "away_goals"
        ).iter_rows():
            column = slot[(index[h], index[a])]
            home_goals[row, column] = hg
            away_goals[row, column] = ag
    return SeasonResults(N_CLUBS, home, away, home_goals, away_goals)


def compare(
    prior_metrics: Mapping[str, dict[str, FloatArray]], real_metrics: dict[str, FloatArray]
) -> pl.DataFrame:
    """One row per metric: the real seasons' range, then each prior's median and 90% interval."""
    rows = []
    for metric, label in METRICS.items():
        real = real_metrics[metric]
        row = {"metric": label, "real seasons": f"{_fmt(real.min())} to {_fmt(real.max())}"}
        for name, metrics in prior_metrics.items():
            low, mid, high = np.nanquantile(metrics[metric], [0.05, 0.5, 0.95])
            row[name] = f"{_fmt(mid)} [{_fmt(low)}, {_fmt(high)}]"
        rows.append(row)
    return pl.DataFrame(rows)


def _fmt(value: float) -> str:
    """Three significant figures, switching to powers of ten for very large values."""
    if abs(value) >= 1e5:
        return f"{value:.1e}"
    return f"{value:.3g}"
