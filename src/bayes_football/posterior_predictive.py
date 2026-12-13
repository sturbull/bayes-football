"""Posterior predictive checks for M1: does the fitted model reproduce the season so far?

Each posterior draw is one plausible set of parameters. Replaying the played matches with
each draw gives as many replicated seasons-so-far as there are draws. A statistic of the
real results should look like a typical replicate; a real value in the far tail of the
replicates shows something M1 misses. Each row reports the real value, the replicates'
median and 90% interval, and the percentile of the real value among the replicates.

The checks reuse the data M1 was fitted to, so they're lenient: they catch a wrong model
shape, not overfitting. With dozens of statistics, about 1 in 10 lands outside the 5-95%
band by chance even for a perfect model, so a single flag means little; a pattern means more.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl
from numpy.typing import NDArray

from bayes_football.models.m1 import Draws
from bayes_football.simulate import SeasonState
from bayes_football.table import SeasonResults, season_totals

IntArray = NDArray[np.int64]
FloatArray = NDArray[np.float64]

# Scorelines counted individually; every match where a side scores this many or more is
# counted together as "4+".
_MAX_SCORE = 4
SCORELINES = [(home, away) for home in range(_MAX_SCORE) for away in range(_MAX_SCORE)]
# Real values below or above these percentiles are flagged.
FLAG_BELOW = 0.05
FLAG_ABOVE = 0.95


def percentile(observed: float | FloatArray, replicated: FloatArray) -> float:
    """Share of replicates below the real value, counting ties as half.

    `observed` is either one value or, for statistics that depend on the parameters, one
    value per draw, compared with the replicate from the same draw.
    """
    below = np.mean(replicated < observed)
    tied = np.mean(replicated == observed)
    return float(below + 0.5 * tied)


def _row(
    group: str,
    statistic: str,
    observed: float | FloatArray,
    replicated: FloatArray,
    team_id: str | None = None,
) -> dict[str, object]:
    """One output row: the real value against the replicates' distribution."""
    low, median, high = np.quantile(replicated, [0.05, 0.5, 0.95])
    share = percentile(observed, replicated)
    return {
        "group": group,
        "statistic": statistic,
        "team_id": team_id,
        "observed": float(np.mean(observed)),
        "replicated_q05": float(low),
        "replicated_median": float(median),
        "replicated_q95": float(high),
        "percentile": share,
        "flagged": share < FLAG_BELOW or share > FLAG_ABOVE,
    }


def scoreline_rows(
    home_goals: IntArray, away_goals: IntArray, rep_home: IntArray, rep_away: IntArray
) -> list[dict[str, object]]:
    """How many matches ended with each scoreline up to 3-3, and with a side scoring 4+."""
    rows = []
    for home, away in SCORELINES:
        observed = float(np.sum((home_goals == home) & (away_goals == away)))
        replicated = np.sum((rep_home == home) & (rep_away == away), axis=1)
        rows.append(_row("scoreline", f"{home}-{away}", observed, replicated))
    observed = float(np.sum(np.maximum(home_goals, away_goals) >= _MAX_SCORE))
    replicated = np.sum(np.maximum(rep_home, rep_away) >= _MAX_SCORE, axis=1)
    rows.append(_row("scoreline", f"{_MAX_SCORE}+", observed, replicated))
    return rows


def outcome_rows(
    home_goals: IntArray, away_goals: IntArray, rep_home: IntArray, rep_away: IntArray
) -> list[dict[str, object]]:
    """How many matches were home wins, draws and away wins."""
    return [
        _row(
            "outcome",
            name,
            float(np.sum(compare(home_goals, away_goals))),
            np.sum(compare(rep_home, rep_away), axis=1),
        )
        for name, compare in (
            ("home_wins", np.greater),
            ("draws", np.equal),
            ("away_wins", np.less),
        )
    ]


def dispersion(goals: IntArray | FloatArray, rate: FloatArray) -> FloatArray:
    """Mean of (goals - rate)^2 / rate over matches, per draw. About 1 for Poisson goals."""
    result: FloatArray = np.mean((goals - rate) ** 2 / rate, axis=-1)
    return result


def dispersion_rows(
    home_goals: IntArray,
    away_goals: IntArray,
    rep_home: IntArray,
    rep_away: IntArray,
    home_rate: FloatArray,
    away_rate: FloatArray,
) -> list[dict[str, object]]:
    """Dispersion of home and away goals around each draw's expected goals."""
    return [
        _row(
            "dispersion",
            "home_goals",
            dispersion(home_goals, home_rate),
            dispersion(rep_home, home_rate),
        ),
        _row(
            "dispersion",
            "away_goals",
            dispersion(away_goals, away_rate),
            dispersion(rep_away, away_rate),
        ),
    ]


def club_rows(
    state: SeasonState, rep_home: IntArray, rep_away: IntArray
) -> list[dict[str, object]]:
    """Each club's goals for, goals against and points (before deductions)."""
    n_clubs = len(state.clubs)
    observed = season_totals(
        SeasonResults(
            n_clubs,
            state.played_home,
            state.played_away,
            state.played_home_goals[np.newaxis, :],
            state.played_away_goals[np.newaxis, :],
        )
    )
    replicated = season_totals(
        SeasonResults(n_clubs, state.played_home, state.played_away, rep_home, rep_away)
    )
    rows = []
    for name in ("goals_for", "goals_against", "points"):
        real = getattr(observed, name)[0]
        reps = getattr(replicated, name)
        for club, team_id in enumerate(state.clubs):
            rows.append(_row("club", name, float(real[club]), reps[:, club], team_id))
    return rows


@dataclass(frozen=True)
class Replicates:
    """Real goals beside replicated goals and the rates behind them.

    `home_goals` and `away_goals` hold the real scores (shape: matches). The rates and the
    replicated goals have one row per posterior draw (shape: draws x matches).
    """

    home_goals: IntArray
    away_goals: IntArray
    home_rate: FloatArray
    away_rate: FloatArray
    rep_home: IntArray
    rep_away: IntArray

    @classmethod
    def concat(cls, parts: Sequence["Replicates"]) -> "Replicates":
        """Join several sets of matches, pairing draw i of each into one replicate.

        This is valid for independent fits (e.g. separate seasons): together, draw i of
        each is one draw from the joint posterior of all the fits.
        """
        return cls(
            *(
                np.concatenate([getattr(part, field) for part in parts], axis=-1)
                for field in (
                    "home_goals",
                    "away_goals",
                    "home_rate",
                    "away_rate",
                    "rep_home",
                    "rep_away",
                )
            )
        )


def replicate(draws: Draws, state: SeasonState, rng: np.random.Generator) -> Replicates:
    """Replay the played matches in `state` once per posterior draw."""
    home_log_rate, away_log_rate = draws.log_rates(state.played_home, state.played_away)
    home_rate = np.exp(home_log_rate)
    away_rate = np.exp(away_log_rate)
    return Replicates(
        home_goals=state.played_home_goals,
        away_goals=state.played_away_goals,
        home_rate=home_rate,
        away_rate=away_rate,
        rep_home=rng.poisson(home_rate).astype(np.int64),
        rep_away=rng.poisson(away_rate).astype(np.int64),
    )


def match_rows(replicates: Replicates) -> list[dict[str, object]]:
    """The scoreline, outcome and dispersion checks."""
    goals = (
        replicates.home_goals,
        replicates.away_goals,
        replicates.rep_home,
        replicates.rep_away,
    )
    return [
        *scoreline_rows(*goals),
        *outcome_rows(*goals),
        *dispersion_rows(*goals, replicates.home_rate, replicates.away_rate),
    ]


def check(draws: Draws, state: SeasonState, rng: np.random.Generator) -> pl.DataFrame:
    """Every posterior predictive check for one fit, one row per statistic."""
    replicates = replicate(draws, state, rng)
    rows = [
        *match_rows(replicates),
        *club_rows(state, replicates.rep_home, replicates.rep_away),
    ]
    return pl.DataFrame(rows, schema_overrides={"team_id": pl.String})
