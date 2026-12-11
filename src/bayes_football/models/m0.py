"""M0, the equal-strength baseline.

Every remaining match is treated as a match between two average clubs. Home goals follow a
Poisson distribution with the league's average home goals per match so far this season, and
away goals the same with the away average. Clubs differ only in the points they've already
won. Any model that knows something about club strength should beat it.
"""

from dataclasses import dataclass
from typing import Self

import numpy as np
from numpy.typing import NDArray

# Scorelines up to this many goals per side are summed when turning goal rates into outcome
# probabilities. The chance of more is below 1e-12 at Championship scoring rates.
_MAX_GOALS = 20


def _poisson_pmf(rate: float) -> NDArray[np.float64]:
    """Probabilities of 0 to _MAX_GOALS goals for a Poisson distribution with this mean."""
    goals = np.arange(_MAX_GOALS + 1)
    log_factorial = np.concatenate(([0.0], np.cumsum(np.log(goals[1:]))))
    return np.asarray(np.exp(goals * np.log(rate) - rate - log_factorial), dtype=np.float64)


@dataclass(frozen=True)
class EqualStrength:
    """League-average home and away scoring rates, the same for every fixture."""

    home_rate: float
    away_rate: float
    name: str = "m0"

    @classmethod
    def fit(cls, home_goals: NDArray[np.int64], away_goals: NDArray[np.int64]) -> Self:
        """Estimate the two rates as average home and away goals in the matches given."""
        if home_goals.size == 0:
            raise ValueError("M0 needs at least one played match to estimate scoring rates")
        return cls(home_rate=float(home_goals.mean()), away_rate=float(away_goals.mean()))

    def outcome_probabilities(
        self, home: NDArray[np.int64], away: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        """Home win, draw and away win probabilities, identical for every fixture."""
        scorelines = np.outer(_poisson_pmf(self.home_rate), _poisson_pmf(self.away_rate))
        # Rows are home goals and columns away goals, so the lower triangle is home wins.
        outcome = np.array(
            [np.tril(scorelines, -1).sum(), np.trace(scorelines), np.triu(scorelines, 1).sum()]
        )
        outcome /= outcome.sum()
        return np.tile(outcome, (home.size, 1))

    def sample_goals(
        self,
        home: NDArray[np.int64],
        away: NDArray[np.int64],
        n_simulations: int,
        rng: np.random.Generator,
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """Independent Poisson draws of home and away goals for every fixture."""
        shape = (n_simulations, home.size)
        return (
            rng.poisson(self.home_rate, shape).astype(np.int64),
            rng.poisson(self.away_rate, shape).astype(np.int64),
        )
