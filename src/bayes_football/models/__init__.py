"""Match models: each turns a fixture into outcome probabilities and simulated scorelines.

Every model fits differently, but the simulator and the backtest only need the two methods in
`MatchModel`, so any model with them can be forecast and scored the same way.
"""

from typing import Protocol

import numpy as np
from numpy.typing import NDArray

# Column order of every outcome-probability array: home win, draw, away win.
OUTCOMES = ("home", "draw", "away")


class MatchModel(Protocol):
    """What the simulator and the backtest need from a fitted match model."""

    @property
    def name(self) -> str:
        """Short identifier used in outputs, e.g. 'm0'."""
        ...

    def outcome_probabilities(
        self, home: NDArray[np.int64], away: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        """Probability of a home win, draw and away win for each fixture (shape: fixtures x 3).

        `home` and `away` are club indices, as in `bayes_football.table`.
        """
        ...

    def sample_goals(
        self,
        home: NDArray[np.int64],
        away: NDArray[np.int64],
        n_simulations: int,
        rng: np.random.Generator,
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """Draw home and away goals for each fixture (each shape: simulations x fixtures)."""
        ...
