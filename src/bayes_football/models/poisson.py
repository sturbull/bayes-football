"""Outcome probabilities when each side's goals follow an independent Poisson distribution."""

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

# Scorelines up to this many goals per side are summed. The chance of more is below 1e-12 at
# Championship scoring rates.
MAX_GOALS = 20
_GOALS = np.arange(MAX_GOALS + 1)
_LOG_FACTORIAL = np.concatenate(([0.0], np.cumsum(np.log(_GOALS[1:]))))


def _pmf(rate: FloatArray) -> FloatArray:
    """Probabilities of 0 to MAX_GOALS goals for each rate (shape: rate.shape + (goals,))."""
    rate = rate[..., np.newaxis]
    pmf: FloatArray = np.exp(_GOALS * np.log(rate) - rate - _LOG_FACTORIAL)
    return pmf


def outcome_probabilities(home_rate: FloatArray, away_rate: FloatArray) -> FloatArray:
    """Home win, draw and away win probabilities for each pair of scoring rates.

    The rates can have any (matching) shape; the result adds a last axis of length 3. The
    three probabilities are normalised to sum to 1, absorbing the tiny mass beyond MAX_GOALS.
    """
    home = _pmf(home_rate)
    away = _pmf(away_rate)
    # P(home = k) x P(away < k), summed over k, is a home win; and the same the other way.
    home_win = np.sum(home[..., 1:] * np.cumsum(away, axis=-1)[..., :-1], axis=-1)
    away_win = np.sum(away[..., 1:] * np.cumsum(home, axis=-1)[..., :-1], axis=-1)
    draw = np.sum(home * away, axis=-1)
    outcomes = np.stack([home_win, draw, away_win], axis=-1)
    normalised: FloatArray = outcomes / outcomes.sum(axis=-1, keepdims=True)
    return normalised
