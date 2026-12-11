"""Scores for probability forecasts. For every score here, lower is better."""

import numpy as np
import polars as pl
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def ranked_probability_score(probabilities: FloatArray, outcomes: NDArray[np.int64]) -> FloatArray:
    """Ranked probability score (RPS) of forecasts over ordered outcomes, one per forecast.

    `probabilities` has one row per forecast and one column per outcome, in their natural order
    (home win, draw, away win; or league positions 1 to 24). `outcomes` gives the index of the
    outcome that happened. RPS compares the cumulative forecast with the cumulative outcome, so
    probability placed near the actual outcome costs less than probability placed far from it.
    Scaled to run from 0 (all probability on what happened) to 1.
    """
    n_outcomes = probabilities.shape[1]
    occurred = np.zeros_like(probabilities)
    occurred[np.arange(outcomes.size), outcomes] = 1.0
    gap = np.cumsum(probabilities, axis=1) - np.cumsum(occurred, axis=1)
    return np.asarray(np.sum(gap[:, :-1] ** 2, axis=1) / (n_outcomes - 1), dtype=np.float64)


def log_loss(probabilities: FloatArray, outcomes: NDArray[np.int64]) -> FloatArray:
    """Minus the log of the probability each forecast gave to what happened."""
    return np.asarray(-np.log(probabilities[np.arange(outcomes.size), outcomes]), dtype=np.float64)


def brier_score(probability: FloatArray, occurred: NDArray[np.bool_]) -> FloatArray:
    """Squared gap between the forecast probability of an event and whether it happened."""
    return np.asarray((probability - occurred) ** 2, dtype=np.float64)


def calibration_table(
    probability: FloatArray, occurred: NDArray[np.bool_], n_bins: int = 10
) -> pl.DataFrame:
    """Compare forecast probabilities with how often the events happened.

    Forecasts are grouped into equal-width probability bins. In a well-calibrated set of
    forecasts, the events in each bin happen about as often as the bin's mean forecast. Bins
    with no forecasts are left out.
    """
    bins = np.minimum((probability * n_bins).astype(np.int64), n_bins - 1)
    # numpy's bincount adds values in a fixed order, so reruns give bit-identical means.
    n = np.bincount(bins, minlength=n_bins)
    forecast_sum = np.bincount(bins, probability, minlength=n_bins)
    occurred_sum = np.bincount(bins, occurred.astype(np.float64), minlength=n_bins)
    used = np.flatnonzero(n)
    return pl.DataFrame(
        {
            "bin_lower": used / n_bins,
            "bin_upper": (used + 1) / n_bins,
            "n": n[used],
            "mean_forecast": forecast_sum[used] / n[used],
            "observed_rate": occurred_sum[used] / n[used],
        }
    )
