"""Tests for the PyMC cross-check of M1 (no sampling)."""

import numpy as np
import polars as pl
import pymc as pm
import pytest

from bayes_football.models.crosscheck import MAX_Z, build_model, compare_summaries
from bayes_football.models.m1 import Priors


def _summary(software: str, means: list[float], sds: list[float]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "parameter": ["intercept", "home"],
            f"{software}_mean": means,
            f"{software}_sd": sds,
            f"{software}_mcse_mean": [0.003, 0.004],
            f"{software}_mcse_sd": [0.002, 0.002],
        }
    )


def test_compare_summaries_measures_gaps_in_standard_errors() -> None:
    stan = _summary("stan", [0.170, 0.250], [0.050, 0.070])
    # The intercept gap is 0.005 / sqrt(2 x 0.003^2) = 1.18 SE; home's is 0.04 / 0.0057 = 7.1.
    pymc = _summary("pymc", [0.165, 0.210], [0.050, 0.070])
    table = compare_summaries(stan, pymc)
    assert table["mean_z"].to_list() == pytest.approx([1.1785, 7.0711], abs=1e-3)
    assert table["sd_z"].to_list() == pytest.approx([0.0, 0.0])
    assert table["agrees"].to_list() == [True, False]
    assert MAX_Z == 4.0


def test_compare_summaries_rejects_mismatched_parameters() -> None:
    stan = _summary("stan", [0.1, 0.2], [0.05, 0.07])
    pymc = _summary("pymc", [0.1, 0.2], [0.05, 0.07]).with_columns(
        parameter=pl.Series(["intercept", "attack[0]"])
    )
    with pytest.raises(ValueError, match="different parameters"):
        compare_summaries(stan, pymc)


def test_pymc_prior_matches_m1_scales() -> None:
    empty = np.zeros(0, dtype=np.int64)
    model = build_model(24, empty, empty, empty, empty, Priors(0.0, 0.5, 0.2, 0.2, 0.25, 0.5))
    attack, defence = pm.draw([model["attack"], model["defence"]], draws=20_000, random_seed=3)
    # Each club's rating has the stated scale as its sd, and the ratings sum to zero.
    assert attack.std(axis=0).mean() == pytest.approx(0.25, rel=0.03)
    assert defence.std(axis=0).mean() == pytest.approx(0.5, rel=0.03)
    assert np.abs(attack.sum(axis=1)).max() < 1e-9
