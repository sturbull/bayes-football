"""Cross-check of M1: the same model written in PyMC and fitted by independent software.

Stan and PyMC share no code: different model languages, gradient engines and NUTS
implementations. If both give the same posterior for the same model and data, the Stan
program matches the model as written down, which parameter recovery can't show because it
uses the Stan program both to simulate and to fit.

PyMC's ZeroSumNormal(sigma) has covariance sigma^2 (I - J/K), the same convention as Stan's
sum_to_zero_vector under normal(0, sigma), so the same scale correction gives the same
prior.

PyMC is a development dependency: `just crosscheck` runs this locally, outside CI.
"""

import arviz as az
import cmdstanpy
import numpy as np
import polars as pl
import pymc as pm
from xarray import DataTree

from bayes_football.models.m1 import CHAINS, DRAWS_PER_CHAIN, WARMUP, IntArray, Priors

PARAMETERS = ("intercept", "home", "attack", "defence")
# Posterior means and sds agree when their gap is within this many combined Monte Carlo
# standard errors. Across ~200 comparisons, a gap this large arises by chance well under 1%
# of the time, while a modelling difference shows up as gaps of 10 or more.
MAX_Z = 4.0


def build_model(
    n_clubs: int,
    home: IntArray,
    away: IntArray,
    home_goals: IntArray,
    away_goals: IntArray,
    priors: Priors,
) -> pm.Model:
    """M1 in PyMC, with the same priors and likelihood as stan/m1_poisson.stan."""
    correction = np.sqrt(n_clubs / (n_clubs - 1))
    with pm.Model() as model:
        intercept = pm.Normal("intercept", priors.intercept_loc, priors.intercept_scale)
        home_advantage = pm.Normal("home", priors.home_loc, priors.home_scale)
        attack = pm.ZeroSumNormal("attack", sigma=priors.attack_scale * correction, shape=n_clubs)
        defence = pm.ZeroSumNormal(
            "defence", sigma=priors.defence_scale * correction, shape=n_clubs
        )
        pm.Poisson(
            "home_goals",
            mu=pm.math.exp(intercept + home_advantage + attack[home] - defence[away]),
            observed=home_goals,
        )
        pm.Poisson(
            "away_goals",
            mu=pm.math.exp(intercept + attack[away] - defence[home]),
            observed=away_goals,
        )
    return model


def sample(model: pm.Model, seed: int) -> DataTree:
    """PyMC's NUTS with the same chains, warm-up and draws as M1's real fits."""
    with model:
        posterior: DataTree = pm.sample(
            draws=DRAWS_PER_CHAIN,
            tune=WARMUP,
            chains=CHAINS,
            cores=CHAINS,
            random_seed=seed,
            progressbar=False,
        )
    return posterior


def _summary(posterior: DataTree, software: str) -> pl.DataFrame:
    """Mean, sd and their Monte Carlo standard errors for every parameter."""
    table = az.summary(posterior, var_names=list(PARAMETERS), kind="all")
    return pl.DataFrame(
        {
            "parameter": [str(label) for label in table.index],
            f"{software}_mean": table["mean"].to_numpy(dtype=float),
            f"{software}_sd": table["sd"].to_numpy(dtype=float),
            f"{software}_mcse_mean": table["mcse_mean"].to_numpy(dtype=float),
            f"{software}_mcse_sd": table["mcse_sd"].to_numpy(dtype=float),
        }
    )


def compare(stan_fit: cmdstanpy.CmdStanMCMC, pymc_posterior: DataTree) -> pl.DataFrame:
    """Stan and PyMC side by side; see `compare_summaries`."""
    return compare_summaries(
        _summary(az.from_cmdstanpy(stan_fit), "stan"), _summary(pymc_posterior, "pymc")
    )


def compare_summaries(stan: pl.DataFrame, pymc: pl.DataFrame) -> pl.DataFrame:
    """Join the two summaries and measure each gap in combined Monte Carlo standard errors.

    A parameter agrees when both its mean and its sd differ by less than MAX_Z standard
    errors. Raises ValueError if the fits don't have the same parameters.
    """
    joined = stan.join(pymc, on="parameter", how="full", coalesce=True, validate="1:1")
    if joined.null_count().sum_horizontal().item():
        raise ValueError("Stan and PyMC fits have different parameters")
    return joined.with_columns(
        mean_z=(pl.col("stan_mean") - pl.col("pymc_mean"))
        / (pl.col("stan_mcse_mean") ** 2 + pl.col("pymc_mcse_mean") ** 2).sqrt(),
        sd_z=(pl.col("stan_sd") - pl.col("pymc_sd"))
        / (pl.col("stan_mcse_sd") ** 2 + pl.col("pymc_mcse_sd") ** 2).sqrt(),
    ).with_columns(agrees=(pl.col("mean_z").abs() < MAX_Z) & (pl.col("sd_z").abs() < MAX_Z))
