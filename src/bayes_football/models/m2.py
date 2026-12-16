"""M2, M1 with partial pooling: the spread of the club ratings is learned from the results.

The Stan program (stan/m2_hierarchical.stan) describes the model. It has M1's parameters,
so its draws are M1's `Draws` and forecast the same way, plus the two spreads,
sigma_attack and sigma_defence.
"""

from dataclasses import dataclass

import cmdstanpy
import numpy as np
from numpy.typing import NDArray

from bayes_football.config import STAN_DIR
from bayes_football.models import m1
from bayes_football.models.m1 import Diagnostics, DiagnosticsError, Draws, IntArray

STAN_FILE = STAN_DIR / "m2_hierarchical.stan"

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Priors:
    """M2's priors: M1's normal priors on the intercept and home advantage, and half-normal
    priors on the spreads, sigma ~ normal(0, scale) restricted to positive values."""

    intercept_loc: float
    intercept_scale: float
    home_loc: float
    home_scale: float
    sigma_attack_scale: float
    sigma_defence_scale: float


def _priors(sigma_scale: float) -> Priors:
    """M1's agreed intercept and home priors with half-normal(0, `sigma_scale`) spreads."""
    base = m1.PRIORS
    return Priors(
        base.intercept_loc,
        base.intercept_scale,
        base.home_loc,
        base.home_scale,
        sigma_scale,
        sigma_scale,
    )


# Candidates for the prior predictive check. A half-normal(0, s) puts half its weight below
# 0.67s and 95% below 1.96s.
CHECKED_PRIORS = {f"sigma_{scale}": _priors(scale) for scale in (0.25, 0.5, 1.0)}
# The two that passed the check (15 Dec 2026); the backtest chooses between them, as it did
# for M1's spread. Half-normal(0, 1) expected 4.6 goals a match and 119-point champions.
PRIOR_OPTIONS = {name: CHECKED_PRIORS[name] for name in ("sigma_0.25", "sigma_0.5")}
# Chosen by the Phase 6 backtest (15 Dec 2026): lower match log loss on 2021-22 to 2024-25,
# though only just. Live fits use these priors.
PRIORS_NAME = "sigma_0.5"
PRIORS = PRIOR_OPTIONS[PRIORS_NAME]


@dataclass(frozen=True)
class Spreads:
    """Draws of the two spreads, each of shape (draws,)."""

    attack: FloatArray
    defence: FloatArray


# The sampler's target acceptance rate, raised from Stan's default of 0.8 (15 Dec 2026). At
# 0.8, 2 of the 90 backtest fits had a divergence, both where a spread was estimated small
# from many matches; at 0.95 none did.
ADAPT_DELTA = 0.95


def sample(
    data: dict[str, object],
    *,
    chains: int,
    warmup: int,
    draws_per_chain: int,
    seed: int,
) -> tuple[Draws, Spreads, cmdstanpy.CmdStanMCMC]:
    """Run Stan's NUTS sampler on M2 and return the ratings, the spreads and the fit."""
    draws, fit = m1.sample(
        data,
        chains=chains,
        warmup=warmup,
        draws_per_chain=draws_per_chain,
        seed=seed,
        stan_file=STAN_FILE,
        adapt_delta=ADAPT_DELTA,
    )
    spreads = Spreads(
        attack=np.asarray(fit.stan_variable("sigma_attack"), dtype=np.float64),
        defence=np.asarray(fit.stan_variable("sigma_defence"), dtype=np.float64),
    )
    return draws, spreads, fit


def fit(
    n_clubs: int,
    home: IntArray,
    away: IntArray,
    home_goals: IntArray,
    away_goals: IntArray,
    priors: Priors,
    seed: int,
) -> tuple[Draws, Spreads, Diagnostics]:
    """Fit M2 to played matches with M1's sampler settings and diagnostics gate.

    Raises DiagnosticsError rather than returning draws from a fit that fails the gate.
    """
    draws, spreads, stan_fit = sample(
        m1.stan_data(n_clubs, home, away, home_goals, away_goals, priors),
        chains=m1.CHAINS,
        warmup=m1.WARMUP,
        draws_per_chain=m1.DRAWS_PER_CHAIN,
        seed=seed,
    )
    diagnostics = m1.diagnose(stan_fit)
    if not diagnostics.passed:
        raise DiagnosticsError(
            f"M2 failed the diagnostics gate (R-hat < {m1.MAX_RHAT}, bulk and tail ESS > "
            f"{m1.MIN_ESS}, no divergences): {diagnostics}"
        )
    return draws, spreads, diagnostics
