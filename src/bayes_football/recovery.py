"""Parameter recovery for M1: does fitting find parameter values we know are right?

Each simulation draws "true" parameters from M1's prior, simulates half a season of results
from them, and fits M1 to those results. When the true values come from the same prior the
fit uses, Bayes' rule guarantees that x% posterior intervals contain the truth x% of the
time. Coverage well away from that points to a bug in the model code or a sampler that isn't
exploring the posterior. This is known as simulation-based calibration.
"""

from dataclasses import asdict, dataclass

import numpy as np
import polars as pl
from numpy.typing import NDArray

from bayes_football.models.m1 import Draws, Priors, diagnose, sample, stan_data

IntArray = NDArray[np.int64]
FloatArray = NDArray[np.float64]

N_CLUBS = 24
# Central posterior intervals whose coverage is checked.
INTERVALS = (0.5, 0.9)


@dataclass(frozen=True)
class RecoveryResults:
    """One row per parameter per simulation, and one row per fit with its diagnostics."""

    parameters: pl.DataFrame
    fits: pl.DataFrame


def draw_truth(priors: Priors, n_clubs: int, rng: np.random.Generator) -> Draws:
    """One set of true parameters drawn from the prior, as a single draw.

    Independent normal ratings with the mean subtracted have exactly the distribution of
    Stan's sum-to-zero vector under the same normal prior, including the scale correction.
    """
    correction = np.sqrt(n_clubs / (n_clubs - 1))

    def ratings(scale: float) -> FloatArray:
        values = rng.normal(0.0, scale * correction, n_clubs)
        return (values - values.mean())[np.newaxis, :]

    return Draws(
        intercept=np.array([rng.normal(priors.intercept_loc, priors.intercept_scale)]),
        home=np.array([rng.normal(priors.home_loc, priors.home_scale)]),
        attack=ratings(priors.attack_scale),
        defence=ratings(priors.defence_scale),
    )


def half_season(n_clubs: int, rng: np.random.Generator) -> tuple[IntArray, IntArray]:
    """Every pair of clubs meeting once, with a random home side: each club plays n - 1."""
    first, second = np.triu_indices(n_clubs, k=1)
    swap = rng.random(first.size) < 0.5
    home = np.where(swap, second, first).astype(np.int64)
    away = np.where(swap, first, second).astype(np.int64)
    return home, away


def simulate_goals(
    truth: Draws, home: IntArray, away: IntArray, rng: np.random.Generator
) -> tuple[IntArray, IntArray]:
    """Poisson goals for each fixture from a single set of parameters."""
    home_log_rate, away_log_rate = truth.log_rates(home, away)
    return (
        rng.poisson(np.exp(home_log_rate[0])).astype(np.int64),
        rng.poisson(np.exp(away_log_rate[0])).astype(np.int64),
    )


def parameter_table(truth: Draws, posterior: Draws) -> pl.DataFrame:
    """Each parameter's true value beside its posterior mean, sd and central intervals."""
    n_clubs = truth.attack.shape[1]
    true = np.concatenate([truth.intercept, truth.home, truth.attack[0], truth.defence[0]])
    draws = np.column_stack(
        [posterior.intercept, posterior.home, posterior.attack, posterior.defence]
    )
    columns: dict[str, object] = {
        "parameter": ["intercept", "home"] + ["attack"] * n_clubs + ["defence"] * n_clubs,
        "club": [None, None, *range(n_clubs), *range(n_clubs)],
        "true_value": true,
        "posterior_mean": draws.mean(axis=0),
        "posterior_sd": draws.std(axis=0, ddof=1),
    }
    for width in INTERVALS:
        lower, upper = np.quantile(draws, [(1 - width) / 2, (1 + width) / 2], axis=0)
        columns[f"covered_{round(width * 100)}"] = (lower <= true) & (true <= upper)
    return pl.DataFrame(columns, schema_overrides={"club": pl.Int64})


def recover(
    name: str,
    priors: Priors,
    n_simulations: int,
    seed: int,
    *,
    chains: int = 4,
    warmup: int = 1000,
    draws_per_chain: int = 1000,
) -> RecoveryResults:
    """Run `n_simulations` simulate-and-fit rounds with one set of priors."""
    parameters = []
    fits = []
    for simulation in range(n_simulations):
        rng = np.random.default_rng([seed, simulation])
        truth = draw_truth(priors, N_CLUBS, rng)
        home, away = half_season(N_CLUBS, rng)
        home_goals, away_goals = simulate_goals(truth, home, away, rng)
        data = stan_data(N_CLUBS, home, away, home_goals, away_goals, priors)
        posterior, fit = sample(
            data,
            chains=chains,
            warmup=warmup,
            draws_per_chain=draws_per_chain,
            seed=int(rng.integers(2**31)),
        )
        labels = {"priors": name, "simulation": simulation}
        parameters.append(
            parameter_table(truth, posterior).with_columns(
                **{key: pl.lit(value) for key, value in labels.items()}
            )
        )
        diagnostics = diagnose(fit)
        fits.append(labels | asdict(diagnostics) | {"passed": diagnostics.passed})
    return RecoveryResults(
        parameters=pl.concat(parameters).select(
            "priors", "simulation", pl.exclude("priors", "simulation")
        ),
        fits=pl.DataFrame(fits),
    )


def coverage_summary(parameters: pl.DataFrame) -> pl.DataFrame:
    """Coverage and precision for each set of priors and each parameter group."""
    return parameters.group_by("priors", "parameter", maintain_order=True).agg(
        pl.len().alias("checks"),
        *(pl.col(f"covered_{round(w * 100)}").mean() for w in INTERVALS),
        pl.col("posterior_sd").mean().alias("mean_posterior_sd"),
        pl.corr("true_value", "posterior_mean").alias("true_vs_estimate_correlation"),
    )
