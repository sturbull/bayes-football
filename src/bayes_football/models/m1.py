"""M1, a Bayesian Poisson model of goals with club attack and defence ratings.

The Stan program (stan/m1_poisson.stan) describes the model. This module prepares its data,
runs the sampler through cmdstanpy, and returns the posterior draws as numpy arrays. Stan
compiles the program the first time it's used, inside the project's container.
"""

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cmdstanpy
import numpy as np
import polars as pl
from numpy.typing import NDArray

from bayes_football.config import STAN_DIR
from bayes_football.models.poisson import outcome_probabilities

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

STAN_FILE = STAN_DIR / "m1_poisson.stan"

IntArray = NDArray[np.int64]
FloatArray = NDArray[np.float64]

# The diagnostics gate agreed for Phase 3: a fit is trusted only if every parameter has
# R-hat below MAX_RHAT and bulk and tail effective sample sizes above MIN_ESS, and the
# sampler reported no divergent transitions.
MAX_RHAT = 1.01
MIN_ESS = 400

# Posterior draws handled at once when computing outcome probabilities, which need a
# scoreline grid per draw and fixture; this keeps memory to tens of megabytes.
_DRAW_CHUNK = 500

# Sampler settings for real fits: 4 chains of 2,500 draws after 1,000 warm-up iterations
# each, giving 10,000 draws: one per simulated season.
CHAINS = 4
WARMUP = 1000
DRAWS_PER_CHAIN = 2500
# Stan's default target acceptance rate during warm-up. Higher values make the sampler take
# smaller steps, which can remove divergences at the cost of slower sampling.
ADAPT_DELTA = 0.8


@dataclass(frozen=True)
class Priors:
    """Normal priors on M1's parameters, all on the log goal-rate scale.

    `attack_scale` and `defence_scale` are the prior standard deviation of one club's rating;
    the ratings themselves are centred on zero by the sum-to-zero constraint.
    """

    intercept_loc: float
    intercept_scale: float
    home_loc: float
    home_scale: float
    attack_scale: float
    defence_scale: float


# Agreed after the prior predictive check (12 Dec 2026): intercept normal(0, 0.5) and home
# advantage normal(0.2, 0.2). The backtest chooses the attack and defence scale from these two.
PRIOR_OPTIONS = {
    "spread_0.25": Priors(0.0, 0.5, 0.2, 0.2, 0.25, 0.25),
    "spread_0.5": Priors(0.0, 0.5, 0.2, 0.2, 0.5, 0.5),
}
# Chosen by the Phase 3 backtest (12 Dec 2026): lower match log loss on 2021-22 to 2024-25,
# mostly from forecasting better before matchday 20. Live fits use these priors.
PRIORS_NAME = "spread_0.25"
PRIORS = PRIOR_OPTIONS[PRIORS_NAME]


def scoring_rate_prior(league_rate: float, priors: Priors = PRIORS) -> tuple[float, float]:
    """A gamma (shape, rate) for one club's goals per game that matches M1's attack prior.

    In M1 a club's scoring rate is the league's rate times exp(attack), with attack ~
    normal(0, attack_scale). The league's rate is learned from every club's matches, so
    for a single club the attack prior is what holds its estimate near average. That
    makes the rate lognormal around `league_rate`; the gamma returned has mean
    `league_rate` and the same coefficient of variation, sqrt(exp(attack_scale^2) - 1).
    Its rate parameter reads as the number of games' evidence the prior is worth.
    """
    shape = 1 / math.expm1(priors.attack_scale**2)
    return shape, shape / league_rate


@dataclass(frozen=True)
class Draws:
    """Posterior (or prior) draws of M1's parameters.

    `intercept` and `home` have shape (draws,); `attack` and `defence` have shape
    (draws, clubs), with clubs in the order of the indices passed to `stan_data`.
    """

    intercept: FloatArray
    home: FloatArray
    attack: FloatArray
    defence: FloatArray

    @property
    def n_draws(self) -> int:
        """How many draws there are."""
        return int(self.intercept.size)

    def every(self, step: int) -> "Draws":
        """Every `step`-th draw. Chains are stored one after another, so this keeps draws
        from every chain."""
        return Draws(
            self.intercept[::step], self.home[::step], self.attack[::step], self.defence[::step]
        )

    def log_rates(self, home: IntArray, away: IntArray) -> tuple[FloatArray, FloatArray]:
        """Log scoring rates of the home and away sides in each fixture, for every draw.

        `home` and `away` hold 0-based club indices; both results have shape (draws, matches).
        """
        intercept = self.intercept[:, np.newaxis]
        home_rate = intercept + self.home[:, np.newaxis] + self.attack[:, home]
        home_rate -= self.defence[:, away]
        away_rate = intercept + self.attack[:, away] - self.defence[:, home]
        return home_rate, away_rate


def stan_data(
    n_clubs: int,
    home: IntArray,
    away: IntArray,
    home_goals: IntArray,
    away_goals: IntArray,
    priors: "DataclassInstance",
) -> dict[str, Any]:
    """The Stan program's data block: the matches, then each field of `priors`.

    Club indices are 0-based here and 1-based in Stan. M2 uses this with its own priors.
    """
    return {
        "N_clubs": n_clubs,
        "N_matches": int(home.size),
        "home_club": (home + 1).tolist(),
        "away_club": (away + 1).tolist(),
        "home_goals": home_goals.tolist(),
        "away_goals": away_goals.tolist(),
        **asdict(priors),
    }


def sample(
    data: dict[str, Any],
    *,
    chains: int,
    warmup: int,
    draws_per_chain: int,
    seed: int,
    stan_file: Path = STAN_FILE,
    adapt_delta: float = ADAPT_DELTA,
) -> tuple[Draws, cmdstanpy.CmdStanMCMC]:
    """Run Stan's NUTS sampler and return the draws, plus the fit for diagnostics.

    `stan_file` can be another program with the same parameters, such as M2's.
    """
    model = cmdstanpy.CmdStanModel(stan_file=stan_file)
    fit = model.sample(
        data=data,
        chains=chains,
        iter_warmup=warmup,
        iter_sampling=draws_per_chain,
        seed=seed,
        adapt_delta=adapt_delta,
        show_progress=False,
    )
    draws = Draws(
        intercept=np.asarray(fit.stan_variable("intercept"), dtype=np.float64),
        home=np.asarray(fit.stan_variable("home"), dtype=np.float64),
        attack=np.asarray(fit.stan_variable("attack"), dtype=np.float64),
        defence=np.asarray(fit.stan_variable("defence"), dtype=np.float64),
    )
    return draws, fit


@dataclass(frozen=True)
class Diagnostics:
    """The worst value of each convergence diagnostic across M1's parameters.

    R-hat compares the spread within each chain with the spread between chains; near 1 means
    the chains agree. Effective sample size (ESS) is how many independent draws the
    correlated draws are worth, for the centre (bulk) and the extremes (tail). A divergence
    is a step where the sampler's simulation broke down, a sign it may have missed part of
    the posterior.
    """

    max_rhat: float
    min_ess_bulk: float
    min_ess_tail: float
    divergences: int

    @property
    def passed(self) -> bool:
        """Whether the fit meets the diagnostics gate."""
        return (
            self.max_rhat < MAX_RHAT
            and self.min_ess_bulk > MIN_ESS
            and self.min_ess_tail > MIN_ESS
            and self.divergences == 0
        )


def diagnose(fit: cmdstanpy.CmdStanMCMC) -> Diagnostics:
    """Summarise a fit's convergence diagnostics over its parameters (not the log density)."""
    summary = fit.summary().drop(index="lp__")
    divergences = fit.divergences
    return Diagnostics(
        max_rhat=float(summary["R_hat"].max()),
        min_ess_bulk=float(summary["ESS_bulk"].min()),
        min_ess_tail=float(summary["ESS_tail"].min()),
        divergences=int(divergences.sum()) if divergences is not None else 0,
    )


class DiagnosticsError(RuntimeError):
    """A fit failed the diagnostics gate, so its draws must not be used."""


def fit(
    n_clubs: int,
    home: IntArray,
    away: IntArray,
    home_goals: IntArray,
    away_goals: IntArray,
    priors: Priors,
    seed: int,
) -> tuple[Draws, Diagnostics]:
    """Fit M1 to played matches with the real-fit sampler settings, enforcing the gate.

    Raises DiagnosticsError rather than returning draws from a fit that fails the gate.
    """
    draws, stan_fit = sample(
        stan_data(n_clubs, home, away, home_goals, away_goals, priors),
        chains=CHAINS,
        warmup=WARMUP,
        draws_per_chain=DRAWS_PER_CHAIN,
        seed=seed,
    )
    diagnostics = diagnose(stan_fit)
    if not diagnostics.passed:
        raise DiagnosticsError(
            f"M1 failed the diagnostics gate (R-hat < {MAX_RHAT}, bulk and tail ESS > "
            f"{MIN_ESS}, no divergences): {diagnostics}"
        )
    return draws, diagnostics


def draws_frame(draws: Draws, clubs: tuple[str, ...]) -> pl.DataFrame:
    """Every draw as one row, for the scenario tool: intercept, home, then attack:<team_id>
    and defence:<team_id> for each club. Float32 halves the file and keeps more precision
    than the browser's simulation needs.
    """
    columns = {"intercept": draws.intercept, "home": draws.home}
    for index, club in enumerate(clubs):
        columns[f"attack:{club}"] = draws.attack[:, index]
    for index, club in enumerate(clubs):
        columns[f"defence:{club}"] = draws.defence[:, index]
    return pl.DataFrame(columns).cast(pl.Float32)


def draws_from_frame(frame: pl.DataFrame) -> tuple[Draws, tuple[str, ...]]:
    """The draws and club order in a frame written by `draws_frame`."""
    clubs = tuple(
        column.removeprefix("attack:") for column in frame.columns if column.startswith("attack:")
    )
    as_float = frame.cast(pl.Float64)
    draws = Draws(
        intercept=as_float["intercept"].to_numpy(),
        home=as_float["home"].to_numpy(),
        attack=as_float.select(f"attack:{club}" for club in clubs).to_numpy(),
        defence=as_float.select(f"defence:{club}" for club in clubs).to_numpy(),
    )
    return draws, clubs


def summarise(draws: Draws, clubs: tuple[str, ...]) -> pl.DataFrame:
    """Posterior mean, sd and 90% interval of every parameter, on the log scale.

    One row each for the intercept and home advantage (team_id null), then one per club for
    attack and for defence.
    """
    values = np.column_stack([draws.intercept, draws.home, draws.attack, draws.defence])
    lower, median, upper = np.quantile(values, [0.05, 0.5, 0.95], axis=0)
    return pl.DataFrame(
        {
            "parameter": ["intercept", "home"] + ["attack"] * len(clubs) + ["defence"] * len(clubs),
            "team_id": [None, None, *clubs, *clubs],
            "mean": values.mean(axis=0),
            "sd": values.std(axis=0, ddof=1),
            "q05": lower,
            "q50": median,
            "q95": upper,
        },
        schema_overrides={"team_id": pl.String},
    )


@dataclass(frozen=True)
class PoissonRatings:
    """A fitted M1 as a match model (see `bayes_football.models.MatchModel`).

    Forecasts carry the posterior uncertainty: outcome probabilities average over every
    draw, and simulated season s uses draw s, so each simulated season has its own
    plausible set of club ratings.
    """

    draws: Draws
    name: str

    def outcome_probabilities(self, home: IntArray, away: IntArray) -> FloatArray:
        """Home win, draw and away win probabilities, averaged over the posterior draws."""
        home_log_rate, away_log_rate = self.draws.log_rates(home, away)
        total = np.zeros((home.size, 3))
        for start in range(0, self.draws.n_draws, _DRAW_CHUNK):
            rows = slice(start, start + _DRAW_CHUNK)
            total += outcome_probabilities(
                np.exp(home_log_rate[rows]), np.exp(away_log_rate[rows])
            ).sum(axis=0)
        probabilities: FloatArray = total / self.draws.n_draws
        return probabilities

    def sample_goals(
        self, home: IntArray, away: IntArray, n_simulations: int, rng: np.random.Generator
    ) -> tuple[IntArray, IntArray]:
        """Poisson goals for each fixture, using posterior draw s for simulated season s.

        With more simulations than draws, the draws are reused in order.
        """
        draw = np.arange(n_simulations) % self.draws.n_draws
        home_log_rate, away_log_rate = self.draws.log_rates(home, away)
        return (
            rng.poisson(np.exp(home_log_rate[draw])).astype(np.int64),
            rng.poisson(np.exp(away_log_rate[draw])).astype(np.int64),
        )
