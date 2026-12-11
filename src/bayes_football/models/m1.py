"""M1, a Bayesian Poisson model of goals with club attack and defence ratings.

The Stan program (stan/m1_poisson.stan) describes the model. This module prepares its data,
runs the sampler through cmdstanpy, and returns the posterior draws as numpy arrays. Stan
compiles the program the first time it's used, inside the project's container.
"""

from dataclasses import asdict, dataclass
from typing import Any

import cmdstanpy
import numpy as np
from numpy.typing import NDArray

from bayes_football.config import STAN_DIR

STAN_FILE = STAN_DIR / "m1_poisson.stan"

IntArray = NDArray[np.int64]
FloatArray = NDArray[np.float64]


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
    priors: Priors,
) -> dict[str, Any]:
    """The Stan program's data block. Club indices are 0-based here and 1-based in Stan."""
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
) -> tuple[Draws, cmdstanpy.CmdStanMCMC]:
    """Run Stan's NUTS sampler and return the draws, plus the fit for diagnostics."""
    model = cmdstanpy.CmdStanModel(stan_file=STAN_FILE)
    fit = model.sample(
        data=data,
        chains=chains,
        iter_warmup=warmup,
        iter_sampling=draws_per_chain,
        seed=seed,
        show_progress=False,
    )
    draws = Draws(
        intercept=np.asarray(fit.stan_variable("intercept"), dtype=np.float64),
        home=np.asarray(fit.stan_variable("home"), dtype=np.float64),
        attack=np.asarray(fit.stan_variable("attack"), dtype=np.float64),
        defence=np.asarray(fit.stan_variable("defence"), dtype=np.float64),
    )
    return draws, fit
