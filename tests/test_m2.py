"""Tests for M2's priors, sampling settings and diagnostics gate (no Stan sampling)."""

from typing import Any

import numpy as np
import pytest

from bayes_football.models import m1, m2
from bayes_football.models.m1 import Diagnostics, DiagnosticsError, Draws

PRIORS = m2.Priors(0.1, 0.2, 0.3, 0.4, 0.25, 0.5)
EMPTY = np.zeros(0, dtype=np.int64)


def _draws() -> Draws:
    return Draws(
        intercept=np.array([0.1, 0.3]),
        home=np.array([0.2, 0.2]),
        attack=np.array([[0.5, -0.5], [0.3, -0.3]]),
        defence=np.array([[-0.1, 0.1], [0.1, -0.1]]),
    )


class _Fit:
    """Stands in for a cmdstanpy fit, holding only the spreads."""

    def stan_variable(self, name: str) -> np.ndarray[Any, np.dtype[np.float64]]:
        return {"sigma_attack": np.array([0.2, 0.3]), "sigma_defence": np.array([0.1, 0.4])}[name]


def test_stan_data_holds_the_spread_priors() -> None:
    data = m1.stan_data(4, EMPTY, EMPTY, EMPTY, EMPTY, PRIORS)
    assert data["sigma_attack_scale"] == 0.25
    assert data["sigma_defence_scale"] == 0.5
    assert "attack_scale" not in data


def test_prior_options_keep_m1s_intercept_and_home_priors() -> None:
    assert set(m2.PRIOR_OPTIONS) == {"sigma_0.25", "sigma_0.5"}
    assert set(m2.CHECKED_PRIORS) == {*m2.PRIOR_OPTIONS, "sigma_1.0"}
    for priors in m2.CHECKED_PRIORS.values():
        assert priors.intercept_scale == m1.PRIORS.intercept_scale
        assert priors.home_loc == m1.PRIORS.home_loc
        assert priors.sigma_attack_scale == priors.sigma_defence_scale


def test_sample_runs_m2s_program_and_returns_the_spreads(monkeypatch: pytest.MonkeyPatch) -> None:
    settings: dict[str, Any] = {}

    def sample(data: dict[str, Any], **kwargs: Any) -> tuple[Draws, _Fit]:
        settings.update(kwargs)
        return _draws(), _Fit()

    monkeypatch.setattr(m1, "sample", sample)
    draws, spreads, _ = m2.sample({}, chains=1, warmup=1, draws_per_chain=2, seed=3)
    assert settings["stan_file"] == m2.STAN_FILE
    assert settings["adapt_delta"] == m2.ADAPT_DELTA
    assert draws.n_draws == 2
    assert spreads.attack.tolist() == [0.2, 0.3]
    assert spreads.defence.tolist() == [0.1, 0.4]


@pytest.mark.parametrize("divergences", [0, 1])
def test_fit_enforces_the_diagnostics_gate(
    monkeypatch: pytest.MonkeyPatch, divergences: int
) -> None:
    diagnostics = Diagnostics(1.001, 5000, 5000, divergences)
    monkeypatch.setattr(m1, "sample", lambda data, **settings: (_draws(), _Fit()))
    monkeypatch.setattr(m1, "diagnose", lambda fit: diagnostics)
    if divergences == 0:
        draws, spreads, checks = m2.fit(2, EMPTY, EMPTY, EMPTY, EMPTY, PRIORS, seed=1)
        assert checks == diagnostics
        assert draws.n_draws == spreads.attack.size == 2
    else:
        with pytest.raises(DiagnosticsError, match="M2 failed the diagnostics gate"):
            m2.fit(2, EMPTY, EMPTY, EMPTY, EMPTY, PRIORS, seed=1)
