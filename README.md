# bayes-football

Forecasts of the final 2026-27 EFL Championship table from Bayesian models, updated after every matchday.

It's a learning project and a worked example of an open analytics stack: a dbt data pipeline, hand-written Stan models, and a static website where you can test scenarios in the browser. The site will explain the Bayesian fundamentals as well as the model behind the current forecast.

**Status:** Phase 0, project foundation. There are no forecasts yet.

## Stack

| Layer | Tools |
|---|---|
| Environment | Python 3.13, uv |
| Data | football-data.co.uk, football-data.org, TheSportsDB (planned) |
| Transform | dbt-core with DuckDB |
| Models | Stan via cmdstanpy, cross-checked with Bambi |
| Site | Quarto and Observable JS, hosted on GitHub Pages |
| Automation | just, pre-commit, GitHub Actions |

## Running it locally

You need [uv](https://docs.astral.sh/uv/). It installs Python 3.13 and every package at the versions pinned in `uv.lock`.

```sh
uv sync                 # create the environment
uv run just setup       # also install the git pre-commit hook
uv run just check       # run the hooks and tests, as CI does
uv run just --list      # show every task
```

## Roadmap

| Phase | Adds | Status |
|---|---|---|
| 0 | Project foundation: environment, linting, type checks, tests, CI | In progress |
| 1 | Data pipeline: ingestion, dbt models and tests, hosted dbt docs | Planned |
| 2 | Season simulator, benchmark forecasts, scoring and backtests | Planned |
| 3 | M1: a Bayesian Poisson model of goals (attack, defence, home advantage) | Planned |
| 4 | Website: forecast, club pages, How it works, scenario tool, model log | Planned |
| 5 | Scheduled updates after each matchday | Planned |
| 6 | First public release, followed by the M2 hierarchical model | Planned |

Later work will add:

- low-score corrections
- team strength that changes over the season
- informative priors from previous seasons
- expected goals (xG)
- play-off simulation
- player and transfer data

## Licence

Code is released under the [MIT licence](LICENSE). Site text, write-ups and model outputs are released under [CC BY 4.0](LICENSE-content).
