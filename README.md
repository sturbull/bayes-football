# bayes-football

Forecasts of the final 2026-27 EFL Championship table from Bayesian models, updated after every matchday.

It's a learning project and a worked example of an open analytics stack: a dbt data pipeline, hand-written Stan models, and a static website where you can test scenarios in the browser. The site will explain the Bayesian fundamentals as well as the model behind the current forecast.

**Status:** Phase 4, the website, is built; Phase 5, scheduled updates, is next. Forecasts come from M0, a baseline that treats every club as equal from here on, and M1, a Bayesian Poisson model of each club's attack and defence.

## Stack

| Layer | Tools |
|---|---|
| Environment | Python 3.13, uv, Docker |
| Data | football-data.co.uk, football-data.org, TheSportsDB |
| Warehouse and transform | DuckDB, dbt-core, SQLFluff |
| Models | Stan via cmdstanpy, cross-checked with PyMC |
| Site | Static HTML built with Jinja2, Observable Plot charts, hosted on GitHub Pages (planned) |
| Automation | just, pre-commit, GitHub Actions |

## Running it locally

You need [uv](https://docs.astral.sh/uv/) and [Docker](https://docs.docker.com/get-docker/). Every task runs inside the project's Linux container (`Dockerfile`, `compose.yaml`), which holds Python 3.13, the packages pinned in `uv.lock`, a C++ compiler and CmdStan. Stan needs the compiler, and the container gives the same toolchain on every machine and in CI. `just` sends each task to the container for you; the local `.venv` serves only `just` and your editor.

```sh
uv sync                 # create the local environment for just and the editor
uv run just setup       # build the image and install the git pre-commit hook
uv run just check       # run the hooks and tests, as CI does
uv run just --list      # show every task
```

To build the data pipeline, copy `.env.example` to `.env` and add a free [football-data.org API key](https://www.football-data.org/client/register). Then:

```sh
uv run just ingest      # download source data to data/raw/ and load it into DuckDB
uv run just transform   # build the dbt models and run their tests
uv run just docs-open   # generate the dbt docs site and open it
uv run just simulate    # forecast the current season and write outputs/latest/
uv run just backtest    # score forecasts on 2021-22 to 2025-26 and write outputs/backtest/
uv run just fit         # fit M1 to the current season; fails if the sampler diagnostics fail
uv run just history     # refit M0 and M1 after each matchday so far, for the history charts and live scores
```

The website is built from the warehouse, `outputs/latest/` and `outputs/backtest/`, so run the pipeline, `fit` and `history` first:

```sh
uv run just site        # build the site and preview it at http://localhost:4200, rebuilding on changes
uv run just site-build  # build the site into site/_site/ without serving it
```

Checks on the M1 model itself:

```sh
uv run just prior-check # simulate seasons from candidate priors and compare them with real ones
uv run just recovery    # fit M1 to simulated seasons and check it recovers the known ratings
uv run just ppc         # replay this season's matches from the fitted M1 and compare with reality
uv run just ppc-history # the same check on each completed season, and on all of them pooled
uv run just crosscheck  # fit M1 in PyMC too and check both give the same posterior (not in CI)
```

Forecasts use 10,000 simulated seasons and a fixed random seed, so the same data always gives the same output. Both commands take `--simulations` and `--seed`.

After a dependency change, rebuild the image with `uv run just image`. To run any other command in the container, use `docker compose run --rm app <command>`; for dbt, that is `docker compose run --rm app uv run python -m bayes_football dbt <command>`.

## Data

| Source | Used for |
|---|---|
| [football-data.co.uk](https://football-data.co.uk) | Results, match statistics, expected goals and bookmaker odds, 2021-22 onwards |
| [football-data.org](https://www.football-data.org) | The fixture list with kick-off times and scores |
| [TheSportsDB](https://www.thesportsdb.com) | Club colours |

Data provided by football-data.org. Raw provider data isn't committed to this repository; the pipeline downloads it on each run.

## Roadmap

| Phase | Adds | Status |
|---|---|---|
| 0 | Project foundation: environment, linting, type checks, tests, CI | Done |
| 1 | Data pipeline: ingestion, dbt models, tests and docs | Done |
| 2 | Season simulator, benchmark forecasts, scoring and backtests | Done |
| 3 | M1: a Bayesian Poisson model of goals (attack, defence, home advantage) | Done |
| 4 | Website: forecast, club pages, How it works, scenario tool, model log | Done |
| 5 | Scheduled updates after each matchday, and hosted dbt docs | Planned |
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

The site serves its own copies of the Barlow Condensed and Inter fonts (SIL Open Font Licence) and of d3 and Observable Plot (ISC licence); their licences are in `site/assets/`.
