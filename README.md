# bayes-football

Forecasts of the final 2026-27 EFL Championship table from Bayesian models, updated after every matchday.

It's a learning project and a worked example of an open analytics stack: a dbt data pipeline, hand-written Stan models, and a static website where you can test scenarios in the browser. The site will explain the Bayesian fundamentals as well as the model behind the current forecast.

**Status:** Phase 2, season simulator and backtests. The first forecasts come from M0, a baseline that treats every club as equal from here on; the Bayesian models follow in Phase 3.

## Stack

| Layer | Tools |
|---|---|
| Environment | Python 3.13, uv |
| Data | football-data.co.uk, football-data.org, TheSportsDB |
| Warehouse and transform | DuckDB, dbt-core, SQLFluff |
| Models | Stan via cmdstanpy, cross-checked with Bambi (planned) |
| Site | Quarto and Observable JS, hosted on GitHub Pages (planned) |
| Automation | just, pre-commit, GitHub Actions |

## Running it locally

You need [uv](https://docs.astral.sh/uv/). It installs Python 3.13 and every package at the versions pinned in `uv.lock`.

```sh
uv sync                 # create the environment
uv run just setup       # also install the git pre-commit hook
uv run just check       # run the hooks and tests, as CI does
uv run just --list      # show every task
```

To build the data pipeline, copy `.env.example` to `.env` and add a free [football-data.org API key](https://www.football-data.org/client/register). Then:

```sh
uv run just ingest      # download source data to data/raw/ and load it into DuckDB
uv run just transform   # build the dbt models and run their tests
uv run just docs        # generate the dbt docs site and open it
uv run just simulate    # forecast the current season and write outputs/latest/
uv run just backtest    # score forecasts on 2021-22 to 2025-26 and write outputs/backtest/
```

Forecasts use 10,000 simulated seasons and a fixed random seed, so the same data always gives the same output. Both commands take `--simulations` and `--seed`.

Tools run as `python -m <tool>` rather than through their own launchers, because some Windows security settings block the launchers uv generates. To run any other dbt command, use `uv run python -m bayes_football dbt <command>`.

## Data

| Source | Used for |
|---|---|
| [football-data.co.uk](https://football-data.co.uk) | Results, match statistics, expected goals and bookmaker odds, 2021-22 onwards |
| [football-data.org](https://www.football-data.org) | The fixture list with kick-off times and scores |
| [TheSportsDB](https://www.thesportsdb.com) | Club badges, kit images and colours |

Data provided by football-data.org. Club crests are the clubs' trade marks; this non-commercial project links to them for identification only. Raw provider data isn't committed to this repository; the pipeline downloads it on each run.

## Roadmap

| Phase | Adds | Status |
|---|---|---|
| 0 | Project foundation: environment, linting, type checks, tests, CI | Done |
| 1 | Data pipeline: ingestion, dbt models, tests and docs | Done |
| 2 | Season simulator, benchmark forecasts, scoring and backtests | In progress |
| 3 | M1: a Bayesian Poisson model of goals (attack, defence, home advantage) | Planned |
| 4 | Website: forecast, club pages, How it works, scenario tool, model log | Planned |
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
