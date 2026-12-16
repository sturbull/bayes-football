# bayes-football

Forecasts of the final 2026-27 EFL Championship table from Bayesian models, updated after every matchday.

It's a learning project and a worked example of an open analytics stack: a dbt data pipeline, hand-written Stan models, and a static website where you can test scenarios in the browser. The site also explains the Bayesian fundamentals behind the forecast and logs how each model version scores.

**Site:** [sturbull.github.io/bayes-football](https://sturbull.github.io/bayes-football/), with the dbt docs at [/dbt-docs/](https://sturbull.github.io/bayes-football/dbt-docs/index.html).

**Status:** Phase 6, the first public release. Forecasts come from M0, a baseline that treats every club as equal from here on; M1, a Bayesian Poisson model of each club's attack and defence; and M2, a hierarchical version of M1 that learns from the results how far apart the clubs are. M1 is the main forecast.

## Stack

| Layer | Tools |
|---|---|
| Environment | Python 3.13, uv, Docker |
| Data | football-data.co.uk, football-data.org, TheSportsDB |
| Warehouse and transform | DuckDB, dbt-core, SQLFluff |
| Models | Stan via cmdstanpy, cross-checked with PyMC |
| Site | Static HTML built with Jinja2, Observable Plot charts, hosted on GitHub Pages |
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
uv run just history     # refit M0, M1 and M2 after each matchday so far, for the history charts and live scores
```

The website is built from the warehouse, `outputs/latest/` and `outputs/backtest/`, so run the pipeline, `fit` and `history` first. If `docs` has generated the dbt docs, the site serves them at `dbt-docs/` and links to them as "Data pipeline".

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

## Scheduled updates

`.github/workflows/update.yml` runs at 22:17 and 06:17 UTC every day. It downloads the data, rebuilds the warehouse and runs `just results-changed`, which compares this season's results and points deductions with the fingerprint in `outputs/latest/manifest.json`. If they've changed, it runs `fit`, `simulate`, `history` and `snapshot`, commits `outputs/` to main and deploys the site with the dbt docs to GitHub Pages. If `fit` fails its diagnostics gate, the run fails and the site keeps the previous forecast. A push to main, or a manual run from the Actions tab, deploys the site too; a manual run can force a refit.

Each update keeps a copy of the forecast's summary in `outputs/snapshots/<date of the latest result>/`, so there's a record of what the site showed.

The workflow needs the `FOOTBALL_DATA_ORG_API_KEY` secret, Pages set to deploy from GitHub Actions (Settings → Pages → Source), and permission to push to main. GitHub switches scheduled workflows off after 60 days without a commit, so re-enable it in the Actions tab at the start of each season.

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
| 5 | Scheduled updates after each matchday, and hosted dbt docs | Done |
| 6 | First public release, followed by the M2 hierarchical model | In progress |

Later work will add:

- a correlation between each club's attack and defence
- low-score corrections
- team strength that changes over the season
- informative priors from previous seasons
- expected goals (xG)
- play-off simulation
- player and transfer data

## Licence

Code is released under the [MIT licence](LICENSE). Site text, write-ups and model outputs are released under [CC BY 4.0](LICENSE-content).

The site serves its own copies of the Barlow Condensed and Inter fonts (SIL Open Font Licence), d3 and Observable Plot (ISC licence), and KaTeX and hyparquet (MIT licence); their licences are in `site/assets/`.
