"""Command-line entry point: `python -m bayes_football <command>`.

Each pipeline step is a subcommand. The justfile wraps them, so `uv run just ingest` and
`uv run python -m bayes_football ingest` do the same thing.
"""

import json
import logging
import os
from importlib.metadata import version
from typing import Annotated

import cmdstanpy
import numpy as np
import polars as pl
import typer

from bayes_football import warehouse
from bayes_football.backtest import run_backtest
from bayes_football.config import (
    BACKTEST_DIR,
    CURRENT_SEASON,
    DBT_DIR,
    HISTORY_SEASONS,
    LATEST_DIR,
    WAREHOUSE_PATH,
)
from bayes_football.docs_check import find_gaps
from bayes_football.forecast import current_forecast
from bayes_football.ingest import Source
from bayes_football.ingest import ingest as run_ingest
from bayes_football.models import m1
from bayes_football.prior_predictive import (
    CANDIDATE_PRIORS,
    N_CLUBS,
    compare,
    real_seasons,
    season_metrics,
    simulate_seasons,
)
from bayes_football.simulate import DEFAULT_SEED, DEFAULT_SIMULATIONS

app = typer.Typer(no_args_is_help=True, help="Forecast the final EFL Championship table.")


@app.callback()
def main() -> None:
    """Run bayes-football pipeline steps."""
    # cmdstanpy logs every compile and chain at INFO; keep warnings and errors only. Its
    # get_logger() sets the logger up on first use, so the level is changed after that.
    cmdstanpy.utils.get_logger().setLevel(logging.WARNING)


@app.command("version")
def show_version() -> None:
    """Print the installed package version."""
    typer.echo(version("bayes-football"))


@app.command()
def ingest(
    source: Annotated[
        list[Source] | None,
        typer.Option(help="Source to ingest; repeat for several. Defaults to all of them."),
    ] = None,
) -> None:
    """Download source data to data/raw/ and load it into the warehouse's raw schema."""
    counts = run_ingest(source or list(Source))
    for table, rows in counts.items():
        typer.echo(f"raw.{table}: {rows} rows")


def run_dbt(args: list[str]) -> None:
    """Run a dbt command against this project through dbt's Python API.

    dbt runs in-process rather than through its `dbt` launcher, which some Windows security
    settings block. Exits with dbt's failure status if the command fails.
    """
    from dbt.cli.main import dbtRunner  # imported here: loading dbt takes a few seconds

    os.environ["BAYES_FOOTBALL_WAREHOUSE"] = str(WAREHOUSE_PATH)
    result = dbtRunner().invoke(
        [*args, "--project-dir", str(DBT_DIR), "--profiles-dir", str(DBT_DIR)]
    )
    if not result.success:
        raise typer.Exit(code=1)


@app.command()
def transform() -> None:
    """Build every dbt seed and model, running each model's tests as it goes (`dbt build`).

    --full-refresh recreates seed tables instead of reloading them into the existing table,
    so adding a column to a seed CSV just works. Nothing in the project is incremental, so
    it costs nothing else.
    """
    run_dbt(["build", "--full-refresh"])


@app.command()
def docs() -> None:
    """Generate the static dbt docs site (one self-contained HTML file)."""
    run_dbt(["docs", "generate", "--static"])
    typer.echo(f"dbt docs written to {DBT_DIR / 'target' / 'static_index.html'}")


@app.command("docs-check")
def docs_check(
    with_catalog: Annotated[
        bool,
        typer.Option(
            "--catalog/--no-catalog",
            help="Also check built tables' columns against the YAML. Needs a built warehouse.",
        ),
    ] = False,
) -> None:
    """Fail if any dbt source, seed, model, column, test or macro lacks a description."""
    run_dbt(["docs", "generate"] if with_catalog else ["parse"])
    target = DBT_DIR / "target"
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    catalog = (
        json.loads((target / "catalog.json").read_text(encoding="utf-8")) if with_catalog else None
    )
    gaps = find_gaps(manifest, catalog)
    for gap in gaps:
        typer.echo(f"Missing description: {gap}")
    if gaps:
        raise typer.Exit(code=1)
    typer.echo("Every dbt object in the project has a description.")


Simulations = Annotated[int, typer.Option(min=1, help="Number of simulated seasons per forecast.")]
Seed = Annotated[
    int, typer.Option(help="Random seed. The same seed and data give the same output.")
]


@app.command()
def simulate(simulations: Simulations = DEFAULT_SIMULATIONS, seed: Seed = DEFAULT_SEED) -> None:
    """Forecast the current season's final table with M0 and write it to outputs/latest/."""
    con = warehouse.connect()
    forecast = current_forecast(
        CURRENT_SEASON.label,
        warehouse.played_matches(con),
        warehouse.remaining_fixtures(con),
        warehouse.points_deductions(con),
        warehouse.season_zones(con),
        simulations,
        seed,
    )
    LATEST_DIR.mkdir(parents=True, exist_ok=True)
    forecast.positions.write_parquet(LATEST_DIR / "positions.parquet")
    forecast.zones.write_parquet(LATEST_DIR / "zones.parquet")
    typer.echo(f"Forecast for {CURRENT_SEASON.label} written to {LATEST_DIR}")


@app.command()
def backtest(simulations: Simulations = DEFAULT_SIMULATIONS, seed: Seed = DEFAULT_SEED) -> None:
    """Backtest M0 and closing odds on completed seasons and write to outputs/backtest/."""
    con = warehouse.connect()
    results = run_backtest(
        tuple(season.label for season in HISTORY_SEASONS),
        warehouse.played_matches(con),
        warehouse.closing_probabilities(con),
        warehouse.points_deductions(con),
        warehouse.season_zones(con),
        simulations,
        seed,
    )
    BACKTEST_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in vars(results).items():
        frame.write_parquet(BACKTEST_DIR / f"{name}.parquet")
    summary = (
        results.scores.filter(pl.col("zone").is_null())
        .group_by("metric", "model")
        .agg(pl.col("value").mean())
        .sort("metric", "model")
    )
    for metric, model, value in summary.iter_rows():
        typer.echo(f"{metric:<16} {model:<14} {value:.4f}")
    typer.echo(f"Backtest written to {BACKTEST_DIR}")


@app.command("prior-check")
def prior_check(seed: Seed = DEFAULT_SEED) -> None:
    """Compare M1's candidate priors with real seasons by simulating seasons from each."""
    rng = np.random.default_rng(seed)
    empty = np.zeros(0, dtype=np.int64)
    prior_metrics = {}
    for name, priors in CANDIDATE_PRIORS.items():
        # With no matches the posterior is the prior, so this samples from the prior.
        data = m1.stan_data(N_CLUBS, empty, empty, empty, empty, priors)
        draws, _ = m1.sample(data, chains=4, warmup=1000, draws_per_chain=1000, seed=seed)
        prior_metrics[name] = season_metrics(simulate_seasons(draws, rng))
    played = warehouse.played_matches(warehouse.connect())
    real = season_metrics(real_seasons(played, tuple(s.label for s in HISTORY_SEASONS)))
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200, fmt_str_lengths=40):
        typer.echo(compare(prior_metrics, real))


@app.command(context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def dbt(ctx: typer.Context) -> None:
    """Run any other dbt command, e.g. `python -m bayes_football dbt test --select dim_teams`."""
    run_dbt(list(ctx.args))
