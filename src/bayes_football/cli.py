"""Command-line entry point: `python -m bayes_football <command>`.

Each pipeline step is a subcommand. The justfile wraps them, so `uv run just ingest` and
`uv run python -m bayes_football ingest` do the same thing.
"""

import json
import logging
import os
from dataclasses import asdict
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
    CHECKS_DIR,
    CURRENT_SEASON,
    DBT_DIR,
    HISTORY_SEASONS,
    LATEST_DIR,
    RECOVERY_DIR,
    WAREHOUSE_PATH,
)
from bayes_football.docs_check import find_gaps
from bayes_football.forecast import current_forecast, current_state
from bayes_football.ingest import Source
from bayes_football.ingest import ingest as run_ingest
from bayes_football.models import m1
from bayes_football.posterior_predictive import check as posterior_check
from bayes_football.prior_predictive import (
    CANDIDATE_PRIORS,
    N_CLUBS,
    compare,
    real_seasons,
    season_metrics,
    simulate_seasons,
)
from bayes_football.recovery import coverage_summary, recover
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


@app.command()
def fit(seed: Seed = DEFAULT_SEED) -> None:
    """Fit M1 to the current season with each prior option and write outputs/latest/.

    Every fit must pass the diagnostics gate. If any fails, nothing is written, so the
    previous outputs stay in place, and the command exits with an error.
    """
    con = warehouse.connect()
    state = current_state(
        CURRENT_SEASON.label,
        warehouse.played_matches(con),
        warehouse.remaining_fixtures(con),
        warehouse.points_deductions(con),
    )
    ratings = []
    diagnostics = []
    for name, priors in m1.PRIOR_OPTIONS.items():
        draws, checks = m1.fit(
            len(state.clubs),
            state.played_home,
            state.played_away,
            state.played_home_goals,
            state.played_away_goals,
            priors,
            seed,
        )
        labels = {"model": "m1", "priors": name, "season": state.season, "as_of": state.as_of}
        ratings.append(
            m1.summarise(draws, state.clubs).with_columns(
                **{k: pl.lit(v) for k, v in labels.items()}
            )
        )
        diagnostics.append(labels | asdict(checks))
    LATEST_DIR.mkdir(parents=True, exist_ok=True)
    pl.concat(ratings).write_parquet(LATEST_DIR / "m1_ratings.parquet")
    pl.DataFrame(diagnostics).write_parquet(LATEST_DIR / "m1_diagnostics.parquet")
    for row in diagnostics:
        typer.echo(
            f"{row['priors']:<12} R-hat {row['max_rhat']:.4f}  ESS bulk {row['min_ess_bulk']:.0f}"
            f"  tail {row['min_ess_tail']:.0f}  divergences {row['divergences']}"
        )
    typer.echo(f"M1 fitted to {state.played_home.size} matches; written to {LATEST_DIR}")


@app.command()
def ppc(seed: Seed = DEFAULT_SEED) -> None:
    """Posterior predictive checks of M1 on the current season; writes outputs/checks/."""
    con = warehouse.connect()
    state = current_state(
        CURRENT_SEASON.label,
        warehouse.played_matches(con),
        warehouse.remaining_fixtures(con),
        warehouse.points_deductions(con),
    )
    rng = np.random.default_rng(seed)
    checks = []
    for name, priors in m1.PRIOR_OPTIONS.items():
        draws, _ = m1.fit(
            len(state.clubs),
            state.played_home,
            state.played_away,
            state.played_home_goals,
            state.played_away_goals,
            priors,
            seed,
        )
        labels = {"model": "m1", "priors": name, "season": state.season, "as_of": state.as_of}
        checks.append(
            posterior_check(draws, state, rng).with_columns(
                **{key: pl.lit(value) for key, value in labels.items()}
            )
        )
    results = pl.concat(checks)
    CHECKS_DIR.mkdir(parents=True, exist_ok=True)
    results.write_parquet(CHECKS_DIR / "m1_ppc.parquet")
    columns = ["statistic", "observed", "replicated_q05", "replicated_median", "replicated_q95"]
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200, float_precision=2):
        for name in m1.PRIOR_OPTIONS:
            fit_checks = results.filter(pl.col("priors") == name)
            typer.echo(f"Priors {name}")
            typer.echo(
                fit_checks.filter(pl.col("group") != "club").select(
                    "group", *columns, "percentile", "flagged"
                )
            )
            clubs = fit_checks.filter(pl.col("group") == "club")
            flagged = clubs.filter("flagged")
            typer.echo(f"Club totals flagged: {flagged.height} of {clubs.height}")
            if flagged.height:
                typer.echo(flagged.select("team_id", *columns, "percentile"))
    typer.echo(f"Checks written to {CHECKS_DIR}")


@app.command()
def crosscheck(seed: Seed = DEFAULT_SEED) -> None:
    """Fit M1 in Stan and in PyMC and check the posteriors agree (dev only, not run in CI)."""
    # PyMC is a development dependency, so it's imported only when this command runs.
    from bayes_football.models import crosscheck as pymc_check

    con = warehouse.connect()
    state = current_state(
        CURRENT_SEASON.label,
        warehouse.played_matches(con),
        warehouse.remaining_fixtures(con),
        warehouse.points_deductions(con),
    )
    match_data = (
        len(state.clubs),
        state.played_home,
        state.played_away,
        state.played_home_goals,
        state.played_away_goals,
    )
    comparisons = []
    for name, priors in m1.PRIOR_OPTIONS.items():
        _, stan_fit = m1.sample(
            m1.stan_data(*match_data, priors),
            chains=m1.CHAINS,
            warmup=m1.WARMUP,
            draws_per_chain=m1.DRAWS_PER_CHAIN,
            seed=seed,
        )
        if not m1.diagnose(stan_fit).passed:
            raise m1.DiagnosticsError(f"Stan fit with {name} failed the diagnostics gate")
        pymc_posterior = pymc_check.sample(pymc_check.build_model(*match_data, priors), seed)
        comparison = pymc_check.compare(stan_fit, pymc_posterior)
        comparisons.append(
            comparison.with_columns(priors=pl.lit(name), season=pl.lit(state.season))
        )
        mean_gap = np.abs(comparison["mean_z"].to_numpy()).max()
        sd_gap = np.abs(comparison["sd_z"].to_numpy()).max()
        typer.echo(
            f"{name:<12} largest gap in means {mean_gap:.2f} SE, in sds {sd_gap:.2f} SE; "
            f"{comparison['agrees'].sum()} of {comparison.height} parameters agree"
        )
    results = pl.concat(comparisons)
    CHECKS_DIR.mkdir(parents=True, exist_ok=True)
    results.write_parquet(CHECKS_DIR / "m1_crosscheck.parquet")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200, float_precision=3):
        typer.echo(
            results.filter(pl.col("parameter").is_in(["intercept", "home"])).select(
                "priors",
                "parameter",
                "stan_mean",
                "pymc_mean",
                "mean_z",
                "stan_sd",
                "pymc_sd",
                "sd_z",
            )
        )
    if not results["agrees"].all():
        typer.echo("Stan and PyMC disagree beyond Monte Carlo error", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"Stan and PyMC agree; written to {CHECKS_DIR}")


@app.command()
def recovery(
    simulations: Annotated[int, typer.Option(help="Simulated seasons per set of priors.")] = 50,
    seed: Seed = DEFAULT_SEED,
) -> None:
    """Check M1 recovers known parameters, and write the results to outputs/recovery/."""
    runs = [recover(name, priors, simulations, seed) for name, priors in m1.PRIOR_OPTIONS.items()]
    parameters = pl.concat([run.parameters for run in runs])
    fits = pl.concat([run.fits for run in runs])
    RECOVERY_DIR.mkdir(parents=True, exist_ok=True)
    parameters.write_parquet(RECOVERY_DIR / "m1_parameters.parquet")
    fits.write_parquet(RECOVERY_DIR / "m1_fits.parquet")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200, float_precision=3):
        typer.echo(coverage_summary(parameters))
        typer.echo(
            fits.group_by("priors", maintain_order=True).agg(
                pl.len().alias("fits"),
                pl.col("passed").sum().alias("passed_gate"),
                pl.col("max_rhat").max(),
                pl.col("min_ess_bulk").min(),
                pl.col("min_ess_tail").min(),
                pl.col("divergences").sum(),
            )
        )
    typer.echo(f"Recovery written to {RECOVERY_DIR}")


@app.command(context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def dbt(ctx: typer.Context) -> None:
    """Run any other dbt command, e.g. `python -m bayes_football dbt test --select dim_teams`."""
    run_dbt(list(ctx.args))
