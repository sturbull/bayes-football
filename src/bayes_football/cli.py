"""Command-line entry point: `python -m bayes_football <command>`.

Each pipeline step is a subcommand. The justfile wraps them, so `uv run just ingest` and
`uv run python -m bayes_football ingest` do the same thing.
"""

import json
import logging
import os
from dataclasses import asdict
from datetime import date
from importlib.metadata import version
from pathlib import Path
from typing import Annotated, Any

import cmdstanpy
import duckdb
import numpy as np
import polars as pl
import typer

from bayes_football import warehouse
from bayes_football.backtest import FAMILIES, ODDS_MODEL, choose_model, run_backtest
from bayes_football.config import (
    BACKTEST_DIR,
    CHECKS_DIR,
    CURRENT_SEASON,
    DBT_DIR,
    DBT_DOCS_PAGE,
    HISTORY_SEASONS,
    LATEST_DIR,
    RECOVERY_DIR,
    SITE_BUILD_DIR,
    SNAPSHOTS_DIR,
    WAREHOUSE_PATH,
)
from bayes_football.docs_check import find_gaps
from bayes_football.forecast import LIVE_MODELS, current_forecast, current_state
from bayes_football.history import (
    HISTORY_FILES,
    LIVE_FILE,
    History,
    live_match_forecasts,
    take_reading,
    update_history,
    wanted_readings,
)
from bayes_football.ingest import Source
from bayes_football.ingest import ingest as run_ingest
from bayes_football.models import m1, m2
from bayes_football.posterior_predictive import (
    Replicates,
    club_rows,
    match_rows,
    replicate,
)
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
from bayes_football.simulate import DEFAULT_SEED, DEFAULT_SIMULATIONS, SeasonState
from bayes_football.updates import manifest, results_changed, write_snapshot
from bayes_football.website import PREVIEW_PORT, build_site, serve_site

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
    typer.echo(f"dbt docs written to {DBT_DOCS_PAGE}")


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


def _current_state(con: duckdb.DuckDBPyConnection) -> SeasonState:
    """The current season as it stands after its last played match."""
    return current_state(
        CURRENT_SEASON.label,
        warehouse.played_matches(con),
        warehouse.remaining_fixtures(con),
        warehouse.points_deductions(con),
    )


def _m1_fit(state: SeasonState, seed: int) -> tuple[m1.Draws, m1.Diagnostics]:
    """M1 with its chosen priors, fitted to the season so far (diagnostics gate enforced)."""
    return m1.fit(
        len(state.clubs),
        state.played_home,
        state.played_away,
        state.played_home_goals,
        state.played_away_goals,
        m1.PRIORS,
        seed,
    )


@app.command()
def simulate(simulations: Simulations = DEFAULT_SIMULATIONS, seed: Seed = DEFAULT_SEED) -> None:
    """Forecast the current season's final table with M0, M1 and M2; write outputs/latest/."""
    con = warehouse.connect()
    state = _current_state(con)
    zones = warehouse.season_zones(con)
    forecasts = [
        current_forecast(state, fitter, zones, simulations, seed) for fitter in LIVE_MODELS
    ]
    LATEST_DIR.mkdir(parents=True, exist_ok=True)
    pl.concat(f.positions for f in forecasts).write_parquet(LATEST_DIR / "positions.parquet")
    pl.concat(f.zones for f in forecasts).write_parquet(LATEST_DIR / "zones.parquet")
    typer.echo(f"Forecast for {CURRENT_SEASON.label} written to {LATEST_DIR}")


@app.command()
def history(
    simulations: Simulations = DEFAULT_SIMULATIONS,
    seed: Seed = DEFAULT_SEED,
    rebuild: Annotated[
        bool, typer.Option(help="Take every reading again, e.g. after a result is corrected.")
    ] = False,
) -> None:
    """Refit the models after each matchday of the current season; write their history.

    Writes M1's rating and zone history, each model's match chances after each matchday, and
    the scores of every match forecast since the first matchday, with the closing odds
    alongside. Readings already in outputs/latest/ are reused, so a normal run fits only the
    matchdays added since the last. Every fit must pass the diagnostics gate; if one fails,
    nothing is written.
    """
    con = warehouse.connect()
    season = CURRENT_SEASON.label
    played = warehouse.played_matches(con).filter(season=season)
    remaining = warehouse.remaining_fixtures(con).filter(season=season)
    deductions = warehouse.points_deductions(con)
    zones = warehouse.season_zones(con).filter(season=season)
    paths = {name: LATEST_DIR / file for name, file in HISTORY_FILES.items()}
    stored = (
        None
        if rebuild or not all(path.exists() for path in paths.values())
        else History(**{name: pl.read_parquet(path) for name, path in paths.items()})
    )

    def take(as_of: date) -> History:
        typer.echo(f"Fitting M0, M1 and M2 to results up to {as_of}")
        return take_reading(season, as_of, played, remaining, deductions, zones, simulations, seed)

    wanted = wanted_readings(season, played)
    readings = update_history(wanted, stored, take)
    live = live_match_forecasts(readings.matches, played, warehouse.closing_probabilities(con))
    LATEST_DIR.mkdir(parents=True, exist_ok=True)
    for name, path in paths.items():
        getattr(readings, name).write_parquet(path)
    live.write_parquet(LATEST_DIR / LIVE_FILE)
    typer.echo(
        f"{wanted.height} readings and {live['match_id'].n_unique()} scored matches for "
        f"{season} written to {LATEST_DIR}"
    )


def _current_manifest(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """What a forecast made now would be made from: see `updates.manifest`."""
    season = CURRENT_SEASON.label
    return manifest(
        season,
        warehouse.played_matches(con).filter(season=season),
        warehouse.points_deductions(con).filter(season=season),
    )


@app.command("results-changed")
def results_changed_command() -> None:
    """Print true if this season's results or deductions have changed since the last update.

    Compares the warehouse with outputs/latest/manifest.json. The update workflow refits the
    models only when this prints true.
    """
    changed = results_changed(_current_manifest(warehouse.connect()), LATEST_DIR)
    typer.echo("true" if changed else "false")


@app.command()
def snapshot() -> None:
    """Copy the latest forecast's summary to outputs/snapshots/ and record it as up to date.

    Run after fit and simulate. Writes outputs/latest/manifest.json, so results-changed then
    prints false until the results change again.
    """
    folder = write_snapshot(_current_manifest(warehouse.connect()), LATEST_DIR, SNAPSHOTS_DIR)
    typer.echo(f"Snapshot written to {folder}")


@app.command()
def backtest(simulations: Simulations = DEFAULT_SIMULATIONS, seed: Seed = DEFAULT_SEED) -> None:
    """Backtest M0, M1, M2 and closing odds on completed seasons; write to outputs/backtest/.

    M1's prior scale and M2's prior on its spreads are each chosen by match log loss on every
    completed season but the last, and the chosen M1 and M2 are compared the same way. The
    last season is held out to score the chosen models on a season that played no part in
    choosing.
    """
    con = warehouse.connect()
    seasons = tuple(season.label for season in HISTORY_SEASONS)
    selection_seasons, holdout = seasons[:-1], seasons[-1]
    results = run_backtest(
        seasons,
        warehouse.played_matches(con),
        warehouse.closing_probabilities(con),
        warehouse.points_deductions(con),
        warehouse.season_zones(con),
        simulations,
        seed,
    )
    selection = pl.concat(
        choose_model(results.match_forecasts, candidates, selection_seasons).with_columns(
            family=pl.lit(family)
        )
        for family, candidates in FAMILIES.items()
    )
    chosen = selection.filter("chosen")["model"].to_list()
    headline = choose_model(results.match_forecasts, chosen, selection_seasons)
    BACKTEST_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in vars(results).items():
        frame.write_parquet(BACKTEST_DIR / f"{name}.parquet")
    selection.with_columns(seasons=pl.lit(", ".join(selection_seasons))).write_parquet(
        BACKTEST_DIR / "model_selection.parquet"
    )

    def summary(scores: pl.DataFrame) -> pl.DataFrame:
        """Mean of each score per model, with every match or table forecast weighted by n."""
        return (
            scores.filter(pl.col("zone").is_null())
            .group_by("metric", "model")
            .agg(((pl.col("value") * pl.col("n")).sum() / pl.col("n").sum()).alias("value"))
            .pivot(on="metric", index="model", values="value")
            .sort("model")
        )

    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200, float_precision=4):
        typer.echo(f"All seasons, {seasons[0]} to {seasons[-1]}:")
        typer.echo(summary(results.scores))
        typer.echo(
            f"Choosing each model's priors on {selection_seasons[0]} to {selection_seasons[-1]}:"
        )
        typer.echo(selection)
        typer.echo("The chosen M1 and M2 on the same seasons:")
        typer.echo(headline)
        typer.echo(f"Held-out season {holdout}:")
        typer.echo(
            summary(
                results.scores.filter(
                    pl.col("season") == holdout,
                    pl.col("model").is_in(["m0", *chosen, ODDS_MODEL]),
                )
            )
        )
    typer.echo(
        f"Chosen: {', '.join(chosen)}; better of the two: "
        f"{headline.filter('chosen')['model'].item()}. Backtest written to {BACKTEST_DIR}"
    )


@app.command("prior-check")
def prior_check(seed: Seed = DEFAULT_SEED) -> None:
    """Compare M1's and M2's candidate priors with real seasons by simulating seasons from
    each. M2's candidates also report their prior on the spread of attack ratings."""
    rng = np.random.default_rng(seed)
    empty = np.zeros(0, dtype=np.int64)
    prior_metrics = {}
    for name, priors in CANDIDATE_PRIORS.items():
        # With no matches the posterior is the prior, so this samples from the prior.
        data = m1.stan_data(N_CLUBS, empty, empty, empty, empty, priors)
        draws, _ = m1.sample(data, chains=4, warmup=1000, draws_per_chain=1000, seed=seed)
        prior_metrics[name] = season_metrics(simulate_seasons(draws, rng))
    for name, m2_priors in m2.CHECKED_PRIORS.items():
        data = m1.stan_data(N_CLUBS, empty, empty, empty, empty, m2_priors)
        draws, spreads, _ = m2.sample(data, chains=4, warmup=1000, draws_per_chain=1000, seed=seed)
        prior_metrics[f"m2_{name}"] = season_metrics(simulate_seasons(draws, rng))
        low, mid, high = np.quantile(spreads.attack, [0.05, 0.5, 0.95])
        typer.echo(f"m2_{name}: attack spread median {mid:.2f}, 90% [{low:.2f}, {high:.2f}]")
    played = warehouse.played_matches(warehouse.connect())
    real = season_metrics(real_seasons(played, tuple(s.label for s in HISTORY_SEASONS)))
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200, fmt_str_lengths=40):
        typer.echo(compare(prior_metrics, real))


@app.command()
def fit(seed: Seed = DEFAULT_SEED) -> None:
    """Fit M1 to the current season; write its ratings, diagnostics and draws to outputs/latest/.

    The draws are the ones `simulate` uses for M1, for the site's scenario tool. The fit must
    pass the diagnostics gate. If it fails, nothing is written, so the previous outputs stay
    in place, and the command exits with an error.
    """
    state = _current_state(warehouse.connect())
    draws, checks = _m1_fit(state, seed)
    labels = {
        "model": "m1",
        "priors": m1.PRIORS_NAME,
        "season": state.season,
        "as_of": state.as_of,
    }
    LATEST_DIR.mkdir(parents=True, exist_ok=True)
    m1.summarise(draws, state.clubs).with_columns(
        **{key: pl.lit(value) for key, value in labels.items()}
    ).write_parquet(LATEST_DIR / "m1_ratings.parquet")
    pl.DataFrame([labels | asdict(checks)]).write_parquet(LATEST_DIR / "m1_diagnostics.parquet")
    m1.draws_frame(draws, state.clubs).write_parquet(
        LATEST_DIR / "m1_draws.parquet", compression="snappy"
    )
    typer.echo(
        f"R-hat {checks.max_rhat:.4f}  ESS bulk {checks.min_ess_bulk:.0f}  "
        f"tail {checks.min_ess_tail:.0f}  divergences {checks.divergences}"
    )
    typer.echo(f"M1 fitted to {state.played_home.size} matches; written to {LATEST_DIR}")


@app.command()
def ppc(seed: Seed = DEFAULT_SEED) -> None:
    """Posterior predictive checks of M1 on the current season; writes outputs/checks/."""
    state = _current_state(warehouse.connect())
    draws, _ = _m1_fit(state, seed)
    labels = {
        "model": "m1",
        "priors": m1.PRIORS_NAME,
        "season": state.season,
        "as_of": state.as_of,
    }
    results = posterior_check(draws, state, np.random.default_rng(seed)).with_columns(
        **{key: pl.lit(value) for key, value in labels.items()}
    )
    CHECKS_DIR.mkdir(parents=True, exist_ok=True)
    results.write_parquet(CHECKS_DIR / "m1_ppc.parquet")
    columns = ["statistic", "observed", "replicated_q05", "replicated_median", "replicated_q95"]
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200, float_precision=2):
        typer.echo(
            results.filter(pl.col("group") != "club").select(
                "group", *columns, "percentile", "flagged"
            )
        )
        clubs = results.filter(pl.col("group") == "club")
        flagged = clubs.filter("flagged")
        typer.echo(f"Club totals flagged: {flagged.height} of {clubs.height}")
        if flagged.height:
            typer.echo(flagged.select("team_id", *columns, "percentile"))
    typer.echo(f"Checks written to {CHECKS_DIR}")


@app.command("ppc-history")
def ppc_history(seed: Seed = DEFAULT_SEED) -> None:
    """Posterior predictive checks of M1 on each completed season, and on all of them pooled.

    Each season gets its own M1 fit with the chosen priors. The pooled rows join replicate i
    of every season into one replicate of all their matches. Every 5th posterior draw is
    used (2,000 per season), which keeps memory down. Writes outputs/checks/.
    """
    con = warehouse.connect()
    played = warehouse.played_matches(con)
    fixtures = warehouse.remaining_fixtures(con)
    deductions = warehouse.points_deductions(con)
    frames = []
    parts = []
    for season in HISTORY_SEASONS:
        state = current_state(season.label, played, fixtures, deductions)
        draws, _ = _m1_fit(state, seed)
        rng = np.random.default_rng([seed, season.start_year])
        replicates = replicate(draws.every(5), state, rng)
        parts.append(replicates)
        rows = [
            *match_rows(replicates),
            *club_rows(state, replicates.rep_home, replicates.rep_away),
        ]
        frames.append(
            pl.DataFrame(rows, schema_overrides={"team_id": pl.String}).with_columns(
                season=pl.lit(season.label)
            )
        )
    frames.append(
        pl.DataFrame(match_rows(Replicates.concat(parts))).with_columns(
            team_id=pl.lit(None, dtype=pl.String), season=pl.lit("pooled")
        )
    )
    results = pl.concat(frames, how="diagonal").with_columns(
        model=pl.lit("m1"), priors=pl.lit(m1.PRIORS_NAME)
    )
    CHECKS_DIR.mkdir(parents=True, exist_ok=True)
    results.write_parquet(CHECKS_DIR / "m1_ppc_history.parquet")

    matches = results.filter(pl.col("group") != "club")
    percentiles = matches.pivot(on="season", index=["group", "statistic"], values="percentile")
    pooled = matches.filter(pl.col("season") == "pooled").select(
        "group",
        "statistic",
        pl.col("observed").alias("pooled_real"),
        pl.col("replicated_median").alias("pooled_replicated"),
    )
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200, float_precision=2):
        typer.echo("Percentile of the real value among the replicates:")
        typer.echo(pooled.join(percentiles, on=["group", "statistic"], maintain_order="left"))
        typer.echo(
            results.filter(pl.col("group") == "club")
            .group_by("season", maintain_order=True)
            .agg(pl.col("flagged").sum().alias("club_totals_flagged"), pl.len().alias("of"))
        )
    typer.echo(f"Checks written to {CHECKS_DIR}")


@app.command()
def crosscheck(seed: Seed = DEFAULT_SEED) -> None:
    """Fit M1 in Stan and in PyMC and check the posteriors agree (dev only, not run in CI)."""
    # PyMC is a development dependency, so it's imported only when this command runs.
    from bayes_football.models import crosscheck as pymc_check

    state = _current_state(warehouse.connect())
    match_data = (
        len(state.clubs),
        state.played_home,
        state.played_away,
        state.played_home_goals,
        state.played_away_goals,
    )
    _, stan_fit = m1.sample(
        m1.stan_data(*match_data, m1.PRIORS),
        chains=m1.CHAINS,
        warmup=m1.WARMUP,
        draws_per_chain=m1.DRAWS_PER_CHAIN,
        seed=seed,
    )
    if not m1.diagnose(stan_fit).passed:
        raise m1.DiagnosticsError("The Stan fit failed the diagnostics gate")
    pymc_posterior = pymc_check.sample(pymc_check.build_model(*match_data, m1.PRIORS), seed)
    results = pymc_check.compare(stan_fit, pymc_posterior).with_columns(
        priors=pl.lit(m1.PRIORS_NAME), season=pl.lit(state.season)
    )
    CHECKS_DIR.mkdir(parents=True, exist_ok=True)
    results.write_parquet(CHECKS_DIR / "m1_crosscheck.parquet")
    mean_gap = np.abs(results["mean_z"].to_numpy()).max()
    sd_gap = np.abs(results["sd_z"].to_numpy()).max()
    typer.echo(
        f"Largest gap in means {mean_gap:.2f} SE, in sds {sd_gap:.2f} SE; "
        f"{results['agrees'].sum()} of {results.height} parameters agree"
    )
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200, float_precision=3):
        typer.echo(
            results.filter(pl.col("parameter").is_in(["intercept", "home"])).select(
                "parameter", "stan_mean", "pymc_mean", "mean_z", "stan_sd", "pymc_sd", "sd_z"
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


def _build_site() -> list[Path]:
    """Build the website with a fresh warehouse connection, closed afterwards."""
    con = warehouse.connect()
    try:
        return build_site(con)
    finally:
        con.close()


@app.command()
def site(
    serve: Annotated[
        bool, typer.Option(help="Serve the site and rebuild it whenever a source file changes.")
    ] = False,
    port: Annotated[int, typer.Option(help="Port for --serve.")] = PREVIEW_PORT,
) -> None:
    """Build the website into site/_site/ from the warehouse and outputs/latest/."""
    pages = _build_site()
    typer.echo(f"Built {len(pages)} pages in {SITE_BUILD_DIR}")
    if serve:
        typer.echo(f"Serving at http://localhost:{port}; rebuilding on changes. Ctrl+C stops.")

        def rebuild() -> None:
            typer.echo(f"Rebuilt {len(_build_site())} pages")

        serve_site(rebuild, port=port)


@app.command(context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def dbt(ctx: typer.Context) -> None:
    """Run any other dbt command, e.g. `python -m bayes_football dbt test --select dim_teams`."""
    run_dbt(list(ctx.args))
