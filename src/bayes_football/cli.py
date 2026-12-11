"""Command-line entry point: `python -m bayes_football <command>`.

Each pipeline step is a subcommand. The justfile wraps them, so `uv run just ingest` and
`uv run python -m bayes_football ingest` do the same thing.
"""

import json
import os
import webbrowser
from importlib.metadata import version
from typing import Annotated

import typer

from bayes_football.config import DBT_DIR, WAREHOUSE_PATH
from bayes_football.docs_check import find_gaps
from bayes_football.ingest import Source
from bayes_football.ingest import ingest as run_ingest

app = typer.Typer(no_args_is_help=True, help="Forecast the final EFL Championship table.")


@app.callback()
def main() -> None:
    """Run bayes-football pipeline steps."""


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
def docs(open_browser: Annotated[bool, typer.Option("--open/--no-open")] = False) -> None:
    """Generate the static dbt docs site (one self-contained HTML file)."""
    run_dbt(["docs", "generate", "--static"])
    page = DBT_DIR / "target" / "static_index.html"
    typer.echo(f"dbt docs written to {page}")
    if open_browser:
        webbrowser.open(page.as_uri())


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


@app.command(context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def dbt(ctx: typer.Context) -> None:
    """Run any other dbt command, e.g. `python -m bayes_football dbt test --select dim_teams`."""
    run_dbt(list(ctx.args))
