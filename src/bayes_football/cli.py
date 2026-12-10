"""Command-line entry point. Each pipeline step becomes a subcommand as it is built."""

from importlib.metadata import version

import typer

app = typer.Typer(no_args_is_help=True, help="Forecast the final EFL Championship table.")


@app.callback()
def main() -> None:
    """Run bayes-football pipeline steps."""


@app.command("version")
def show_version() -> None:
    """Print the installed package version."""
    typer.echo(version("bayes-football"))
