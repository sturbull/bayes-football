from importlib.metadata import version

from typer.testing import CliRunner

from bayes_football.cli import app

runner = CliRunner()


def test_version_prints_installed_version() -> None:
    result = runner.invoke(app, ["version"])

    assert result.exit_code == 0
    assert result.stdout.strip() == version("bayes-football")


def test_no_arguments_shows_help() -> None:
    result = runner.invoke(app, [])

    assert "Forecast the final EFL Championship table." in result.stdout
