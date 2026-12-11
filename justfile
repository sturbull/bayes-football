# Pipeline and development tasks. Run `uv run just --list` to see them all.
# GitHub Actions calls the same recipes, so local and CI runs match.
#
# Python tools run as `python -m <tool>` rather than through their own .exe launchers,
# because some Windows security settings block the launchers uv generates.

set windows-shell := ["powershell.exe", "-NoLogo", "-NoProfile", "-Command"]

# List the recipes
default:
    @just --list

# Build the environment from uv.lock and install the git pre-commit hook
setup:
    uv sync --locked
    uv run python -m pre_commit install

# Download source data and load it into the warehouse's raw schema
ingest:
    uv run python -m bayes_football ingest

# Build dbt seeds and models and run their tests
transform:
    uv run python -m bayes_football transform

# Forecast the current season with M0 and write outputs/latest/
simulate:
    uv run python -m bayes_football simulate

# Backtest the models on completed seasons and write outputs/backtest/
backtest:
    uv run python -m bayes_football backtest

# Ingest, then transform
pipeline: ingest transform

# Generate the static dbt docs and open them in a browser
docs:
    uv run python -m bayes_football docs --open

# Fail if any dbt object or built column lacks a description (needs a built warehouse)
docs-check:
    uv run python -m bayes_football docs-check --catalog

# Format code, apply safe lint fixes, and fix SQL style
format:
    uv run ruff format .
    uv run ruff check --fix .
    uv run python -m sqlfluff fix dbt/models dbt/tests

# Check formatting and lint rules without changing files
lint:
    uv run ruff format --check .
    uv run ruff check .
    uv run python -m sqlfluff lint dbt/models dbt/tests

# Type-check src/ and tests/ with mypy (strict mode)
typecheck:
    uv run python -m mypy

# Run the unit tests
test:
    uv run python -m pytest

# Run the pre-commit hooks on every file
hooks:
    uv run python -m pre_commit run --all-files

# Run everything CI runs
check: hooks test
