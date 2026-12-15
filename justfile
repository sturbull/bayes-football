# Pipeline and development tasks. Run `uv run just --list` to see them all.
# GitHub Actions calls the same recipes, so local and CI runs match.
#
# Every recipe runs in the project's Docker container (Dockerfile, compose.yaml). On Windows,
# `windows-shell` sends each recipe line to a fresh container; inside the container, and in
# CI, which runs `just` in the container, the lines run directly. Recipes marked [script] run
# on the Windows host instead: they set up the host or open files there.

set windows-shell := ["docker", "compose", "run", "--rm", "app", "sh", "-c"]

# List the recipes
default:
    @just --list

# Build the container image, the editor's .venv, and point git at the commit hook (host)
[script("powershell.exe", "-NoLogo", "-NoProfile", "-File")]
[extension(".ps1")]
setup:
    docker compose build
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    uv sync --locked
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    git config core.hooksPath .githooks

# Rebuild the container image, e.g. after a dependency change (host)
[script("powershell.exe", "-NoLogo", "-NoProfile", "-File")]
[extension(".ps1")]
image:
    docker compose build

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

# Fit M1 to the current season (diagnostics gate enforced) and write outputs/latest/
fit:
    uv run python -m bayes_football fit

# Refit M0 and M1 after each matchday this season; write history and live scores to outputs/latest/
history:
    uv run python -m bayes_football history

# Print true if this season's results have changed since the last update (needs a built warehouse)
results-changed:
    @uv run python -m bayes_football results-changed

# Copy the forecast summary to outputs/snapshots/ and mark the results as up to date
snapshot:
    uv run python -m bayes_football snapshot

# Posterior predictive checks of M1 on the current season; writes outputs/checks/
ppc:
    uv run python -m bayes_football ppc

# Posterior predictive checks of M1 on each completed season and pooled; writes outputs/checks/
ppc-history:
    uv run python -m bayes_football ppc-history

# Fit M1 in Stan and PyMC and check they agree (dev only; not run in CI)
crosscheck:
    uv run python -m bayes_football crosscheck

# Simulate seasons from M1's candidate priors and compare them with real seasons
prior-check:
    uv run python -m bayes_football prior-check

# Check M1 recovers known parameters from simulated seasons and write outputs/recovery/
recovery:
    uv run python -m bayes_football recovery

# Ingest, then transform
pipeline: ingest transform

# Build the website into site/_site/ (needs the warehouse and outputs/latest/)
site-build:
    uv run python -m bayes_football site

# Preview the website at http://localhost:4200, rebuilding on changes (host; the container serves it)
[script("powershell.exe", "-NoLogo", "-NoProfile", "-File")]
[extension(".ps1")]
site:
    docker compose run --rm --service-ports app uv run python -m bayes_football site --serve

# Generate the static dbt docs
docs:
    uv run python -m bayes_football docs

# Open the generated dbt docs in a browser (host)
[script("powershell.exe", "-NoLogo", "-NoProfile", "-File")]
[extension(".ps1")]
docs-open: docs
    Invoke-Item dbt/target/static_index.html

# Fail if any dbt object or built column lacks a description (needs a built warehouse)
docs-check:
    uv run python -m bayes_football docs-check --catalog

# Format code, apply safe lint fixes, and fix SQL style
format:
    uv run ruff format . && uv run ruff check --fix . && uv run python -m sqlfluff fix dbt/models dbt/tests

# Check formatting and lint rules without changing files
lint:
    uv run ruff format --check . && uv run ruff check . && uv run python -m sqlfluff lint dbt/models dbt/tests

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
