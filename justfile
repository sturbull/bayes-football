# Pipeline and development tasks. Run `uv run just --list` to see them all.
# GitHub Actions calls the same recipes, so local and CI runs match.

set windows-shell := ["powershell.exe", "-NoLogo", "-NoProfile", "-Command"]

# List the recipes
default:
    @just --list

# Build the environment from uv.lock and install the git pre-commit hook
setup:
    uv sync --locked
    uv run pre-commit install

# Format code and apply safe lint fixes
format:
    uv run ruff format .
    uv run ruff check --fix .

# Check formatting and lint rules without changing files
lint:
    uv run ruff format --check .
    uv run ruff check .

# Type-check src/ and tests/ with mypy (strict mode)
typecheck:
    uv run mypy

# Run the unit tests
test:
    uv run pytest

# Run the pre-commit hooks (file hygiene, ruff, mypy) on every file
hooks:
    uv run pre-commit run --all-files

# Run everything CI runs
check: hooks test
