"""Download Championship fixtures and the league table from the football-data.org API (v4).

The free tier covers the Championship (competition code ELC) but needs an API key, read from
the FOOTBALL_DATA_ORG_API_KEY environment variable or the repo's .env file. Anywhere this data
is shown must carry the credit "Data provided by football-data.org".
"""

import os
from pathlib import Path

import httpx
from dotenv import load_dotenv

from bayes_football.config import REPO_ROOT, Season
from bayes_football.ingest.http import get_with_retry

API_URL = "https://api.football-data.org/v4"
COMPETITION = "ELC"
API_KEY_ENV = "FOOTBALL_DATA_ORG_API_KEY"
RESOURCES = ("matches", "standings")


class MissingApiKeyError(RuntimeError):
    """Raised when no football-data.org API key is configured."""


def api_key_from_env(env_file: Path = REPO_ROOT / ".env") -> str:
    """Return the API key, loading .env first. Values already in the environment win."""
    load_dotenv(env_file, override=False)
    key = os.environ.get(API_KEY_ENV, "").strip()
    if not key:
        raise MissingApiKeyError(
            f"No football-data.org API key. Register for a free key at "
            f"https://www.football-data.org/client/register and add "
            f"{API_KEY_ENV}=<your key> to the .env file in the repo root."
        )
    return key


def resource_path(dest_dir: Path, season: Season, resource: str) -> Path:
    """Where one response is saved, e.g. ELC_2026-27_matches.json."""
    return dest_dir / f"{COMPETITION}_{season.label}_{resource}.json"


def download(client: httpx.Client, season: Season, api_key: str, dest_dir: Path) -> list[Path]:
    """Save the season's matches and standings responses as JSON and return the paths."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for resource in RESOURCES:
        response = get_with_retry(
            client,
            f"{API_URL}/competitions/{COMPETITION}/{resource}",
            headers={"X-Auth-Token": api_key},
            params={"season": str(season.start_year)},
        )
        path = resource_path(dest_dir, season, resource)
        path.write_bytes(response.content)
        paths.append(path)
    return paths
