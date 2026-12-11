"""Download club details (badge, kit image, colours, stadium) from TheSportsDB.

The free API key ('123') can't list every club in the Championship, so each club is fetched
by its TheSportsDB ID, read from the team map seed. The free key allows roughly 30 requests a
minute and blocks clients that go over it, so requests are spaced out.
"""

import csv
import time
from collections.abc import Callable, Iterable
from pathlib import Path

import httpx

from bayes_football.ingest.http import get_with_retry

API_URL = "https://www.thesportsdb.com/api/v1/json/123"
REQUEST_INTERVAL_SECONDS = 2.5


def team_ids_from_seed(seed_path: Path) -> list[str]:
    """TheSportsDB IDs of the clubs in the team map seed that have one."""
    with seed_path.open(newline="", encoding="utf-8") as seed:
        return [row["tsdb_team_id"] for row in csv.DictReader(seed) if row["tsdb_team_id"]]


def team_path(dest_dir: Path, team_id: str) -> Path:
    """Where one club's response is saved, e.g. team_133599.json."""
    return dest_dir / f"team_{team_id}.json"


def download(
    client: httpx.Client,
    team_ids: Iterable[str],
    dest_dir: Path,
    sleep: Callable[[float], None] = time.sleep,
) -> list[Path]:
    """Save one JSON response per club and return the paths.

    Files from an earlier run are removed first, so clubs that have left the seed (for
    example after relegation) don't linger in the raw data.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    for old in dest_dir.glob("team_*.json"):
        old.unlink()
    paths = []
    for index, team_id in enumerate(team_ids):
        if index:
            sleep(REQUEST_INTERVAL_SECONDS)
        response = get_with_retry(
            client, f"{API_URL}/lookupteam.php", params={"id": team_id}, sleep=sleep
        )
        path = team_path(dest_dir, team_id)
        path.write_bytes(response.content)
        paths.append(path)
    return paths
