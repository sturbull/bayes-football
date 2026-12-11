"""Download Championship results, match statistics and odds from football-data.co.uk.

There is one CSV per season at https://football-data.co.uk/mmz4281/<code>/E1.csv, where E1 is
the Championship and <code> is the season (2627 for 2026-27). Column meanings are listed at
https://football-data.co.uk/notes.txt.
"""

from collections.abc import Iterable
from pathlib import Path

import httpx

from bayes_football.config import Season
from bayes_football.ingest.http import get_with_retry

BASE_URL = "https://football-data.co.uk/mmz4281"
DIVISION = "E1"


def season_url(season: Season) -> str:
    """URL of one season's Championship CSV."""
    return f"{BASE_URL}/{season.fdco_code}/{DIVISION}.csv"


def season_path(dest_dir: Path, season: Season) -> Path:
    """Where one season's CSV is saved, e.g. E1_2026-27.csv."""
    return dest_dir / f"{DIVISION}_{season.label}.csv"


def download(
    client: httpx.Client, seasons: Iterable[Season], current: Season, dest_dir: Path
) -> list[Path]:
    """Save each season's CSV under dest_dir and return the paths.

    Files for completed seasons don't change, so an existing copy is kept. The current
    season is always downloaded again to pick up new results.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for season in seasons:
        path = season_path(dest_dir, season)
        if season == current or not path.exists():
            path.write_bytes(get_with_retry(client, season_url(season)).content)
        paths.append(path)
    return paths
