"""Whether the current season's results have changed since the forecast was last updated.

The scheduled update (.github/workflows/update.yml) refits the models only when they have.
After an update, `snapshot` keeps a copy of the forecast's summary in outputs/snapshots/,
one folder per update named by the date of the latest result, and records the results the
forecast was made from in outputs/latest/manifest.json.
"""

import hashlib
import json
import shutil
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

MANIFEST_FILE = "manifest.json"
# The forecast's summary, copied into each snapshot. M1's draws and the history are left out:
# the draws are large, and the history is rebuilt from the results.
SNAPSHOT_FILES = (
    "positions.parquet",
    "zones.parquet",
    "m1_ratings.parquet",
    "m1_diagnostics.parquet",
)
RESULT_COLUMNS = [
    "match_id",
    "match_date",
    "home_team_id",
    "away_team_id",
    "home_goals",
    "away_goals",
]
DEDUCTION_COLUMNS = ["team_id", "points_deducted", "effective_date"]


def results_fingerprint(played: pl.DataFrame, deductions: pl.DataFrame) -> str:
    """A SHA-256 of one season's played results and points deductions.

    The forecast depends on nothing else that changes during a season, so the fingerprint
    changes when a result is added or corrected, or a deduction is added or changed. Row
    order doesn't matter.
    """
    parts = [
        played.select(RESULT_COLUMNS).sort(RESULT_COLUMNS).write_csv(),
        deductions.select(DEDUCTION_COLUMNS).sort(DEDUCTION_COLUMNS).write_csv(),
    ]
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def manifest(season: str, played: pl.DataFrame, deductions: pl.DataFrame) -> dict[str, Any]:
    """What a forecast was made from: the season, its latest result date, its played match
    count and the fingerprint of its results and deductions.

    `played` and `deductions` hold this season's rows only.
    """
    as_of = played["match_date"].max()
    if not isinstance(as_of, date):
        raise ValueError(f"No matches played in {season} yet")
    return {
        "season": season,
        "as_of": as_of.isoformat(),
        "matches_played": played.height,
        "fingerprint": results_fingerprint(played, deductions),
    }


def results_changed(current: dict[str, Any], latest_dir: Path) -> bool:
    """Whether `current` differs from the manifest of the last update in `latest_dir`.

    With no manifest yet, the results count as changed.
    """
    path = latest_dir / MANIFEST_FILE
    if not path.exists():
        return True
    stored = json.loads(path.read_text(encoding="utf-8"))
    return bool(stored != current)


def write_snapshot(current: dict[str, Any], latest_dir: Path, snapshots_dir: Path) -> Path:
    """Copy the forecast summary to a snapshot folder and record `current` as the manifest.

    The folder is named by the latest result date, so a later update for the same results,
    such as after a corrected score, replaces it. Fails if any file in the summary isn't
    dated to that result, so a snapshot never pairs a manifest with an older forecast.
    """
    for name in SNAPSHOT_FILES:
        dates = [str(day) for day in pl.read_parquet(latest_dir / name)["as_of"].unique()]
        if dates != [current["as_of"]]:
            raise ValueError(
                f"{name} is dated {dates}, not {current['as_of']}; run fit and simulate first"
            )
    folder = snapshots_dir / str(current["as_of"])
    folder.mkdir(parents=True, exist_ok=True)
    for name in SNAPSHOT_FILES:
        shutil.copyfile(latest_dir / name, folder / name)
    text = json.dumps(current, indent=2) + "\n"
    (folder / MANIFEST_FILE).write_text(text, encoding="utf-8", newline="\n")
    (latest_dir / MANIFEST_FILE).write_text(text, encoding="utf-8", newline="\n")
    return folder
