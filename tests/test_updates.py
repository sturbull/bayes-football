import json
from datetime import date
from pathlib import Path

import polars as pl
import pytest

from bayes_football.updates import (
    MANIFEST_FILE,
    SNAPSHOT_FILES,
    manifest,
    results_changed,
    results_fingerprint,
    write_snapshot,
)

PLAYED = pl.DataFrame(
    {
        "season": "2026-27",
        "match_id": ["a-b", "c-d", "b-c"],
        "match_date": [date(2026, 8, 8), date(2026, 8, 8), date(2026, 8, 15)],
        "home_team_id": ["alpha", "gamma", "beta"],
        "away_team_id": ["beta", "delta", "gamma"],
        "home_goals": [2, 0, 1],
        "away_goals": [1, 0, 3],
    }
)
DEDUCTIONS = pl.DataFrame(
    {
        "season": ["2026-27"],
        "team_id": ["delta"],
        "points_deducted": [6],
        "effective_date": [date(2026, 8, 1)],
    }
)


def test_fingerprint_ignores_row_order() -> None:
    assert results_fingerprint(PLAYED, DEDUCTIONS) == results_fingerprint(
        PLAYED.reverse(), DEDUCTIONS
    )


def test_fingerprint_changes_with_a_new_or_corrected_result_or_deduction() -> None:
    before = results_fingerprint(PLAYED, DEDUCTIONS)
    corrected = PLAYED.with_columns(
        pl.when(pl.col("match_id") == "b-c")
        .then(2)
        .otherwise(pl.col("home_goals"))
        .alias("home_goals")
    )
    added = pl.concat([PLAYED, PLAYED.head(1).with_columns(match_id=pl.lit("d-a"))])
    deducted = DEDUCTIONS.with_columns(points_deducted=pl.lit(3, dtype=pl.Int64))
    after = {
        results_fingerprint(corrected, DEDUCTIONS),
        results_fingerprint(added, DEDUCTIONS),
        results_fingerprint(PLAYED, deducted),
        results_fingerprint(PLAYED, DEDUCTIONS.clear()),
    }
    assert before not in after
    assert len(after) == 4


def test_manifest_records_the_latest_result() -> None:
    assert manifest("2026-27", PLAYED, DEDUCTIONS) == {
        "season": "2026-27",
        "as_of": "2026-08-15",
        "matches_played": 3,
        "fingerprint": results_fingerprint(PLAYED, DEDUCTIONS),
    }
    with pytest.raises(ValueError, match="No matches played"):
        manifest("2026-27", PLAYED.clear(), DEDUCTIONS)


def _latest(tmp_path: Path, as_of: date) -> Path:
    latest = tmp_path / "latest"
    latest.mkdir()
    for name in SNAPSHOT_FILES:
        pl.DataFrame({"as_of": [as_of], "value": [name]}).write_parquet(latest / name)
    return latest


def test_results_changed_compares_with_the_last_update(tmp_path: Path) -> None:
    current = manifest("2026-27", PLAYED, DEDUCTIONS)
    # No update yet.
    assert results_changed(current, tmp_path)
    (tmp_path / MANIFEST_FILE).write_text(json.dumps(current), encoding="utf-8")
    assert not results_changed(current, tmp_path)
    assert results_changed(manifest("2026-27", PLAYED.head(2), DEDUCTIONS), tmp_path)


def test_write_snapshot_copies_the_summary_and_records_the_manifest(tmp_path: Path) -> None:
    current = manifest("2026-27", PLAYED, DEDUCTIONS)
    latest = _latest(tmp_path, date(2026, 8, 15))
    folder = write_snapshot(current, latest, tmp_path / "snapshots")
    assert folder == tmp_path / "snapshots" / "2026-08-15"
    for name in SNAPSHOT_FILES:
        assert pl.read_parquet(folder / name)["value"].to_list() == [name]
    for path in (folder / MANIFEST_FILE, latest / MANIFEST_FILE):
        assert json.loads(path.read_text(encoding="utf-8")) == current
    assert not results_changed(current, latest)


def test_write_snapshot_refuses_an_older_forecast(tmp_path: Path) -> None:
    current = manifest("2026-27", PLAYED, DEDUCTIONS)
    latest = _latest(tmp_path, date(2026, 8, 8))
    with pytest.raises(ValueError, match="run fit and simulate first"):
        write_snapshot(current, latest, tmp_path / "snapshots")
    assert not (latest / MANIFEST_FILE).exists()
