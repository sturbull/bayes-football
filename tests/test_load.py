import json
from pathlib import Path

import duckdb

from bayes_football.ingest.load import load_csv_files, load_json_records


def test_csv_files_combine_by_column_name_as_text(tmp_path: Path) -> None:
    (tmp_path / "E1_2024-25.csv").write_text("HomeTeam,FTHG\nAlpha,1\nBeta,2\n", encoding="utf-8")
    (tmp_path / "E1_2025-26.csv").write_text("﻿HomeTeam,FTHG,HxG\nGamma,0,1.4\n", encoding="utf-8")
    con = duckdb.connect()

    rows = load_csv_files(con, "matches", tmp_path / "E1_*.csv")

    assert rows == 3
    result = con.execute(
        "select HomeTeam, FTHG, HxG, _season, _source_file from raw.matches order by HomeTeam"
    ).fetchall()
    assert result == [
        ("Alpha", "1", None, "2024-25", "E1_2024-25.csv"),
        ("Beta", "2", None, "2024-25", "E1_2024-25.csv"),
        ("Gamma", "0", "1.4", "2025-26", "E1_2025-26.csv"),
    ]
    column_types = dict(
        con.execute(
            "select column_name, data_type from information_schema.columns "
            "where table_name = 'matches'"
        ).fetchall()
    )
    assert column_types["FTHG"] == "VARCHAR"
    assert column_types["_loaded_at"].startswith("TIMESTAMP")


def test_csv_reload_replaces_previous_rows(tmp_path: Path) -> None:
    csv_file = tmp_path / "E1_2025-26.csv"
    csv_file.write_text("HomeTeam\nAlpha\n", encoding="utf-8")
    con = duckdb.connect()
    load_csv_files(con, "matches", csv_file)

    csv_file.write_text("HomeTeam\nAlpha\nBeta\n", encoding="utf-8")

    assert load_csv_files(con, "matches", csv_file) == 2


def test_json_records_become_one_row_each(tmp_path: Path) -> None:
    (tmp_path / "ELC_2026-27_matches.json").write_text(
        json.dumps({"count": 2, "matches": [{"id": 1, "status": "FINISHED"}, {"id": 2}]})
    )
    con = duckdb.connect()

    rows = load_json_records(con, "fixtures", tmp_path / "*_matches.json", "$.matches")

    assert rows == 2
    result = con.execute(
        "select record ->> 'id', record ->> 'status', _season from raw.fixtures order by 1"
    ).fetchall()
    assert result == [("1", "FINISHED", "2026-27"), ("2", None, "2026-27")]


def test_json_files_without_a_season_get_null_season(tmp_path: Path) -> None:
    (tmp_path / "team_101.json").write_text(json.dumps({"teams": [{"idTeam": "101"}]}))
    con = duckdb.connect()

    load_json_records(con, "teams", tmp_path / "team_*.json", "$.teams")

    assert con.execute("select _season from raw.teams").fetchall() == [(None,)]
