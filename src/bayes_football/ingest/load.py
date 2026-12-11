"""Load downloaded files, unchanged, into the warehouse's raw schema for dbt to transform.

Every raw table is rebuilt from scratch on each run and carries three metadata columns:
_season (parsed from the file name, null when the file has none), _source_file (the file
name) and _loaded_at.
"""

from pathlib import Path

import duckdb

RAW_SCHEMA = "raw"
SEASON_IN_FILENAME = r"(\d{4}-\d{2})"


def _sql_string(value: str) -> str:
    """Quote a value as a SQL string literal."""
    return "'" + value.replace("'", "''") + "'"


def _metadata_columns() -> str:
    return f"""
        nullif(regexp_extract(filename, {_sql_string(SEASON_IN_FILENAME)}, 1), '') as _season,
        parse_filename(filename) as _source_file,
        current_timestamp as _loaded_at"""


def load_csv_files(con: duckdb.DuckDBPyConnection, table: str, pattern: Path) -> int:
    """Replace raw.<table> with every CSV matching pattern and return the row count.

    All columns are loaded as text, so the raw table holds exactly what the files say;
    staging models choose the types. Files with different columns are combined by column
    name, with nulls where a file lacks a column.
    """
    con.execute(f"create schema if not exists {RAW_SCHEMA}")
    con.execute(f"""
        create or replace table {RAW_SCHEMA}.{table} as
        select * exclude (filename), {_metadata_columns()}
        from read_csv(
            {_sql_string(pattern.as_posix())},
            all_varchar = true,
            union_by_name = true,
            filename = true
        )
    """)
    return _row_count(con, table)


def load_json_records(
    con: duckdb.DuckDBPyConnection, table: str, pattern: Path, records_path: str
) -> int:
    """Replace raw.<table> with one row per record found at records_path in each JSON file.

    records_path is a JSONPath to an array, e.g. '$.teams'. Each record is stored whole in a
    JSON column called record, so a change in the provider's fields can't break loading;
    staging models extract the fields they need.
    """
    con.execute(f"create schema if not exists {RAW_SCHEMA}")
    con.execute(f"""
        create or replace table {RAW_SCHEMA}.{table} as
        select
            unnest(json_extract(content, {_sql_string(records_path + "[*]")})) as record,
            {_metadata_columns()}
        from read_text({_sql_string(pattern.as_posix())})
    """)
    return _row_count(con, table)


def _row_count(con: duckdb.DuckDBPyConnection, table: str) -> int:
    result = con.execute(f"select count(*) from {RAW_SCHEMA}.{table}").fetchone()
    return int(result[0]) if result else 0
