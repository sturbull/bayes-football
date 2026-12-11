from pathlib import Path

import httpx
import pytest

from bayes_football.config import Season
from bayes_football.ingest import football_data_co_uk, football_data_org, thesportsdb
from bayes_football.ingest.http import make_client


def recording_client(body: bytes = b"data") -> tuple[httpx.Client, list[httpx.Request]]:
    """A client that answers every request with 200 and records the requests."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=body)

    return make_client(httpx.MockTransport(handler)), seen


def test_fdco_url_uses_season_code() -> None:
    assert (
        football_data_co_uk.season_url(Season(2026))
        == "https://football-data.co.uk/mmz4281/2627/E1.csv"
    )


def test_fdco_keeps_completed_seasons_and_refreshes_the_current_one(tmp_path: Path) -> None:
    past, current = Season(2024), Season(2025)
    football_data_co_uk.season_path(tmp_path, past).write_text("old past file")
    football_data_co_uk.season_path(tmp_path, current).write_text("old current file")
    client, seen = recording_client(b"new")

    paths = football_data_co_uk.download(client, [past, current], current, tmp_path)

    assert [request.url.path for request in seen] == ["/mmz4281/2526/E1.csv"]
    assert paths[0].read_text() == "old past file"
    assert paths[1].read_text() == "new"


def test_fdco_downloads_missing_completed_seasons(tmp_path: Path) -> None:
    client, seen = recording_client()

    football_data_co_uk.download(client, [Season(2021)], Season(2026), tmp_path)

    assert len(seen) == 1
    assert (tmp_path / "E1_2021-22.csv").exists()


def test_fdorg_sends_key_and_season_and_saves_both_resources(tmp_path: Path) -> None:
    client, seen = recording_client(b"{}")

    paths = football_data_org.download(client, Season(2026), "secret-key", tmp_path)

    assert [request.url.path for request in seen] == [
        "/v4/competitions/ELC/matches",
        "/v4/competitions/ELC/standings",
    ]
    assert all(request.headers["X-Auth-Token"] == "secret-key" for request in seen)
    assert all(request.url.params["season"] == "2026" for request in seen)
    assert [path.name for path in paths] == [
        "ELC_2026-27_matches.json",
        "ELC_2026-27_standings.json",
    ]


def test_fdorg_missing_key_raises_helpful_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(football_data_org.API_KEY_ENV, raising=False)

    with pytest.raises(football_data_org.MissingApiKeyError, match=r"football-data\.org"):
        football_data_org.api_key_from_env(tmp_path / "no.env")


def test_fdorg_reads_key_from_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(football_data_org.API_KEY_ENV, raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(f"{football_data_org.API_KEY_ENV}=from-file\n")

    assert football_data_org.api_key_from_env(env_file) == "from-file"


def test_tsdb_reads_ids_from_seed_skipping_blanks(tmp_path: Path) -> None:
    seed = tmp_path / "team_map.csv"
    seed.write_text("team_id,tsdb_team_id\nclub-a,101\nclub-b,\nclub-c,103\n", encoding="utf-8")

    assert thesportsdb.team_ids_from_seed(seed) == ["101", "103"]


def test_tsdb_spaces_requests_and_replaces_old_files(tmp_path: Path) -> None:
    (tmp_path / "team_999.json").write_text("stale club")
    client, seen = recording_client(b'{"teams": []}')
    waits: list[float] = []

    paths = thesportsdb.download(client, ["101", "102"], tmp_path, sleep=waits.append)

    assert [request.url.params["id"] for request in seen] == ["101", "102"]
    assert waits == [thesportsdb.REQUEST_INTERVAL_SECONDS]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["team_101.json", "team_102.json"]
    assert paths == [tmp_path / "team_101.json", tmp_path / "team_102.json"]
