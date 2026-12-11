import pytest

from bayes_football.config import ALL_SEASONS, CURRENT_SEASON, Season


def test_season_label_and_fdco_code() -> None:
    season = Season(2026)

    assert season.label == "2026-27"
    assert season.fdco_code == "2627"


def test_season_spanning_a_century_boundary() -> None:
    assert Season(2099).label == "2099-00"
    assert Season(2099).fdco_code == "9900"


def test_from_label_round_trips() -> None:
    assert Season.from_label("2021-22") == Season(2021)


@pytest.mark.parametrize("label", ["2026/27", "26-27", "2026-28", "2026-2027"])
def test_from_label_rejects_malformed_labels(label: str) -> None:
    with pytest.raises(ValueError):
        Season.from_label(label)


def test_all_seasons_are_consecutive_and_end_with_the_current_one() -> None:
    years = [season.start_year for season in ALL_SEASONS]

    assert years == list(range(years[0], years[0] + len(years)))
    assert ALL_SEASONS[-1] == CURRENT_SEASON
