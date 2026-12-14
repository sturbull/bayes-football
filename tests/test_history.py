from datetime import date, timedelta

import polars as pl

from bayes_football.history import (
    RATING_COLUMNS,
    ZONE_COLUMNS,
    reading_dates,
    update_history,
    wanted_readings,
)

START = date(2026, 8, 1)


def _dates(per_day: list[int]) -> pl.Series:
    """Match dates in order: per_day[i] matches on the ith day of the season."""
    return pl.Series(
        [START + timedelta(days=day) for day, count in enumerate(per_day) for _ in range(count)],
        dtype=pl.Date,
    )


def test_reading_dates_end_each_matchday_then_the_latest_result() -> None:
    # Matches 1-4 on day 0, 5-8 on day 1, 9-10 on day 2: with 4 a matchday, matchday 1 ends
    # on day 0 and matchday 2 on day 1; the latest result is on day 2.
    dates = _dates([4, 4, 2])
    assert reading_dates(dates, matches_per_matchday=4) == [
        START,
        START + timedelta(days=1),
        START + timedelta(days=2),
    ]


def test_reading_dates_count_a_date_once() -> None:
    # Matchday 2 ends on the date of the latest result, and matchday 1 ends on a date shared
    # with the start of matchday 2.
    dates = _dates([6, 2])
    assert reading_dates(dates, matches_per_matchday=4) == [START, START + timedelta(days=1)]
    assert reading_dates(_dates([]), matches_per_matchday=4) == []


def test_wanted_readings_count_every_match_on_the_reading_date() -> None:
    dates = _dates([3, 2, 3])
    played = pl.DataFrame({"match_date": dates.shuffle(seed=1)})
    wanted = wanted_readings("2026-27", played)
    # With 12 matches a matchday, eight played matches make no complete matchday.
    assert wanted.rows() == [("2026-27", START + timedelta(days=2), 8)]


def _reading(as_of: date, played: int, value: float) -> tuple[pl.DataFrame, pl.DataFrame]:
    keys = {"season": "2026-27", "as_of": as_of, "matches_played": played}
    ratings = pl.DataFrame(
        [{**keys, "team_id": "alpha", "parameter": "attack", "mean": value, "q05": 0.0, "q95": 1.0}]
    ).select(RATING_COLUMNS)
    zones = pl.DataFrame(
        [{**keys, "team_id": "alpha", "zone": "champions", "probability": value}]
    ).select(ZONE_COLUMNS)
    return ratings, zones


def test_update_history_reuses_stored_readings_and_takes_the_rest() -> None:
    day = [START + timedelta(days=n) for n in range(4)]
    stored = [
        _reading(day[0], 12, 0.1),  # still wanted: reused
        _reading(day[1], 20, 0.2),  # 4 more matches have been played on day[1] since
        _reading(day[2], 30, 0.3),  # an earlier latest result: dropped
    ]
    stored_ratings = pl.concat(r for r, _ in stored)
    # day[3]'s reading is in the ratings file only, as if a run stopped between the files.
    stored_zones = pl.concat(z for _, z in stored)
    stored_ratings = pl.concat([stored_ratings, _reading(day[3], 36, 0.0)[0]])
    wanted = pl.DataFrame(
        {"season": "2026-27", "as_of": [day[0], day[1], day[3]], "matches_played": [12, 24, 36]}
    )
    taken = []

    def take(as_of: date) -> tuple[pl.DataFrame, pl.DataFrame]:
        taken.append(as_of)
        played = {day[1]: 24, day[3]: 36}[as_of]
        return _reading(as_of, played, 0.9)

    ratings, zones = update_history(wanted, stored_ratings, stored_zones, take)

    assert taken == [day[1], day[3]]
    assert ratings.select("as_of", "matches_played", "mean").rows() == [
        (day[0], 12, 0.1),
        (day[1], 24, 0.9),
        (day[3], 36, 0.9),
    ]
    assert zones["probability"].to_list() == [0.1, 0.9, 0.9]


def test_update_history_takes_every_reading_without_a_stored_history() -> None:
    wanted = pl.DataFrame({"season": "2026-27", "as_of": [START], "matches_played": [12]})
    ratings, zones = update_history(wanted, None, None, lambda as_of: _reading(as_of, 12, 0.5))
    assert ratings["mean"].to_list() == [0.5]
    assert zones.columns == ZONE_COLUMNS
