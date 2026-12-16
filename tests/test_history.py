from datetime import date, timedelta

import numpy as np
import polars as pl

from bayes_football.backtest import ODDS_MODEL
from bayes_football.history import (
    LIVE_COLUMNS,
    MATCH_COLUMNS,
    RATING_COLUMNS,
    ZONE_COLUMNS,
    History,
    live_match_forecasts,
    pair_chances,
    reading_dates,
    update_history,
    wanted_readings,
)
from bayes_football.models.m0 import EqualStrength
from bayes_football.simulate import build_state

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


def _reading(as_of: date, played: int, value: float) -> History:
    keys = {"season": "2026-27", "as_of": as_of, "matches_played": played}
    ratings = pl.DataFrame(
        [{**keys, "team_id": "alpha", "parameter": "attack", "mean": value, "q05": 0.0, "q95": 1.0}]
    ).select(RATING_COLUMNS)
    zones = pl.DataFrame(
        [{**keys, "team_id": "alpha", "zone": "champions", "probability": value}]
    ).select(ZONE_COLUMNS)
    matches = pl.DataFrame(
        [
            {
                **keys,
                "model": "m1",
                "home_team_id": "alpha",
                "away_team_id": "beta",
                "p_home": value,
                "p_draw": 0.0,
                "p_away": 1 - value,
            }
        ]
    ).select(MATCH_COLUMNS)
    return History(ratings=ratings, zones=zones, matches=matches)


def _concat(readings: list[History]) -> History:
    return History(
        ratings=pl.concat(r.ratings for r in readings),
        zones=pl.concat(r.zones for r in readings),
        matches=pl.concat(r.matches for r in readings),
    )


def test_update_history_reuses_stored_readings_and_takes_the_rest() -> None:
    day = [START + timedelta(days=n) for n in range(4)]
    stored = _concat(
        [
            _reading(day[0], 12, 0.1),  # still wanted: reused
            _reading(day[1], 20, 0.2),  # 4 more matches have been played on day[1] since
            _reading(day[2], 30, 0.3),  # an earlier latest result: dropped
        ]
    )
    # day[3]'s reading is in the ratings and match files only, as if a run stopped between
    # the files.
    partial = _reading(day[3], 36, 0.0)
    stored = History(
        ratings=pl.concat([stored.ratings, partial.ratings]),
        zones=stored.zones,
        matches=pl.concat([stored.matches, partial.matches]),
    )
    wanted = pl.DataFrame(
        {"season": "2026-27", "as_of": [day[0], day[1], day[3]], "matches_played": [12, 24, 36]}
    )
    taken = []

    def take(as_of: date) -> History:
        taken.append(as_of)
        played = {day[1]: 24, day[3]: 36}[as_of]
        return _reading(as_of, played, 0.9)

    history = update_history(wanted, stored, take, models=("m1",))

    assert taken == [day[1], day[3]]
    assert history.ratings.select("as_of", "matches_played", "mean").rows() == [
        (day[0], 12, 0.1),
        (day[1], 24, 0.9),
        (day[3], 36, 0.9),
    ]
    assert history.zones["probability"].to_list() == [0.1, 0.9, 0.9]
    assert history.matches["p_home"].to_list() == [0.1, 0.9, 0.9]


def test_update_history_takes_every_reading_without_a_stored_history() -> None:
    wanted = pl.DataFrame({"season": "2026-27", "as_of": [START], "matches_played": [12]})
    history = update_history(wanted, None, lambda as_of: _reading(as_of, 12, 0.5), ("m1",))
    assert history.ratings["mean"].to_list() == [0.5]
    assert history.zones.columns == ZONE_COLUMNS
    assert history.matches.columns == MATCH_COLUMNS


def test_update_history_retakes_readings_without_every_model() -> None:
    # A reading stored before M2 joined holds only M1's chances, so it's taken again.
    wanted = pl.DataFrame({"season": "2026-27", "as_of": [START], "matches_played": [12]})
    stored = _reading(START, 12, 0.1)
    taken = []

    def take(as_of: date) -> History:
        taken.append(as_of)
        return _reading(as_of, 12, 0.9)

    assert update_history(wanted, stored, take, ("m1",)).matches["p_home"].to_list() == [0.1]
    assert not taken
    update_history(wanted, stored, take, ("m1", "m2"))
    assert taken == [START]


def test_pair_chances_cover_every_ordered_pair_once() -> None:
    state = build_state(
        "2026-27",
        START,
        pl.DataFrame(
            {
                "season": "2026-27",
                "match_id": ["a-b", "c-a"],
                "match_date": [START, START],
                "home_team_id": ["alpha", "gamma"],
                "away_team_id": ["beta", "alpha"],
                "home_goals": [2, 0],
                "away_goals": [1, 0],
            }
        ),
        pl.DataFrame(
            {
                "season": "2026-27",
                "match_id": ["b-c"],
                "match_date": [START + timedelta(days=7)],
                "home_team_id": ["beta"],
                "away_team_id": ["gamma"],
            }
        ),
        pl.DataFrame(
            schema={
                "season": pl.String,
                "team_id": pl.String,
                "points_deducted": pl.Int64,
                "effective_date": pl.Date,
            }
        ),
    )
    model = EqualStrength.fit(state.played_home_goals, state.played_away_goals)
    chances = pair_chances(state, model)
    assert chances.height == 6
    assert chances.select("home_team_id", "away_team_id").n_unique() == 6
    assert chances.filter(pl.col("home_team_id") == pl.col("away_team_id")).is_empty()
    expected = model.outcome_probabilities(np.array([0]), np.array([1]))[0]
    assert chances.row(0, named=True)["model"] == "m0"
    assert np.allclose(chances.select("p_home", "p_draw", "p_away").row(0), expected)


def _match(
    match_id: str, day: int, home: str, away: str, goals: tuple[int, int]
) -> dict[str, object]:
    return {
        "season": "2026-27",
        "match_id": match_id,
        "match_date": START + timedelta(days=day),
        "home_team_id": home,
        "away_team_id": away,
        "home_goals": goals[0],
        "away_goals": goals[1],
    }


def _chances(day: int, p_home: float) -> dict[str, object]:
    return {
        "season": "2026-27",
        "as_of": START + timedelta(days=day),
        "matches_played": day,
        "model": "m1",
        "home_team_id": "alpha",
        "away_team_id": "beta",
        "p_home": p_home,
        "p_draw": 0.25,
        "p_away": 0.75 - p_home,
    }


def test_live_match_forecasts_use_the_latest_reading_before_each_match() -> None:
    chances = pl.DataFrame([_chances(0, 0.5), _chances(3, 0.6)])
    played = pl.DataFrame(
        [
            _match("first", 0, "alpha", "beta", (1, 1)),  # on the first reading's date: no forecast
            _match("second", 2, "alpha", "beta", (2, 0)),  # from day 0's reading
            _match(
                "third", 3, "alpha", "beta", (0, 1)
            ),  # from day 0's: day 3's counts it as played
            _match("fourth", 5, "alpha", "beta", (3, 0)),  # from day 3's reading
            _match("no-odds", 6, "alpha", "beta", (0, 0)),  # no closing odds: left out
        ]
    )
    odds = pl.DataFrame(
        {
            "match_id": ["first", "second", "third", "fourth"],
            "closing_prob_home": [0.4] * 4,
            "closing_prob_draw": [0.3] * 4,
            "closing_prob_away": [0.3] * 4,
        }
    )
    live = live_match_forecasts(chances, played, odds)
    assert live.columns == LIVE_COLUMNS
    m1_rows = live.filter(model="m1")
    assert m1_rows.select("match_id", "forecast_as_of", "p_home", "outcome").rows() == [
        ("second", START, 0.5, "home"),
        ("third", START, 0.5, "away"),
        ("fourth", START + timedelta(days=3), 0.6, "home"),
    ]
    assert np.allclose(m1_rows["log_loss"], [-np.log(0.5), -np.log(0.25), -np.log(0.6)])
    odds_rows = live.filter(model=ODDS_MODEL)
    assert odds_rows["match_id"].to_list() == ["second", "third", "fourth"]
    assert np.allclose(odds_rows["log_loss"], [-np.log(0.4), -np.log(0.3), -np.log(0.4)])
