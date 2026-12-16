import json
import math
import re
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from bayes_football.config import SITE_DIR, SITE_URL
from bayes_football.models.m1 import Draws
from bayes_football.simulate import SeasonState
from bayes_football.website import (
    BACKGROUND,
    DARK_TEXT,
    DRAWS_FILE,
    FALLBACK_COLOUR,
    LIGHT_TEXT,
    MIN_GRAPHIC_CONTRAST,
    chance,
    club_summary,
    clubs_payload,
    contrast_ratio,
    forecast_payload,
    how_it_works_payload,
    long_date,
    model_log_payload,
    ordinal,
    percent,
    relative_luminance,
    render_markdown,
    render_site,
    scenarios_payload,
    scorecard,
    screen_colour,
    signed,
    text_colour,
    zone_key,
)

CLUBS = pl.DataFrame(
    {
        "team_id": ["alpha", "beta"],
        "team_name": ["Alpha Town", "Beta United"],
        "short_name": ["Alpha", "Beta"],
        "team_code": ["ALP", "BET"],
        "colour_primary": ["#00194a", None],
    }
)


def test_luminance_and_contrast_match_wcag_reference_values() -> None:
    assert relative_luminance("#000000") == 0
    assert relative_luminance("#ffffff") == pytest.approx(1)
    assert contrast_ratio("#ffffff", "#000000") == pytest.approx(21)
    assert contrast_ratio("#000000", "#ffffff") == pytest.approx(21)
    # WCAG's worked example: #777777 on white is just under 4.5:1.
    assert contrast_ratio("#777777", "#ffffff") == pytest.approx(4.48, abs=0.01)


def test_screen_colour_keeps_colours_that_pass() -> None:
    assert contrast_ratio("#fdb913", BACKGROUND) >= MIN_GRAPHIC_CONTRAST
    assert screen_colour("#fdb913") == "#fdb913"


def test_screen_colour_lightens_dark_colours_just_enough() -> None:
    lightened = screen_colour("#00194a")
    assert contrast_ratio(lightened, BACKGROUND) >= MIN_GRAPHIC_CONTRAST
    # It stops at the first mix that passes, so the result is only just over the line.
    red, green, blue = (int(lightened[i : i + 2], 16) for i in (1, 3, 5))
    assert red < green < blue  # still navy-blue in hue
    assert contrast_ratio(lightened, BACKGROUND) < MIN_GRAPHIC_CONTRAST + 0.2


def test_screen_colour_rejects_malformed_colours() -> None:
    with pytest.raises(ValueError, match="Expected a colour"):
        screen_colour("00194a")


def test_text_colour_picks_the_higher_contrast() -> None:
    assert text_colour("#00194a") == LIGHT_TEXT
    assert text_colour("#fdb913") == DARK_TEXT
    # A mid red is the hardest case; the code on its disc still needs 4.5:1.
    assert contrast_ratio(text_colour("#e03a3e"), "#e03a3e") >= 4.5


def test_background_matches_the_site_stylesheet() -> None:
    styles = (SITE_DIR / "assets" / "css" / "site.css").read_text(encoding="utf-8")
    match = re.search(r"^\s*--background:\s*(#[0-9a-f]{6});", styles, re.MULTILINE)
    assert match is not None
    assert match.group(1) == BACKGROUND


def _positions(model: str, by_club: dict[str, list[float]]) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "team_id": team,
                "position": place,
                "probability": p,
                "model": model,
                "as_of": date(2026, 12, 9),
            }
            for team, probabilities in by_club.items()
            for place, p in enumerate(probabilities, start=1)
        ]
    )


def test_forecast_payload_combines_table_and_forecasts() -> None:
    table = pl.DataFrame(
        {
            "team_id": ["beta", "alpha"],
            "league_position": [1, 2],
            "played": [3, 3],
            "points": [7, 4],
            "goal_difference": [3, -3],
        }
    )
    positions = pl.concat(
        [
            _positions("m1", {"alpha": [0.25, 0.75], "beta": [0.75, 0.25]}),
            _positions("m0", {"alpha": [0.5, 0.5], "beta": [0.5, 0.5]}),
        ]
    )
    zones = pl.DataFrame(
        {
            "team_id": ["alpha", "beta"],
            "zone": ["champions", "champions"],
            "probability": [0.25, 0.75],
            "model": ["m1", "m1"],
        }
    )
    zone_definitions = pl.DataFrame(
        {
            "zone": ["champions"],
            "zone_label": ["Champions"],
            "first_position": [1],
            "last_position": [1],
        }
    )
    payload = forecast_payload(CLUBS, table, positions, zones, zone_definitions)

    assert payload["as_of"] == "2026-12-09"
    assert payload["zones"] == [{"zone": "champions", "label": "Champions", "first": 1, "last": 1}]
    alpha, beta = payload["clubs"]
    assert alpha["position"] == 2 and alpha["points"] == 4 and alpha["goal_difference"] == -3
    assert alpha["band"] == "#00194a" and alpha["band_text"] == LIGHT_TEXT
    assert contrast_ratio(alpha["colour"], BACKGROUND) >= MIN_GRAPHIC_CONTRAST
    assert alpha["forecast"]["m1"] == {
        "positions": [0.25, 0.75],
        "expected": 1.75,
        "most_likely": 2,
        "zones": {"champions": 0.25},
    }
    assert alpha["forecast"]["m0"]["zones"] == {}
    assert list(alpha["forecast"]) == ["m1", "m0"]
    # A club with no recorded colour falls back to grey.
    assert beta["band"] == FALLBACK_COLOUR and beta["colour"] == FALLBACK_COLOUR


def test_forecast_payload_rejects_mixed_forecast_dates() -> None:
    positions = pl.concat(
        [
            _positions("m1", {"alpha": [1.0, 0.0]}),
            _positions("m1", {"beta": [0.0, 1.0]}).with_columns(as_of=pl.lit(date(2026, 12, 1))),
        ]
    )
    with pytest.raises(ValueError, match="one forecast date"):
        forecast_payload(CLUBS, pl.DataFrame(), positions, pl.DataFrame(), pl.DataFrame())


def test_clubs_payload_lists_results_newest_first_from_each_side() -> None:
    ratings = pl.DataFrame(
        {
            "parameter": ["intercept", "attack", "attack", "defence", "defence"],
            "team_id": [None, "alpha", "beta", "alpha", "beta"],
            "mean": [0.1, 0.12345, -0.12345, 0.0, 0.0],
            "q05": [0.0, -0.1, -0.3, -0.2, -0.2],
            "q95": [0.2, 0.3, 0.1, 0.2, 0.2],
        }
    )
    matches = pl.DataFrame(
        {
            "match_id": ["m1", "m2"],
            "match_date": [date(2026, 8, 1), date(2026, 8, 8)],
            "home_team_id": ["alpha", "beta"],
            "away_team_id": ["beta", "alpha"],
            "home_goals": [2, 1],
            "away_goals": [0, 1],
        }
    )
    fixtures = pl.DataFrame(
        {
            "match_id": ["f1"],
            "match_date": [date(2026, 12, 20)],
            "home_team_id": ["alpha"],
            "away_team_id": ["beta"],
        }
    )
    payload = clubs_payload(CLUBS, ratings, matches, fixtures, *_history([]))

    assert payload["ratings"]["attack"]["alpha"] == {"mean": 0.123, "q05": -0.1, "q95": 0.3}
    assert "None" not in payload["ratings"]["attack"]
    assert payload["results"]["alpha"] == [
        {"date": "2026-08-08", "opponent": "beta", "venue": "A", "for": 1, "against": 1},
        {"date": "2026-08-01", "opponent": "beta", "venue": "H", "for": 2, "against": 0},
    ]
    assert payload["results"]["beta"][1] == {
        "date": "2026-08-01",
        "opponent": "alpha",
        "venue": "A",
        "for": 0,
        "against": 2,
    }
    assert payload["fixtures"]["beta"] == [
        {"date": "2026-12-20", "opponent": "alpha", "venue": "A"}
    ]
    assert payload["history"] == {"alpha": [], "beta": []}


HISTORY_KEYS = {"season": pl.String, "as_of": pl.Date, "matches_played": pl.Int64}


def _history(readings: list[tuple[date, int]]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Rating and zone history for CLUBS, one reading per (as_of, matches_played). At the nth
    reading listed, alpha's attack rating is 0.1n and every title chance is 0.01n; the other
    ratings are 0, and every 90% interval is the mean ± 0.2."""
    rating_rows = []
    zone_rows = []
    for n, (as_of, played) in enumerate(readings, start=1):
        for team in ("alpha", "beta"):
            for parameter in ("attack", "defence"):
                mean = 0.1 * n if (team, parameter) == ("alpha", "attack") else 0.0
                rating_rows.append(
                    ("2026-27", as_of, played, team, parameter, mean, mean - 0.2, mean + 0.2)
                )
            zone_rows.append(("2026-27", as_of, played, team, "champions", 0.01 * n))
    ratings = pl.DataFrame(
        rating_rows,
        schema={**HISTORY_KEYS, "team_id": pl.String, "parameter": pl.String}
        | dict.fromkeys(("mean", "q05", "q95"), pl.Float64),
        orient="row",
    )
    zones = pl.DataFrame(
        zone_rows,
        schema={**HISTORY_KEYS, "team_id": pl.String, "zone": pl.String, "probability": pl.Float64},
        orient="row",
    )
    return ratings, zones


def test_clubs_payload_gives_each_club_its_readings_in_date_order() -> None:
    matches = pl.DataFrame(
        schema={
            "match_id": pl.String,
            "match_date": pl.Date,
            "home_team_id": pl.String,
            "away_team_id": pl.String,
            "home_goals": pl.Int64,
            "away_goals": pl.Int64,
        }
    )
    ratings, zones = _history([(date(2026, 8, 23), 25), (date(2026, 8, 16), 12)])
    latest = ratings.filter(as_of=date(2026, 8, 23))
    fixtures = matches.drop("home_goals", "away_goals")
    payload = clubs_payload(CLUBS, latest, matches, fixtures, ratings, zones)

    alpha = payload["history"]["alpha"]
    # Readings come out in date order, whatever order they're stored in; 25 matches is
    # just past the second matchday.
    assert [reading["matchday"] for reading in alpha] == [1.0, 2.08]
    assert alpha[0]["attack"] == {"mean": 0.2, "q05": 0.0, "q95": 0.4}
    assert alpha[1]["attack"]["mean"] == pytest.approx(0.1)
    assert alpha[1]["defence"] == {"mean": 0.0, "q05": -0.2, "q95": 0.2}
    assert alpha[1]["zones"] == {"champions": 0.01}
    assert payload["history"]["beta"][0]["attack"]["mean"] == 0.0


def test_scenarios_payload_numbers_clubs_as_the_state_does() -> None:
    state = SeasonState(
        season="2026-27",
        as_of=date(2026, 12, 9),
        clubs=("alpha", "beta"),
        played_home=np.array([0]),
        played_away=np.array([1]),
        played_home_goals=np.array([2]),
        played_away_goals=np.array([1]),
        remaining_home=np.array([1]),
        remaining_away=np.array([0]),
        deductions=np.array([0, 3]),
    )
    fixtures = pl.DataFrame(
        {
            "match_id": ["late", "early"],
            "match_date": [date(2027, 1, 2), date(2026, 12, 19)],
            "home_team_id": ["alpha", "beta"],
            "away_team_id": ["beta", "alpha"],
        }
    )
    # One draw in which both clubs score at rate 1 everywhere.
    draws = Draws(np.zeros(1), np.zeros(1), np.zeros((1, 2)), np.zeros((1, 2)))

    payload = scenarios_payload(state, fixtures, draws, 2026)

    assert payload["clubs"] == ["alpha", "beta"]
    assert payload["played"] == {"home": [0], "away": [1], "home_goals": [2], "away_goals": [1]}
    assert payload["deductions"] == [0, 3]
    assert payload["seed"] == 2026
    assert payload["draws"] == DRAWS_FILE
    # Soonest first, sides as club indices, and equal sides give equal win chances.
    assert [(f["id"], f["date"], f["home"], f["away"]) for f in payload["fixtures"]] == [
        ("early", "2026-12-19", 1, 0),
        ("late", "2027-01-02", 0, 1),
    ]
    home_win, draw, away_win = payload["fixtures"][0]["p"]
    assert home_win == away_win
    assert home_win + draw + away_win == pytest.approx(1, abs=1e-3)


@pytest.mark.parametrize(
    ("number", "expected"),
    [
        (1, "1st"),
        (2, "2nd"),
        (3, "3rd"),
        (4, "4th"),
        (11, "11th"),
        (12, "12th"),
        (13, "13th"),
        (21, "21st"),
        (22, "22nd"),
        (23, "23rd"),
        (24, "24th"),
        (111, "111th"),
    ],
)
def test_ordinal(number: int, expected: str) -> None:
    assert ordinal(number) == expected


@pytest.mark.parametrize(
    ("probability", "expected"),
    [
        (0.0, "–"),
        (0.004, "<1%"),
        (0.005, "1%"),
        (0.125, "13%"),
        (0.5, "50%"),
        (0.994, "99%"),
        (0.995, ">99%"),
        (1.0, ">99%"),
    ],
)
def test_percent_matches_the_sites_javascript(probability: float, expected: str) -> None:
    # 0.125 rounds up to 13%, as Math.round does in site.js (Python's round() gives 12).
    assert percent(probability) == expected


def test_signed_and_long_date() -> None:
    assert [signed(3), signed(0), signed(-2)] == ["+3", "0", "−2"]
    assert long_date(date(2026, 12, 9)) == "9 December 2026"


ZONES = [
    {"zone": "champions", "label": "Champions", "first": 1, "last": 1},
    {"zone": "automatic_promotion", "label": "Automatic promotion", "first": 1, "last": 2},
    {"zone": "play_offs", "label": "Play-offs", "first": 3, "last": 8},
    {"zone": "play_off_semi_finals", "label": "Play-off semi-finals", "first": 3, "last": 4},
    {"zone": "relegation", "label": "Relegation", "first": 22, "last": 24},
]


def _site_club(team: str, name: str, positions: list[float]) -> dict[str, Any]:
    return {
        "id": team,
        "name": name,
        "short": name.split()[0],
        "code": team[:3].upper(),
        "colour": "#4f6082",
        "band": "#00194a",
        "band_text": LIGHT_TEXT,
        "position": 2,
        "played": 20,
        "points": 22,
        "goal_difference": -6,
        "forecast": {
            "m1": {
                "positions": positions,
                "expected": 16.6,
                "most_likely": 9,
                "zones": {"relegation": 0.08},
            },
        },
    }


def test_zone_key_describes_each_marked_zone() -> None:
    assert zone_key({"zones": ZONES}) == [
        {"class": "promotion", "text": "1st–2nd: automatic promotion"},
        {
            "class": "play-offs",
            "text": "3rd–8th: play-offs (3rd and 4th go straight to the semi-finals)",
        },
        {"class": "relegation", "text": "22nd–24th: relegation to League One"},
    ]


def test_club_summary_adds_up_play_off_chances() -> None:
    positions = [0.0, 0.01, 0.01, 0.01, 0.0, 0.0, 0.0, 0.0] + [0.97 / 16] * 16
    summary = club_summary(_site_club("millwall", "Millwall", positions), {"zones": ZONES})
    assert summary == {
        "standing": "2nd · 22 pts from 20 games · goal difference −6",
        "most_likely": "9th",
        "average": "16.6",
        "play_offs": "3%",
        "relegation": "8%",
    }


def _live_rows(model: str, log_losses: list[float]) -> list[dict[str, Any]]:
    days = [date(2026, 8, 15), date(2026, 8, 15), date(2026, 8, 22)]
    return [
        {
            "season": "2026-27",
            "match_id": f"m{i}",
            "match_date": day,
            "model": model,
            "rps": loss / 10,
            "log_loss": loss,
        }
        for i, (day, loss) in enumerate(zip(days, log_losses, strict=True))
    ]


def _backtest_rows(model: str, season: str, metric: str, value: float, n: int) -> dict[str, Any]:
    return {
        "model": model,
        "season": season,
        "cutoff_matchday": 5,
        "metric": metric,
        "zone": None,
        "value": value,
        "n": n,
    }


def _model_log() -> dict[str, Any]:
    live = pl.DataFrame(
        _live_rows("m0", [1.2, 1.2, 1.2])
        + _live_rows("m1", [1.0, 1.2, 1.4])
        + _live_rows("m2", [1.0, 1.1, 1.5])
        + _live_rows("closing_odds", [1.0, 1.0, 1.3])
    )
    # 24 matches by the first date and 36 by the second: matchdays 2 and 3.
    played = pl.DataFrame({"match_date": [date(2026, 8, 15)] * 24 + [date(2026, 8, 22)] * 12})
    rows = []
    for season, scale in (("2024-25", 1.0), ("2025-26", 1.1)):
        for model, value in (
            ("m0", 1.2),
            ("m1_spread_0.25", 1.1),
            ("m1_spread_0.5", 1.15),
            ("m2_sigma_0.25", 1.13),
            ("m2_sigma_0.5", 1.12),
        ):
            rows.append(_backtest_rows(model, season, "match_log_loss", value * scale, 10))
            rows.append(_backtest_rows(model, season, "match_rps", value / 5 * scale, 10))
            rows.append(_backtest_rows(model, season, "table_rps", value / 10 * scale, 24))
        rows.append(_backtest_rows("closing_odds", season, "match_log_loss", 1.0 * scale, 10))
        rows.append(_backtest_rows("closing_odds", season, "match_rps", 0.2 * scale, 10))
    # A zone score, which the log leaves out.
    rows.append({**_backtest_rows("m0", "2024-25", "zone_brier", 9.0, 24), "zone": "relegation"})
    selection = pl.DataFrame(
        {
            "model": ["m1_spread_0.25", "m1_spread_0.5", "m2_sigma_0.5", "m2_sigma_0.25"],
            "match_log_loss": [1.1, 1.15, 1.12, 1.13],
            "n": [10] * 4,
            "chosen": [True, False, True, False],
            "family": ["m1", "m1", "m2", "m2"],
            "seasons": ["2023-24, 2024-25"] * 4,
        }
    )
    return model_log_payload(live, played, pl.DataFrame(rows), selection, "2025-26")


def test_model_log_payload_scores_the_season_so_far() -> None:
    live = _model_log()["live"]
    assert live["matches"] == 3
    # Mean log loss: M0 1.2, M1 1.2, closing odds 1.1.
    assert live["models"] == [
        {"id": "m0", "chance": round(math.exp(-1.2), 4), "rps": 0.12},
        {"id": "m1", "chance": round(math.exp(-1.2), 4), "rps": 0.12},
        {"id": "m2", "chance": round(math.exp(-1.2), 4), "rps": 0.12},
        {"id": "closing_odds", "chance": round(math.exp(-1.1), 4), "rps": 0.11},
    ]
    assert live["best"] == "closing_odds"
    assert live["gap_closed"] == 0
    assert live["matchdays"] == 46
    # M1's running mean after each date: 1.1 over two matches, then 1.2 over three.
    assert [r for r in live["running"] if r["model"] == "m1"] == [
        {"model": "m1", "matchday": 2.0, "chance": round(math.exp(-1.1), 4)},
        {"model": "m1", "matchday": 3.0, "chance": round(math.exp(-1.2), 4)},
    ]


def test_model_log_payload_shows_the_chosen_m1_and_m2_by_season() -> None:
    payload = _model_log()
    chances, match_rps, table_rps = payload["backtest"]["tables"]
    assert chances["metric"] == "match_log_loss"
    assert chances["models"] == ["m0", "m1", "m2", "closing_odds"]
    assert table_rps["models"] == ["m0", "m1", "m2"]
    assert [row["season"] for row in chances["rows"]] == ["2024-25", "2025-26", "All"]
    assert [row["held_out"] for row in chances["rows"]] == [False, True, False]
    first = chances["rows"][0]
    assert first["values"] == {
        "m0": round(math.exp(-1.2), 4),
        "m1": round(math.exp(-1.1), 4),
        "m2": round(math.exp(-1.12), 4),
        "closing_odds": round(math.exp(-1.0), 4),
    }
    assert first["best"] == "closing_odds"
    # The total weights each season by its number of forecasts.
    assert table_rps["rows"][2]["values"]["m1"] == round(0.11 * (1 + 1.1) / 2, 4)
    assert table_rps["rows"][2]["best"] == "m1"
    assert match_rps["rows"][1]["best"] == "closing_odds"
    assert payload["backtest"]["matches"] == 20
    assert payload["prior_choice"] == {
        "m1": {"0.25": round(math.exp(-1.1), 4), "0.5": round(math.exp(-1.15), 4)},
        "m2": {"0.5": round(math.exp(-1.12), 4), "0.25": round(math.exp(-1.13), 4)},
    }
    assert payload["prior_seasons"] == "2023-24 to 2024-25"


def _live(m0: float, m1: float, odds: float, gap: float | None) -> dict[str, Any]:
    return {
        "season": "2026-27",
        "matches": 228,
        "models": [
            {"id": "m0", "chance": m0},
            {"id": "m1", "chance": m1},
            {"id": "closing_odds", "chance": odds},
        ],
        "gap_closed": gap,
    }


def test_scorecard_answers_whether_m1_beats_the_closing_odds() -> None:
    behind = scorecard(_live(0.339, 0.345, 0.353, 0.42))
    assert behind == {
        "answer": "Not yet.",
        "detail": "Over the 228 matches of 2026-27 scored so far, the closing odds gave the "
        "result that happened a 35.3% chance on average, and M1 34.5%.",
        "gap": "M1 has closed 42% of the gap between M0, which treats every club as equal, "
        "and the closing odds.",
    }
    ahead = scorecard(_live(0.339, 0.36, 0.353, 1.3))
    assert ahead["answer"] == "So far, yes."
    assert ahead["gap"] is None
    assert scorecard(_live(0.339, 0.33, 0.353, -0.2))["gap"] == (
        "M1 has done worse than M0, which treats every club as equal."
    )
    assert scorecard({**_live(0, 0, 0, None), "models": []})["answer"] == ("No matches scored yet.")


def test_chance_shows_one_decimal_place() -> None:
    assert chance(0.34497) == "34.5%"
    assert chance(0.3) == "30.0%"


def test_render_site_writes_every_page_and_removes_old_ones(tmp_path: Path) -> None:
    out = tmp_path / "_site"
    (out / "clubs").mkdir(parents=True)
    (out / "clubs" / "relegated-club.html").write_text("old", encoding="utf-8")
    forecast = {
        "season": "2026-27",
        "as_of": "2026-12-09",
        "zones": ZONES,
        "clubs": [
            _site_club("millwall", "Millwall", [1 / 24] * 24),
            _site_club("alpha", "Alpha & Omega", [1 / 24] * 24),
        ],
    }

    draws = tmp_path / "m1_draws.parquet"
    draws.write_bytes(b"draws")

    pages = render_site(
        forecast,
        {"ratings": {}},
        {"games": []},
        {"fixtures": []},
        _model_log(),
        draws,
        SITE_DIR,
        out,
    )

    assert sorted(str(p.relative_to(out)).replace("\\", "/") for p in pages) == [
        "ai-use/index.html",
        "clubs/alpha.html",
        "clubs/index.html",
        "clubs/millwall.html",
        "how-it-works/index.html",
        "index.html",
        "model-log/index.html",
        "scenarios/index.html",
    ]
    log = (out / "model-log" / "index.html").read_text(encoding="utf-8")
    assert 'href="../model-log/index.html" aria-current="page"' in log
    assert "<strong>Not yet.</strong>" in log
    assert 'modelLog("../data/model-log.json")' in log
    # The version entries quote the backtest's prior choice, filled in at build time.
    assert f"a {chance(math.exp(-1.1))} chance on average and the wider one" in log
    assert "2023-24 to 2024-25" in log
    assert "{{" not in log
    # Without dbt docs there's no page for the nav to link to.
    assert "dbt-docs" not in log
    assert not (out / "dbt-docs").exists()
    assert not (out / "clubs" / "relegated-club.html").exists()
    assert (out / "assets" / "js" / "site.js").exists()
    assert json.loads((out / "data" / "forecast.json").read_text(encoding="utf-8")) == forecast
    assert (out / "data" / DRAWS_FILE).read_bytes() == b"draws"

    scenarios = (out / "scenarios" / "index.html").read_text(encoding="utf-8")
    assert 'scenarios("../data/forecast.json", "../data/scenarios.json")' in scenarios
    assert 'href="../scenarios/index.html" aria-current="page"' in scenarios

    home = (out / "index.html").read_text(encoding="utf-8")
    assert "Updated 9 December 2026." in home
    # Module imports need an explicit "./" or "../"; a bare "assets/..." fails to load.
    assert 'href="./assets/css/site.css"' in home
    assert 'from "./assets/js/site.js"' in home
    assert '<a class="maker" href="https://sturbull.github.io/">' in home
    assert '<a href="./ai-use/index.html">How AI is used</a>' in home
    ai_use = (out / "ai-use" / "index.html").read_text(encoding="utf-8")
    assert "<h2" in ai_use and "Claude Code" in ai_use
    assert (out / "assets" / "img" / "smt-logo-dark.svg").exists()
    assert "3rd–8th: play-offs" in home

    club = (out / "clubs" / "millwall.html").read_text(encoding="utf-8")
    assert "--club: #4f6082; --club-band: #00194a; --club-band-text: #ffffff;" in club
    assert 'href="../assets/css/site.css"' in club
    assert 'club("millwall", "../data/forecast.json", "../data/clubs.json")' in club

    # Link previews: each page has its public address, title and description, and the shared
    # card image is addressed in full, since other sites fetch it.
    assert f'<link rel="canonical" href="{SITE_URL}">' in home
    assert f'<link rel="canonical" href="{SITE_URL}clubs/millwall.html">' in club
    assert f'<meta property="og:url" content="{SITE_URL}model-log/">' in log
    assert '<meta property="og:title" content="Millwall · Championship forecast 2026-27">' in club
    assert '<meta property="og:description" content="Millwall\'s chances of the title' in club
    assert f'<meta property="og:image" content="{SITE_URL}assets/img/social-card.png">' in club
    assert (out / "assets" / "img" / "social-card.png").exists()
    assert 'href="../assets/img/favicon.svg"' in club

    index = (out / "clubs" / "index.html").read_text(encoding="utf-8")
    # Names are HTML-escaped, and clubs are listed alphabetically.
    assert "Alpha &amp; Omega" in index
    assert index.index("Alpha") < index.index("Millwall")


def test_render_site_serves_the_dbt_docs_and_links_to_them(tmp_path: Path) -> None:
    out = tmp_path / "_site"
    forecast = {
        "season": "2026-27",
        "as_of": "2026-12-09",
        "zones": ZONES,
        "clubs": [_site_club("millwall", "Millwall", [1 / 24] * 24)],
    }
    draws = tmp_path / "m1_draws.parquet"
    draws.write_bytes(b"draws")
    docs = tmp_path / "static_index.html"
    docs.write_text("<html>dbt</html>", encoding="utf-8")

    render_site(
        forecast,
        {"ratings": {}},
        {"games": []},
        {"fixtures": []},
        _model_log(),
        draws,
        SITE_DIR,
        out,
        docs,
    )

    assert (out / "dbt-docs" / "index.html").read_text(encoding="utf-8") == "<html>dbt</html>"
    home = (out / "index.html").read_text(encoding="utf-8")
    assert '<a href="./dbt-docs/index.html">Data pipeline</a>' in home
    club = (out / "clubs" / "millwall.html").read_text(encoding="utf-8")
    assert '<a href="../dbt-docs/index.html">Data pipeline</a>' in club


def test_render_markdown_lists_sections_and_leaves_maths_for_katex() -> None:
    html, contents = render_markdown(
        "## Learning one number\n\n"
        "A rate $\\lambda < 2$ costs $5.\n\n"
        "::: maths\n$$\na_1 & b\n$$\n:::\n\n"
        "## Priors\n\n"
        '<figure class="interactive" id="bayes-update"></figure>\n\n'
        "| Metric | Real |\n|---|---|\n| Goals | 2.5 |\n"
    )
    assert contents == [
        {"id": "learning-one-number", "title": "Learning one number"},
        {"id": "priors", "title": "Priors"},
    ]
    assert '<h2 id="learning-one-number">' in html
    # TeX is escaped for site.js to typeset; a lone dollar sign stays as text.
    assert '<span class="math inline">\\lambda &lt; 2</span> costs $5.' in html
    assert '<details class="maths">\n<summary>The maths</summary>' in html
    assert '<div class="math block">\na_1 &amp; b\n</div>' in html
    assert '<figure class="interactive" id="bayes-update"></figure>' in html
    assert "<td>Goals</td>" in html
    # Tables scroll on a phone, so they take keyboard focus.
    assert '<table tabindex="0">' in html


def test_how_it_works_section_links_are_unique() -> None:
    _, contents = render_markdown(
        (SITE_DIR / "content" / "how-it-works.md").read_text(encoding="utf-8")
    )
    assert contents
    assert len({item["id"] for item in contents}) == len(contents)


def test_how_it_works_payload_follows_one_club_through_a_season() -> None:
    matches = pl.DataFrame(
        {
            "season": ["2025-26", "2025-26", "2025-26", "2024-25"],
            "match_id": [2, 1, 3, 9],
            "match_date": [
                date(2025, 8, 16),
                date(2025, 8, 9),
                date(2025, 8, 23),
                date(2025, 1, 1),
            ],
            "home_team_id": ["blades", "owls", "blades", "blades"],
            "away_team_id": ["owls", "blades", "rams", "owls"],
            "home_goals": [2, 1, 0, 9],
            "away_goals": [0, 3, 1, 9],
        }
    )
    names = pl.DataFrame(
        {
            "team_id": ["blades", "owls", "rams"],
            "team_name": ["Blades FC", "Owls FC", "Rams FC"],
            "short_name": ["Blades", "Owls", "Rams"],
        }
    )

    payload = how_it_works_payload(matches, names, "blades", "2025-26")

    # In date order, with the club's own goals; the 2024-25 match is ignored.
    assert payload["games"] == [
        {"date": "2025-08-09", "opponent": "Owls", "venue": "A", "goals": 3},
        {"date": "2025-08-16", "opponent": "Owls", "venue": "H", "goals": 2},
        {"date": "2025-08-23", "opponent": "Rams", "venue": "H", "goals": 0},
    ]
    assert payload["club"] == "Blades FC"
    # 7 goals in 3 matches: 7 / 6 goals per club per game.
    assert payload["league_rate"] == pytest.approx(7 / 6, abs=1e-3)
    shape, rate = payload["prior"]["shape"], payload["prior"]["rate"]
    assert shape / rate == pytest.approx(7 / 6, abs=1e-3)


def test_how_it_works_payload_needs_the_season() -> None:
    empty = pl.DataFrame(
        schema={
            "season": pl.String,
            "match_id": pl.Int64,
            "match_date": pl.Date,
            "home_team_id": pl.String,
            "away_team_id": pl.String,
            "home_goals": pl.Int64,
            "away_goals": pl.Int64,
        }
    )
    with pytest.raises(ValueError, match="No played matches for 2025-26"):
        how_it_works_payload(empty, pl.DataFrame(), "blades", "2025-26")
