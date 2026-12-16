"""Build the static website in site/ into site/_site/.

The build writes JSON files from the model outputs and the warehouse, copies M1's posterior
draws, the fonts, styles and scripts in site/assets/, and renders one HTML page per template:
the forecast, the clubs index, a page for each current club, the scenario tool, How it works
and the model log, the last two with text from Markdown in site/content/. Static text and
tables are rendered here; the interactive parts (model switch, heatmap, charts, scenarios)
and the maths are drawn in the browser by site/assets/js/site.js.
"""

import functools
import http.server
import json
import math
import shutil
import threading
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import jinja2
import numpy as np
import polars as pl
from markdown_it import MarkdownIt
from markdown_it.renderer import RendererHTML
from markdown_it.token import Token
from markdown_it.utils import EnvType, OptionsDict
from mdit_py_plugins.anchors import anchors_plugin
from mdit_py_plugins.container import container_plugin
from mdit_py_plugins.dollarmath import dollarmath_plugin

from bayes_football import warehouse
from bayes_football.backtest import MATCHES_PER_MATCHDAY, ODDS_MODEL
from bayes_football.config import (
    BACKTEST_DIR,
    CURRENT_SEASON,
    DBT_DOCS_PAGE,
    HISTORY_SEASONS,
    LATEST_DIR,
    SITE_BUILD_DIR,
    SITE_DIR,
    SITE_URL,
)
from bayes_football.forecast import current_state
from bayes_football.history import LIVE_FILE
from bayes_football.models import m1
from bayes_football.simulate import DEFAULT_SEED, SeasonState

# The site's page background. It must match --background in site/assets/css/site.css.
BACKGROUND = "#0e1013"
# Text on a club's colour is black or white, whichever contrasts more. One of the two always
# reaches 4.58:1, above the 4.5:1 WCAG AA asks of small text such as the code on a club disc.
DARK_TEXT = "#000000"
LIGHT_TEXT = "#ffffff"
# WCAG 2.1 minimum contrast for chart marks and other graphics against their background.
MIN_GRAPHIC_CONTRAST = 3.0
# Colour for a club that has none recorded: a mid grey that passes MIN_GRAPHIC_CONTRAST.
FALLBACK_COLOUR = "#8a919c"
# Probabilities are rounded for the site; four places is finer than 10,000 simulations resolve.
DECIMALS = 4
PREVIEW_PORT = 4200
# How it works follows one club through a finished season to show a Bayesian update: Sheffield
# United scored 4 goals in their first 10 games of 2025-26 and 66 in 46.
EXAMPLE_CLUB = "sheffield-united"
EXAMPLE_SEASON = "2025-26"
# M1's posterior draws, as `fit` writes them to outputs/latest/ and the site serves them in
# data/ for the scenario tool.
DRAWS_FILE = "m1_draws.parquet"
# The models the model log scores, in the order it shows them.
LOG_MODELS = ("m0", "m1", "m2", ODDS_MODEL)
# The models whose final-table forecasts the model log scores; the odds price matches only.
TABLE_MODELS = ("m0", "m1", "m2")


def _channels(colour: str) -> tuple[int, int, int]:
    """The red, green and blue channels (0-255) of a hex colour such as '#00194a'."""
    if len(colour) != 7 or not colour.startswith("#"):
        raise ValueError(f"Expected a colour like '#00194a', got {colour!r}")
    return int(colour[1:3], 16), int(colour[3:5], 16), int(colour[5:7], 16)


def relative_luminance(colour: str) -> float:
    """WCAG 2.1 relative luminance: 0 for black, 1 for white."""
    linear = []
    for channel in _channels(colour):
        value = channel / 255
        linear.append(value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4)
    red, green, blue = linear
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def contrast_ratio(first: str, second: str) -> float:
    """WCAG 2.1 contrast ratio between two colours, from 1 (identical) to 21."""
    lighter, darker = sorted((relative_luminance(first), relative_luminance(second)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


def screen_colour(
    colour: str, background: str = BACKGROUND, minimum: float = MIN_GRAPHIC_CONTRAST
) -> str:
    """The club colour to draw with: the colour itself, lightened until it passes `minimum`.

    Lightening mixes the colour with white one per cent at a time, so the hue is kept and
    the change is as small as it can be. White always passes against a dark background.
    """
    red, green, blue = _channels(colour)
    for step in range(101):
        share = step / 100
        mixed = "#" + "".join(
            f"{round(channel + (255 - channel) * share):02x}" for channel in (red, green, blue)
        )
        if contrast_ratio(mixed, background) >= minimum:
            return mixed
    raise ValueError(f"No lightened version of {colour} reaches {minimum}:1 on {background}")


def text_colour(background: str) -> str:
    """White or dark text, whichever contrasts more with `background`."""
    light = contrast_ratio(LIGHT_TEXT, background)
    dark = contrast_ratio(DARK_TEXT, background)
    return LIGHT_TEXT if light >= dark else DARK_TEXT


def _club(row: dict[str, Any]) -> dict[str, Any]:
    """A club's names and colours as the site uses them."""
    band = row["colour_primary"] or FALLBACK_COLOUR
    return {
        "id": row["team_id"],
        "name": row["team_name"],
        "short": row["short_name"],
        "code": row["team_code"],
        "colour": screen_colour(band),
        "band": band,
        "band_text": text_colour(band),
    }


def forecast_payload(
    clubs: pl.DataFrame,
    table: pl.DataFrame,
    positions: pl.DataFrame,
    zones: pl.DataFrame,
    zone_definitions: pl.DataFrame,
) -> dict[str, Any]:
    """The home page's data: each club's table so far and every model's forecast.

    `table` and `zone_definitions` hold the current season only; `positions` and `zones` are
    the latest forecast outputs, with one row per club, model and position or zone.
    """
    as_of = positions["as_of"].unique().to_list()
    if len(as_of) != 1:
        raise ValueError(f"Expected one forecast date in positions, found {as_of}")
    standings = {row["team_id"]: row for row in table.iter_rows(named=True)}
    entries = []
    for row in clubs.iter_rows(named=True):
        team = row["team_id"]
        forecasts: dict[str, Any] = {}
        for model in positions["model"].unique(maintain_order=True).to_list():
            probabilities = (
                positions.filter(model=model, team_id=team)
                .sort("position")["probability"]
                .to_list()
            )
            expected = sum(place * p for place, p in enumerate(probabilities, start=1))
            # The highest position wins a tie for the most likely.
            most_likely = max(range(len(probabilities)), key=probabilities.__getitem__) + 1
            forecasts[model] = {
                "positions": [round(p, DECIMALS) for p in probabilities],
                "expected": round(expected, 2),
                "most_likely": most_likely,
                "zones": {
                    zone["zone"]: round(zone["probability"], DECIMALS)
                    for zone in zones.filter(model=model, team_id=team).iter_rows(named=True)
                },
            }
        standing = standings[team]
        entries.append(
            {
                **_club(row),
                "position": standing["league_position"],
                "played": standing["played"],
                "points": int(standing["points"]),
                "goal_difference": int(standing["goal_difference"]),
                "forecast": forecasts,
            }
        )
    return {
        "season": CURRENT_SEASON.label,
        "as_of": str(as_of[0]),
        "zones": [
            {
                "zone": zone["zone"],
                "label": zone["zone_label"],
                "first": zone["first_position"],
                "last": zone["last_position"],
            }
            for zone in zone_definitions.iter_rows(named=True)
        ],
        "clubs": entries,
    }


def clubs_payload(
    clubs: pl.DataFrame,
    ratings: pl.DataFrame,
    matches: pl.DataFrame,
    fixtures: pl.DataFrame,
    rating_history: pl.DataFrame,
    zone_history: pl.DataFrame,
) -> dict[str, Any]:
    """The club pages' data: M1 ratings now and after each matchday, M1's zone chances after
    each matchday, results so far and fixtures still to play.

    `matches`, `fixtures` and the histories hold the current season only. Results run newest
    first, fixtures soonest first and history readings in date order. A reading's matchday is
    its matches played over the matches in a matchday, so it can fall between whole matchdays.
    """
    payload: dict[str, Any] = {"ratings": {}, "results": {}, "fixtures": {}, "history": {}}
    for parameter in ("attack", "defence"):
        payload["ratings"][parameter] = {
            row["team_id"]: {key: round(row[key], 3) for key in ("mean", "q05", "q95")}
            for row in ratings.filter(parameter=parameter).iter_rows(named=True)
        }
    readings = rating_history.select("as_of", "matches_played").unique().sort("as_of")
    for team in clubs["team_id"].to_list():
        own_ratings = rating_history.filter(team_id=team)
        own_zones = zone_history.filter(team_id=team)
        payload["history"][team] = [
            {
                "matchday": round(reading["matches_played"] / MATCHES_PER_MATCHDAY, 2),
                **{
                    row["parameter"]: {key: round(row[key], 3) for key in ("mean", "q05", "q95")}
                    for row in own_ratings.filter(as_of=reading["as_of"]).iter_rows(named=True)
                },
                "zones": {
                    row["zone"]: round(row["probability"], DECIMALS)
                    for row in own_zones.filter(as_of=reading["as_of"]).iter_rows(named=True)
                },
            }
            for reading in readings.iter_rows(named=True)
        ]
        results = []
        for match in (
            matches.filter((pl.col("home_team_id") == team) | (pl.col("away_team_id") == team))
            .sort("match_date", "match_id", descending=True)
            .iter_rows(named=True)
        ):
            home = match["home_team_id"] == team
            results.append(
                {
                    "date": str(match["match_date"]),
                    "opponent": match["away_team_id"] if home else match["home_team_id"],
                    "venue": "H" if home else "A",
                    "for": match["home_goals"] if home else match["away_goals"],
                    "against": match["away_goals"] if home else match["home_goals"],
                }
            )
        payload["results"][team] = results
        payload["fixtures"][team] = [
            {
                "date": str(match["match_date"]),
                "opponent": match["away_team_id"]
                if match["home_team_id"] == team
                else match["home_team_id"],
                "venue": "H" if match["home_team_id"] == team else "A",
            }
            for match in fixtures.filter(
                (pl.col("home_team_id") == team) | (pl.col("away_team_id") == team)
            )
            .sort("match_date", "match_id")
            .iter_rows(named=True)
        ]
    return payload


def scenarios_payload(
    state: SeasonState, fixtures: pl.DataFrame, draws: m1.Draws, seed: int
) -> dict[str, Any]:
    """The scenario tool's data: the season so far and the fixtures left, for the browser's
    simulator (site/assets/js/simulator.js), which reads M1's draws from DRAWS_FILE.

    Clubs are numbered by their place in `state.clubs`. `fixtures` holds the current season's
    remaining fixtures, soonest first; each carries M1's home win, draw and away win chances.
    """
    index = {club: i for i, club in enumerate(state.clubs)}
    ordered = fixtures.sort("match_date", "match_id")
    home = np.array([index[club] for club in ordered["home_team_id"]], dtype=np.int64)
    away = np.array([index[club] for club in ordered["away_team_id"]], dtype=np.int64)
    chances = m1.PoissonRatings(draws, "m1").outcome_probabilities(home, away)
    return {
        "as_of": str(state.as_of),
        "seed": seed,
        "draws": DRAWS_FILE,
        "clubs": list(state.clubs),
        "played": {
            "home": state.played_home.tolist(),
            "away": state.played_away.tolist(),
            "home_goals": state.played_home_goals.tolist(),
            "away_goals": state.played_away_goals.tolist(),
        },
        "deductions": state.deductions.tolist(),
        "fixtures": [
            {
                "id": match_id,
                "date": str(match_date),
                "home": int(h),
                "away": int(a),
                "p": [round(float(p), DECIMALS) for p in row],
            }
            for match_id, match_date, h, a, row in zip(
                ordered["match_id"], ordered["match_date"], home, away, chances, strict=True
            )
        ],
    }


def how_it_works_payload(
    matches: pl.DataFrame, names: pl.DataFrame, club: str, season: str
) -> dict[str, Any]:
    """Data for How it works: one club's goals in each game of `season`, in date order, the
    league's goals per club per game that season, and the gamma prior M1's attack prior
    gives a club's scoring rate (see `m1.scoring_rate_prior`).
    """
    played = matches.filter(season=season)
    if played.is_empty():
        raise ValueError(f"No played matches for {season}")
    # Goals per club per game: the mean over matches of (home goals + away goals) / 2.
    league_rate = float(played.select(pl.mean_horizontal("home_goals", "away_goals").mean()).item())
    short = dict(zip(names["team_id"], names["short_name"], strict=True))
    own = played.filter((pl.col("home_team_id") == club) | (pl.col("away_team_id") == club))
    games = [
        {
            "date": row["match_date"].isoformat(),
            "opponent": short[row["away_team_id"] if home else row["home_team_id"]],
            "venue": "H" if home else "A",
            "goals": row["home_goals"] if home else row["away_goals"],
        }
        for row in own.sort("match_date", "match_id").iter_rows(named=True)
        for home in [row["home_team_id"] == club]
    ]
    shape, rate = m1.scoring_rate_prior(league_rate)
    return {
        "club": names.filter(team_id=club)["team_name"].item(),
        "season": season,
        "league_rate": round(league_rate, 3),
        "prior": {"shape": round(shape, 3), "rate": round(rate, 3)},
        "games": games,
    }


def _weighted_mean(scores: pl.DataFrame) -> float:
    """The mean of backtest scores with each weighted by its number of forecasts."""
    return float(scores.select((pl.col("value") * pl.col("n")).sum() / pl.col("n").sum()).item())


def _best(values: dict[str, float], higher_is_better: bool) -> str:
    """The model with the best of `values`."""
    pick = max if higher_is_better else min
    return pick(values, key=values.__getitem__)


def model_log_payload(
    live: pl.DataFrame,
    played: pl.DataFrame,
    scores: pl.DataFrame,
    selection: pl.DataFrame,
    holdout: str,
) -> dict[str, Any]:
    """The model log's data: the live scorecard for the current season and the backtest.

    `live` holds the scored match forecasts from `history` and `played` the current season's
    played matches. `scores` and `selection` are the backtest's scores and its choice of
    priors for each model family; each family's chosen option is shown under the family's
    name, M1 or M2. `holdout` is the season held out from that choice. Match
    log loss is shown as the chance a model gave, on average, to what happened: the geometric
    mean of those chances, exp(-mean log loss).
    """
    chosen = dict(selection.filter("chosen").select("model", "family").iter_rows())

    def summary(rows: pl.DataFrame) -> dict[str, dict[str, float]]:
        means = rows.group_by("model").agg(pl.col("log_loss").mean(), pl.col("rps").mean())
        return {
            row["model"]: {"log_loss": row["log_loss"], "rps": row["rps"]}
            for row in means.iter_rows(named=True)
        }

    overall = summary(live)
    models: list[dict[str, Any]] = [
        {
            "id": model,
            "chance": round(math.exp(-overall[model]["log_loss"]), DECIMALS),
            "rps": round(overall[model]["rps"], DECIMALS),
        }
        for model in LOG_MODELS
        if model in overall
    ]
    gap_closed = None
    if overall and overall["m0"]["log_loss"] > overall[ODDS_MODEL]["log_loss"]:
        gap_closed = round(
            (overall["m0"]["log_loss"] - overall["m1"]["log_loss"])
            / (overall["m0"]["log_loss"] - overall[ODDS_MODEL]["log_loss"]),
            DECIMALS,
        )
    # The running score after each date with matches scored, placed by matchday as on the
    # club pages: the season's matches played by that date over the matches in a matchday.
    dates = played["match_date"].sort()
    running = []
    for model in LOG_MODELS:
        cumulative = (
            live.filter(model=model)
            .sort("match_date", "match_id")
            .select(
                "match_date",
                (pl.col("log_loss").cum_sum() / pl.int_range(1, pl.len() + 1)).alias("mean"),
            )
        )
        for day, mean in cumulative.group_by("match_date", maintain_order=True).last().iter_rows():
            running.append(
                {
                    "model": model,
                    "matchday": round(int((dates <= day).sum()) / MATCHES_PER_MATCHDAY, 2),
                    "chance": round(math.exp(-mean), DECIMALS),
                }
            )

    backtest = scores.filter(pl.col("zone").is_null()).with_columns(pl.col("model").replace(chosen))
    seasons = sorted(backtest["season"].unique().to_list())
    tables = []
    for metric, models_shown, higher_is_better in (
        ("match_log_loss", LOG_MODELS, True),
        ("match_rps", LOG_MODELS, False),
        ("table_rps", TABLE_MODELS, False),
    ):
        rows: list[dict[str, Any]] = []
        for label, chosen_seasons in [
            *((season, [season]) for season in seasons),
            ("All", seasons),
        ]:
            values = {}
            for model in models_shown:
                mean = _weighted_mean(
                    backtest.filter(
                        pl.col("model") == model,
                        pl.col("metric") == metric,
                        pl.col("season").is_in(chosen_seasons),
                    )
                )
                values[model] = math.exp(-mean) if metric == "match_log_loss" else mean
            rows.append(
                {
                    "season": label,
                    "held_out": label == holdout,
                    "values": {model: round(value, DECIMALS) for model, value in values.items()},
                    "best": _best(values, higher_is_better),
                }
            )
        tables.append({"metric": metric, "models": list(models_shown), "rows": rows})

    return {
        "live": {
            "season": CURRENT_SEASON.label,
            "matches": live["match_id"].n_unique(),
            "models": models,
            "best": _best({m["id"]: m["chance"] for m in models}, True) if models else None,
            "gap_closed": gap_closed,
            # A double round robin: each club plays every other twice.
            "matchdays": 2 * (2 * MATCHES_PER_MATCHDAY - 1),
            "running": running,
        },
        "backtest": {
            "holdout": holdout,
            "matches": int(backtest.filter(model="m0", metric="match_log_loss")["n"].sum()),
            "tables": tables,
        },
        # The chance each family's options gave to what happened in the seasons that chose
        # between them, by the option's scale: prior_choice["m1"]["0.25"].
        "prior_choice": {
            family: {
                row["model"].rsplit("_", 1)[-1]: round(math.exp(-row["match_log_loss"]), DECIMALS)
                for row in selection.filter(family=family).iter_rows(named=True)
            }
            for family in selection["family"].unique(maintain_order=True)
        },
        "prior_seasons": " to ".join(selection["seasons"][0].split(", ")[i] for i in (0, -1)),
    }


def chance(probability: float) -> str:
    """A chance given to what happened, to one decimal place: '34.5%'.

    The models' averages differ by a point or two, so whole per cents would hide the gaps.
    """
    return f"{probability * 100:.1f}%"


# How the model log names each model.
MODEL_NAMES = {
    "m0": {"label": "M0", "description": "Every club equal"},
    "m1": {"label": "M1", "description": "Poisson ratings"},
    "m2": {"label": "M2", "description": "Partial pooling"},
    ODDS_MODEL: {"label": "Closing odds", "description": "The bookmakers' average"},
}
# The model log's backtest tables: a title, how to show a value and a note for each score.
LOG_METRICS: dict[str, dict[str, Any]] = {
    "match_log_loss": {
        "title": "Matches: chance given to what happened",
        "format": chance,
        "note": "The chance each gave, on average, to the result that happened. Higher is better.",
    },
    "match_rps": {
        "title": "Matches: ranked probability score",
        "format": "{:.3f}".format,
        "note": "Average RPS of the match forecasts. Lower is better.",
    },
    "table_rps": {
        "title": "Final table: ranked probability score",
        "format": "{:.3f}".format,
        "note": "Average RPS of each club's forecast final position. There are no closing "
        "odds for the final table. Lower is better.",
    },
}


def scorecard(live: dict[str, Any]) -> dict[str, str | None]:
    """The answer to "Does M1 beat the bookies?" from the live scores in `model_log_payload`.

    Returns the answer, a sentence with the numbers behind it, and a sentence on how much of
    the gap from M0 to the closing odds M1 has closed (None when that doesn't apply: before
    any match is scored, or when M1 is ahead of the odds or the odds aren't ahead of M0).
    """
    if not live["models"]:
        return {
            "answer": "No matches scored yet.",
            "detail": "Scoring starts once the second matchday is played.",
            "gap": None,
        }
    chances = {model["id"]: model["chance"] for model in live["models"]}
    so_far = f"Over the {live['matches']} matches of {live['season']} scored so far,"
    if chances["m1"] > chances[ODDS_MODEL]:
        answer = "So far, yes."
        detail = (
            f"{so_far} M1 gave the result that happened a {chance(chances['m1'])} chance on "
            f"average, and the closing odds {chance(chances[ODDS_MODEL])}."
        )
    else:
        answer = "Not yet."
        detail = (
            f"{so_far} the closing odds gave the result that happened a "
            f"{chance(chances[ODDS_MODEL])} chance on average, and M1 {chance(chances['m1'])}."
        )
    gap_closed = live["gap_closed"]
    gap = None
    if gap_closed is not None and gap_closed < 1:
        gap = (
            f"M1 has closed {gap_closed * 100:.0f}% of the gap between M0, which treats every "
            "club as equal, and the closing odds."
            if gap_closed >= 0
            else "M1 has done worse than M0, which treats every club as equal."
        )
    return {"answer": answer, "detail": detail, "gap": gap}


def ordinal(number: int) -> str:
    """1st, 2nd, 3rd, 4th ... 11th, 12th, 13th, 21st."""
    if number % 100 in (11, 12, 13):
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")
    return f"{number}{suffix}"


def percent(probability: float) -> str:
    """A probability as the site shows it: whole per cents, with '<1%', '>99%' and '–' for 0.

    Rounds halves up, as JavaScript's Math.round does in site.js.
    """
    if probability >= 0.995:
        return ">99%"
    if probability <= 0:
        return "–"
    if probability < 0.005:
        return "<1%"
    return f"{math.floor(probability * 100 + 0.5)}%"


def signed(number: int) -> str:
    """A goal difference with its sign: +3, −2 (a true minus sign) or 0."""
    if number > 0:
        return f"+{number}"
    return f"−{abs(number)}" if number < 0 else "0"


def long_date(day: date) -> str:
    """A date such as '9 December 2026'."""
    return f"{day.day} {day:%B %Y}"


def _zone(forecast: dict[str, Any], zone: str) -> dict[str, Any]:
    """One zone's definition (label, first and last position) from the forecast data."""
    return next(z for z in forecast["zones"] if z["zone"] == zone)


def zone_key(forecast: dict[str, Any]) -> list[dict[str, str]]:
    """The legend under the heatmap: each marked zone's positions and what they mean."""

    def span(zone: dict[str, Any]) -> str:
        return f"{ordinal(zone['first'])}–{ordinal(zone['last'])}"

    play_offs = _zone(forecast, "play_offs")
    semis = [z for z in forecast["zones"] if z["zone"] == "play_off_semi_finals"]
    note = (
        f" ({ordinal(semis[0]['first'])} and {ordinal(semis[0]['last'])} go straight to the "
        "semi-finals)"
        if semis
        else ""
    )
    return [
        {
            "class": "promotion",
            "text": f"{span(_zone(forecast, 'automatic_promotion'))}: automatic promotion",
        },
        {"class": "play-offs", "text": f"{span(play_offs)}: play-offs{note}"},
        {
            "class": "relegation",
            "text": f"{span(_zone(forecast, 'relegation'))}: relegation to League One",
        },
    ]


def club_summary(club: dict[str, Any], forecast: dict[str, Any]) -> dict[str, str]:
    """The figures in a club page's header: its table so far and M1's headline forecasts."""
    m1 = club["forecast"]["m1"]
    last_play_off = _zone(forecast, "play_offs")["last"]
    relegation = m1["zones"].get("relegation", 0)
    return {
        "standing": (
            f"{ordinal(club['position'])} · {club['points']} pts from {club['played']} games"
            f" · goal difference {signed(club['goal_difference'])}"
        ),
        "most_likely": ordinal(m1["most_likely"]),
        "average": f"{m1['expected']:.1f}",
        "play_offs": percent(sum(m1["positions"][:last_play_off])),
        "relegation": percent(relegation) if relegation > 0 else "0%",
    }


def _maths_box(
    renderer: RendererHTML, tokens: Sequence[Token], idx: int, options: OptionsDict, env: EnvType
) -> str:
    """Open or close a `::: maths` block as a collapsed "The maths" box."""
    if tokens[idx].nesting == 1:
        return '<details class="maths">\n<summary>The maths</summary>\n'
    return "</details>\n"


def render_markdown(text: str) -> tuple[str, list[dict[str, str]]]:
    """Render page Markdown to HTML; also return the contents: each section's id and title.

    Sections are the level-2 headings, which get ids from their text. `$...$` and `$$...$$`
    maths becomes escaped TeX in `math inline` and `math block` elements, which site.js
    typesets with KaTeX. `::: maths` blocks become collapsed boxes, and pipe tables become
    tables that take keyboard focus, since a wide one scrolls sideways on a phone. Raw HTML
    is passed through, so a page can hold placeholders for the interactive parts.
    """
    md = (
        MarkdownIt("commonmark", {"html": True})
        .enable("table")
        .use(dollarmath_plugin)
        .use(anchors_plugin, min_level=2, max_level=2)
        .use(container_plugin, "maths", render=_maths_box)
    )
    tokens = md.parse(text)
    for token in tokens:
        if token.type == "table_open":
            token.attrSet("tabindex", "0")
    contents = [
        {"id": str(token.attrGet("id")), "title": tokens[i + 1].content}
        for i, token in enumerate(tokens)
        if token.type == "heading_open" and token.tag == "h2"
    ]
    return md.renderer.render(tokens, md.options, {}), contents


def _templates(site_dir: Path) -> jinja2.Environment:
    """The page templates in site/templates/, with HTML escaping on."""
    return jinja2.Environment(
        loader=jinja2.FileSystemLoader(site_dir / "templates"),
        autoescape=jinja2.select_autoescape(),
        undefined=jinja2.StrictUndefined,
        keep_trailing_newline=True,
    )


def _write(path: Path, text: str) -> Path:
    """Write a built file, creating its folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def render_site(
    forecast: dict[str, Any],
    clubs: dict[str, Any],
    how_it_works: dict[str, Any],
    scenarios: dict[str, Any],
    model_log: dict[str, Any],
    draws: Path,
    site_dir: Path = SITE_DIR,
    out_dir: Path = SITE_BUILD_DIR,
    dbt_docs: Path | None = None,
) -> list[Path]:
    """Build the site into `out_dir` from the data payloads and M1's draws file; return the
    pages written.

    `dbt_docs` is the static dbt docs page (`docs` writes it); when given, it's served at
    dbt-docs/ and the nav links to it. `out_dir` is emptied first, so pages for clubs no
    longer in the league disappear.
    """
    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(site_dir / "assets", out_dir / "assets")
    if dbt_docs is not None:
        (out_dir / "dbt-docs").mkdir(parents=True)
        shutil.copyfile(dbt_docs, out_dir / "dbt-docs" / "index.html")
    for name, payload in (
        ("forecast", forecast),
        ("clubs", clubs),
        ("how-it-works", how_it_works),
        ("scenarios", scenarios),
        ("model-log", model_log),
    ):
        _write(out_dir / "data" / f"{name}.json", json.dumps(payload, separators=(",", ":")))
    shutil.copyfile(draws, out_dir / "data" / DRAWS_FILE)

    templates = _templates(site_dir)
    templates.globals["dbt_docs"] = dbt_docs is not None
    templates.globals["site_url"] = SITE_URL
    season = forecast["season"]
    as_of = long_date(date.fromisoformat(forecast["as_of"]))
    zones = zone_key(forecast)

    def page(path: str, template: str, **context: Any) -> Path:
        """Render a template to `path` in the build, with links back to the site's root and
        the page's public address (a folder's index page is addressed by the folder)."""
        return _write(
            out_dir / path,
            templates.get_template(template).render(
                root="../" * path.count("/") or "./",
                url=SITE_URL + path.removesuffix("index.html"),
                season=season,
                **context,
            ),
        )

    pages = [
        page("index.html", "home.html", section="forecast", as_of=as_of, zone_key=zones),
        page(
            "clubs/index.html",
            "clubs.html",
            section="clubs",
            clubs=sorted(forecast["clubs"], key=lambda club: club["name"]),
        ),
        page(
            "scenarios/index.html",
            "scenarios.html",
            section="scenarios",
            as_of=as_of,
            zone_key=zones,
        ),
    ]
    pages += [
        page(
            f"clubs/{club['id']}.html",
            "club.html",
            section="clubs",
            club=club,
            summary=club_summary(club, forecast),
        )
        for club in forecast["clubs"]
    ]
    body, contents = render_markdown(
        (site_dir / "content" / "how-it-works.md").read_text(encoding="utf-8")
    )
    pages.append(
        page(
            "how-it-works/index.html",
            "how-it-works.html",
            section="how-it-works",
            body=body,
            contents=contents,
        )
    )
    # The version entries are Jinja then Markdown, so they can quote the backtest's numbers.
    entries = templates.from_string(
        (site_dir / "content" / "model-log.md").read_text(encoding="utf-8")
    ).render(chance=chance, **model_log)
    versions, _ = render_markdown(entries)
    pages.append(
        page(
            "model-log/index.html",
            "model-log.html",
            section="model-log",
            live=model_log["live"],
            scorecard=scorecard(model_log["live"]),
            backtest=model_log["backtest"],
            backtest_matches=f"{model_log['backtest']['matches']:,}",
            prior_seasons=model_log["prior_seasons"],
            versions=versions,
            names=MODEL_NAMES,
            metrics=LOG_METRICS,
            chance=chance,
        )
    )
    ai_use, _ = render_markdown((site_dir / "content" / "ai-use.md").read_text(encoding="utf-8"))
    pages.append(page("ai-use/index.html", "ai-use.html", section="ai-use", body=ai_use))
    return pages


def build_site(
    con: duckdb.DuckDBPyConnection,
    latest_dir: Path = LATEST_DIR,
    site_dir: Path = SITE_DIR,
    out_dir: Path = SITE_BUILD_DIR,
    backtest_dir: Path = BACKTEST_DIR,
    dbt_docs: Path = DBT_DOCS_PAGE,
) -> list[Path]:
    """Build the site from the warehouse, the latest model outputs and the backtest.

    The static dbt docs are included if `docs` has generated them.
    """
    season = CURRENT_SEASON.label
    clubs = warehouse.current_clubs(con)
    state = current_state(
        season,
        warehouse.played_matches(con),
        warehouse.remaining_fixtures(con),
        warehouse.points_deductions(con),
    )
    draws, draw_clubs = m1.draws_from_frame(pl.read_parquet(latest_dir / DRAWS_FILE))
    if draw_clubs != state.clubs:
        raise ValueError(f"{DRAWS_FILE} is for other clubs; run fit again")
    forecast = forecast_payload(
        clubs,
        warehouse.standings(con).filter(season=season),
        pl.read_parquet(latest_dir / "positions.parquet"),
        pl.read_parquet(latest_dir / "zones.parquet"),
        warehouse.season_zones(con).filter(season=season),
    )
    details = clubs_payload(
        clubs,
        pl.read_parquet(latest_dir / "m1_ratings.parquet"),
        warehouse.played_matches(con).filter(season=season),
        warehouse.remaining_fixtures(con).filter(season=season),
        pl.read_parquet(latest_dir / "m1_rating_history.parquet").filter(season=season),
        pl.read_parquet(latest_dir / "m1_zone_history.parquet").filter(season=season),
    )
    example = how_it_works_payload(
        warehouse.played_matches(con), warehouse.team_names(con), EXAMPLE_CLUB, EXAMPLE_SEASON
    )
    scenarios = scenarios_payload(
        state, warehouse.remaining_fixtures(con).filter(season=season), draws, DEFAULT_SEED
    )
    model_log = model_log_payload(
        pl.read_parquet(latest_dir / LIVE_FILE).filter(season=season),
        warehouse.played_matches(con).filter(season=season),
        pl.read_parquet(backtest_dir / "scores.parquet"),
        pl.read_parquet(backtest_dir / "model_selection.parquet"),
        HISTORY_SEASONS[-1].label,
    )
    return render_site(
        forecast,
        details,
        example,
        scenarios,
        model_log,
        latest_dir / DRAWS_FILE,
        site_dir,
        out_dir,
        dbt_docs if dbt_docs.exists() else None,
    )


def serve_site(
    rebuild: Callable[[], object],
    watched: Sequence[Path] = (
        SITE_DIR / "templates",
        SITE_DIR / "content",
        SITE_DIR / "assets",
        LATEST_DIR,
    ),
    out_dir: Path = SITE_BUILD_DIR,
    port: int = PREVIEW_PORT,
) -> None:
    """Serve `out_dir` on `port` and call `rebuild` whenever a watched file changes.

    Runs until interrupted. It binds to every interface so a port published from the
    container reaches it. Polling is used because file events from a Windows host don't
    reach a Linux container.
    """
    from watchfiles import watch  # a dev dependency, needed only for previews

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(out_dir))
    server = http.server.ThreadingHTTPServer(("0.0.0.0", port), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        for _changes in watch(*watched, force_polling=True):
            rebuild()
    finally:
        server.shutdown()
