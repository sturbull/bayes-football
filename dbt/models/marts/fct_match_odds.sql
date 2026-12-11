{%- set opening = ['avg_home_odds', 'avg_draw_odds', 'avg_away_odds'] -%}
{%- set closing = ['avg_closing_home_odds', 'avg_closing_draw_odds', 'avg_closing_away_odds'] -%}

select
    match_id,
    season,
    match_date,
    home_team_id,
    away_team_id,
    avg_home_odds,
    avg_draw_odds,
    avg_away_odds,
    avg_closing_home_odds,
    avg_closing_draw_odds,
    avg_closing_away_odds,
    {{ bookmaker_margin(opening) }} as opening_margin,
    {{ implied_probability('avg_home_odds', opening) }} as opening_prob_home,
    {{ implied_probability('avg_draw_odds', opening) }} as opening_prob_draw,
    {{ implied_probability('avg_away_odds', opening) }} as opening_prob_away,
    {{ bookmaker_margin(closing) }} as closing_margin,
    {{ implied_probability('avg_closing_home_odds', closing) }} as closing_prob_home,
    {{ implied_probability('avg_closing_draw_odds', closing) }} as closing_prob_draw,
    {{ implied_probability('avg_closing_away_odds', closing) }} as closing_prob_away
from {{ ref('int_matches_unified') }}
where is_played
