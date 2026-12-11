with

source as (
    select * from {{ source('football_data_co_uk', 'fdco_matches') }}
),

renamed as (
    select
        _season as season,
        "HomeTeam" as home_team_name,
        "AwayTeam" as away_team_name,
        strptime("Date", '%d/%m/%Y')::date as match_date,
        strptime("Time", '%H:%M')::time as kickoff_time_uk,
        "FTHG"::integer as home_goals,
        "FTAG"::integer as away_goals,
        "FTR" as result,
        "HTHG"::integer as half_time_home_goals,
        "HTAG"::integer as half_time_away_goals,
        "HTR" as half_time_result,
        "Referee" as referee,
        "HxG"::double as home_xg,
        "AxG"::double as away_xg,
        "HS"::integer as home_shots,
        "AS"::integer as away_shots,
        "HST"::integer as home_shots_on_target,
        "AST"::integer as away_shots_on_target,
        "HF"::integer as home_fouls,
        "AF"::integer as away_fouls,
        "HC"::integer as home_corners,
        "AC"::integer as away_corners,
        "HY"::integer as home_yellow_cards,
        "AY"::integer as away_yellow_cards,
        "HR"::integer as home_red_cards,
        "AR"::integer as away_red_cards,
        "AvgH"::double as avg_home_odds,
        "AvgD"::double as avg_draw_odds,
        "AvgA"::double as avg_away_odds,
        "AvgCH"::double as avg_closing_home_odds,
        "AvgCD"::double as avg_closing_draw_odds,
        "AvgCA"::double as avg_closing_away_odds,
        _source_file,
        _loaded_at
    from source
)

select
    *,
    season || '|' || home_team_name || '|' || away_team_name as fdco_match_key
from renamed
