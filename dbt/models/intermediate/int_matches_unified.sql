with

team_map as (
    select * from {{ ref('team_map') }}
),

fdco as (
    select
        matches.season,
        home.team_id as home_team_id,
        away.team_id as away_team_id,
        matches.match_date,
        matches.kickoff_time_uk,
        matches.home_goals,
        matches.away_goals,
        matches.result,
        matches.half_time_home_goals,
        matches.half_time_away_goals,
        matches.home_xg,
        matches.away_xg,
        matches.home_shots,
        matches.away_shots,
        matches.home_shots_on_target,
        matches.away_shots_on_target,
        matches.home_corners,
        matches.away_corners,
        matches.home_yellow_cards,
        matches.away_yellow_cards,
        matches.home_red_cards,
        matches.away_red_cards,
        matches.referee,
        matches.avg_home_odds,
        matches.avg_draw_odds,
        matches.avg_away_odds,
        matches.avg_closing_home_odds,
        matches.avg_closing_draw_odds,
        matches.avg_closing_away_odds
    from {{ ref('stg_fdco__matches') }} as matches
    inner join team_map as home on matches.home_team_name = home.fdco_name
    inner join team_map as away on matches.away_team_name = away.fdco_name
),

fdorg as (
    select
        fixtures.season,
        home.team_id as home_team_id,
        away.team_id as away_team_id,
        fixtures.fdorg_match_id,
        fixtures.matchday,
        fixtures.kickoff_utc,
        fixtures.status
    from {{ ref('stg_fdorg__matches') }} as fixtures
    inner join team_map as home on fixtures.home_fdorg_team_id = home.fdorg_team_id
    inner join team_map as away on fixtures.away_fdorg_team_id = away.fdorg_team_id
),

unified as (
    select
        coalesce(fdco.season, fdorg.season) as season,
        coalesce(fdco.home_team_id, fdorg.home_team_id) as home_team_id,
        coalesce(fdco.away_team_id, fdorg.away_team_id) as away_team_id,
        fdco.home_team_id is not null as is_played,
        fdorg.status as fdorg_status,
        fdorg.fdorg_match_id,
        fdorg.matchday,
        coalesce(fdco.match_date, fdorg.kickoff_utc::date) as match_date,
        fdorg.kickoff_utc,
        fdco.kickoff_time_uk,
        fdco.home_goals,
        fdco.away_goals,
        fdco.result,
        fdco.half_time_home_goals,
        fdco.half_time_away_goals,
        fdco.home_xg,
        fdco.away_xg,
        fdco.home_shots,
        fdco.away_shots,
        fdco.home_shots_on_target,
        fdco.away_shots_on_target,
        fdco.home_corners,
        fdco.away_corners,
        fdco.home_yellow_cards,
        fdco.away_yellow_cards,
        fdco.home_red_cards,
        fdco.away_red_cards,
        fdco.referee,
        fdco.avg_home_odds,
        fdco.avg_draw_odds,
        fdco.avg_away_odds,
        fdco.avg_closing_home_odds,
        fdco.avg_closing_draw_odds,
        fdco.avg_closing_away_odds
    from fdco
    full outer join fdorg
        on
            fdco.season = fdorg.season
            and fdco.home_team_id = fdorg.home_team_id
            and fdco.away_team_id = fdorg.away_team_id
)

select
    *,
    season || '_' || home_team_id || '_' || away_team_id as match_id
from unified
