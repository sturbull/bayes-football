with

played as (
    select * from {{ ref('int_matches_unified') }}
    where is_played
),

home_rows as (
    select
        match_id,
        season,
        match_date,
        home_team_id as team_id,
        away_team_id as opponent_id,
        true as is_home,
        home_goals as goals_for,
        away_goals as goals_against,
        home_xg as xg_for,
        away_xg as xg_against
    from played
),

away_rows as (
    select
        match_id,
        season,
        match_date,
        away_team_id as team_id,
        home_team_id as opponent_id,
        false as is_home,
        away_goals as goals_for,
        home_goals as goals_against,
        away_xg as xg_for,
        home_xg as xg_against
    from played
),

team_rows as (
    select * from home_rows
    union all
    select * from away_rows
)

select
    *,
    case
        when goals_for > goals_against then 'W'
        when goals_for = goals_against then 'D'
        else 'L'
    end as outcome,
    case
        when goals_for > goals_against then 3
        when goals_for = goals_against then 1
        else 0
    end as points
from team_rows
