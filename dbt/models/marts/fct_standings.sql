with

team_matches as (
    select * from {{ ref('int_team_matches') }}
),

deductions as (
    select
        season,
        team_id,
        sum(points_deducted) as points_deducted
    from {{ ref('points_deductions') }}
    group by season, team_id
),

-- Every club that played in a season, including any with no completed match yet.
season_teams as (
    select distinct
        season,
        home_team_id as team_id
    from {{ ref('int_matches_unified') }}
),

totals as (
    select
        season,
        team_id,
        count(*) as played,
        count(*) filter (where outcome = 'W') as won,
        count(*) filter (where outcome = 'D') as drawn,
        count(*) filter (where outcome = 'L') as lost,
        sum(goals_for) as goals_for,
        sum(goals_against) as goals_against,
        sum(points) as points_earned
    from team_matches
    group by season, team_id
),

standings as (
    select
        season_teams.season,
        season_teams.team_id,
        coalesce(totals.played, 0) as played,
        coalesce(totals.won, 0) as won,
        coalesce(totals.drawn, 0) as drawn,
        coalesce(totals.lost, 0) as lost,
        coalesce(totals.goals_for, 0) as goals_for,
        coalesce(totals.goals_against, 0) as goals_against,
        coalesce(totals.goals_for, 0) - coalesce(totals.goals_against, 0) as goal_difference,
        coalesce(totals.points_earned, 0) as points_earned,
        coalesce(deductions.points_deducted, 0) as points_deducted,
        coalesce(totals.points_earned, 0) - coalesce(deductions.points_deducted, 0) as points
    from season_teams
    left join totals
        on season_teams.season = totals.season and season_teams.team_id = totals.team_id
    left join deductions
        on season_teams.season = deductions.season and season_teams.team_id = deductions.team_id
)

select
    *,
    row_number() over (
        partition by season
        order by points desc, goal_difference desc, goals_for desc, team_id asc
    ) as league_position
from standings
