with

matches as (
    select * from {{ ref('int_matches_unified') }}
),

current_season as (
    select max(season) as season from matches
)

select
    matches.match_id,
    matches.season,
    matches.matchday,
    matches.match_date,
    matches.kickoff_utc,
    matches.home_team_id,
    matches.away_team_id,
    matches.fdorg_status as status
from matches
inner join current_season on matches.season = current_season.season
where not matches.is_played
