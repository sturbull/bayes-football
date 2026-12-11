with

team_map as (
    select * from {{ ref('team_map') }}
),

tsdb as (
    select * from {{ ref('stg_tsdb__teams') }}
),

matches as (
    select * from {{ ref('int_matches_unified') }}
),

seasons as (
    select
        home_team_id as team_id,
        count(distinct season) as seasons_in_data,
        max(season) as latest_season
    from matches
    group by home_team_id
),

current_season as (
    select max(season) as season from matches
)

select
    team_map.team_id,
    team_map.team_name,
    team_map.short_name,
    team_map.team_code,
    tsdb.stadium,
    coalesce(team_map.colour_primary, tsdb.colour_primary) as colour_primary,
    coalesce(team_map.colour_secondary, tsdb.colour_secondary) as colour_secondary,
    tsdb.colour_tertiary,
    tsdb.badge_url,
    tsdb.kit_url,
    seasons.seasons_in_data,
    coalesce(seasons.latest_season = current_season.season, false) as is_current_season
from team_map
cross join current_season
left join tsdb on team_map.tsdb_team_id = tsdb.tsdb_team_id
left join seasons on team_map.team_id = seasons.team_id
