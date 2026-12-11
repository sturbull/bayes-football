-- Every zone in the season_zones seed must lie inside a 24-club table with its first position
-- no lower than its last, and every season with matches must have zones. Returns one row per
-- problem, with the season, the zone (null for a season with none) and what's wrong.

with

zones as (
    select * from {{ ref('season_zones') }}
),

seasons as (
    select distinct season from {{ ref('int_matches_unified') }}
),

bad_ranges as (
    select
        season,
        zone as zone_name,
        'position range outside 1 to 24 or reversed' as problem
    from zones
    where
        first_position < 1
        or last_position > 24
        or first_position > last_position
),

missing_seasons as (
    select
        seasons.season,
        null as zone_name,
        'season has no zones' as problem
    from seasons
    left join zones on seasons.season = zones.season
    where zones.season is null
)

select * from bad_ranges
union all
select * from missing_seasons
