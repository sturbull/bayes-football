with

source as (
    select * from {{ source('football_data_org', 'fdorg_matches') }}
)

select
    _season as season,
    (record ->> 'id')::integer as fdorg_match_id,
    (record -> 'homeTeam' ->> 'id')::integer as home_fdorg_team_id,
    (record -> 'awayTeam' ->> 'id')::integer as away_fdorg_team_id,
    record -> 'homeTeam' ->> 'name' as home_fdorg_team_name,
    record -> 'awayTeam' ->> 'name' as away_fdorg_team_name,
    strptime(record ->> 'utcDate', '%Y-%m-%dT%H:%M:%SZ') as kickoff_utc,
    (record ->> 'matchday')::integer as matchday,
    lower(record ->> 'status') as status,
    (record -> 'score' -> 'fullTime' ->> 'home')::integer as home_goals,
    (record -> 'score' -> 'fullTime' ->> 'away')::integer as away_goals,
    strptime(record ->> 'lastUpdated', '%Y-%m-%dT%H:%M:%SZ') as last_updated_utc,
    _source_file,
    _loaded_at
from source
