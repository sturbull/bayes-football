with

source as (
    select * from {{ source('thesportsdb', 'tsdb_teams') }}
)

select
    record ->> 'idTeam' as tsdb_team_id,
    record ->> 'strTeam' as team_name,
    record ->> 'strLeague' as league,
    record ->> 'strStadium' as stadium,
    nullif(lower(record ->> 'strColour1'), '') as colour_primary,
    nullif(lower(record ->> 'strColour2'), '') as colour_secondary,
    nullif(lower(record ->> 'strColour3'), '') as colour_tertiary,
    nullif(record ->> 'strBadge', '') as badge_url,
    nullif(record ->> 'strEquipment', '') as kit_url,
    _source_file,
    _loaded_at
from source
