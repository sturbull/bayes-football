with

source as (
    select * from {{ source('football_data_org', 'fdorg_standings') }}
),

total_table as (
    select
        _season as season,
        unnest(json_extract(record, '$.table[*]')) as table_row,
        _source_file,
        _loaded_at
    from source
    where record ->> 'type' = 'TOTAL'
)

select
    season,
    (table_row -> 'team' ->> 'id')::integer as fdorg_team_id,
    table_row -> 'team' ->> 'name' as fdorg_team_name,
    (table_row ->> 'position')::integer as league_position,
    (table_row ->> 'playedGames')::integer as played,
    (table_row ->> 'won')::integer as won,
    (table_row ->> 'draw')::integer as drawn,
    (table_row ->> 'lost')::integer as lost,
    (table_row ->> 'goalsFor')::integer as goals_for,
    (table_row ->> 'goalsAgainst')::integer as goals_against,
    (table_row ->> 'goalDifference')::integer as goal_difference,
    (table_row ->> 'points')::integer as points,
    _source_file,
    _loaded_at
from total_table
