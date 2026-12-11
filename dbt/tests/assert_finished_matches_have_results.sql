-- Warns when football-data.org says a match has finished but football-data.co.uk doesn't have
-- its result yet. The match is then treated as still to play, so the forecast lags by one
-- result until the next run. Usually clears itself within a few hours.

{{ config(severity = 'warn') }}

select
    match_id,
    match_date,
    fdorg_status
from {{ ref('int_matches_unified') }}
where
    not is_played
    and fdorg_status = 'finished'
