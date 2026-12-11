-- football-data.co.uk and football-data.org must agree on every result they both have. Covers
-- the seasons football-data.org is downloaded for. Returns one row per disagreeing match:
-- either the two scores differ, or a football-data.co.uk result has no matching fixture in
-- football-data.org, which usually means a club is mapped to the wrong team_id. Matches
-- football-data.org has finished but football-data.co.uk hasn't added yet are left to the
-- assert_finished_matches_have_results warning.

with

matches as (
    select * from {{ ref('int_matches_unified') }}
),

fdorg as (
    select * from {{ ref('stg_fdorg__matches') }}
),

fdorg_seasons as (
    select distinct season from fdorg
)

select
    matches.match_id,
    matches.home_goals as fdco_home_goals,
    matches.away_goals as fdco_away_goals,
    fdorg.status as fdorg_status,
    fdorg.home_goals as fdorg_home_goals,
    fdorg.away_goals as fdorg_away_goals
from matches
inner join fdorg_seasons on matches.season = fdorg_seasons.season
left join fdorg on matches.fdorg_match_id = fdorg.fdorg_match_id
where
    matches.is_played
    and (
        fdorg.fdorg_match_id is null
        or (
            fdorg.status = 'finished'
            and (
                matches.home_goals != fdorg.home_goals
                or matches.away_goals != fdorg.away_goals
            )
        )
    )
