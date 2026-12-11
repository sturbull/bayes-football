{% docs season %}
The season the match belongs to, labelled by its start and end years, for example `2026-27`.
Championship seasons run from August to May.
{% enddocs %}

{% docs team_id %}
The project's ID for a club: a lower-case slug of its full name, for example
`west-ham-united`. Defined in the `team_map` seed and used in every join, output file and site
URL.
{% enddocs %}

{% docs home_team_id %}
`team_id` of the home club. See the `team_map` seed.
{% enddocs %}

{% docs away_team_id %}
`team_id` of the away club. See the `team_map` seed.
{% enddocs %}

{% docs match_id %}
The project's ID for a match: season, home club and away club joined by underscores, for
example `2026-27_west-ham-united_wolverhampton-wanderers`. In a league season each club hosts
every other club exactly once, so this combination is unique.
{% enddocs %}

{% docs home_goals %}
Goals scored by the home club at full time (after stoppage time, excluding any penalty
shoot-out, which league matches don't have).
{% enddocs %}

{% docs away_goals %}
Goals scored by the away club at full time.
{% enddocs %}

{% docs result %}
Full-time result from the home club's point of view: `H` home win, `D` draw, `A` away win.
{% enddocs %}

{% docs home_xg %}
Expected goals (xG) for the home club: the sum, over the club's shots, of the estimated
probability that each shot would be scored, based on where and how it was taken. A measure of
chance quality that is less noisy than goals. football-data.co.uk provides it from 2026-27; it
is null for earlier seasons.
{% enddocs %}

{% docs away_xg %}
Expected goals (xG) for the away club. Null before 2026-27. See `home_xg`.
{% enddocs %}

{% docs match_date %}
Date of the match (UK local date).
{% enddocs %}

{% docs kickoff_utc %}
Scheduled kick-off time in UTC, from football-data.org. UK local time is UTC in winter and
UTC+1 in summer.
{% enddocs %}

{% docs _source_file %}
Name of the downloaded file this row was loaded from.
{% enddocs %}

{% docs _loaded_at %}
When the row was loaded into the raw schema (UTC). Every run reloads the raw tables, so this
is the time of the latest pipeline run.
{% enddocs %}

{% docs _season_raw %}
Season label parsed from the downloaded file's name, for example `2026-27`.
{% enddocs %}

{% docs json_record %}
One record from the provider's JSON response, stored whole as a JSON value. Staging models
extract the fields they need, so a new or renamed field in the provider's data can't break
loading.
{% enddocs %}
