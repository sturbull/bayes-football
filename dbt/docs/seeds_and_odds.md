{% docs team_map %}
One row per club that has played in the Championship since 2021-22, with the project's own
IDs and each data source's name or ID for the club.

Each source names clubs differently: football-data.co.uk writes `West Ham`, football-data.org
uses a numeric ID, and TheSportsDB uses its own numeric ID. Without a single mapping, joins
between sources would silently drop clubs whose names don't match. The `team_map` seed is that
mapping, maintained by hand. When clubs are promoted or relegated, new rows are added here
before the new season's data is loaded. Tests check that every club in every source appears in
this seed.
{% enddocs %}

{% docs points_deductions %}
Points deducted from clubs' Championship totals by the EFL, for example for entering
administration or breaching financial rules. No free data source lists these reliably, so
they're maintained by hand, each with a link to the announcement.

A deduction applies to the season's table as a whole, so `fct_standings` subtracts it from the
club's points regardless of when in the season it was announced. Only deductions applied to a
Championship table are listed; deductions that hit a club after it left the division are not.
{% enddocs %}

{% docs season_zones %}
The table positions that decide each club's season, one row per season and zone. The forecast
reports the probability of finishing in each zone, and the backtest scores those probabilities.

The zones change with the competition's rules, so they're stored per season rather than in
code. Up to 2025-26 the top two were promoted, 3rd to 6th went into the play-offs and 22nd to
24th were relegated. From 2026-27 the play-offs cover 3rd to 8th: 3rd and 4th go straight to
the two-legged semi-finals, while 5th to 8th play one-legged eliminators (5th v 8th, 6th v 7th)
for the other two semi-final places. EFL clubs approved the change on 5 March 2026
([Sky Sports](https://www.skysports.com/football/news/13571710/championship-play-offs-change-explained-how-revamped-2026-27-format-from-top-six-to-top-eight-will-work)).

Zones can overlap: `champions` sits inside `automatic_promotion`, and the two 2026-27 play-off
stages sit inside `play_offs`.
{% enddocs %}

{% docs odds_and_margins %}
Decimal odds of 2.50 mean a winning 1-unit bet returns 2.50 units, so the bookmaker is implying
a probability of 1 / 2.50 = 40%. Adding the implied probabilities of every outcome in a market
(home win, draw, away win) gives slightly more than 100%. The excess is the bookmaker's margin,
also called the overround: it's how bookmakers make money.

To use odds as a benchmark forecast, the margin has to be removed. This project uses the
simplest method, proportional scaling: divide each implied probability by their sum, so the
three probabilities add up to exactly 1. Other methods spread the margin unevenly (bookmakers
tend to take more margin on long shots), but the differences are small for three-way football
markets.

football-data.co.uk provides two snapshots of the market-average odds: one collected a day or
two before the match (`AvgH`, `AvgD`, `AvgA`) and the closing odds just before kick-off
(`AvgCH`, `AvgCD`, `AvgCA`). Closing odds include the latest information, such as team news,
and are usually the harder benchmark to beat.
{% enddocs %}
