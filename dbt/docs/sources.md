{% docs source_football_data_co_uk %}
[football-data.co.uk](https://football-data.co.uk) publishes a free CSV for each season of
each league. The Championship file is `E1.csv` under a season folder (`mmz4281/2627/E1.csv` for
2026-27). Each row is one played match, added the same evening.

Columns follow the site's own short codes, explained in its
[notes](https://football-data.co.uk/notes.txt): `FTHG` is full-time home goals, `HST` home
shots on target, `AvgCH` the market-average closing odds for a home win, and so on. The set of
columns changes between seasons as bookmakers come and go; expected goals (`HxG`, `AxG`)
first appear in 2026-27. The loader combines seasons by column name, so a column a season
lacks is null for that season's rows.
{% enddocs %}

{% docs source_football_data_org %}
[football-data.org](https://www.football-data.org) runs a REST API with a free tier that
includes the Championship (competition code `ELC`). The pipeline uses two responses for the
current season:

- `matches`: every fixture, played or not, with kick-off time (UTC), matchday, status and
  full-time score.
- `standings`: football-data.org's league table. In December 2026 it reflected about half
  the results in its own match feed, and its points ignored deductions, so the pipeline
  loads it but doesn't use it.

Responses are JSON. The loader stores one row per match (or per standings group) with the
record kept whole. Data provided by football-data.org.
{% enddocs %}

{% docs source_thesportsdb %}
[TheSportsDB](https://www.thesportsdb.com) is a community-maintained sports database. The
pipeline uses its free API key to fetch each current Championship club by ID, for its badge
URL, kit image, stadium and colours (stored as hex codes such as `#7a263a`). Some clubs have
no colours recorded.

Badges are linked from TheSportsDB rather than copied into the repository. Club crests are the
clubs' trade marks and are shown for identification only.
{% enddocs %}
