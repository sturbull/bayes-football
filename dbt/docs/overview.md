{% docs __overview__ %}

# bayes-football data pipeline

This site documents the data pipeline behind
[bayes-football](https://github.com/sturbull/bayes-football), which forecasts the final
EFL Championship table with Bayesian models. The pipeline turns three free data sources into
clean, tested tables that the models and the website read.

## Sources

| Source | What it provides | Raw table |
|---|---|---|
| [football-data.co.uk](https://football-data.co.uk) | Results, match statistics, expected goals (from 2026-27) and bookmaker odds, 2021-22 onwards | `raw.fdco_matches` |
| [football-data.org](https://www.football-data.org) | The full fixture list with kick-off times and scores, and a league table (loaded, not used) | `raw.fdorg_matches`, `raw.fdorg_standings` |
| [TheSportsDB](https://www.thesportsdb.com) | Club badges, kit images and colours | `raw.tsdb_teams` |

Data provided by football-data.org.

## How the pipeline works

1. **Extract and load** (Python, outside dbt). `python -m bayes_football ingest` downloads
   each source's files to `data/raw/` and loads them, unchanged, into the `raw` schema of a
   DuckDB database. Every column from a CSV is loaded as text, and every JSON record is kept
   whole, so the raw tables hold exactly what the provider sent.
2. **Transform** (dbt). The models in this project read the raw tables and build three layers:
   - **staging** (`stg_` models, views): one model per raw table. Columns are renamed and
     given proper types. Nothing is joined or filtered.
   - **intermediate** (`int_` models, views): sources are matched to one set of club IDs and
     combined.
   - **marts** (`fct_` and `dim_` models, tables): the finished tables that the models and the
     website use.
3. **Seeds** are small CSV files kept in the repository: `team_map` (one row per club, with
   each source's name for it) and `points_deductions`.
4. **Tests** run as part of `dbt build`. If a test fails, the models that depend on the tested
   model are skipped, so bad data doesn't reach the forecasts.

## Reading the lineage graph

Click the blue graph icon in the bottom-right corner of any page to see how models depend on
each other. Green nodes are sources and seeds; blue nodes are models. Select a model and use
`+model_name+` in the filter box at the bottom to show everything upstream and downstream of it.

{% enddocs %}
