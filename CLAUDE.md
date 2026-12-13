# bayes-football

A public portfolio project that forecasts the final EFL Championship table with Bayesian models and publishes the forecasts on a static website. The README holds the phase roadmap and status.

## Working with Steven

- Each phase opens with a check-in and closes with a walkthrough. The check-in explains the concepts involved and asks the open questions, with the recommended option listed first. Don't start the next phase without Steven's go-ahead.
- Don't make design or modelling choices on Steven's behalf. Ask.
- Build each phase on its own branch (e.g. `phase-1-data-pipeline`) and merge it through a pull request. Commit and push only when asked.

## Data policy

This section overrides the global data-inspection rules for this project only.

- All data here is public football data: match results, statistics, odds and club metadata. Steven has confirmed it is safe, so reading raw values, printing rows and computing summary statistics are allowed.
- Organisation rules still apply. From the player-data phase onwards, don't print player-level records in chat; keep them in code and on the site.
- API keys live in `.env` locally and in GitHub secrets for CI. Never read or echo them.
- Don't commit raw provider data. Only model outputs under `outputs/` are committed.

## Conventions

- Python 3.13, managed by uv. Add packages with `uv add`; never edit `uv.lock` by hand. Rebuild the image (`uv run just image`) after a dependency change.
- Everything runs in the Linux container (`Dockerfile`, `compose.yaml`). On Windows, `uv run just <recipe>` sends each recipe line to the container; `[script]` recipes run on the host. `uv run just check` runs everything CI runs. For a one-off command use `docker compose run --rm app <command>`.
- The Windows `.venv` exists only for `just` and the editor. Don't run pipeline steps, tests or Stan from it: an IT-managed Defender rule blocks RTools' `bash.exe`, so CmdStan can't build on Windows. Don't work around that rule.
- Run Python tools as `uv run python -m <tool>` (and dbt through `python -m bayes_football dbt ...`). Windows security settings on Steven's machine block some uv-generated `.exe` launchers; a first-run "Access is denied" from a new launcher sometimes clears on retry.
- polars for dataframes. Type hints on every function; mypy runs in strict mode.
- SQL style is enforced by SQLFluff (config in `pyproject.toml`), linting through the dbt `lint` target.
- NZ spelling in site text, docs and dbt descriptions.
- The site is static HTML: `website.py` renders `site/templates/` with Jinja2 and `site/assets/js/site.js` draws the interactive parts from JSON. It makes no third-party requests: fonts and JS libraries are pinned copies in `site/assets/`. After changing the site, check a built page's console errors and network requests in a headless browser.
- Every dbt source, seed, model, column, singular test, macro and macro argument needs a description. `python -m bayes_football docs-check` enforces it; add `--catalog` to also catch built columns missing from YAML.
