# Git conventions

## Message format

```text
[marker] [type]: [short description]

[optional body]
```

## Markers and types

Use exactly one marker per commit. The marker and the type always agree.

| Emoji | Codepoints | Type | Use for |
| --- | --- | --- | --- |
| ✨ | U+2728 | `feat` | A new capability |
| 🐛 | U+1F41B | `fix` | A defect correction |
| ♻️ | U+267B U+FE0F | `refactor` | Restructuring with no behaviour change |
| ⚡️ | U+26A1 U+FE0F | `perf` | A performance improvement |
| ✅ | U+2705 | `test` | A test-only change |
| 📝 | U+1F4DD | `docs` | A documentation-only change |
| 🎨 | U+1F3A8 | `style` | Formatting only, no behaviour change |
| 📦 | U+1F4E6 | `build` | Dependencies, packaging, environment setup |
| 👷 | U+1F477 | `ci` | CI/CD configuration |
| 🧹 | U+1F9F9 | `chore` | Maintenance not covered above |
| ⏪️ | U+23EA U+FE0F | `revert` | Reverting an earlier commit |

Copy the marker exactly, including any variation selector, and follow it with an ordinary space.

Pick the type from the result, not the effort. A large rewrite that leaves behaviour unchanged is `refactor`. An intentional visual change is `feat`; a corrected visual defect is `fix`.

## Classifying changes in this repository

- A new pipeline step, CLI command, dbt model, Stan model, site page or scenario-tool feature is `feat`.
- A correction to ingest code, SQL, model code or a seed (a wrong team mapping or points deduction, say) is `fix`.
- A change to dbt data tests or pytest tests alone is `test`.
- dbt descriptions and doc blocks, the README, `CLAUDE.md` and files under `docs/` are `docs`.
- `uv.lock` and `pyproject.toml` dependency updates, the justfile, the pre-commit config, the Dockerfile and `compose.yaml` are `build`.
- Changes under `.github/workflows/` are `ci`.
- Changes to the site's CSS, Jinja2 templates and `site.js` drawing code follow the visual rule above.
- Commit model outputs under `outputs/` with the change that produced them, under that change's type. Raw provider data and the DuckDB warehouse are never committed.
- The scheduled update (`.github/workflows/update.yml`) commits refreshed outputs straight to main as `🧹 chore: updated forecast`, with the date of the latest result in the body. Only that workflow uses this message, and its commits touch only `outputs/`.
- The rendered site and the static dbt docs are not committed; GitHub Actions builds them and deploys them to GitHub Pages.

## Subject

- Lowercase past tense. Describe the result, not the activity.
- Do not restate the type. No trailing period.
- Aim for 20 to 30 characters; do not exceed 50.

Examples:

```text
✨ feat: added season simulator
🐛 fix: corrected team mapping
✅ test: added fixture count test
📦 build: updated uv lockfile
```

## Body

Most commits need no body. Add one only for durable information the diff does not show, such as a tradeoff, non-obvious behaviour, or a constraint future work must preserve. Leave out investigation history, reproduction steps and measurements.

For a necessary cross-area change, keep one primary subject line and list the secondary changes as short body bullets.

Never put data values, row-level details or personal information in a commit message.
