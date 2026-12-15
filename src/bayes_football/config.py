"""Project paths and the seasons the pipeline covers."""

from dataclasses import dataclass
from pathlib import Path

# uv installs the project in editable mode, so this file stays in src/bayes_football/.
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
WAREHOUSE_PATH = DATA_DIR / "warehouse.duckdb"
DBT_DIR = REPO_ROOT / "dbt"
# The static dbt docs site, one self-contained page, as `dbt docs generate --static` writes it.
DBT_DOCS_PAGE = DBT_DIR / "target" / "static_index.html"
TEAM_MAP_SEED = DBT_DIR / "seeds" / "team_map.csv"
# Stan programs; compiled models are written beside them and git-ignored.
STAN_DIR = REPO_ROOT / "stan"
# Model outputs, committed to the repo: the latest forecast, the backtest and model checks.
OUTPUTS_DIR = REPO_ROOT / "outputs"
LATEST_DIR = OUTPUTS_DIR / "latest"
# A copy of the forecast's summary from each scheduled update.
SNAPSHOTS_DIR = OUTPUTS_DIR / "snapshots"
BACKTEST_DIR = OUTPUTS_DIR / "backtest"
RECOVERY_DIR = OUTPUTS_DIR / "recovery"
CHECKS_DIR = OUTPUTS_DIR / "checks"
# The website's templates and assets, and the built site (git-ignored).
SITE_DIR = REPO_ROOT / "site"
SITE_BUILD_DIR = SITE_DIR / "_site"
# Where GitHub Pages serves the site, for canonical links and link previews.
SITE_URL = "https://sturbull.github.io/bayes-football/"


@dataclass(frozen=True, order=True)
class Season:
    """A football season, identified by the calendar year it starts in."""

    start_year: int

    @property
    def label(self) -> str:
        """Label used throughout the project, e.g. '2026-27'."""
        return f"{self.start_year}-{(self.start_year + 1) % 100:02d}"

    @property
    def fdco_code(self) -> str:
        """Code football-data.co.uk uses in its URLs, e.g. '2627'."""
        return f"{self.start_year % 100:02d}{(self.start_year + 1) % 100:02d}"

    @classmethod
    def from_label(cls, label: str) -> "Season":
        """Parse a label such as '2026-27'."""
        start, _, end = label.partition("-")
        if not (start.isdigit() and len(start) == 4 and end.isdigit() and len(end) == 2):
            raise ValueError(f"Season label must look like '2026-27', got {label!r}")
        season = cls(int(start))
        if season.label != label:
            raise ValueError(f"Season label {label!r} does not span consecutive years")
        return season


CURRENT_SEASON = Season(2026)
# Completed seasons used for backtesting, oldest first.
HISTORY_SEASONS = tuple(Season(year) for year in range(2021, 2026))
ALL_SEASONS = (*HISTORY_SEASONS, CURRENT_SEASON)
