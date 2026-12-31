"""Project-wide paths and Phase 1 runtime defaults."""

from __future__ import annotations

from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
PARQUET_DIR = DATA_DIR / "parquet"
RAW_CACHE_DIR = DATA_DIR / "raw_cache"
DUCKDB_PATH = DATA_DIR / "nba.duckdb"
LEDGER_DIR = DATA_DIR / "ledger"
REPORTS_DIR = DATA_DIR / "reports"
INJURIES_DIR = DATA_DIR / "injuries"

# The public picks channel posts only these tickets. The model-output channel and
# the ledger keep every market and book.
POSTED_BOOK = "fanduel"
POSTED_MARKET = "totals"
# Running balance shown on the picks channel. Suggested stakes are sized from it,
# and it moves with the posted picks settled on or after the start date.
PICKS_START_BALANCE = 100.0
PICKS_BALANCE_START = date(2026, 12, 31)

# NBA Stats / data.nba endpoints are sensitive to burst traffic.
DEFAULT_REQUESTS_PER_SECOND = 1.5
DEFAULT_MAX_RETRIES = 5
DEFAULT_BACKOFF_SECONDS = 1.5

# Garbage-time / low-leverage filters (Layer 1).
GARBAGE_TIME_MARGIN = 20
GARBAGE_TIME_PERIOD = 4
LOW_LEVERAGE_WP_THRESHOLD = 0.05  # win-prob outside [5%, 95%] when available

# Seasons targeted by the Phase 1 backfill acceptance path.
DEFAULT_BACKFILL_SEASONS = ("2022-23", "2023-24", "2024-25")


def ensure_data_dirs() -> None:
    """Create local lakehouse directories if they do not exist."""
    for path in (DATA_DIR, PARQUET_DIR, RAW_CACHE_DIR, LEDGER_DIR, INJURIES_DIR):
        path.mkdir(parents=True, exist_ok=True)
    for sub in ("games", "possessions", "boxscores", "tracking"):
        (PARQUET_DIR / sub).mkdir(parents=True, exist_ok=True)
    for sub in ("game_details", "overrides", "pbp", "schedule", "rosters"):
        (RAW_CACHE_DIR / sub).mkdir(parents=True, exist_ok=True)