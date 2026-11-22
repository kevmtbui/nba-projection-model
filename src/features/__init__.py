"""Leakage-free pre-tip feature scans and matchup contracts."""

from src.features.config import assign_generic_guards
from src.features.io import ridge_season_window, scan_history, scan_slate
from src.features.schema import FEATURE_COLUMNS, MatchupSlate, MatchupVector

__all__ = [
    "FEATURE_COLUMNS",
    "MatchupSlate",
    "MatchupVector",
    "assign_generic_guards",
    "ridge_season_window",
    "scan_history",
    "scan_slate",
]
