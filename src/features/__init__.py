"""Leakage-free pre-tip feature scans and matchup contracts."""

from src.features.config import assign_generic_guards
from src.features.io import ridge_season_window, scan_history, scan_slate
from src.features.pace import (
    ewma_pace,
    expected_game_pace,
    shrink_pace,
    team_pace_features,
)
from src.features.prep import (
    parse_clock_seconds,
    possession_duration_seconds,
    start_type_bucket,
    team_game_spine,
    with_possession_facts,
)
from src.features.schema import FEATURE_COLUMNS, MatchupSlate, MatchupVector

__all__ = [
    "FEATURE_COLUMNS",
    "MatchupSlate",
    "MatchupVector",
    "assign_generic_guards",
    "ewma_pace",
    "expected_game_pace",
    "parse_clock_seconds",
    "possession_duration_seconds",
    "ridge_season_window",
    "scan_history",
    "scan_slate",
    "shrink_pace",
    "start_type_bucket",
    "team_game_spine",
    "team_pace_features",
    "with_possession_facts",
]
