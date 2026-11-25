"""Leakage-free pre-tip feature scans and matchup contracts."""

from src.features.adjust import player_position_buckets, team_adjusted_efg
from src.features.assemble import build_matchup_vectors
from src.features.config import assign_generic_guards
from src.features.context import matchup_context
from src.features.factors import team_factor_features
from src.features.io import latest_available_season, ridge_season_window, scan_history, scan_slate
from src.features.officials import crew_features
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
from src.features.reference import home_arena, lookup_arena
from src.features.roster import roster_features
from src.features.schema import FEATURE_COLUMNS, MatchupSlate, MatchupVector
from src.features.spatial import team_spatial_features

__all__ = [
    "FEATURE_COLUMNS",
    "MatchupSlate",
    "MatchupVector",
    "assign_generic_guards",
    "build_matchup_vectors",
    "crew_features",
    "ewma_pace",
    "expected_game_pace",
    "home_arena",
    "latest_available_season",
    "lookup_arena",
    "matchup_context",
    "parse_clock_seconds",
    "player_position_buckets",
    "possession_duration_seconds",
    "ridge_season_window",
    "roster_features",
    "scan_history",
    "scan_slate",
    "shrink_pace",
    "team_adjusted_efg",
    "team_factor_features",
    "team_spatial_features",
    "start_type_bucket",
    "team_game_spine",
    "team_pace_features",
    "with_possession_facts",
]
