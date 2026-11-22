"""Pre-tip scans over the hive-partitioned Parquet lake."""

from __future__ import annotations

from datetime import date

import polars as pl

from src.features.config import (
    FEATURE_SEASON_TYPES,
    HISTORY_DROP_COLUMNS,
    LAKE_ENTITIES,
    RIDGE_SEASONS,
    SLATE_IDENTITY_COLUMNS,
)
from src.storage import ParquetLake

_HIVE_SCHEMA = {"season": pl.String, "game_date": pl.Date}

_ENTITY_SCHEMA: dict[str, dict[str, pl.DataType]] = {
    "games": {
        "game_id": pl.String,
        "season_type": pl.String,
        "home_team_id": pl.Int64,
        "away_team_id": pl.Int64,
        "home_team_tricode": pl.String,
        "away_team_tricode": pl.String,
        "home_score": pl.Int64,
        "away_score": pl.Int64,
        "status": pl.String,
        "arena": pl.String,
        "ingested_at": pl.Datetime(time_unit="us"),
        **_HIVE_SCHEMA,
    },
    "possessions": {
        "game_id": pl.String,
        "possession_number": pl.Int64,
        "period": pl.Int64,
        "offense_team_id": pl.Int64,
        "defense_team_id": pl.Int64,
        "start_clock": pl.String,
        "end_clock": pl.String,
        "start_score_margin": pl.Int64,
        "points_scored": pl.Int64,
        "field_goal_attempts": pl.Int64,
        "field_goals_made": pl.Int64,
        "three_point_attempts": pl.Int64,
        "three_points_made": pl.Int64,
        "free_throw_attempts": pl.Int64,
        "free_throws_made": pl.Int64,
        "offensive_rebounds": pl.Int64,
        "turnovers": pl.Int64,
        "possession_start_type": pl.String,
        "is_garbage_time": pl.Boolean,
        "is_low_leverage": pl.Boolean,
        "win_prob_offense": pl.Float64,
        **_HIVE_SCHEMA,
    },
    "boxscores": {
        "game_id": pl.String,
        "team_id": pl.Int64,
        "player_id": pl.Int64,
        "player_name": pl.String,
        "start_position": pl.String,
        "minutes": pl.Float64,
        "points": pl.Int64,
        "rebounds": pl.Int64,
        "offensive_rebounds": pl.Int64,
        "defensive_rebounds": pl.Int64,
        "assists": pl.Int64,
        "steals": pl.Int64,
        "blocks": pl.Int64,
        "turnovers": pl.Int64,
        "fouls": pl.Int64,
        "fga": pl.Int64,
        "fgm": pl.Int64,
        "fg3a": pl.Int64,
        "fg3m": pl.Int64,
        "fta": pl.Int64,
        "ftm": pl.Int64,
        "plus_minus": pl.Int64,
        **_HIVE_SCHEMA,
    },
    "tracking": {
        "game_id": pl.String,
        "event_id": pl.Int64,
        "period": pl.Int64,
        "clock": pl.String,
        "team_id": pl.Int64,
        "player_id": pl.Int64,
        "x_loc": pl.Float64,
        "y_loc": pl.Float64,
        "shot_distance": pl.Float64,
        "action_type": pl.String,
        "shot_type": pl.String,
        "is_make": pl.Boolean,
        **_HIVE_SCHEMA,
    },
}


def competitive_mask() -> pl.Expr:
    """Possession population shared with TEAM_METRICS_SQL."""
    return ~(pl.col("is_garbage_time").fill_null(False)) & ~(
        pl.col("is_low_leverage").fill_null(False)
    )


def scan_entity(lake: ParquetLake, entity: str) -> pl.LazyFrame:
    """Scan one lake entity, restoring hive season and game_date."""
    if entity not in LAKE_ENTITIES:
        raise ValueError(f"unknown entity: {entity}")
    paths = [str(path) for path in lake.glob(entity)]
    if not paths:
        return pl.LazyFrame(schema=_ENTITY_SCHEMA[entity])
    return pl.scan_parquet(
        paths,
        hive_partitioning=True,
        hive_schema=_HIVE_SCHEMA,
        missing_columns="insert",
        extra_columns="ignore",
        cache=False,
        glob=False,
    )


def scan_history(lake: ParquetLake, entity: str, target_date: date) -> pl.LazyFrame:
    """Rows with game_date strictly before tip.

    Game history drops scores. Possession, box score, and tracking rows are
    kept only when their game survives that game filter, so preseason and
    play-in games stay out of the feature sample.
    """
    frame = scan_entity(lake, entity).filter(pl.col("game_date") < target_date)
    if entity == "games":
        return _eligible_games(frame)
    if not any(lake.glob("games")):
        return frame
    game_ids = scan_history(lake, "games", target_date).select("game_id")
    return frame.join(game_ids, on="game_id", how="semi")


def scan_slate(lake: ParquetLake, target_date: date) -> pl.LazyFrame:
    """Identity columns for games on target_date. Scores are not selected."""
    games = scan_entity(lake, "games").filter(pl.col("game_date") == target_date)
    present = games.collect_schema().names()
    columns = [name for name in SLATE_IDENTITY_COLUMNS if name in present]
    return games.select(columns)


def ridge_season_window(
    lake: ParquetLake,
    target_date: date,
    *,
    n: int = RIDGE_SEASONS,
) -> list[str]:
    """Last `n` seasons that contain at least one eligible game before tip.

    Opening night has no current-season games yet, so the window is the two
    prior seasons present in the lake. Once the current season has a game
    before tip, that season enters the window.
    """
    if n < 1:
        return []
    seasons = (
        scan_history(lake, "games", target_date)
        .select("season")
        .drop_nulls()
        .unique()
        .collect()
        .get_column("season")
        .to_list()
    )
    ordered = sorted({str(season) for season in seasons}, key=_season_start_year)
    return ordered[-n:]


def _eligible_games(games: pl.LazyFrame) -> pl.LazyFrame:
    names = games.collect_schema().names()
    drop = [column for column in HISTORY_DROP_COLUMNS if column in names]
    if drop:
        games = games.drop(drop)
    if "season_type" not in names:
        return games
    # Null season_type has no label to reject; explicit preseason / play-in drop.
    return games.filter(
        pl.col("season_type").is_in(list(FEATURE_SEASON_TYPES))
        | pl.col("season_type").is_null()
    )


def _season_start_year(season: str) -> int:
    try:
        return int(season[:4])
    except ValueError:
        return -1
