"""Join pre-tip blocks onto the slate and validate each matchup vector."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl

from src.features.adjust import team_adjusted_efg
from src.features.context import matchup_context
from src.features.io import latest_available_season, scan_history, scan_slate
from src.features.officials import crew_features
from src.features.pace import expected_game_pace, team_pace_features
from src.features.factors import team_factor_features
from src.features.prep import team_game_spine
from src.features.roster import roster_features
from src.features.schema import (
    FEATURE_COLUMNS,
    ContextBlock,
    MatchupSlate,
    MatchupVector,
    PaceBlock,
    TeamSide,
)
from src.features.spatial import team_spatial_features
from src.storage import ParquetLake

_Reference = pl.DataFrame | pl.LazyFrame | str | Path | None

_ZERO_FIELDS = ("usage_lost", "ts_delta", "pm100_removed")
_HAT_FIELDS = ("efg_hat_pg", "efg_hat_sg", "efg_hat_wing", "efg_hat_big")
_CONTEXT_FIELDS = tuple(name for name in ContextBlock.model_fields if not name.startswith("crew_"))


def build_matchup_vectors(
    target_date: date,
    *,
    lake: ParquetLake,
    injuries: _Reference = None,
    officials: _Reference = None,
) -> MatchupSlate:
    """One validated vector per game on ``target_date``.

    History is ``game_date < target_date``. A missing injuries or officials
    file leaves injury deltas at 0 and crew fields null. A date with no games
    returns an empty map.
    """
    slate = _slate_frame(lake, target_date)
    if slate.is_empty():
        return MatchupSlate(target_date=target_date, feature_cutoff=target_date, games={})

    games = scan_history(lake, "games", target_date).collect()
    possessions = scan_history(lake, "possessions", target_date).collect()
    boxscores = scan_history(lake, "boxscores", target_date).collect()
    tracking = scan_history(lake, "tracking", target_date).collect()
    spine = team_game_spine(games, possessions, target_date=target_date)
    team_features = _team_features(
        slate,
        spine=spine,
        possessions=possessions,
        tracking=tracking,
        games=games,
        target_date=target_date,
    )
    adjusted = team_adjusted_efg(boxscores, games, slate, target_date=target_date)
    context = matchup_context(games, possessions, slate, target_date=target_date)
    crew = crew_features(
        games,
        possessions,
        boxscores,
        slate,
        _read_reference(officials),
        target_date=target_date,
    )
    roster = _roster(
        slate,
        boxscores=boxscores,
        spine=spine,
        availability=_read_reference(injuries),
        target_date=target_date,
    )
    sides = _side_table(slate, team_features, adjusted, roster)
    return _validate(target_date, slate, sides, context, crew)


def _slate_frame(lake: ParquetLake, target_date: date) -> pl.DataFrame:
    slate = scan_slate(lake, target_date).collect()
    if slate.is_empty():
        return slate
    columns = [
        pl.col("game_id").cast(pl.String).str.strip_chars().str.zfill(10),
        pl.col("season").cast(pl.String),
        pl.col("home_team_id").cast(pl.Int64),
        pl.col("away_team_id").cast(pl.Int64),
    ]
    if "arena" in slate.columns:
        columns.append(pl.col("arena").cast(pl.String))
    else:
        columns.append(pl.lit(None, dtype=pl.String).alias("arena"))
    frame = slate.with_columns(columns)
    keep = ["game_id", "season", "home_team_id", "away_team_id", "arena"]
    if "is_cup_game" in frame.columns:
        keep.append("is_cup_game")
    return frame.select(keep)


def _team_features(
    slate: pl.DataFrame,
    *,
    spine: pl.DataFrame,
    possessions: pl.DataFrame,
    tracking: pl.DataFrame,
    games: pl.DataFrame,
    target_date: date,
) -> pl.DataFrame:
    parts: list[pl.DataFrame] = []
    history_seasons = (
        [] if games.is_empty() else games.get_column("season").to_list()
    )
    for season in slate.get_column("season").unique().to_list():
        label = str(season)
        # A 2026-27 slate with no played games still reads the latest season
        # that is actually in the lake (2025-26, then 2024-25, then 2023-24).
        source = latest_available_season(history_seasons, label)
        ids = _team_ids(slate.filter(pl.col("season") == season))
        pace = team_pace_features(spine, season=source, target_date=target_date, team_ids=ids)
        factors = team_factor_features(
            possessions, season=source, target_date=target_date, team_ids=ids
        )
        spatial = team_spatial_features(
            possessions,
            tracking,
            games,
            season=source,
            target_date=target_date,
            team_ids=ids,
        )
        merged = (
            pace.join(factors, on="team_id", how="full", coalesce=True)
            .join(spatial, on="team_id", how="full", coalesce=True)
            .with_columns(pl.lit(label).alias("season"))
        )
        parts.append(merged)
    return pl.concat(parts, how="diagonal_relaxed")


def _roster(
    slate: pl.DataFrame,
    *,
    boxscores: pl.DataFrame,
    spine: pl.DataFrame,
    availability: pl.DataFrame | pl.LazyFrame | None,
    target_date: date,
) -> pl.DataFrame:
    parts: list[pl.DataFrame] = []
    history_seasons = (
        [] if boxscores.is_empty() or "season" not in boxscores.columns
        else boxscores.get_column("season").to_list()
    )
    for season in slate.get_column("season").unique().to_list():
        label = str(season)
        source = latest_available_season(history_seasons, label)
        matchups = slate.filter(pl.col("season") == season)
        parts.append(
            roster_features(
                boxscores,
                spine,
                matchups,
                availability,
                season=source,
                target_date=target_date,
            )
        )
    return pl.concat(parts, how="vertical")


def _side_table(
    slate: pl.DataFrame,
    team_features: pl.DataFrame,
    adjusted: pl.DataFrame,
    roster: pl.DataFrame,
) -> pl.DataFrame:
    home = slate.select(
        "game_id",
        "season",
        pl.col("home_team_id").alias("team_id"),
    )
    away = slate.select(
        "game_id",
        "season",
        pl.col("away_team_id").alias("team_id"),
    )
    base = pl.concat([home, away], how="vertical")
    hats = adjusted.select("game_id", "team_id", *_HAT_FIELDS)
    joined = (
        base.join(team_features, on=["season", "team_id"], how="left")
        .join(hats, on=["game_id", "team_id"], how="left")
        .join(roster, on=["game_id", "team_id"], how="left")
        .with_columns(
            pl.col("season_games").fill_null(0).cast(pl.Int64),
            *[pl.col(name).fill_null(0.0) for name in _ZERO_FIELDS],
        )
    )
    return joined


def _validate(
    target_date: date,
    slate: pl.DataFrame,
    sides: pl.DataFrame,
    context: pl.DataFrame,
    crew: pl.DataFrame,
) -> MatchupSlate:
    by_side = {
        (row["game_id"], int(row["team_id"])): row for row in sides.iter_rows(named=True)
    }
    by_context = {row["game_id"]: row for row in context.iter_rows(named=True)}
    by_crew = {row["game_id"]: row for row in crew.iter_rows(named=True)}
    games: dict[str, MatchupVector] = {}
    for game in slate.iter_rows(named=True):
        game_id = str(game["game_id"])
        home_row = by_side[(game_id, int(game["home_team_id"]))]
        away_row = by_side[(game_id, int(game["away_team_id"]))]
        expected, delta = expected_game_pace(home_row.get("pace_shrunk"), away_row.get("pace_shrunk"))
        matchup = MatchupVector(
            game_id=game_id,
            season=str(game["season"]),
            home_team_id=int(game["home_team_id"]),
            away_team_id=int(game["away_team_id"]),
            pace=PaceBlock(expected_pace=expected, pace_delta=delta),
            home=TeamSide(**_side_payload(home_row)),
            away=TeamSide(**_side_payload(away_row)),
            context=_context_block(by_context.get(game_id), by_crew.get(game_id)),
        )
        if len(matchup.vector) != len(FEATURE_COLUMNS):
            raise ValueError(f"vector width {len(matchup.vector)} != {len(FEATURE_COLUMNS)}")
        games[matchup.game_id] = matchup
    return MatchupSlate(target_date=target_date, feature_cutoff=target_date, games=games)


def _side_payload(row: dict[str, object]) -> dict[str, object]:
    payload: dict[str, object] = {}
    for name in TeamSide.model_fields:
        value = row.get(name)
        if name == "season_games":
            payload[name] = 0 if value is None else int(value)
        elif name in _ZERO_FIELDS:
            payload[name] = 0.0 if value is None else float(value)
        elif value is None:
            payload[name] = None
        else:
            payload[name] = float(value)
    return payload


def _context_block(
    context: dict[str, object] | None,
    crew: dict[str, object] | None,
) -> ContextBlock:
    payload: dict[str, object] = {}
    for name in _CONTEXT_FIELDS:
        payload[name] = None if context is None else context.get(name)
    for name in ("crew_foul_rate", "crew_ftr_delta", "crew_pace_delta", "crew_home_bias"):
        value = None if crew is None else crew.get(name)
        payload[name] = None if value is None else float(value)
    return ContextBlock(**payload)


def _team_ids(slate: pl.DataFrame) -> list[int]:
    home = slate.get_column("home_team_id").to_list()
    away = slate.get_column("away_team_id").to_list()
    return list(dict.fromkeys([*home, *away]))


def _read_reference(source: _Reference) -> pl.DataFrame | pl.LazyFrame | None:
    """Missing path and ``None`` both mean the reference file is absent."""
    if source is None or isinstance(source, (pl.DataFrame, pl.LazyFrame)):
        return source
    path = Path(source)
    if not path.exists():
        return None
    return pl.read_parquet(path)
