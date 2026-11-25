"""Active team rosters for a slate the lake has not played yet.

``CommonTeamRoster`` responses are cached under ``data/raw_cache/rosters`` so
a later slate does not refetch the same team. A timeout or an empty season
falls back to the previous season's roster, then to no rows for that team.
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import polars as pl

from src.config import RAW_CACHE_DIR, ensure_data_dirs
from src.features.pace import previous_season

logger = logging.getLogger(__name__)

ROSTER_COLUMNS = ("team_id", "player_id", "player_name", "position", "season")

_SCHEMA: dict[str, pl.DataType] = {
    "team_id": pl.Int64,
    "player_id": pl.Int64,
    "player_name": pl.String,
    "position": pl.String,
    "season": pl.String,
}


def load_rosters(
    team_ids: list[int] | tuple[int, ...],
    season: str,
    *,
    cache_dir: Path | None = None,
) -> pl.DataFrame | None:
    """One row per active player. Missing teams are omitted, not fatal."""
    unique = list(dict.fromkeys(int(team_id) for team_id in team_ids if int(team_id) > 0))
    if not unique:
        return None
    root = cache_dir or (RAW_CACHE_DIR / "rosters")
    root.mkdir(parents=True, exist_ok=True)
    frames: list[pl.DataFrame] = []
    for team_id in unique:
        cached = _read_cache(root, team_id, season)
        if cached is not None:
            frames.append(cached)
            continue
        fetched = _fetch_team(team_id, season)
        if fetched is None or fetched.is_empty():
            continue
        _write_cache(root, team_id, season, fetched)
        frames.append(fetched)
    if not frames:
        return None
    return pl.concat(frames, how="vertical").unique(
        subset=["team_id", "player_id"],
        maintain_order=True,
    )


def _fetch_team(team_id: int, season: str) -> pl.DataFrame | None:
    frame = _fetch_season(team_id, season)
    if frame is not None and not frame.is_empty():
        return frame
    earlier = previous_season(season)
    if earlier is None:
        return frame
    logger.info("Roster %s %s empty; trying %s", team_id, season, earlier)
    fallback = _fetch_season(team_id, earlier)
    if fallback is None or fallback.is_empty():
        return frame
    return fallback.with_columns(pl.lit(season).alias("season"))


def _fetch_season(team_id: int, season: str) -> pl.DataFrame | None:
    try:
        from nba_api.stats.endpoints import commonteamroster

        ensure_data_dirs()
        roster = commonteamroster.CommonTeamRoster(
            team_id=team_id,
            season=season,
            timeout=30,
        )
        rows = roster.common_team_roster.get_data_frame().to_dict(orient="records")
    except Exception as exc:  # noqa: BLE001 - one team must not sink the slate
        logger.warning("Roster fetch failed for %s %s: %s", team_id, season, exc)
        return None
    parsed = _rows_from_roster(rows, team_id=team_id, season=season)
    if not parsed:
        return pl.DataFrame(schema=_SCHEMA)
    return pl.DataFrame(parsed, schema=_SCHEMA)


def _rows_from_roster(
    rows: list[dict[str, object]],
    *,
    team_id: int,
    season: str,
) -> list[dict[str, object]]:
    parsed: list[dict[str, object]] = []
    for row in rows:
        player_id = _clean_int(row.get("PLAYER_ID", row.get("player_id")))
        if player_id is None or player_id <= 0:
            continue
        name = str(row.get("PLAYER") or row.get("player_name") or player_id).strip()
        position = row.get("POSITION") or row.get("position")
        parsed.append(
            {
                "team_id": team_id,
                "player_id": player_id,
                "player_name": name or str(player_id),
                "position": None if position is None else str(position),
                "season": season,
            }
        )
    return parsed


def _cache_path(root: Path, team_id: int, season: str) -> Path:
    return root / f"{team_id}_{season}.parquet"


def _read_cache(root: Path, team_id: int, season: str) -> pl.DataFrame | None:
    path = _cache_path(root, team_id, season)
    if not path.exists():
        return None
    frame = pl.read_parquet(path)
    if frame.is_empty():
        return None
    return frame.select([name for name in ROSTER_COLUMNS if name in frame.columns])


def _write_cache(root: Path, team_id: int, season: str, frame: pl.DataFrame) -> None:
    path = _cache_path(root, team_id, season)
    frame.with_columns(pl.lit(datetime.now()).alias("cached_at")).write_parquet(path)


def _clean_int(value: object) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = int(float(str(value)))
    except (TypeError, ValueError):
        return None
    return number
