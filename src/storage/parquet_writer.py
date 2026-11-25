"""Season / game-date partitioned Parquet lake helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import polars as pl

from src.config import PARQUET_DIR, ensure_data_dirs
from src.schemas import GameMeta, PlayerBoxScore, PossessionEvent, TrackingPoint


class ParquetLake:
    """Write normalized entity batches into columnar partitions."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = root or PARQUET_DIR
        ensure_data_dirs()

    def _partition_path(self, entity: str, season: str, game_date: str) -> Path:
        path = self.root / entity / f"season={season}" / f"game_date={game_date}"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def write_games(self, games: Sequence[GameMeta]) -> list[Path]:
        return self._write_models("games", games, filename="games.parquet")

    def write_possessions(self, possessions: Sequence[PossessionEvent]) -> list[Path]:
        return self._write_models(
            "possessions", possessions, filename="possessions.parquet"
        )

    def write_boxscores(self, boxes: Sequence[PlayerBoxScore]) -> list[Path]:
        return self._write_models("boxscores", boxes, filename="boxscores.parquet")

    def write_tracking(self, points: Sequence[TrackingPoint]) -> list[Path]:
        return self._write_models("tracking", points, filename="tracking.parquet")

    def _write_models(
        self,
        entity: str,
        models: Sequence[GameMeta | PossessionEvent | PlayerBoxScore | TrackingPoint],
        *,
        filename: str,
    ) -> list[Path]:
        if not models:
            return []

        from src.features.io import _ENTITY_SCHEMA

        # Default inference only looks at 100 rows. A leading run of nulls
        # becomes Null, and a later string such as an arena name cannot append.
        rows = [model.model_dump() for model in models]
        frame = _align_file_schema(
            entity, pl.DataFrame(rows, schema=_ENTITY_SCHEMA[entity])
        )
        written: list[Path] = []
        for (season, game_date), group in frame.group_by(["season", "game_date"]):
            date_str = str(game_date)
            out = self._partition_path(entity, str(season), date_str) / filename
            group.drop(["season", "game_date"]).write_parquet(out)
            written.append(out)
        return written

    def glob(self, entity: str) -> Iterable[Path]:
        yield from sorted((self.root / entity).rglob("*.parquet"))


def _align_file_schema(entity: str, frame: pl.DataFrame) -> pl.DataFrame:
    """Write canonical dtypes so an all-null arena is String, not Null."""
    from src.features.io import _FILE_SCHEMA

    schema = _FILE_SCHEMA[entity]
    casts = [
        pl.col(name).cast(dtype, strict=False)
        for name, dtype in schema.items()
        if name in frame.columns and frame.schema[name] != dtype
    ]
    if not casts:
        return frame
    return frame.with_columns(casts)