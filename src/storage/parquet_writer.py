"""Season / game-date partitioned Parquet lake helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import polars as pl

from src.config import PARQUET_DIR, ensure_data_dirs
from src.schemas import GameMeta, PlayerBoxScore, PossessionEvent, TrackingPoint

# One file per game. A shared name in the date partition is replaced on the
# next write, so a slate of 8–12 games used to keep only the last one.
_PER_GAME_ENTITIES = frozenset({"boxscores", "possessions", "tracking"})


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
        """Schedule batches stay one ``games.parquet`` per season and date."""
        return self._write_models("games", games, filename="games.parquet")

    def write_possessions(self, possessions: Sequence[PossessionEvent]) -> list[Path]:
        return self._write_models("possessions", possessions)

    def write_boxscores(self, boxes: Sequence[PlayerBoxScore]) -> list[Path]:
        return self._write_models("boxscores", boxes)

    def write_tracking(self, points: Sequence[TrackingPoint]) -> list[Path]:
        return self._write_models("tracking", points)

    def _write_models(
        self,
        entity: str,
        models: Sequence[GameMeta | PossessionEvent | PlayerBoxScore | TrackingPoint],
        *,
        filename: str | None = None,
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
        if entity in _PER_GAME_ENTITIES:
            return self._write_game_files(entity, frame)
        written: list[Path] = []
        for (season, game_date), group in frame.group_by(["season", "game_date"]):
            date_str = str(game_date)
            out = self._partition_path(entity, str(season), date_str) / (
                filename or f"{entity}.parquet"
            )
            group.drop(["season", "game_date"]).write_parquet(out)
            written.append(out)
        return written

    def _write_game_files(self, entity: str, frame: pl.DataFrame) -> list[Path]:
        """One ``<game_id>.parquet`` inside each season / game_date partition."""
        written: list[Path] = []
        cleared: set[Path] = set()
        for (season, game_date, game_id), group in frame.group_by(
            ["season", "game_date", "game_id"]
        ):
            partition = self._partition_path(entity, str(season), str(game_date))
            if partition not in cleared:
                _remove_shared_partition_file(partition, entity)
                cleared.add(partition)
            out = partition / f"{game_id}.parquet"
            group.drop(["season", "game_date"]).write_parquet(out)
            written.append(out)
        return written

    def glob(self, entity: str) -> Iterable[Path]:
        yield from sorted((self.root / entity).rglob("*.parquet"))

    def scan(self, entity: str) -> pl.LazyFrame:
        """Scan every date partition, including ones written before a column existed.

        ``missing_columns="insert"`` fills a column such as ``is_cup_game`` with
        null on older files. ``extra_columns="ignore"`` drops a column that only
        some later partitions carry. Known lake entities also use the canonical
        file schema, so a Null arena still unions with a String arena.
        """
        from src.features.config import LAKE_ENTITIES
        from src.features.io import scan_entity

        if entity in LAKE_ENTITIES:
            return scan_entity(self, entity)
        paths = [str(path) for path in self.glob(entity)]
        if not paths:
            return pl.LazyFrame()
        return pl.scan_parquet(
            paths,
            hive_partitioning=True,
            missing_columns="insert",
            extra_columns="ignore",
            cache=False,
            glob=False,
        )

    def read(self, entity: str) -> pl.DataFrame:
        """Collect :meth:`scan`."""
        return self.scan(entity).collect()


def _remove_shared_partition_file(partition: Path, entity: str) -> None:
    """Drop the old one-file-per-date object so it is not scanned beside game files."""
    shared = partition / f"{entity}.parquet"
    if shared.is_file():
        shared.unlink()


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