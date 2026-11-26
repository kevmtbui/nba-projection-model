"""ETL orchestration for season backfills into the Parquet lakehouse."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from pathlib import Path

from src.config import DEFAULT_BACKFILL_SEASONS, ensure_data_dirs
from src.ingestion.clients import NbaDataClient
from src.schemas import GameMeta
from src.storage import DuckDBStore, ParquetLake

logger = logging.getLogger(__name__)


@dataclass
class BackfillStats:
    seasons: list[str] = field(default_factory=list)
    games_seen: int = 0
    games_written: int = 0
    possessions_written: int = 0
    boxscores_written: int = 0
    failures: list[str] = field(default_factory=list)


class IngestionPipeline:
    """Pull schedule + game detail feeds and persist normalized Parquet."""

    def __init__(
        self,
        *,
        client: NbaDataClient | None = None,
        lake: ParquetLake | None = None,
        store: DuckDBStore | None = None,
        concurrency: int = 2,
    ) -> None:
        ensure_data_dirs()
        self.client = client or NbaDataClient()
        self.lake = lake or ParquetLake()
        self.store = store or DuckDBStore()
        self.concurrency = max(1, concurrency)

    async def backfill_seasons(
        self,
        seasons: tuple[str, ...] | list[str] = DEFAULT_BACKFILL_SEASONS,
        *,
        season_type: str = "Regular Season",
        max_games: int | None = None,
        refresh_views: bool = True,
    ) -> BackfillStats:
        stats = BackfillStats(seasons=list(seasons))
        sem = asyncio.Semaphore(self.concurrency)

        for season in seasons:
            logger.info("Loading schedule for %s (%s)", season, season_type)
            games = await self.client.list_season_games(season, season_type=season_type)
            if max_games is not None:
                games = games[:max_games]
            stats.games_seen += len(games)
            self.lake.write_games(games)

            async def _one(game: GameMeta) -> None:
                async with sem:
                    if _is_scheduled(game):
                        logger.info(
                            "Scheduled %s stays on the games partition",
                            game.game_id,
                        )
                        return
                    if _already_ingested(self.lake, game):
                        logger.info("Already ingested %s", game.game_id)
                        return
                    possessions: list = []
                    boxes: list = []
                    try:
                        # Sequential on purpose: both paths share pbpstats Game loading
                        # and data.nba rate limits; parallel doubles pressure.
                        possessions = await self.client.fetch_possessions(game)
                        boxes = await self.client.fetch_player_boxscores(game)
                        if possessions:
                            self.lake.write_possessions(possessions)
                            stats.possessions_written += len(possessions)
                        if boxes:
                            self.lake.write_boxscores(boxes)
                            stats.boxscores_written += len(boxes)
                        if possessions or boxes:
                            stats.games_written += 1
                        logger.info(
                            "Ingested %s (%s possessions, %s box rows)",
                            game.game_id,
                            len(possessions),
                            len(boxes),
                        )
                    except Exception as exc:  # noqa: BLE001 - collect and continue
                        msg = f"{game.game_id}: {exc}"
                        stats.failures.append(msg)
                        logger.exception("Failed ingesting %s", game.game_id)

            await asyncio.gather(*[_one(game) for game in games])

        if refresh_views:
            self.store.init_schema()
        return stats


def _is_scheduled(game: GameMeta) -> bool:
    """Unplayed schedule rows are stored on ``games`` and not fetched again."""
    status = (game.status or "").strip().lower()
    if not status or "final" in status:
        return False
    return True


def _already_ingested(lake: ParquetLake, game: GameMeta) -> bool:
    """True when this game's detail files are on disk.

    A ``game_date`` directory, or a shared ``possessions.parquet`` left by an
    older write, is not enough. Those partitions held one game and used to
    hide the rest of the slate.
    """
    return all(_detail_file(lake, entity, game).is_file() for entity in ("possessions", "boxscores"))


def _detail_file(lake: ParquetLake, entity: str, game: GameMeta) -> Path:
    return (
        lake.root
        / entity
        / f"season={game.season}"
        / f"game_date={game.game_date.isoformat()}"
        / f"{game.game_id}.parquet"
    )


async def run_backfill(
    seasons: tuple[str, ...] | list[str] = DEFAULT_BACKFILL_SEASONS,
    *,
    max_games: int | None = None,
    concurrency: int = 2,
) -> BackfillStats:
    pipeline = IngestionPipeline(concurrency=concurrency)
    try:
        return await pipeline.backfill_seasons(seasons, max_games=max_games)
    finally:
        pipeline.store.close()