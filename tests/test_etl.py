"""ETL pipeline tests using a fake client."""

from datetime import date
from pathlib import Path

import polars as pl
import pytest

from src.ingestion.etl import IngestionPipeline
from src.schemas import GameMeta, PlayerBoxScore, PossessionEvent
from src.storage import DuckDBStore, ParquetLake


class FakeClient:
    async def list_season_games(self, season: str, season_type: str = "Regular Season"):
        return [
            GameMeta(
                game_id="0022200001",
                season=season,
                season_type="Regular Season",
                game_date=date(2022, 10, 18),
                home_team_id=1610612747,
                away_team_id=1610612744,
            )
        ]

    async def fetch_possessions(self, game: GameMeta):
        return [
            PossessionEvent(
                game_id=game.game_id,
                season=game.season,
                game_date=game.game_date,
                possession_number=1,
                period=1,
                offense_team_id=game.home_team_id,
                defense_team_id=game.away_team_id,
                start_clock="12:00",
                end_clock="11:30",
                start_score_margin=0,
                points_scored=2,
                field_goal_attempts=1,
                field_goals_made=1,
            )
        ]

    async def fetch_player_boxscores(self, game: GameMeta):
        return [
            PlayerBoxScore(
                game_id=game.game_id,
                season=game.season,
                game_date=game.game_date,
                team_id=game.home_team_id,
                player_id=2544,
                player_name="LeBron James",
                points=20,
            )
        ]


class ScheduleClient(FakeClient):
    def __init__(self) -> None:
        self.detail_ids: list[str] = []

    async def list_season_games(self, season: str, season_type: str = "Regular Season"):
        played = await super().list_season_games(season, season_type=season_type)
        played.append(
            GameMeta(
                game_id="0022200999",
                season=season,
                season_type="Regular Season",
                game_date=date(2022, 10, 20),
                home_team_id=1610612738,
                away_team_id=1610612755,
                status="Scheduled",
            )
        )
        return played

    async def fetch_possessions(self, game: GameMeta):
        self.detail_ids.append(game.game_id)
        return await super().fetch_possessions(game)

    async def fetch_player_boxscores(self, game: GameMeta):
        self.detail_ids.append(game.game_id)
        return await super().fetch_player_boxscores(game)


@pytest.mark.asyncio
async def test_pipeline_writes_partitions(tmp_path: Path) -> None:
    lake = ParquetLake(root=tmp_path / "parquet")
    store = DuckDBStore(db_path=tmp_path / "t.duckdb", parquet_root=tmp_path / "parquet")
    pipeline = IngestionPipeline(client=FakeClient(), lake=lake, store=store)
    stats = await pipeline.backfill_seasons(["2022-23"])
    store.close()

    assert stats.games_written == 1
    assert stats.possessions_written == 1
    assert stats.boxscores_written == 1
    assert list((tmp_path / "parquet" / "possessions").rglob("*.parquet"))


@pytest.mark.asyncio
async def test_scheduled_games_are_stored_without_a_detail_fetch(tmp_path: Path) -> None:
    lake = ParquetLake(root=tmp_path / "parquet")
    store = DuckDBStore(db_path=tmp_path / "t.duckdb", parquet_root=tmp_path / "parquet")
    client = ScheduleClient()
    pipeline = IngestionPipeline(client=client, lake=lake, store=store)
    stats = await pipeline.backfill_seasons(["2022-23"])
    store.close()

    assert stats.games_seen == 2
    assert stats.games_written == 1
    assert client.detail_ids == ["0022200001", "0022200001"]
    stored = pl.read_parquet(list(lake.glob("games")))
    assert set(stored.get_column("game_id").to_list()) == {"0022200001", "0022200999"}