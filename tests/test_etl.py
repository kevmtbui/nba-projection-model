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


class SameDateClient(FakeClient):
    def __init__(self) -> None:
        self.fetched: list[str] = []

    async def list_season_games(self, season: str, season_type: str = "Regular Season"):
        return [
            GameMeta(
                game_id=game_id,
                season=season,
                season_type="Regular Season",
                game_date=date(2026, 10, 20),
                home_team_id=1610612747,
                away_team_id=1610612744,
                status="Final",
            )
            for game_id in ("0022600001", "0022600002")
        ]

    async def fetch_possessions(self, game: GameMeta):
        self.fetched.append(game.game_id)
        return await super().fetch_possessions(game)

    async def fetch_player_boxscores(self, game: GameMeta):
        self.fetched.append(game.game_id)
        return await super().fetch_player_boxscores(game)


@pytest.mark.asyncio
async def test_backfill_skips_a_game_file_and_still_fetches_the_rest_of_the_date(
    tmp_path: Path,
) -> None:
    root = tmp_path / "parquet"
    lake = ParquetLake(root=root)
    day = root / "possessions" / "season=2026-27" / "game_date=2026-10-20"
    day.mkdir(parents=True)
    # The date directory exists, and the old shared file holds one game.
    # That must not hide the other game on the slate.
    pl.DataFrame({"game_id": ["0022600001"]}).write_parquet(day / "possessions.parquet")
    (root / "boxscores" / "season=2026-27" / "game_date=2026-10-20").mkdir(parents=True)

    store = DuckDBStore(db_path=tmp_path / "t.duckdb", parquet_root=root)
    client = SameDateClient()
    pipeline = IngestionPipeline(client=client, lake=lake, store=store)
    await pipeline.backfill_seasons(["2026-27"])
    store.close()

    assert sorted(client.fetched) == ["0022600001", "0022600001", "0022600002", "0022600002"]
    boxes = pl.read_parquet(list(lake.glob("boxscores")))
    possessions = pl.read_parquet(list(lake.glob("possessions")))
    assert boxes.get_column("game_id").n_unique() == 2
    assert possessions.get_column("game_id").n_unique() == 2

    again = SameDateClient()
    store = DuckDBStore(db_path=tmp_path / "t2.duckdb", parquet_root=root)
    pipeline = IngestionPipeline(client=again, lake=lake, store=store)
    await pipeline.backfill_seasons(["2026-27"])
    store.close()
    assert again.fetched == []