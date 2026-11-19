"""Storage layer tests for Parquet partitions and DuckDB views."""

from datetime import date
from pathlib import Path

from src.schemas import GameMeta, PossessionEvent
from src.storage import DuckDBStore, ParquetLake


def test_parquet_and_duckdb_roundtrip(tmp_path: Path) -> None:
    parquet_root = tmp_path / "parquet"
    db_path = tmp_path / "test.duckdb"
    lake = ParquetLake(root=parquet_root)

    game = GameMeta(
        game_id="0022200001",
        season="2022-23",
        game_date=date(2022, 10, 18),
        home_team_id=1610612747,
        away_team_id=1610612744,
        home_score=110,
        away_score=105,
    )
    possession = PossessionEvent(
        game_id="0022200001",
        season="2022-23",
        game_date=date(2022, 10, 18),
        possession_number=1,
        period=1,
        offense_team_id=1610612747,
        defense_team_id=1610612744,
        start_clock="12:00",
        end_clock="11:20",
        start_score_margin=0,
        points_scored=2,
        field_goal_attempts=1,
        field_goals_made=1,
    )

    lake.write_games([game])
    lake.write_possessions([possession])

    with DuckDBStore(db_path=db_path, parquet_root=parquet_root) as store:
        store.init_schema()
        games = store.execute("SELECT game_id, home_score FROM games").fetchall()
        metrics = store.team_metrics()

    assert games[0][0] == "0022200001"
    assert metrics[0]["possessions"] == 1.0
    assert metrics[0]["offensive_rating"] == 200.0