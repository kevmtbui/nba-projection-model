"""Phase 1 acceptance: team metrics across 3 seasons in under 50ms."""

from pathlib import Path

from src.ingestion.seed_synthetic import seed_synthetic_possessions
from src.storage import DuckDBStore


def test_team_metrics_query_under_50ms(tmp_path: Path) -> None:
    parquet_root = tmp_path / "parquet"
    db_path = tmp_path / "accept.duckdb"

    rows = seed_synthetic_possessions(
        seasons=("2022-23", "2023-24", "2024-25"),
        games_per_season=1230,
        possessions_per_game=200,
        parquet_root=parquet_root,
        db_path=db_path,
    )
    assert rows == 1230 * 200 * 3

    with DuckDBStore(db_path=db_path, parquet_root=parquet_root) as store:
        store.init_schema()
        metrics = store.team_metrics()
        median_ms = store.benchmark_team_metrics_ms(repeats=7)

    seasons = {row["season"] for row in metrics}
    teams = {row["team_id"] for row in metrics}
    assert seasons == {"2022-23", "2023-24", "2024-25"}
    assert len(teams) == 30
    assert all(row["possessions"] > 0 for row in metrics)
    assert all(row["offensive_rating"] is not None for row in metrics)
    assert all(row["turnover_pct"] is not None for row in metrics)
    assert median_ms < 50.0, f"median latency {median_ms:.2f}ms exceeded 50ms gate"