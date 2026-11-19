"""DuckDB catalog over the Parquet lakehouse."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb

from src.config import DUCKDB_PATH, PARQUET_DIR, ensure_data_dirs


TEAM_METRICS_SQL = """
WITH filtered AS (
    SELECT
        season,
        offense_team_id AS team_id,
        points_scored,
        turnovers,
        is_garbage_time,
        is_low_leverage
    FROM possessions
    WHERE NOT is_garbage_time
      AND NOT is_low_leverage
),
agg AS (
    SELECT
        season,
        team_id,
        COUNT(*)::DOUBLE AS possessions,
        SUM(points_scored)::DOUBLE AS points,
        SUM(turnovers)::DOUBLE AS turnovers
    FROM filtered
    GROUP BY 1, 2
)
SELECT
    season,
    team_id,
    possessions,
    points,
    turnovers,
    (points / NULLIF(possessions, 0.0)) * 100.0 AS offensive_rating,
    (turnovers / NULLIF(possessions, 0.0)) * 100.0 AS turnover_pct
FROM agg
ORDER BY season, team_id
"""


class DuckDBStore:
    """Thin wrapper that registers hive-partitioned Parquet + analytic tables."""

    def __init__(self, db_path: Path | None = None, parquet_root: Path | None = None) -> None:
        ensure_data_dirs()
        self.db_path = db_path or DUCKDB_PATH
        self.parquet_root = parquet_root or PARQUET_DIR
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect(str(self.db_path))

    def close(self) -> None:
        self.con.close()

    def __enter__(self) -> DuckDBStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def init_schema(self, *, materialize_possessions: bool = True) -> None:
        """Register lake views and optionally materialize possessions for fast SQL."""
        for entity in ("games", "boxscores", "tracking"):
            self._register_parquet_relation(entity, relation_type="view")

        # Possessions power the Phase 1 acceptance query; keep a native table copy.
        if materialize_possessions:
            self.materialize_possessions()
        else:
            self._register_parquet_relation("possessions", relation_type="view")

    def materialize_possessions(self) -> int:
        """Load partitioned possession Parquet into a native DuckDB table."""
        entity_dir = self.parquet_root / "possessions"
        files = list(entity_dir.rglob("*.parquet"))
        self._drop_relation("possessions")
        if not files:
            self.con.execute(
                """
                CREATE TABLE possessions AS
                SELECT
                    NULL::VARCHAR AS game_id,
                    NULL::VARCHAR AS season,
                    NULL::DATE AS game_date,
                    NULL::BIGINT AS possession_number,
                    NULL::INTEGER AS period,
                    NULL::BIGINT AS offense_team_id,
                    NULL::BIGINT AS defense_team_id,
                    NULL::VARCHAR AS start_clock,
                    NULL::VARCHAR AS end_clock,
                    NULL::INTEGER AS start_score_margin,
                    NULL::INTEGER AS points_scored,
                    NULL::INTEGER AS turnovers,
                    NULL::BOOLEAN AS is_garbage_time,
                    NULL::BOOLEAN AS is_low_leverage
                WHERE FALSE
                """
            )
            return 0

        pattern = str(entity_dir / "**" / "*.parquet").replace("\\", "/")
        self.con.execute(
            f"""
            CREATE TABLE possessions AS
            SELECT *
            FROM read_parquet('{pattern}', hive_partitioning=true, union_by_name=true)
            """
        )
        count = self.con.execute("SELECT COUNT(*) FROM possessions").fetchone()[0]
        return int(count)

    def _drop_relation(self, name: str) -> None:
        """Drop a table or view of the given name if either exists."""
        row = self.con.execute(
            """
            SELECT table_type
            FROM information_schema.tables
            WHERE table_schema = 'main' AND table_name = ?
            """,
            [name],
        ).fetchone()
        if not row:
            return
        kind = row[0]
        if kind == "VIEW":
            self.con.execute(f"DROP VIEW IF EXISTS {name}")
        else:
            self.con.execute(f"DROP TABLE IF EXISTS {name}")

    def _register_parquet_relation(self, entity: str, *, relation_type: str) -> None:
        entity_dir = self.parquet_root / entity
        files = list(entity_dir.rglob("*.parquet"))
        self._drop_relation(entity)
        if not files:
            self.con.execute(
                f"""
                CREATE VIEW {entity} AS
                SELECT * FROM (
                    SELECT
                        NULL::VARCHAR AS season,
                        NULL::DATE AS game_date
                    WHERE FALSE
                )
                """
            )
            return

        pattern = str(entity_dir / "**" / "*.parquet").replace("\\", "/")
        ddl = "CREATE VIEW" if relation_type == "view" else "CREATE TABLE"
        connector = "AS" if relation_type == "view" else "AS"
        self.con.execute(
            f"""
            {ddl} {entity} {connector}
            SELECT *
            FROM read_parquet('{pattern}', hive_partitioning=true, union_by_name=true)
            """
        )

    def execute(self, sql: str, params: list[Any] | None = None) -> duckdb.DuckDBPyConnection:
        return self.con.execute(sql, params or [])

    def team_metrics(self) -> list[dict[str, Any]]:
        """Return possession / ORtg / TOV% aggregates used by the Phase 1 test."""
        relation = self.con.execute(TEAM_METRICS_SQL)
        columns = [col[0] for col in relation.description]
        return [dict(zip(columns, row)) for row in relation.fetchall()]

    def benchmark_team_metrics_ms(self, repeats: int = 5) -> float:
        """Return median wall time (ms) for the acceptance aggregation."""
        import time

        # Warm caches once.
        self.con.execute(TEAM_METRICS_SQL).fetchall()
        samples: list[float] = []
        for _ in range(repeats):
            start = time.perf_counter()
            self.con.execute(TEAM_METRICS_SQL).fetchall()
            samples.append((time.perf_counter() - start) * 1000.0)
        samples.sort()
        return samples[len(samples) // 2]