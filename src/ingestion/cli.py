"""CLI entrypoints for Phase 1 lakehouse operations."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys

from src.config import DEFAULT_BACKFILL_SEASONS, ensure_data_dirs
from src.ingestion.etl import run_backfill
from src.storage import DuckDBStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nba-ingest",
        description="Phase 1 NBA ingestion and lakehouse utilities",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init-db", help="Create data directories and DuckDB views")

    backfill = sub.add_parser("backfill", help="Backfill seasons into Parquet")
    backfill.add_argument(
        "--seasons",
        default=",".join(DEFAULT_BACKFILL_SEASONS),
        help="Comma-separated seasons (e.g. 2022-23,2023-24)",
    )
    backfill.add_argument(
        "--max-games",
        type=int,
        default=None,
        help="Optional cap per season (useful for smoke tests)",
    )
    backfill.add_argument(
        "--concurrency",
        type=int,
        default=2,
        help="Max concurrent game detail fetches",
    )

    verify = sub.add_parser(
        "verify-latency",
        help="Run the Phase 1 team-metrics acceptance query",
    )
    verify.add_argument(
        "--threshold-ms",
        type=float,
        default=50.0,
        help="Maximum allowed median query latency",
    )

    seed = sub.add_parser(
        "seed-synthetic",
        help="Seed synthetic 3-season possession data for offline acceptance tests",
    )
    seed.add_argument("--games-per-season", type=int, default=1230)
    seed.add_argument("--possessions-per-game", type=int, default=200)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = build_parser().parse_args(argv)

    if args.command == "init-db":
        ensure_data_dirs()
        with DuckDBStore() as store:
            store.init_schema()
        print("Initialized data directories and DuckDB views.")
        return 0

    if args.command == "backfill":
        seasons = tuple(s.strip() for s in args.seasons.split(",") if s.strip())
        stats = asyncio.run(
            run_backfill(
                seasons,
                max_games=args.max_games,
                concurrency=args.concurrency,
            )
        )
        print(
            f"Backfill complete: seasons={stats.seasons} "
            f"games_seen={stats.games_seen} games_written={stats.games_written} "
            f"possessions={stats.possessions_written} "
            f"boxscores={stats.boxscores_written} failures={len(stats.failures)}"
        )
        for failure in stats.failures[:20]:
            print(f"  ! {failure}")
        return 1 if stats.failures and stats.games_written == 0 else 0

    if args.command == "seed-synthetic":
        from src.ingestion.seed_synthetic import seed_synthetic_possessions

        rows = seed_synthetic_possessions(
            games_per_season=args.games_per_season,
            possessions_per_game=args.possessions_per_game,
        )
        print(f"seeded_rows={rows}")
        return 0

    if args.command == "verify-latency":
        with DuckDBStore() as store:
            store.init_schema()
            metrics = store.team_metrics()
            median_ms = store.benchmark_team_metrics_ms()
        print(f"teams_rows={len(metrics)} median_ms={median_ms:.2f}")
        if not metrics:
            print("No possession rows available. Run backfill or seed fixtures first.")
            return 1
        if median_ms > args.threshold_ms:
            print(
                f"FAILED latency gate: {median_ms:.2f}ms > {args.threshold_ms:.2f}ms"
            )
            return 1
        print(f"PASSED latency gate (<= {args.threshold_ms:.2f}ms)")
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())