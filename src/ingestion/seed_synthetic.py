"""Generate synthetic multi-season possession data for local acceptance tests."""

from __future__ import annotations

from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from src.config import DEFAULT_BACKFILL_SEASONS, PARQUET_DIR, ensure_data_dirs
from src.storage import DuckDBStore

NBA_TEAM_IDS = [
    1610612737,
    1610612738,
    1610612739,
    1610612740,
    1610612741,
    1610612742,
    1610612743,
    1610612744,
    1610612745,
    1610612746,
    1610612747,
    1610612748,
    1610612749,
    1610612750,
    1610612751,
    1610612752,
    1610612753,
    1610612754,
    1610612755,
    1610612756,
    1610612757,
    1610612758,
    1610612759,
    1610612760,
    1610612761,
    1610612762,
    1610612763,
    1610612764,
    1610612765,
    1610612766,
]


def seed_synthetic_possessions(
    *,
    seasons: tuple[str, ...] | list[str] = DEFAULT_BACKFILL_SEASONS,
    games_per_season: int = 1230,
    possessions_per_game: int = 200,
    parquet_root: Path | None = None,
    db_path: Path | None = None,
    seed: int = 42,
) -> int:
    """
    Write hive-partitioned possession Parquet approximating 3 full seasons.

    Returns the number of possession rows written.
    """
    ensure_data_dirs()
    root = parquet_root or PARQUET_DIR
    rng = np.random.default_rng(seed)
    teams = np.array(NBA_TEAM_IDS, dtype=np.int64)
    total_rows = 0

    for season_idx, season in enumerate(seasons):
        start = date(2000 + int(season[:4]) % 100, 10, 15)
        by_date: dict[date, list[pl.DataFrame]] = defaultdict(list)

        for game_i in range(games_per_season):
            home, away = rng.choice(teams, size=2, replace=False)
            game_id = f"{season_idx + 2:02d}2{game_i:06d}"
            game_date = start + timedelta(days=int(game_i % 170))
            n = possessions_per_game
            offense = np.where(rng.random(n) > 0.5, home, away).astype(np.int64)
            defense = np.where(offense == home, away, home)
            points = rng.choice([0, 2, 3], size=n, p=[0.55, 0.35, 0.10])
            turnovers = rng.choice([0, 1], size=n, p=[0.85, 0.15])
            periods = np.clip((np.arange(n) // 50) + 1, 1, 4)
            margins = rng.integers(-25, 26, size=n)
            garbage = (periods >= 4) & (np.abs(margins) > 20)

            by_date[game_date].append(
                pl.DataFrame(
                    {
                        "game_id": [game_id] * n,
                        "possession_number": list(range(1, n + 1)),
                        "period": periods.tolist(),
                        "offense_team_id": offense.tolist(),
                        "defense_team_id": defense.tolist(),
                        "start_clock": ["11:00"] * n,
                        "end_clock": ["10:40"] * n,
                        "start_score_margin": margins.tolist(),
                        "points_scored": points.tolist(),
                        "field_goal_attempts": [1] * n,
                        "field_goals_made": (points > 0).astype(int).tolist(),
                        "three_point_attempts": (points == 3).astype(int).tolist(),
                        "three_points_made": (points == 3).astype(int).tolist(),
                        "free_throw_attempts": [0] * n,
                        "free_throws_made": [0] * n,
                        "offensive_rebounds": [0] * n,
                        "turnovers": turnovers.tolist(),
                        "possession_start_type": ["JumpBall"] * n,
                        "is_garbage_time": garbage.tolist(),
                        "is_low_leverage": garbage.tolist(),
                        "win_prob_offense": [None] * n,
                    }
                )
            )
            total_rows += n

        for game_date, frames in by_date.items():
            out_dir = (
                root
                / "possessions"
                / f"season={season}"
                / f"game_date={game_date.isoformat()}"
            )
            out_dir.mkdir(parents=True, exist_ok=True)
            pl.concat(frames).write_parquet(out_dir / "possessions.parquet")

    store = DuckDBStore(db_path=db_path, parquet_root=root)
    try:
        store.init_schema()
    finally:
        store.close()
    return total_rows


if __name__ == "__main__":
    n = seed_synthetic_possessions()
    print(f"seeded_rows={n}")