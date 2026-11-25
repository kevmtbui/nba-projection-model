"""All-null partitions must scan beside populated ones."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import polars as pl

from src.features import build_matchup_vectors
from src.features.io import scan_slate
from src.schemas import GameMeta
from src.storage import ParquetLake

OLD = date(2023, 11, 1)
TIP = date(2026, 11, 25)
HOME = 1610612743
AWAY = 1610612747


def test_null_arena_partition_unions_with_a_string_arena(tmp_path: Path) -> None:
    root = tmp_path / "parquet"
    _write_games(
        root,
        season="2023-24",
        game_date=OLD,
        game_id="0022300001",
        arena=None,
    )
    _write_games(
        root,
        season="2026-27",
        game_date=TIP,
        game_id="0022600001",
        arena="Ball Arena",
    )
    old_file = root / "games" / "season=2023-24" / "game_date=2023-11-01" / "games.parquet"
    new_file = root / "games" / "season=2026-27" / "game_date=2026-11-25" / "games.parquet"
    assert pl.read_parquet(old_file).schema["arena"] == pl.Null
    assert pl.read_parquet(new_file).schema["arena"] == pl.String

    lake = ParquetLake(root=root)
    current = scan_slate(lake, TIP).collect()
    previous = scan_slate(lake, OLD).collect()
    assert current.get_column("arena").to_list() == ["Ball Arena"]
    assert previous.get_column("arena").to_list() == [None]

    slate = build_matchup_vectors(TIP, lake=lake)
    assert set(slate.games) == {"0022600001"}
    assert slate.games["0022600001"].season == "2026-27"


def test_arena_string_past_the_inference_window_writes(tmp_path: Path) -> None:
    games = [
        GameMeta(
            game_id=f"{index + 1:010d}",
            season="2023-24",
            game_date=date(2023, 10, 24),
            home_team_id=HOME,
            away_team_id=AWAY,
            arena="Xfinity Mobile Arena" if index == 101 else None,
        )
        for index in range(105)
    ]
    assert [game.arena for game in games[:101]] == [None] * 101
    assert games[101].arena == "Xfinity Mobile Arena"

    lake = ParquetLake(root=tmp_path / "parquet")
    written = lake.write_games(games)
    frame = pl.read_parquet(written)
    assert frame.schema["arena"] == pl.String
    assert frame.get_column("arena").drop_nulls().to_list() == ["Xfinity Mobile Arena"]


def _write_games(
    root: Path,
    *,
    season: str,
    game_date: date,
    game_id: str,
    arena: str | None,
) -> None:
    path = root / "games" / f"season={season}" / f"game_date={game_date.isoformat()}"
    path.mkdir(parents=True, exist_ok=True)
    frame = pl.DataFrame(
        {
            "game_id": [game_id],
            "season_type": ["Regular Season"],
            "home_team_id": [HOME],
            "away_team_id": [AWAY],
            "home_team_tricode": ["DEN" if arena else None],
            "away_team_tricode": ["LAL" if arena else None],
            "home_score": [110 if arena else None],
            "away_score": [105 if arena else None],
            "status": ["Final" if arena else None],
            "arena": [arena],
            "ingested_at": [datetime(2026, 11, 25, 12, 0, 0) if arena else None],
        }
    )
    if arena is None:
        frame = frame.with_columns(
            pl.col("arena").cast(pl.Null),
            pl.col("home_team_tricode").cast(pl.Null),
            pl.col("away_team_tricode").cast(pl.Null),
            pl.col("home_score").cast(pl.Null),
            pl.col("away_score").cast(pl.Null),
            pl.col("status").cast(pl.Null),
            pl.col("ingested_at").cast(pl.Null),
        )
    frame.write_parquet(path / "games.parquet")
