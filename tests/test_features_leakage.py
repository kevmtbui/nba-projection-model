"""Slice 1: slate-date rows cannot enter history, and null pace validates."""

from __future__ import annotations

import math
from datetime import date, datetime
from pathlib import Path

import polars as pl

from src.features import (
    FEATURE_COLUMNS,
    MatchupSlate,
    MatchupVector,
    assign_generic_guards,
    ridge_season_window,
    scan_history,
    scan_slate,
)
from src.features.io import scan_entity
from src.features.schema import (
    GAME_FEATURE_COLUMNS,
    SIDE_FEATURE_COLUMNS,
    ContextBlock,
    PaceBlock,
    TeamSide,
)
from src.schemas import GameMeta, PossessionEvent
from src.storage import ParquetLake

PRIOR = date(2024, 1, 15)
SLATE = date(2024, 1, 16)
HOME = 1610612747
AWAY = 1610612744


def _game(
    game_id: str,
    game_date: date,
    season: str,
    *,
    season_type: str = "Regular Season",
    home_score: int = 100,
) -> GameMeta:
    return GameMeta(
        game_id=game_id,
        season=season,
        season_type=season_type,
        game_date=game_date,
        home_team_id=HOME,
        away_team_id=AWAY,
        home_score=home_score,
        away_score=90,
        arena="Crypto.com Arena",
        ingested_at=datetime(2024, 1, 16, 3, 0, 0),
    )


def _possession(game_id: str, game_date: date, season: str, points: int) -> PossessionEvent:
    return PossessionEvent(
        game_id=game_id,
        season=season,
        game_date=game_date,
        possession_number=1,
        period=1,
        offense_team_id=HOME,
        defense_team_id=AWAY,
        start_clock="12:00",
        end_clock="11:40",
        start_score_margin=0,
        points_scored=points,
        field_goal_attempts=1,
        field_goals_made=1 if points else 0,
    )


def _write_pair(lake: ParquetLake, game: GameMeta, points: int) -> None:
    lake.write_games([game])
    lake.write_possessions(
        [_possession(game.game_id, game.game_date, game.season, points)]
    )


def test_slate_mutation_does_not_change_history(tmp_path: Path) -> None:
    lake = ParquetLake(root=tmp_path / "parquet")
    _write_pair(lake, _game("0022300001", PRIOR, "2023-24", home_score=110), points=2)
    _write_pair(lake, _game("0022300002", SLATE, "2023-24", home_score=80), points=3)

    before = scan_history(lake, "possessions", SLATE).collect()
    games_before = scan_history(lake, "games", SLATE).collect()

    assert before["game_date"].max() < SLATE
    assert set(before["game_id"].to_list()) == {"0022300001"}
    assert before["points_scored"].sum() == 2
    assert "home_score" not in games_before.columns
    assert "away_score" not in games_before.columns
    assert "ingested_at" not in games_before.columns

    slate = scan_slate(lake, SLATE).collect()
    assert slate["game_id"].to_list() == ["0022300002"]
    assert "home_score" not in slate.columns

    _write_pair(lake, _game("0022300002", SLATE, "2023-24", home_score=140), points=99)

    after = scan_history(lake, "possessions", SLATE).collect()
    games_after = scan_history(lake, "games", SLATE).collect()
    mutated = (
        scan_entity(lake, "possessions")
        .filter(pl.col("game_date") == SLATE)
        .collect()
    )

    assert mutated["points_scored"].sum() == 99
    assert after.sort("game_id").equals(before.sort("game_id"))
    assert games_after.sort("game_id").equals(games_before.sort("game_id"))


def test_opening_night_null_pace_validates() -> None:
    matchup = MatchupVector(
        game_id="22400001",
        season="2024-25",
        home_team_id=HOME,
        away_team_id=AWAY,
    )
    slate = MatchupSlate(
        target_date=date(2024, 10, 22),
        feature_cutoff=date(2024, 10, 22),
        games={matchup.game_id: matchup},
    )

    assert matchup.game_id == "0022400001"
    assert matchup.pace.expected_pace is None
    assert matchup.pace.pace_delta is None
    assert len(matchup.vector) == len(FEATURE_COLUMNS) == 91
    assert math.isnan(matchup.vector[FEATURE_COLUMNS.index("expected_pace")])
    assert math.isnan(matchup.vector[FEATURE_COLUMNS.index("pace_delta")])
    assert matchup.vector[FEATURE_COLUMNS.index("home_usage_lost")] == 0.0
    assert matchup.vector[FEATURE_COLUMNS.index("away_pm100_removed")] == 0.0
    assert set(slate.games) == {"0022400001"}
    assert set(PaceBlock.model_fields) == {"expected_pace", "pace_delta"}
    assert set(TeamSide.model_fields) == set(SIDE_FEATURE_COLUMNS)
    assert set(ContextBlock.model_fields) == set(GAME_FEATURE_COLUMNS[2:])


def test_ridge_window_uses_seasons_with_games_before_tip(tmp_path: Path) -> None:
    lake = ParquetLake(root=tmp_path / "parquet")
    _write_pair(lake, _game("0022200001", date(2023, 2, 1), "2022-23"), points=2)
    _write_pair(lake, _game("0022300100", date(2024, 2, 1), "2023-24"), points=2)
    _write_pair(
        lake,
        _game("0012400001", date(2024, 10, 10), "2024-25", season_type="Pre Season"),
        points=2,
    )
    _write_pair(lake, _game("0022400001", date(2024, 10, 22), "2024-25"), points=2)
    _write_pair(lake, _game("0022400008", date(2024, 10, 24), "2024-25"), points=2)

    opening_night = date(2024, 10, 22)
    assert ridge_season_window(lake, opening_night) == ["2022-23", "2023-24"]
    assert ridge_season_window(lake, date(2024, 10, 26)) == ["2023-24", "2024-25"]

    gap = ParquetLake(root=tmp_path / "gap")
    _write_pair(gap, _game("0022100001", date(2022, 2, 1), "2021-22"), points=2)
    _write_pair(gap, _game("0022300001", date(2024, 2, 1), "2023-24"), points=2)
    assert ridge_season_window(gap, date(2024, 10, 22)) == ["2021-22", "2023-24"]
    assert ridge_season_window(ParquetLake(root=tmp_path / "empty"), opening_night) == []


def test_generic_guards_assign_one_pg_and_remaining_sg() -> None:
    assigned = assign_generic_guards([(101, 0.20), (202, 0.55), (303, 0.31)])
    assert assigned == {202: "PG", 101: "SG", 303: "SG"}

    tied = assign_generic_guards([(11, 0.40), (10, 0.40), (12, None)])
    assert tied == {10: "PG", 11: "SG", 12: "SG"}
    assert assign_generic_guards([]) == {}
