"""Phase 2 acceptance: slate vectors ignore same-day outcomes."""

from __future__ import annotations

import math
from datetime import date, datetime
from pathlib import Path

import polars as pl
import pytest

from src.features import FEATURE_COLUMNS, build_matchup_vectors, scan_history
from src.schemas import GameMeta, PlayerBoxScore, PossessionEvent, TrackingPoint
from src.storage import ParquetLake

OPENING = date(2024, 10, 22)
PRIOR_A = date(2024, 11, 18)
PRIOR_B = date(2024, 11, 19)
SLATE = date(2024, 11, 20)
EMPTY = date(2024, 12, 25)
SEASON = "2024-25"

LAKERS = 1610612747
WARRIORS = 1610612744
CELTICS = 1610612738
NUGGETS = 1610612743
STAR = 101
WHEN = datetime(2024, 11, 20, 3, 0, 0)


def test_slate_vectors_are_invariant_and_cover_empty_dates(tmp_path: Path) -> None:
    lake = ParquetLake(root=tmp_path / "parquet")
    injuries = tmp_path / "availability.parquet"
    officials = tmp_path / "officials.parquet"
    _write_opening(lake)
    _write_history(lake)
    _write_slate(lake, home_score=100)
    pl.DataFrame(
        [{"team_id": LAKERS, "player_id": STAR, "game_date": SLATE, "status": "Out"}]
    ).write_parquet(injuries)
    pl.DataFrame(
        [
            {"game_id": "0022400001", "official_id": "7"},
            {"game_id": "0022400003", "official_id": "7"},
            {"game_id": "0022400004", "official_id": "7"},
        ]
    ).write_parquet(officials)

    opening = build_matchup_vectors(
        OPENING, lake=lake, injuries=None, officials=None
    )
    assert len(opening.games) == 1
    opener = opening.games["0022400100"]
    assert len(opener.vector) == len(FEATURE_COLUMNS) == 90
    assert opener.pace.expected_pace is None
    assert math.isnan(opener.vector[FEATURE_COLUMNS.index("expected_pace")])
    assert opener.home.usage_lost == 0.0
    assert opener.vector[FEATURE_COLUMNS.index("home_usage_lost")] == 0.0
    assert opener.context.crew_foul_rate is None
    assert math.isnan(opener.vector[FEATURE_COLUMNS.index("crew_foul_rate")])

    built = build_matchup_vectors(
        SLATE, lake=lake, injuries=injuries, officials=officials
    )
    assert built.feature_cutoff == SLATE
    assert set(built.games) == {"0022400003", "0022400004"}
    lakers = built.games["0022400003"]
    nuggets = built.games["0022400004"]
    assert len(lakers.vector) == 90
    assert lakers.pace.expected_pace == pytest.approx(72.0)
    assert nuggets.pace.expected_pace == pytest.approx(72.0)
    assert lakers.home.usage_lost == pytest.approx(1.0)
    assert lakers.home.ts_delta == 0.0
    assert lakers.home.pm100_removed == pytest.approx(8.0 * 4800.0 / (32.0 * 72.0))
    assert lakers.vector[FEATURE_COLUMNS.index("home_usage_lost")] == pytest.approx(1.0)
    assert nuggets.home.usage_lost == 0.0
    assert nuggets.away.usage_lost == 0.0
    assert lakers.context.crew_foul_rate == pytest.approx(2.5)
    assert nuggets.home.rim_freq is None
    assert math.isnan(nuggets.vector[FEATURE_COLUMNS.index("home_rim_freq")])
    before = built.model_dump()

    _write_slate(lake, home_score=150)
    lake.write_possessions(
        [
            _possession("0022400003", SLATE, LAKERS, CELTICS, 1, points=40),
            _possession("0022400004", SLATE, NUGGETS, WARRIORS, 1, points=40),
        ]
    )
    lake.write_boxscores(
        [
            _box("0022400003", SLATE, LAKERS, 102, minutes=36, fga=80, fouls=20, plus_minus=15),
            _box("0022400004", SLATE, NUGGETS, 402, minutes=36, fga=80, fouls=20, plus_minus=15),
        ]
    )
    lake.write_tracking(
        [
            TrackingPoint(
                game_id="0022400003",
                season=SEASON,
                game_date=SLATE,
                event_id=9,
                period=1,
                clock="10:00",
                team_id=LAKERS,
                player_id=102,
                shot_distance=1.0,
                shot_type="Dunk Shot",
                is_make=True,
            )
        ]
    )
    rebuilt = build_matchup_vectors(
        SLATE, lake=lake, injuries=injuries, officials=officials
    )
    assert _equal(before, rebuilt.model_dump())
    history_max = (
        scan_history(lake, "games", SLATE).select(pl.col("game_date").max()).collect().item()
    )
    assert history_max < SLATE

    empty = build_matchup_vectors(
        EMPTY, lake=lake, injuries=injuries, officials=officials
    )
    assert empty.games == {}
    assert empty.feature_cutoff == EMPTY


def _write_opening(lake: ParquetLake) -> None:
    lake.write_games(
        [_game("0022400100", OPENING, LAKERS, WARRIORS, "Crypto.com Arena", home_score=None)]
    )


def _write_history(lake: ParquetLake) -> None:
    lake.write_games(
        [
            _game("0022400001", PRIOR_A, LAKERS, WARRIORS, "Crypto.com Arena", home_score=110),
            _game("0022400002", PRIOR_B, CELTICS, NUGGETS, "TD Garden", home_score=108),
        ]
    )
    lake.write_possessions(
        [
            _possession("0022400001", PRIOR_A, LAKERS, WARRIORS, 1, points=2),
            _possession("0022400001", PRIOR_A, WARRIORS, LAKERS, 2, points=1),
            _possession("0022400002", PRIOR_B, CELTICS, NUGGETS, 1, points=2),
            _possession("0022400002", PRIOR_B, NUGGETS, CELTICS, 2, points=1),
        ]
    )
    lake.write_boxscores(
        [
            _box("0022400001", PRIOR_A, LAKERS, STAR, minutes=32, fga=10, fgm=5, tov=2, fouls=3, plus_minus=8),
            _box("0022400001", PRIOR_A, WARRIORS, 201, minutes=30, fga=10, fgm=4, tov=1, fouls=2, plus_minus=-8),
            _box("0022400002", PRIOR_B, CELTICS, 301, minutes=34, fga=12, fgm=6, tov=2, fouls=4, plus_minus=6),
            _box("0022400002", PRIOR_B, NUGGETS, 401, minutes=33, fga=11, fgm=5, tov=1, fouls=3, plus_minus=-6),
        ]
    )
    lake.write_tracking(
        [
            TrackingPoint(
                game_id="0022400001",
                season=SEASON,
                game_date=PRIOR_A,
                event_id=1,
                period=1,
                clock="11:00",
                team_id=LAKERS,
                player_id=STAR,
                shot_distance=2.0,
                shot_type="Jump Shot",
                is_make=True,
            ),
            TrackingPoint(
                game_id="0022400001",
                season=SEASON,
                game_date=PRIOR_A,
                event_id=2,
                period=1,
                clock="10:00",
                team_id=LAKERS,
                player_id=STAR,
                shot_distance=18.0,
                shot_type="Jump Shot",
                is_make=False,
            ),
        ]
    )


def _write_slate(lake: ParquetLake, *, home_score: int) -> None:
    lake.write_games(
        [
            _game("0022400003", SLATE, LAKERS, CELTICS, "Crypto.com Arena", home_score=home_score),
            _game("0022400004", SLATE, NUGGETS, WARRIORS, "Ball Arena", home_score=home_score),
        ]
    )


def _game(
    game_id: str,
    game_date: date,
    home: int,
    away: int,
    arena: str,
    *,
    home_score: int | None,
) -> GameMeta:
    return GameMeta(
        game_id=game_id,
        season=SEASON,
        season_type="Regular Season",
        game_date=game_date,
        home_team_id=home,
        away_team_id=away,
        home_score=home_score,
        away_score=None if home_score is None else 99,
        arena=arena,
        ingested_at=WHEN,
    )


def _possession(
    game_id: str,
    game_date: date,
    offense: int,
    defense: int,
    number: int,
    *,
    points: int,
) -> PossessionEvent:
    end = "11:40" if number == 1 else "11:20"
    start = "12:00" if number == 1 else "11:40"
    return PossessionEvent(
        game_id=game_id,
        season=SEASON,
        game_date=game_date,
        possession_number=number,
        period=1,
        offense_team_id=offense,
        defense_team_id=defense,
        start_clock=start,
        end_clock=end,
        start_score_margin=0,
        points_scored=points,
        field_goal_attempts=1,
        field_goals_made=1 if points >= 2 else 0,
    )


def _box(
    game_id: str,
    game_date: date,
    team_id: int,
    player_id: int,
    *,
    minutes: float,
    fga: int,
    fgm: int = 0,
    tov: int = 0,
    fouls: int = 0,
    plus_minus: int = 0,
) -> PlayerBoxScore:
    return PlayerBoxScore(
        game_id=game_id,
        season=SEASON,
        game_date=game_date,
        team_id=team_id,
        player_id=player_id,
        player_name=f"p{player_id}",
        start_position="PG",
        minutes=minutes,
        fga=fga,
        fgm=fgm,
        turnovers=tov,
        fouls=fouls,
        plus_minus=plus_minus,
        points=fgm * 2,
    )


def _equal(left: object, right: object) -> bool:
    if isinstance(left, float) and isinstance(right, float):
        if math.isnan(left) and math.isnan(right):
            return True
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_equal(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_equal(a, b) for a, b in zip(left, right, strict=True))
    return left == right
