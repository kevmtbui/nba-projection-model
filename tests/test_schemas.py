"""Unit tests for Layer 1 Pydantic contracts."""

from datetime import date

import pytest
from pydantic import ValidationError

from src.schemas import GameMeta, PossessionEvent, PlayerBoxScore, TrackingPoint


def test_game_meta_zero_pads_game_id() -> None:
    game = GameMeta(
        game_id="21900001",
        season="2022-23",
        game_date=date(2022, 10, 18),
        home_team_id=1610612747,
        away_team_id=1610612744,
    )
    assert game.game_id == "0021900001"


def test_possession_rejects_made_over_attempts() -> None:
    with pytest.raises(ValidationError):
        PossessionEvent(
            game_id="0022200001",
            season="2022-23",
            game_date=date(2022, 10, 18),
            possession_number=1,
            period=1,
            offense_team_id=1,
            defense_team_id=2,
            start_clock="12:00",
            end_clock="11:30",
            start_score_margin=0,
            field_goal_attempts=1,
            field_goals_made=2,
        )


def test_boxscore_and_tracking_accept_minimal_rows() -> None:
    box = PlayerBoxScore(
        game_id="0022200001",
        season="2022-23",
        game_date=date(2022, 10, 18),
        team_id=1610612747,
        player_id=2544,
        player_name="LeBron James",
        points=28,
    )
    point = TrackingPoint(
        game_id="0022200001",
        season="2022-23",
        game_date=date(2022, 10, 18),
        event_id=12,
        period=1,
        clock="10:01",
        x_loc=25.0,
        y_loc=5.5,
    )
    assert box.points == 28
    assert point.event_id == 12