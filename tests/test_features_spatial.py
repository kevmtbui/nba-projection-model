"""Slice 3: possession 3PAr and tracked-game rim frequency."""

from __future__ import annotations

from datetime import date, timedelta

import polars as pl
import pytest

from src.features.config import RIM_WINDOW
from src.features.spatial import team_spatial_features

HOME = 1610612747
AWAY = 1610612744
NEW = 1610612738
TIP = date(2024, 12, 20)
PLAYED = date(2024, 11, 1)


def _poss(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "season": "2024-25",
        "game_date": PLAYED,
        "game_id": "0022400001",
        "offense_team_id": HOME,
        "defense_team_id": AWAY,
        "field_goal_attempts": 0,
        "three_point_attempts": 0,
        "is_garbage_time": False,
        "is_low_leverage": False,
    }
    base.update(overrides)
    return base


def _game(game_id: str, game_date: date) -> dict[str, object]:
    return {
        "game_id": game_id,
        "season": "2024-25",
        "game_date": game_date,
        "home_team_id": HOME,
        "away_team_id": AWAY,
    }


def _shot(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "game_id": "0022400001",
        "season": "2024-25",
        "game_date": PLAYED,
        "team_id": AWAY,
        "shot_distance": None,
        "shot_type": None,
    }
    base.update(overrides)
    return base


def test_three_par_uses_competitive_possessions_only() -> None:
    possessions = pl.DataFrame(
        [
            _poss(field_goal_attempts=4, three_point_attempts=1),
            _poss(
                offense_team_id=AWAY,
                defense_team_id=HOME,
                field_goal_attempts=2,
                three_point_attempts=2,
            ),
            _poss(
                field_goal_attempts=10,
                three_point_attempts=10,
                is_garbage_time=True,
            ),
            _poss(
                field_goal_attempts=8,
                three_point_attempts=8,
                is_low_leverage=True,
            ),
            _poss(
                game_date=TIP,
                field_goal_attempts=8,
                three_point_attempts=8,
            ),
        ]
    )
    features = team_spatial_features(
        possessions,
        pl.DataFrame(schema={"game_id": pl.String}),
        pl.DataFrame(schema={"game_id": pl.String}),
        season="2024-25",
        target_date=TIP,
        team_ids=[HOME, AWAY],
    )
    by_team = {row["team_id"]: row for row in features.iter_rows(named=True)}
    assert by_team[HOME]["three_par"] == pytest.approx(0.25)
    assert by_team[HOME]["three_par_allowed"] == pytest.approx(1.0)
    assert by_team[AWAY]["three_par"] == pytest.approx(1.0)
    assert by_team[AWAY]["three_par_allowed"] == pytest.approx(0.25)
    assert by_team[HOME]["rim_freq"] is None
    assert by_team[AWAY]["rim_freq_allowed"] is None


def test_rim_rules_and_missing_history_stay_null() -> None:
    shots = pl.DataFrame(
        [
            _shot(shot_distance=4.0, shot_type="Jump Shot"),
            _shot(shot_distance=4.01, shot_type="Jump Shot"),
            _shot(shot_distance=None, shot_type=" layup "),
            _shot(shot_distance=None, shot_type="DUNK"),
            _shot(shot_distance=None, shot_type="Layup Shot"),
            _shot(shot_distance=None, shot_type="Jump Shot"),
            _shot(shot_distance=10.0, shot_type="layup"),
            _shot(shot_distance=2.0, shot_type="Jump Shot"),
            _shot(shot_distance=None, shot_type=None),
            _shot(team_id=HOME, shot_distance=None, shot_type=None),
            _shot(
                game_date=TIP,
                shot_distance=0.0,
                shot_type="dunk",
            ),
        ]
    )
    features = team_spatial_features(
        pl.DataFrame([_poss(field_goal_attempts=1, three_point_attempts=0)]),
        shots,
        pl.DataFrame([_game("0022400001", PLAYED), _game("0022400099", TIP)]),
        season="2024-25",
        target_date=TIP,
        team_ids=[HOME, AWAY, NEW],
    )
    by_team = {row["team_id"]: row for row in features.iter_rows(named=True)}
    # 5 rims out of 8 shots. Null-distance jump shots stay in the denominator.
    assert by_team[AWAY]["rim_freq"] == pytest.approx(5 / 8)
    assert by_team[HOME]["rim_freq_allowed"] == pytest.approx(5 / 8)
    assert by_team[HOME]["rim_freq"] is None
    assert by_team[AWAY]["rim_freq_allowed"] is None
    assert by_team[NEW]["rim_freq"] is None
    assert by_team[NEW]["rim_freq_allowed"] is None
    assert by_team[NEW]["three_par"] is None


def test_rim_frequency_is_the_mean_of_tracked_games_only() -> None:
    games = []
    shots = []
    # Oldest tracked game is a rim. The next 15 tracked games are not.
    # One calendar date in between has no tracking and must not count as zero.
    for index in range(RIM_WINDOW + 1):
        game_date = date(2024, 10, 1) + timedelta(days=index * 2)
        game_id = f"002240{index:04d}"
        games.append(_game(game_id, game_date))
        if index == 0:
            shots.append(
                _shot(game_id=game_id, game_date=game_date, team_id=HOME, shot_distance=1.0)
            )
        else:
            shots.append(
                _shot(
                    game_id=game_id,
                    game_date=game_date,
                    team_id=HOME,
                    shot_distance=20.0,
                    shot_type="Jump Shot",
                )
            )
            shots.append(
                _shot(
                    game_id=game_id,
                    game_date=game_date,
                    team_id=HOME,
                    shot_distance=22.0,
                    shot_type="Jump Shot",
                )
            )
    gap_date = date(2024, 10, 2)
    games.append(_game("0022400099", gap_date))
    features = team_spatial_features(
        pl.DataFrame([_poss()]),
        pl.DataFrame(shots),
        pl.DataFrame(games),
        season="2024-25",
        target_date=TIP,
        team_ids=[HOME, AWAY],
    )
    by_team = {row["team_id"]: row for row in features.iter_rows(named=True)}
    assert by_team[HOME]["rim_freq"] == pytest.approx(0.0)
    assert by_team[HOME]["rim_freq"] != pytest.approx(1 / (RIM_WINDOW + 1))
    assert by_team[AWAY]["rim_freq"] is None

    # Two tracked games with unequal shot counts: equal game weights, not FGA weights.
    weighted = team_spatial_features(
        pl.DataFrame([_poss()]),
        pl.DataFrame(
            [
                _shot(game_id="0022401001", game_date=date(2024, 11, 1), team_id=HOME, shot_distance=1.0),
                _shot(game_id="0022401002", game_date=date(2024, 11, 3), team_id=HOME, shot_distance=20.0),
                _shot(game_id="0022401002", game_date=date(2024, 11, 3), team_id=HOME, shot_distance=21.0),
                _shot(game_id="0022401002", game_date=date(2024, 11, 3), team_id=HOME, shot_distance=22.0),
                _shot(game_id="0022401001", game_date=date(2024, 11, 1), team_id=AWAY, shot_distance=25.0),
                _shot(game_id="0022401002", game_date=date(2024, 11, 3), team_id=AWAY, shot_distance=1.0),
            ]
        ),
        pl.DataFrame(
            [
                _game("0022401001", date(2024, 11, 1)),
                _game("0022401002", date(2024, 11, 3)),
            ]
        ),
        season="2024-25",
        target_date=TIP,
        team_ids=[HOME],
    ).row(0, named=True)
    assert weighted["rim_freq"] == pytest.approx(0.5)
    assert weighted["rim_freq_allowed"] == pytest.approx(0.5)
