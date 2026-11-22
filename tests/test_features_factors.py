"""Slice 3: Oliver factors, defensive mirrors, and start-type PPP."""

from __future__ import annotations

from datetime import date

import polars as pl
import pytest

from src.features.config import OLIVER_FTA_WEIGHT
from src.features.factors import team_factor_features

HOME = 1610612747
AWAY = 1610612744
NEW = 1610612738
TIP = date(2024, 11, 20)
PLAYED = date(2024, 11, 1)


def _row(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "game_id": "0022400001",
        "season": "2024-25",
        "game_date": PLAYED,
        "possession_number": 1,
        "offense_team_id": HOME,
        "defense_team_id": AWAY,
        "start_clock": "12:00",
        "end_clock": "11:00",
        "points_scored": 0,
        "field_goal_attempts": 0,
        "field_goals_made": 0,
        "three_point_attempts": 0,
        "three_points_made": 0,
        "free_throw_attempts": 0,
        "free_throws_made": 0,
        "offensive_rebounds": 0,
        "turnovers": 0,
        "possession_start_type": "OffDeadball",
        "is_garbage_time": False,
        "is_low_leverage": False,
    }
    base.update(overrides)
    return base


def _sample() -> pl.DataFrame:
    rows = [
        # Home dead-ball trip, then a live-ball turnover to away.
        _row(
            possession_number=1,
            field_goal_attempts=4,
            field_goals_made=2,
            three_point_attempts=2,
            three_points_made=1,
            free_throw_attempts=2,
            free_throws_made=1,
            offensive_rebounds=1,
            turnovers=1,
            points_scored=5,
        ),
        _row(
            possession_number=2,
            offense_team_id=AWAY,
            defense_team_id=HOME,
            possession_start_type="OffLiveBallTurnover",
            field_goal_attempts=1,
            field_goals_made=1,
            points_scored=2,
        ),
        _row(
            possession_number=3,
            possession_start_type="OffMissedFG",
        ),
        # Missed-FG points must not enter trans_pts_conceded.
        _row(
            possession_number=4,
            offense_team_id=AWAY,
            defense_team_id=HOME,
            possession_start_type="OffMissedFG",
            field_goal_attempts=2,
            offensive_rebounds=1,
            points_scored=6,
        ),
        _row(
            possession_number=5,
            possession_start_type="OffMadeFG",
            field_goal_attempts=2,
            field_goals_made=1,
            turnovers=1,
            points_scored=2,
        ),
        _row(
            possession_number=6,
            offense_team_id=AWAY,
            defense_team_id=HOME,
            turnovers=1,
        ),
        _row(
            possession_number=7,
            free_throw_attempts=4,
            free_throws_made=3,
            points_scored=3,
        ),
        # Excluded from the competitive pool and from the turnover link.
        _row(
            possession_number=8,
            offense_team_id=AWAY,
            defense_team_id=HOME,
            possession_start_type="OffMadeFG",
            field_goal_attempts=10,
            field_goals_made=10,
            three_points_made=10,
            points_scored=40,
            is_garbage_time=True,
        ),
        _row(
            possession_number=50,
            field_goal_attempts=8,
            field_goals_made=8,
            points_scored=16,
            is_low_leverage=True,
        ),
        _row(
            possession_number=9,
            game_date=TIP,
            offense_team_id=AWAY,
            defense_team_id=HOME,
            possession_start_type="OffLiveBallTurnover",
            field_goal_attempts=10,
            field_goals_made=10,
            points_scored=100,
        ),
        _row(
            possession_number=1,
            game_id="0022300099",
            season="2023-24",
            game_date=date(2024, 3, 1),
            field_goal_attempts=10,
            points_scored=0,
        ),
    ]
    return pl.DataFrame(rows)


def test_oliver_factors_mirrors_and_start_splits() -> None:
    features = team_factor_features(
        _sample(),
        season="2024-25",
        target_date=TIP,
        team_ids=[HOME, AWAY, NEW],
    )
    by_team = {row["team_id"]: row for row in features.iter_rows(named=True)}
    home = by_team[HOME]
    away = by_team[AWAY]

    efg = (3 + 0.5 * 1) / 6
    tov = 2 / (6 + OLIVER_FTA_WEIGHT * 6 + 2)
    assert home["efg"] == pytest.approx(efg)
    assert home["tov_pct"] == pytest.approx(tov)
    assert home["oreb_pct"] == pytest.approx(1 / 3)
    assert home["ftr"] == pytest.approx(1.0)
    assert home["ft_pct"] == pytest.approx(4 / 6)
    assert home["pts_per_oreb"] == pytest.approx(5.0)
    assert home["efg_allowed"] == pytest.approx(1 / 3)
    assert home["tov_forced"] == pytest.approx(1 / 4)
    assert home["dreb_pct"] == pytest.approx(0.5)
    assert home["dreb_pct"] == pytest.approx(1 - away["oreb_pct"])
    assert home["ftr_allowed"] == pytest.approx(0.0)
    assert home["trans_pts_conceded"] == pytest.approx(2.0)

    assert home["ppp_live_tov"] is None
    assert home["ppp_missed_fg"] == pytest.approx(0.0)
    assert home["ppp_made_fg"] == pytest.approx(2.0)
    assert home["ppp_deadball"] == pytest.approx(4.0)
    assert home["transition_ppp"] == pytest.approx(0.0)
    # 2 made-FG points and 8 dead-ball points, not the mean of the two PPPs.
    assert home["halfcourt_ppp"] == pytest.approx(10 / 3)
    assert home["live_dead_tov_ratio"] == pytest.approx(1.0)

    assert away["efg"] == pytest.approx(home["efg_allowed"])
    assert away["oreb_pct"] == pytest.approx(0.5)
    assert away["ft_pct"] is None
    assert away["pts_per_oreb"] == pytest.approx(6.0)
    assert away["ppp_live_tov"] == pytest.approx(2.0)
    assert away["ppp_missed_fg"] == pytest.approx(6.0)
    assert away["ppp_made_fg"] is None
    assert away["ppp_deadball"] == pytest.approx(0.0)
    assert away["transition_ppp"] == pytest.approx(4.0)
    assert away["halfcourt_ppp"] == pytest.approx(0.0)
    assert away["efg_allowed"] == pytest.approx(efg)
    assert away["tov_forced"] == pytest.approx(tov)
    assert away["ftr_allowed"] == pytest.approx(1.0)
    assert away["dreb_pct"] == pytest.approx(1 - home["oreb_pct"])
    assert away["trans_pts_conceded"] is None
    assert away["live_dead_tov_ratio"] == pytest.approx(0.0)

    assert all(value is None for key, value in by_team[NEW].items() if key != "team_id")


def test_oreb_pct_plus_opponent_dreb_pct_is_one() -> None:
    rows = pl.DataFrame(
        [
            _row(
                possession_number=1,
                field_goal_attempts=4,
                field_goals_made=1,
                offensive_rebounds=2,
            ),
            _row(
                possession_number=2,
                offense_team_id=AWAY,
                defense_team_id=HOME,
                field_goal_attempts=5,
                field_goals_made=2,
                offensive_rebounds=1,
            ),
        ]
    )
    features = team_factor_features(rows, season="2024-25", target_date=TIP)
    by_team = {row["team_id"]: row for row in features.iter_rows(named=True)}
    home = by_team[HOME]
    away = by_team[AWAY]

    assert home["oreb_pct"] == pytest.approx(2 / 3)
    assert away["dreb_pct"] == pytest.approx(1 / 3)
    assert away["oreb_pct"] == pytest.approx(1 / 3)
    assert home["dreb_pct"] == pytest.approx(2 / 3)
    assert home["oreb_pct"] + away["dreb_pct"] == pytest.approx(1.0)
    assert away["oreb_pct"] + home["dreb_pct"] == pytest.approx(1.0)


def test_oreb_above_missed_field_goals_clamps_to_one() -> None:
    # 4 OREB and 2 missed FGs: extra boards are missed free throws, so the raw
    # share is 2. 0 missed FGs still leaves the rate undefined.
    rows = pl.DataFrame(
        [
            _row(
                possession_number=1,
                field_goal_attempts=3,
                field_goals_made=1,
                free_throw_attempts=6,
                free_throws_made=2,
                offensive_rebounds=4,
            ),
            _row(
                possession_number=2,
                offense_team_id=AWAY,
                defense_team_id=HOME,
                field_goal_attempts=2,
                field_goals_made=2,
                free_throw_attempts=3,
                free_throws_made=1,
                offensive_rebounds=1,
            ),
        ]
    )
    features = team_factor_features(rows, season="2024-25", target_date=TIP)
    by_team = {row["team_id"]: row for row in features.iter_rows(named=True)}
    home = by_team[HOME]
    away = by_team[AWAY]

    assert home["oreb_pct"] == pytest.approx(1.0)
    assert away["dreb_pct"] == pytest.approx(0.0)
    assert home["oreb_pct"] + away["dreb_pct"] == pytest.approx(1.0)
    assert away["oreb_pct"] is None
    assert home["dreb_pct"] is None


def test_no_competitive_possessions_stay_null() -> None:
    rows = _sample().head(1).with_columns(pl.lit("2022-23").alias("season"))
    features = team_factor_features(
        rows,
        season="2024-25",
        target_date=TIP,
        team_ids=[HOME],
    ).row(0, named=True)
    assert features["efg"] is None
    assert features["tov_pct"] is None
    assert features["oreb_pct"] is None
    assert features["pts_per_oreb"] is None
    assert features["efg_allowed"] is None
    assert features["dreb_pct"] is None
    assert features["ppp_live_tov"] is None
    assert features["transition_ppp"] is None
    assert features["halfcourt_ppp"] is None
    assert features["live_dead_tov_ratio"] is None
    assert features["trans_pts_conceded"] is None
