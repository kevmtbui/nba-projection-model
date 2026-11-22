"""Slice 6: usage redistribution when a player is out."""

from __future__ import annotations

from datetime import date

import polars as pl
import pytest

from src.features.config import TS_QUAD, TS_SLOPE, USAGE_REDIST_GAMMA
from src.features.roster import roster_features

TEAM = 10
OTHER = 11
TIP = date(2024, 11, 20)
SEASON = "2024-25"


def _box(
    game_id: str,
    on: date,
    player_id: int,
    *,
    team_id: int = TEAM,
    minutes: float,
    fga: float,
    fta: float = 0.0,
    turnovers: float = 0.0,
    plus_minus: float = 0.0,
    season_type: str = "Regular Season",
) -> dict[str, object]:
    return {
        "game_id": game_id,
        "season": SEASON,
        "season_type": season_type,
        "game_date": on,
        "team_id": team_id,
        "player_id": player_id,
        "minutes": minutes,
        "fga": fga,
        "fta": fta,
        "turnovers": turnovers,
        "plus_minus": plus_minus,
    }


def _pace(game_id: str, on: date, pace: float, team_id: int = TEAM) -> dict[str, object]:
    return {
        "game_id": game_id,
        "team_id": team_id,
        "season": SEASON,
        "game_date": on,
        "pace": pace,
    }


def _matchups() -> pl.DataFrame:
    return pl.DataFrame(
        [{"game_id": "slate", "home_team_id": TEAM, "away_team_id": OTHER}]
    )


def test_missing_availability_is_exact_zero() -> None:
    boxes = pl.DataFrame(
        [_box("a", date(2024, 11, 1), 1, minutes=36, fga=20, plus_minus=12)]
    )
    pace = pl.DataFrame([_pace("a", date(2024, 11, 1), 100.0)])
    row = roster_features(
        boxes, pace, _matchups(), None, season=SEASON, target_date=TIP
    ).row(0, named=True)
    assert row["usage_lost"] == 0.0
    assert row["ts_delta"] == 0.0
    assert row["pm100_removed"] == 0.0

    questionable = pl.DataFrame(
        [
            {
                "team_id": TEAM,
                "player_id": 1,
                "game_date": TIP,
                "status": "Questionable",
            },
            {
                "team_id": TEAM,
                "player_id": 1,
                "game_date": date(2024, 11, 1),
                "status": "Out",
            },
        ]
    )
    again = roster_features(
        boxes, pace, _matchups(), questionable, season=SEASON, target_date=TIP
    ).row(0, named=True)
    assert again["usage_lost"] == 0.0
    assert again["pm100_removed"] == 0.0


def test_out_usage_is_redistributed_with_minutes_weighted_pace() -> None:
    boxes = pl.DataFrame(
        [
            _box("a", date(2024, 11, 1), 1, minutes=30, fga=10, plus_minus=0),
            _box("b", date(2024, 11, 2), 1, minutes=10, fga=10, plus_minus=10),
            _box("a", date(2024, 11, 1), 2, minutes=20, fga=5),
            _box("b", date(2024, 11, 2), 2, minutes=20, fga=5),
            _box("a", date(2024, 11, 1), 3, minutes=5, fga=0),
            _box("b", date(2024, 11, 2), 3, minutes=5, fga=0),
            _box("slate", TIP, 1, minutes=40, fga=40, plus_minus=30),
            _box(
                "pre",
                date(2024, 10, 1),
                1,
                minutes=40,
                fga=40,
                plus_minus=30,
                season_type="Pre Season",
            ),
        ]
    )
    pace = pl.DataFrame(
        [
            _pace("a", date(2024, 11, 1), 80.0),
            _pace("b", date(2024, 11, 2), 160.0),
            _pace("slate", TIP, 70.0),
            _pace("pre", date(2024, 10, 1), 70.0),
        ]
    )
    availability = pl.DataFrame(
        [{"team_id": TEAM, "player_id": 1, "game_date": TIP, "status": " OUT "}]
    )
    row = roster_features(
        boxes, pace, _matchups(), availability, season=SEASON, target_date=TIP
    ).row(0, named=True)
    lost = 20.0 / 30.0
    assert row["usage_lost"] == pytest.approx(lost)
    assert row["ts_delta"] == pytest.approx(TS_SLOPE * lost + TS_QUAD * lost * lost)
    # Minutes-weighted pace is 100, so 10 * 4800 / (40 * 100) = 12.
    assert row["pm100_removed"] == pytest.approx(12.0)
    away = roster_features(
        boxes, pace, _matchups(), availability, season=SEASON, target_date=TIP
    ).filter(pl.col("team_id") == OTHER).row(0, named=True)
    assert away["usage_lost"] == 0.0


def test_two_absorbers_split_usage_by_usage_to_the_1_3() -> None:
    boxes = pl.DataFrame(
        [
            _box("a", date(2024, 11, 1), 1, minutes=36, fga=50, fta=0, turnovers=0, plus_minus=8),
            _box("a", date(2024, 11, 1), 2, minutes=30, fga=30, plus_minus=0),
            _box("a", date(2024, 11, 1), 3, minutes=20, fga=20, plus_minus=0),
            _box("a", date(2024, 11, 1), 4, minutes=10, fga=40, plus_minus=0),
        ]
    )
    pace = pl.DataFrame([_pace("a", date(2024, 11, 1), 100.0)])
    availability = pl.DataFrame(
        [{"team_id": TEAM, "player_id": 1, "game_date": TIP, "status": "Out"}]
    )
    row = roster_features(
        boxes, pace, _matchups(), availability, season=SEASON, target_date=TIP
    ).filter(pl.col("team_id") == TEAM).row(0, named=True)
    shares = {
        1: 50.0 / 140.0,
        2: 30.0 / 140.0,
        3: 20.0 / 140.0,
        4: 40.0 / 140.0,
    }
    lost = shares[1]
    weight_2 = shares[2] ** USAGE_REDIST_GAMMA
    weight_3 = shares[3] ** USAGE_REDIST_GAMMA
    delta_2 = lost * weight_2 / (weight_2 + weight_3)
    delta_3 = lost * weight_3 / (weight_2 + weight_3)
    ts_2 = TS_SLOPE * delta_2 + TS_QUAD * delta_2 * delta_2
    ts_3 = TS_SLOPE * delta_3 + TS_QUAD * delta_3 * delta_3
    assert row["usage_lost"] == pytest.approx(lost)
    assert row["ts_delta"] == pytest.approx((30.0 * ts_2 + 20.0 * ts_3) / 50.0)
    assert row["pm100_removed"] == pytest.approx(8.0 * 4800.0 / (36.0 * 100.0))
