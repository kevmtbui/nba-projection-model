"""Slice 6: crew rates and the ridge home-edge residual."""

from __future__ import annotations

from datetime import date

import polars as pl
import pytest

from src.features.officials import crew_features

HOME = 1
AWAY = 2
TIP = date(2024, 11, 20)
SEASON = "2024-25"


def _games() -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "game_id": "g1",
                "season": SEASON,
                "season_type": "Regular Season",
                "game_date": date(2024, 11, 1),
                "home_team_id": HOME,
                "away_team_id": AWAY,
            },
            {
                "game_id": "g2",
                "season": SEASON,
                "season_type": "Regular Season",
                "game_date": date(2024, 11, 2),
                "home_team_id": AWAY,
                "away_team_id": HOME,
            },
            {
                "game_id": "pre",
                "season": SEASON,
                "season_type": "Pre Season",
                "game_date": date(2024, 11, 3),
                "home_team_id": HOME,
                "away_team_id": AWAY,
            },
            {
                "game_id": "slate",
                "season": SEASON,
                "season_type": "Regular Season",
                "game_date": TIP,
                "home_team_id": HOME,
                "away_team_id": AWAY,
            },
        ]
    )


def _possessions() -> pl.DataFrame:
    rows: list[dict[str, object]] = []
    rows.extend(_side("g1", HOME, points=2.0, fta=1.0, clock=("12:00", "11:44"), n=10))
    rows.extend(_side("g1", AWAY, points=1.0, fta=0.0, clock=("12:00", "11:44"), n=10))
    rows.append(
        {
            "game_id": "g1",
            "game_date": date(2024, 11, 1),
            "offense_team_id": HOME,
            "points_scored": 50.0,
            "field_goal_attempts": 1.0,
            "free_throw_attempts": 10.0,
            "is_garbage_time": True,
            "is_low_leverage": False,
            "start_clock": "2:00",
            "end_clock": "1:00",
        }
    )
    rows.extend(_side("g2", AWAY, points=1.0, fta=0.0, clock=("12:00", "11:48"), n=10))
    rows.extend(_side("g2", HOME, points=1.0, fta=0.0, clock=("12:00", "11:48"), n=10))
    rows.extend(_side("pre", HOME, points=9.0, fta=5.0, clock=("12:00", "11:00"), n=10))
    rows.extend(_side("pre", AWAY, points=0.0, fta=0.0, clock=("12:00", "11:00"), n=10))
    rows.extend(_side("slate", HOME, points=20.0, fta=8.0, clock=("12:00", "11:00"), n=10, on=TIP))
    rows.extend(_side("slate", AWAY, points=0.0, fta=0.0, clock=("12:00", "11:00"), n=10, on=TIP))
    return pl.DataFrame(rows)


def _side(
    game_id: str,
    offense: int,
    *,
    points: float,
    fta: float,
    clock: tuple[str, str],
    n: int,
    on: date = date(2024, 11, 1),
) -> list[dict[str, object]]:
    return [
        {
            "game_id": game_id,
            "game_date": on if game_id != "g2" else date(2024, 11, 2),
            "offense_team_id": offense,
            "points_scored": points,
            "field_goal_attempts": 1.0,
            "free_throw_attempts": fta,
            "is_garbage_time": False,
            "is_low_leverage": False,
            "start_clock": clock[0],
            "end_clock": clock[1],
        }
        for _ in range(n)
    ]


def _boxes() -> pl.DataFrame:
    return pl.DataFrame(
        [
            {"game_id": "g1", "game_date": date(2024, 11, 1), "fouls": 30},
            {"game_id": "g2", "game_date": date(2024, 11, 2), "fouls": 10},
            {"game_id": "pre", "game_date": date(2024, 11, 3), "fouls": 0},
            {"game_id": "slate", "game_date": TIP, "fouls": 400},
        ]
    )


def _matchups() -> pl.DataFrame:
    return pl.DataFrame(
        [
            {"game_id": "slate", "home_team_id": HOME, "away_team_id": AWAY},
            {"game_id": "both", "home_team_id": HOME, "away_team_id": AWAY},
            {"game_id": "open", "home_team_id": HOME, "away_team_id": AWAY},
        ]
    )


def _officials() -> pl.DataFrame:
    return pl.DataFrame(
        [
            {"game_id": "g1", "official_id": 7},
            {"game_id": "g2", "official_id": 8},
            {"game_id": "pre", "official_id": 7},
            {"game_id": "slate", "official_id": 7},
            {"game_id": "slate", "official_id": 99},
            {"game_id": "both", "official_id": 7},
            {"game_id": "both", "official_id": 8},
        ]
    )


def test_missing_crew_file_or_assignment_is_null() -> None:
    absent = crew_features(
        _games(),
        _possessions(),
        _boxes(),
        _matchups(),
        None,
        target_date=TIP,
    )
    assert absent["crew_foul_rate"].null_count() == absent.height
    assert absent["crew_home_bias"].null_count() == absent.height

    unassigned = crew_features(
        _games(),
        _possessions(),
        _boxes(),
        _matchups().filter(pl.col("game_id") == "open"),
        _officials(),
        target_date=TIP,
    )
    row = unassigned.row(0, named=True)
    assert row["crew_foul_rate"] is None
    assert row["crew_ftr_delta"] is None
    assert row["crew_pace_delta"] is None
    assert row["crew_home_bias"] is None


def test_crew_means_exclude_preseason_garbage_and_the_slate() -> None:
    rows = {
        row["game_id"]: row
        for row in crew_features(
            _games(),
            _possessions(),
            _boxes(),
            _matchups(),
            _officials(),
            target_date=TIP,
        ).iter_rows(named=True)
    }
    # g1 pace 90, g2 pace 120, league 105. FTr 0.5 and 0, season mean 0.25.
    # Home edges 100 and 0. Ridge residual on g1 is 600/7; the two-official mean is 50.
    assert rows["slate"]["crew_foul_rate"] == pytest.approx(1.5)
    assert rows["slate"]["crew_ftr_delta"] == pytest.approx(0.25)
    assert rows["slate"]["crew_pace_delta"] == pytest.approx(-15.0)
    assert rows["slate"]["crew_home_bias"] == pytest.approx(600.0 / 7.0)
    assert rows["both"]["crew_foul_rate"] == pytest.approx(1.0)
    assert rows["both"]["crew_ftr_delta"] == pytest.approx(0.0)
    assert rows["both"]["crew_pace_delta"] == pytest.approx(0.0)
    assert rows["both"]["crew_home_bias"] == pytest.approx(50.0)
    assert rows["open"]["crew_foul_rate"] is None
