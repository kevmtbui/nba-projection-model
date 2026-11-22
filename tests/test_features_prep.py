"""Slice 2: clock edges and the competitive possession filter."""

from __future__ import annotations

from datetime import date

import polars as pl
import pytest

from src.features.config import REGULATION_SECONDS
from src.features.prep import (
    possession_duration_seconds,
    start_type_bucket,
    team_game_spine,
    with_possession_facts,
)

HOME = 1610612747
AWAY = 1610612744
PRIOR = date(2024, 1, 15)
SLATE = date(2024, 1, 16)


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        ("12:00", "11:40", 20.0),
        ("0:07.4", "0:00", 7.4),
        ("0:07.40", "0:00.00", 7.4),
        (" 5:03 ", "4:00", 63.0),
        ("12:00.0", "11:59.1", 0.9),
        ("1:00.25", "0:59", 1.25),
        ("9:00", "9:00", 0.0),
        ("10:00", "11:00", None),
        (None, "11:00", None),
        ("12:00", None, None),
        ("", "11:00", None),
        ("abc", "11:00", None),
        ("12:60", "12:00", None),
        ("12", "11:00", None),
        ("12:00:00", "11:00", None),
        ("12:5", "12:00", None),
        ("-1:00", "0:00", None),
        ("1:00.", "0:30", None),
    ],
)
def test_clock_duration_edges(start: str | None, end: str | None, expected: float | None) -> None:
    assert possession_duration_seconds(start, end) == pytest.approx(expected, abs=1e-9)


def test_frame_durations_match_clock_parser() -> None:
    pairs = [
        ("12:00", "11:40"),
        ("0:07.4", "0:00"),
        ("0:07.40", "0:00.00"),
        ("10:00", "11:00"),
        ("12:60", "12:00"),
        (None, "11:00"),
        ("", "1:00"),
    ]
    frame = with_possession_facts(
        pl.DataFrame(
            {
                "start_clock": [start for start, _end in pairs],
                "end_clock": [end for _start, end in pairs],
                "is_garbage_time": [False] * len(pairs),
                "is_low_leverage": [False] * len(pairs),
                "possession_start_type": [None] * len(pairs),
            }
        )
    )
    assert isinstance(frame, pl.DataFrame)
    parsed = [possession_duration_seconds(start, end) for start, end in pairs]
    assert frame["duration_seconds"].to_list() == pytest.approx(parsed, abs=1e-9)


def test_start_type_buckets() -> None:
    assert start_type_bucket("OffLiveBallTurnover") == "live_tov"
    assert start_type_bucket("Off Missed FG") == "missed_fg"
    assert start_type_bucket("OffMadeFG") == "made_fg"
    assert start_type_bucket("OffDeadball") == "deadball"
    assert start_type_bucket("JumpBall") == "deadball"
    assert start_type_bucket(None) == "deadball"
    assert start_type_bucket("not-a-start") == "deadball"

    facts = with_possession_facts(
        pl.DataFrame(
            {
                "start_clock": ["12:00"],
                "end_clock": ["11:40"],
                "is_garbage_time": [False],
                "is_low_leverage": [False],
                "possession_start_type": ["OffMissedFG"],
            }
        )
    )
    assert isinstance(facts, pl.DataFrame)
    assert facts["start_bucket"].to_list() == ["missed_fg"]
    assert facts["is_transition"].to_list() == [True]
    assert facts["is_halfcourt"].to_list() == [False]


def test_competitive_filter_keeps_broken_clocks_in_the_count_only() -> None:
    """Null duration stays out of the seconds and still increments possessions."""
    games = pl.DataFrame(
        {
            "game_id": ["0022300001", "0022300002"],
            "season": ["2023-24", "2023-24"],
            "game_date": [PRIOR, SLATE],
            "home_team_id": [HOME, HOME],
            "away_team_id": [AWAY, AWAY],
            "arena": ["Crypto.com Arena", "Crypto.com Arena"],
        }
    )
    possessions = pl.DataFrame(
        {
            "game_id": ["0022300001"] * 5 + ["0022300002"],
            "game_date": [PRIOR] * 5 + [SLATE],
            "offense_team_id": [HOME, HOME, AWAY, HOME, AWAY, HOME],
            "start_clock": ["12:00", "11:00", "10:00", "9:00", "8:00", "12:00"],
            "end_clock": ["11:10", "bogus", "9:10", "8:10", "7:10", "0:00"],
            "is_garbage_time": [False, False, False, True, False, False],
            "is_low_leverage": [False, False, False, False, True, False],
            "possession_start_type": ["OffMadeFG"] * 6,
        }
    )
    # Prior game: two 50s clocks plus one null competitive clock. Garbage and
    # low-leverage rows are out of both the count and the seconds.
    # pace = 2880 * 3 / (2 * 100) = 43.2. The slate game is excluded.
    spine = team_game_spine(games, possessions, target_date=SLATE)
    assert set(spine["game_id"].to_list()) == {"0022300001"}

    home = spine.filter(pl.col("team_id") == HOME).row(0, named=True)
    away = spine.filter(pl.col("team_id") == AWAY).row(0, named=True)
    assert home["offensive_poss"] == 2
    assert home["opponent_poss"] == 1
    assert away["offensive_poss"] == 1
    assert away["opponent_poss"] == 2
    assert home["competitive_seconds"] == pytest.approx(100.0)
    assert away["competitive_seconds"] == pytest.approx(100.0)
    expected = REGULATION_SECONDS * 3 / (2 * 100)
    assert home["pace"] == pytest.approx(expected)
    assert away["pace"] == pytest.approx(home["pace"])
    assert home["is_home"] is True
    assert away["is_home"] is False


def test_null_leverage_flags_stay_competitive() -> None:
    games = pl.DataFrame(
        {
            "game_id": ["0022300001"],
            "season": ["2023-24"],
            "game_date": [PRIOR],
            "home_team_id": [HOME],
            "away_team_id": [AWAY],
        }
    )
    possessions = pl.DataFrame(
        {
            "game_id": ["0022300001", "0022300001"],
            "offense_team_id": [HOME, AWAY],
            "start_clock": ["12:00", "11:00"],
            "end_clock": ["11:00", "10:00"],
            "is_garbage_time": [None, False],
            "is_low_leverage": [None, None],
        }
    )
    facts = with_possession_facts(possessions)
    assert isinstance(facts, pl.DataFrame)
    assert facts["is_competitive"].to_list() == [True, True]

    spine = team_game_spine(games, possessions)
    # 2880 * 2 / (2 * 120) = 24.
    assert spine["pace"].to_list() == pytest.approx([24.0, 24.0])


def test_game_without_competitive_seconds_has_null_pace() -> None:
    games = pl.DataFrame(
        {
            "game_id": ["0022300001"],
            "season": ["2023-24"],
            "game_date": [PRIOR],
            "home_team_id": [HOME],
            "away_team_id": [AWAY],
        }
    )
    possessions = pl.DataFrame(
        {
            "game_id": ["0022300001"],
            "offense_team_id": [HOME],
            "start_clock": ["10:00"],
            "end_clock": ["11:00"],
            "is_garbage_time": [False],
            "is_low_leverage": [False],
        }
    )
    spine = team_game_spine(games, possessions)
    home = spine.filter(pl.col("is_home")).row(0, named=True)
    assert home["offensive_poss"] == 1
    assert home["competitive_seconds"] == 0.0
    assert home["pace"] is None
