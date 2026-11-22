"""Slice 2: EWMA, Bayesian shrinkage, and the opening-night prior."""

from __future__ import annotations

import statistics
from datetime import date, timedelta

import polars as pl
import pytest

from src.features.config import PACE_EWMA_HALF_LIFE, PACE_PRIOR_STRENGTH
from src.features.pace import (
    ewma_pace,
    expected_game_pace,
    previous_season,
    shrink_pace,
    team_pace_features,
)

OPENING = date(2024, 10, 22)
TEAM = 1610612747
OTHER = 1610612744
NEW = 1610612738


def test_ewma_weights_match_half_life() -> None:
    paces = [100.0, 110.0, 90.0]
    decay = 0.5 ** (1.0 / PACE_EWMA_HALF_LIFE)
    weights = [decay**2, decay**1, decay**0]
    hand = sum(weight * pace for weight, pace in zip(weights, paces, strict=True)) / sum(weights)
    assert ewma_pace(paces) == pytest.approx(hand)
    assert ewma_pace([104.0]) == pytest.approx(104.0)
    assert ewma_pace([]) is None


def test_shrinkage_blend() -> None:
    assert shrink_pace(100.0, 110.0, 15) == pytest.approx(105.0)
    assert shrink_pace(100.0, 80.0, 20) == pytest.approx(
        (20 * 100.0 + PACE_PRIOR_STRENGTH * 80.0) / (20 + PACE_PRIOR_STRENGTH)
    )
    assert shrink_pace(None, 99.0, 0) == pytest.approx(99.0)
    assert shrink_pace(100.0, None, 4) == pytest.approx(100.0)
    assert shrink_pace(None, None, 0) is None
    with pytest.raises(ValueError):
        shrink_pace(100.0, 100.0, -1)


def test_rolling_windows_and_bayesian_blend_use_season_order() -> None:
    # Two early 50s sit outside the 10-game window and inside the 15-game window.
    # Input order is reversed so the sort key (game_date, game_id) has to win.
    early = [50.0, 50.0]
    middle = [100.0] * 8
    late = [130.0, 150.0]
    paces = early + middle + late
    rows = []
    for index, pace in enumerate(reversed(paces)):
        rows.append(
            {
                "team_id": TEAM,
                "season": "2024-25",
                "game_date": date(2024, 11, 20) - timedelta(days=index),
                "game_id": f"002240{index:04d}",
                "pace": pace,
            }
        )
    # Same calendar date: the higher game_id is the later observation.
    rows.append(
        {
            "team_id": TEAM,
            "season": "2023-24",
            "game_date": date(2024, 4, 10),
            "game_id": "0022300002",
            "pace": 120.0,
        }
    )
    rows.append(
        {
            "team_id": TEAM,
            "season": "2023-24",
            "game_date": date(2024, 4, 10),
            "game_id": "0022300001",
            "pace": 100.0,
        }
    )
    features = team_pace_features(
        pl.DataFrame(rows),
        season="2024-25",
        target_date=date(2024, 11, 21),
        team_ids=[TEAM],
    ).row(0, named=True)

    last_10 = middle + late
    assert features["season_games"] == 12
    assert features["pace_10"] == pytest.approx(sum(last_10) / 10)
    assert features["pace_15"] == pytest.approx(sum(paces) / 12)
    assert features["pace_var_15"] == pytest.approx(statistics.variance(paces))
    assert features["pace_ewma"] == pytest.approx(ewma_pace(paces))
    prior = ewma_pace([100.0, 120.0])
    assert features["prior_pace"] == pytest.approx(prior)
    assert features["pace_shrunk"] == pytest.approx(shrink_pace(ewma_pace(paces), prior, 12))


def test_sixteen_game_windows_drop_the_oldest_observation() -> None:
    paces = [0.0] + [10.0] * 15
    rows = [
        {
            "team_id": TEAM,
            "season": "2024-25",
            "game_date": date(2024, 10, 23) + timedelta(days=index),
            "game_id": f"002240{index:04d}",
            "pace": pace,
        }
        for index, pace in enumerate(paces)
    ]
    features = team_pace_features(
        pl.DataFrame(rows),
        season="2024-25",
        target_date=date(2025, 4, 1),
    ).row(0, named=True)
    assert features["pace_10"] == pytest.approx(10.0)
    assert features["pace_15"] == pytest.approx(10.0)
    assert features["pace_var_15"] == pytest.approx(0.0)
    assert features["pace_ewma"] == pytest.approx(ewma_pace(paces))
    assert features["pace_ewma"] != pytest.approx(10.0)


def test_opening_night_prior_falls_back_when_previous_season_is_absent() -> None:
    rows = [
        {
            "team_id": TEAM,
            "season": "2023-24",
            "game_date": date(2024, 1, 1),
            "game_id": "0022300001",
            "pace": 100.0,
        },
        {
            "team_id": TEAM,
            "season": "2023-24",
            "game_date": date(2024, 1, 5),
            "game_id": "0022300002",
            "pace": 120.0,
        },
        {
            "team_id": OTHER,
            "season": "2022-23",
            "game_date": date(2023, 1, 1),
            "game_id": "0022200001",
            "pace": 90.0,
        },
        {
            "team_id": TEAM,
            "season": "2024-25",
            "game_date": OPENING,
            "game_id": "0022400001",
            "pace": 200.0,
        },
    ]
    features = team_pace_features(
        pl.DataFrame(rows),
        season="2024-25",
        target_date=OPENING,
        team_ids=[TEAM, OTHER, NEW],
    )
    by_team = {row["team_id"]: row for row in features.iter_rows(named=True)}
    team_prior = ewma_pace([100.0, 120.0])
    league_mean = (100.0 + 120.0 + 90.0) / 3.0

    assert by_team[TEAM]["season_games"] == 0
    assert by_team[TEAM]["pace_10"] is None
    assert by_team[TEAM]["pace_ewma"] is None
    assert by_team[TEAM]["pace_var_15"] is None
    assert by_team[TEAM]["prior_pace"] == pytest.approx(team_prior)
    assert by_team[TEAM]["prior_pace"] != pytest.approx(110.0)
    assert by_team[TEAM]["pace_shrunk"] == pytest.approx(team_prior)

    assert by_team[OTHER]["season_games"] == 0
    assert by_team[OTHER]["prior_pace"] == pytest.approx(league_mean)
    assert by_team[OTHER]["pace_shrunk"] == pytest.approx(league_mean)
    assert by_team[NEW]["prior_pace"] == pytest.approx(league_mean)
    assert by_team[NEW]["pace_shrunk"] == pytest.approx(shrink_pace(None, league_mean, 0))


def test_no_history_leaves_opening_night_null() -> None:
    features = team_pace_features(
        pl.DataFrame(
            schema={
                "team_id": pl.Int64,
                "season": pl.String,
                "game_date": pl.Date,
                "game_id": pl.String,
                "pace": pl.Float64,
            }
        ),
        season="2024-25",
        target_date=OPENING,
        team_ids=[TEAM],
    ).row(0, named=True)
    assert features["season_games"] == 0
    assert features["prior_pace"] is None
    assert features["pace_shrunk"] is None
    assert expected_game_pace(None, None) == (None, None)


def test_expected_pace_is_the_mean_of_shrunk_sides() -> None:
    assert expected_game_pace(100.0, 110.0) == pytest.approx((105.0, -10.0))
    assert expected_game_pace(100.0, None) == (None, None)


def test_previous_season_label() -> None:
    assert previous_season("2024-25") == "2023-24"
    assert previous_season("2000-01") == "1999-00"
    assert previous_season("not-a-season") is None
