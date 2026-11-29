"""Slice 5: arenas, shrunk HCA, rest, and travel."""

from __future__ import annotations

from datetime import date

import polars as pl
import pytest

from src.features.config import (
    ALTITUDE_FT,
    HCA_BASELINE_PER_100,
    HCA_MAX_PER_100,
    HCA_MIN_PER_100,
    HCA_PRIOR_STRENGTH,
)
from src.features.context import matchup_context, utc_offset_hours
from src.features.schedule import games_from_scoreboard, is_nba_cup_game
from src.features.reference import (
    NBA_TEAM_IDS,
    haversine_miles,
    home_arena,
    lookup_arena,
    normalize_arena,
)

LAKERS = 1610612747
WARRIORS = 1610612744
NUGGETS = 1610612743
JAZZ = 1610612762
KNICKS = 1610612752
TIP = date(2024, 11, 20)


def test_arena_table_covers_every_team_and_aliases() -> None:
    assert len(NBA_TEAM_IDS) == 30
    altitude = [team_id for team_id in NBA_TEAM_IDS if home_arena(team_id).elevation_ft >= ALTITUDE_FT]
    assert set(altitude) == {NUGGETS, JAZZ}
    assert normalize_arena("Crypto.com Arena") == "crypto com arena"
    assert lookup_arena("Staples Center") is lookup_arena("Crypto.com Arena")
    assert lookup_arena("Vivint Smart Home Arena") is home_arena(JAZZ)
    assert lookup_arena("Pepsi Center") is home_arena(NUGGETS)
    assert lookup_arena("T-Mobile Arena").team_id is None
    assert lookup_arena(None) is None
    assert lookup_arena("Not A Real Gym") is None
    assert home_arena(LAKERS).timezone == "America/Los_Angeles"
    assert home_arena(999999) is None

    chase = home_arena(WARRIORS)
    crypto = home_arena(LAKERS)
    same = haversine_miles(chase.latitude, chase.longitude, chase.latitude, chase.longitude)
    west = haversine_miles(crypto.latitude, crypto.longitude, chase.latitude, chase.longitude)
    east = haversine_miles(chase.latitude, chase.longitude, crypto.latitude, crypto.longitude)
    assert same == pytest.approx(0.0, abs=1e-6)
    assert west == pytest.approx(east)
    assert 300.0 < west < 420.0


def _poss(game_id: str, offense: int, points: float, *, garbage: bool = False) -> dict[str, object]:
    return {
        "game_id": game_id,
        "game_date": date(2024, 11, 1),
        "offense_team_id": offense,
        "points_scored": points,
        "is_garbage_time": garbage,
        "is_low_leverage": False,
    }


def test_hca_shrinks_team_edge_toward_the_league() -> None:
    games = pl.DataFrame(
        [
            {
                "game_id": "h1",
                "game_date": date(2024, 11, 1),
                "home_team_id": LAKERS,
                "away_team_id": WARRIORS,
                "arena": "Crypto.com Arena",
            },
            {
                "game_id": "h2",
                "game_date": date(2024, 11, 2),
                "home_team_id": KNICKS,
                "away_team_id": NUGGETS,
                "arena": "Madison Square Garden",
            },
            {
                "game_id": "slate",
                "game_date": TIP,
                "home_team_id": LAKERS,
                "away_team_id": WARRIORS,
                "arena": "Crypto.com Arena",
            },
        ]
    )
    possessions = pl.DataFrame(
        [
            _poss("h1", LAKERS, 1.2),
            _poss("h1", WARRIORS, 1.0),
            _poss("h1", LAKERS, 10.0, garbage=True),
            _poss("h2", KNICKS, 1.1),
            _poss("h2", NUGGETS, 1.0),
            _poss("slate", LAKERS, 50.0),
            _poss("slate", WARRIORS, 0.0),
        ]
    )
    possessions = possessions.with_columns(
        pl.when(pl.col("game_id") == "slate").then(pl.lit(TIP)).otherwise(pl.lit(date(2024, 11, 1))).alias("game_date")
    )
    matchups = pl.DataFrame(
        [
            {
                "game_id": "slate",
                "home_team_id": LAKERS,
                "away_team_id": WARRIORS,
                "arena": "Crypto.com Arena",
            },
            {"game_id": "new", "home_team_id": 99, "away_team_id": LAKERS, "arena": "Crypto.com Arena"},
        ]
    )
    rows = {row["game_id"]: row for row in matchup_context(games, possessions, matchups, target_date=TIP).iter_rows(named=True)}
    # One Lakers home game at +20 per 100, shrunk toward the +2.0 baseline, then clamped.
    raw = (20.0 + HCA_PRIOR_STRENGTH * HCA_BASELINE_PER_100) / (1 + HCA_PRIOR_STRENGTH)
    assert rows["slate"]["hca_pts_per_100"] == pytest.approx(
        min(max(raw, HCA_MIN_PER_100), HCA_MAX_PER_100)
    )
    assert HCA_MIN_PER_100 <= rows["slate"]["hca_pts_per_100"] <= HCA_MAX_PER_100
    assert rows["new"]["hca_pts_per_100"] == pytest.approx(HCA_BASELINE_PER_100)
    assert rows["slate"]["is_cup_game"] is False


def test_cup_group_date_and_schedule_label_mark_the_game() -> None:
    cup_night = date(2026, 11, 27)
    games = pl.DataFrame(
        [
            {
                "game_id": "cup",
                "game_date": date(2026, 11, 20),
                "home_team_id": LAKERS,
                "away_team_id": WARRIORS,
                "arena": "Crypto.com Arena",
            }
        ]
    )
    possessions = pl.DataFrame(
        schema={
            "game_id": pl.String,
            "offense_team_id": pl.Int64,
            "points_scored": pl.Float64,
            "is_garbage_time": pl.Boolean,
            "is_low_leverage": pl.Boolean,
        }
    )
    group = matchup_context(
        games,
        possessions,
        pl.DataFrame(
            [{"game_id": "cup", "home_team_id": LAKERS, "away_team_id": WARRIORS, "arena": "Crypto.com Arena"}]
        ),
        target_date=cup_night,
    ).row(0, named=True)
    assert group["is_cup_game"] is True

    labeled = matchup_context(
        games,
        possessions,
        pl.DataFrame(
            [
                {
                    "game_id": "ko",
                    "home_team_id": LAKERS,
                    "away_team_id": WARRIORS,
                    "arena": "Crypto.com Arena",
                    "gameLabel": "Emirates NBA Cup",
                    "seriesText": "West Quarterfinal",
                }
            ]
        ),
        target_date=date(2026, 12, 4),
    ).row(0, named=True)
    assert labeled["is_cup_game"] is True
    assert is_nba_cup_game(date(2026, 11, 28)) is False
    assert is_nba_cup_game(date(2026, 12, 4), "Emirates NBA Cup") is True
    assert is_nba_cup_game(date(2026, 12, 4), stored=False) is False

    loaded = games_from_scoreboard(
        [
            {
                "GAME_ID": "0022600999",
                "HOME_TEAM_ID": LAKERS,
                "VISITOR_TEAM_ID": WARRIORS,
                "GAME_STATUS_TEXT": "7:00 pm ET",
                "GAME_LABEL": "Emirates NBA Cup",
            }
        ],
        [],
        target_date=date(2026, 12, 4),
    )
    assert loaded[0].is_cup_game is True


def test_rest_cap_b2b_and_three_in_four() -> None:
    games = pl.DataFrame(
        [
            {"game_id": "a1", "game_date": date(2024, 11, 17), "home_team_id": LAKERS, "away_team_id": JAZZ, "arena": "Crypto.com Arena"},
            {"game_id": "a2", "game_date": date(2024, 11, 19), "home_team_id": JAZZ, "away_team_id": LAKERS, "arena": "Delta Center"},
            {"game_id": "b1", "game_date": date(2024, 11, 10), "home_team_id": NUGGETS, "away_team_id": WARRIORS, "arena": "Ball Arena"},
            {"game_id": "slate", "game_date": TIP, "home_team_id": LAKERS, "away_team_id": WARRIORS, "arena": "Crypto.com Arena"},
        ]
    )
    possessions = pl.DataFrame(
        schema={
            "game_id": pl.String,
            "offense_team_id": pl.Int64,
            "points_scored": pl.Float64,
            "is_garbage_time": pl.Boolean,
            "is_low_leverage": pl.Boolean,
        }
    )
    matchups = games.filter(pl.col("game_id") == "slate")
    row = matchup_context(games, possessions, matchups, target_date=TIP).row(0, named=True)
    assert row["home_b2b"] is True
    assert row["away_b2b"] is False
    assert row["home_3in4"] is True
    assert row["away_3in4"] is False
    assert row["rest_diff"] == pytest.approx(0 - 7)
    assert row["hca_pts_per_100"] is None


def test_travel_timezone_altitude_and_null_arena_fallback() -> None:
    games = pl.DataFrame(
        [
            {"game_id": "p1", "game_date": date(2024, 11, 18), "home_team_id": WARRIORS, "away_team_id": LAKERS, "arena": "Chase Center"},
            {"game_id": "p2", "game_date": date(2024, 11, 18), "home_team_id": NUGGETS, "away_team_id": JAZZ, "arena": None},
            {"game_id": "m1", "game_date": date(2024, 11, 1), "home_team_id": LAKERS, "away_team_id": WARRIORS, "arena": "Chase Center"},
            {"game_id": "m2", "game_date": date(2024, 11, 2), "home_team_id": LAKERS, "away_team_id": WARRIORS, "arena": "Chase Center"},
        ]
    )
    possessions = pl.DataFrame(
        schema={
            "game_id": pl.String,
            "offense_team_id": pl.Int64,
            "points_scored": pl.Float64,
            "is_garbage_time": pl.Boolean,
            "is_low_leverage": pl.Boolean,
        }
    )
    matchups = pl.DataFrame(
        [
            {"game_id": "den", "home_team_id": NUGGETS, "away_team_id": LAKERS, "arena": "Ball Arena"},
            {"game_id": "modal", "home_team_id": LAKERS, "away_team_id": KNICKS, "arena": None},
            {"game_id": "static", "home_team_id": JAZZ, "away_team_id": KNICKS, "arena": None},
        ]
    )
    rows = {
        row["game_id"]: row
        for row in matchup_context(games, possessions, matchups, target_date=TIP).iter_rows(named=True)
    }
    denver = home_arena(NUGGETS)
    chase = home_arena(WARRIORS)
    crypto = home_arena(LAKERS)
    assert rows["den"]["is_altitude"] is True
    assert rows["den"]["elevation_ft"] == pytest.approx(denver.elevation_ft)
    assert rows["den"]["elevation_delta_home"] == pytest.approx(0.0)
    assert rows["den"]["away_miles"] == pytest.approx(
        haversine_miles(chase.latitude, chase.longitude, denver.latitude, denver.longitude)
    )
    assert rows["den"]["away_tz_crossed"] == pytest.approx(
        utc_offset_hours(denver.timezone, TIP) - utc_offset_hours(chase.timezone, TIP)
    )
    assert rows["den"]["away_tz_crossed"] == pytest.approx(1.0)
    # Null previous building uses the host's static home (Jazz at Denver).
    assert rows["den"]["home_miles"] == pytest.approx(0.0)

    assert rows["modal"]["elevation_ft"] == pytest.approx(chase.elevation_ft)
    assert rows["modal"]["is_altitude"] is False
    assert rows["modal"]["home_miles"] == pytest.approx(0.0)
    assert rows["modal"]["away_miles"] is None
    assert rows["modal"]["home_tz_crossed"] == pytest.approx(0.0)

    delta = home_arena(JAZZ)
    assert rows["static"]["elevation_ft"] == pytest.approx(delta.elevation_ft)
    assert rows["static"]["is_altitude"] is True
    # Null road building follows that game's home team, so Utah flew from Denver.
    assert rows["static"]["home_miles"] == pytest.approx(
        haversine_miles(denver.latitude, denver.longitude, delta.latitude, delta.longitude)
    )
    assert rows["static"]["elevation_ft"] != pytest.approx(crypto.elevation_ft)
