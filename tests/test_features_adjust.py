"""Slice 4: positional buckets and schedule-adjusted matchup eFG."""

from __future__ import annotations

from datetime import date

import polars as pl
import pytest

from src.features.adjust import player_position_buckets, team_adjusted_efg

TIP = date(2024, 11, 20)
A, B, C, D, W, E = 1, 2, 3, 4, 5, 6
# Makes out of 100. A only faces the weak defense; B's lower number is against the elite.
SCHEDULE = (
    (A, W, 70),
    (C, W, 66),
    (D, W, 66),
    (B, E, 55),
    (C, E, 40),
    (D, E, 40),
)
REPEATS = 20


def _box(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "game_id": "0022400001",
        "season": "2024-25",
        "game_date": date(2024, 11, 1),
        "team_id": 1,
        "player_id": 1,
        "start_position": "PG",
        "minutes": 30.0,
        "assists": 5.0,
        "fga": 0.0,
        "fgm": 0.0,
        "fg3m": 0.0,
    }
    base.update(overrides)
    return base


def _game(
    game_id: str,
    game_date: date,
    home: int,
    away: int,
    *,
    season: str = "2024-25",
) -> dict[str, object]:
    return {
        "game_id": game_id,
        "season": season,
        "game_date": game_date,
        "home_team_id": home,
        "away_team_id": away,
    }


def _schedule_frames() -> tuple[pl.DataFrame, pl.DataFrame]:
    games: list[dict[str, object]] = []
    boxes: list[dict[str, object]] = []
    index = 0
    for _repeat in range(REPEATS):
        for offense, defense, makes in SCHEDULE:
            game_date = date(2024, 11, 1)
            game_id = f"002240{index:04d}"
            fga = 100.0
            games.append(_game(game_id, game_date, offense, defense))
            boxes.append(
                _box(
                    game_id=game_id,
                    game_date=game_date,
                    team_id=offense,
                    player_id=offense,
                    fga=fga,
                    fgm=float(makes),
                )
            )
            index += 1
    return pl.DataFrame(games), pl.DataFrame(boxes)


def _hats(games: pl.DataFrame, boxes: pl.DataFrame, matchups: pl.DataFrame) -> dict[tuple[int, int], dict]:
    projected = team_adjusted_efg(boxes, games, matchups, target_date=TIP)
    return {
        (row["team_id"], row["opponent_id"]): row for row in projected.iter_rows(named=True)
    }


def test_schedule_adjustment_rewards_beating_elite_perimeter_defenses() -> None:
    games, boxes = _schedule_frames()
    matchups = pl.DataFrame(
        {
            "game_id": ["0022409001", "0022409002", "0022409003", "0022409004"],
            "home_team_id": [C, C, B, A],
            "away_team_id": [W, E, W, W],
        }
    )
    hats = _hats(games, boxes, matchups)
    # Same offense, higher projection against the weak perimeter defense.
    assert hats[(C, W)]["efg_hat_pg"] > hats[(C, E)]["efg_hat_pg"]
    # B's raw eFG is 0.55 and A's is 0.70, but B did it against the elite defense.
    assert hats[(B, W)]["efg_hat_pg"] > hats[(A, W)]["efg_hat_pg"]


def test_fga_below_10_and_older_seasons_stay_out_of_the_fit() -> None:
    games = pl.DataFrame(
        [
            _game("0022300001", date(2024, 1, 5), 10, 20, season="2023-24"),
            _game("0022400001", date(2024, 11, 1), 10, 20),
            _game("0022200001", date(2023, 1, 5), 10, 20, season="2022-23"),
            _game("0022400002", date(2024, 11, 2), 10, 20),
            _game("0022400099", TIP, 10, 20),
        ]
    )
    boxes = pl.DataFrame(
        [
            _box(game_id="0022300001", season="2023-24", game_date=date(2024, 1, 5), team_id=10, player_id=10, fga=20, fgm=10),
            _box(game_id="0022400001", game_date=date(2024, 11, 1), team_id=10, player_id=10, fga=20, fgm=10),
            _box(game_id="0022200001", season="2022-23", game_date=date(2023, 1, 5), team_id=10, player_id=10, fga=100, fgm=10),
            _box(game_id="0022400002", game_date=date(2024, 11, 2), team_id=10, player_id=10, fga=9, fgm=9),
            _box(game_id="0022400099", game_date=TIP, team_id=10, player_id=10, fga=20, fgm=20),
        ]
    )
    matchup = pl.DataFrame({"game_id": ["0022408001"], "home_team_id": [10], "away_team_id": [20]})
    kept = _hats(games, boxes, matchup)[(10, 20)]
    assert kept["efg_hat_pg"] == pytest.approx(0.5)

    added = pl.concat(
        [
            games,
            pl.DataFrame([_game("0022400003", date(2024, 11, 3), 10, 20)]),
        ]
    )
    added_boxes = pl.concat(
        [
            boxes,
            pl.DataFrame(
                [_box(game_id="0022400003", game_date=date(2024, 11, 3), team_id=10, player_id=10, fga=10, fgm=10)]
            ),
        ]
    )
    moved = _hats(added, added_boxes, matchup)[(10, 20)]
    # Two 0.50 games plus one 1.00 game at the FGA floor.
    assert moved["efg_hat_pg"] == pytest.approx(2 / 3)


def test_unseen_team_uses_league_efg_and_empty_bucket_is_null() -> None:
    games, boxes = _schedule_frames()
    league = sum(makes for _offense, _defense, makes in SCHEDULE) / (100 * len(SCHEDULE))
    matchups = pl.DataFrame(
        {
            "game_id": ["0022407001", "0022407002", "0022407003"],
            "home_team_id": [99, C, C],
            "away_team_id": [98, 99, W],
        }
    )
    hats = _hats(games, boxes, matchups)
    unseen = hats[(99, 98)]
    assert unseen["efg_hat_pg"] == pytest.approx(league)
    assert unseen["efg_hat_sg"] is None
    assert unseen["efg_hat_wing"] is None
    assert unseen["efg_hat_big"] is None
    # Known offense vs an unseen defense keeps the offensive coefficient only.
    assert hats[(C, 99)]["efg_hat_pg"] != pytest.approx(league)
    assert hats[(C, W)]["efg_hat_pg"] > hats[(C, 99)]["efg_hat_pg"]


def test_modal_position_before_tip_and_generic_guards() -> None:
    rows = [
        _box(game_id="g1", game_date=date(2024, 11, 1), player_id=10, start_position="PG"),
        _box(game_id="g2", game_date=date(2024, 11, 2), player_id=10, start_position="PG"),
        _box(game_id="g3", game_date=date(2024, 11, 3), player_id=10, start_position="SG"),
        _box(game_id="g4", game_date=TIP, player_id=10, start_position="C"),
        _box(game_id="g5", game_date=date(2024, 11, 1), player_id=11, team_id=1, start_position="G", assists=8, minutes=20),
        _box(game_id="g6", game_date=date(2024, 11, 2), player_id=11, team_id=1, start_position="G", assists=8, minutes=20),
        _box(game_id="g7", game_date=date(2024, 11, 1), player_id=12, team_id=1, start_position="G", assists=2, minutes=20),
        _box(game_id="g8", game_date=date(2024, 11, 2), player_id=12, team_id=1, start_position="G", assists=2, minutes=20),
        _box(game_id="g9", game_date=date(2024, 11, 1), player_id=19, team_id=2, start_position="G", assists=1, minutes=20),
        _box(game_id="g10", game_date=date(2024, 11, 1), player_id=13, start_position="F"),
        _box(game_id="g11", game_date=date(2024, 11, 1), player_id=16, start_position="SF"),
        _box(game_id="g12", game_date=date(2024, 11, 1), player_id=15, start_position="PF"),
        _box(game_id="g13", game_date=date(2024, 11, 1), player_id=14, start_position="C"),
        _box(game_id="g14", game_date=date(2024, 11, 1), player_id=18, start_position=""),
        _box(game_id="g15", game_date=date(2024, 11, 1), player_id=17, start_position="PG"),
        _box(game_id="g16", game_date=TIP, player_id=17, start_position="C"),
        _box(game_id="g17", game_date=TIP, player_id=17, start_position="C"),
    ]
    buckets = {
        row["player_id"]: row["bucket"]
        for row in player_position_buckets(pl.DataFrame(rows), target_date=TIP).iter_rows(named=True)
    }
    assert buckets[10] == "PG"
    assert buckets[11] == "PG"
    assert buckets[12] == "SG"
    assert buckets[19] == "PG"
    assert buckets[13] == "Wing"
    assert buckets[16] == "Wing"
    assert buckets[15] == "Big"
    assert buckets[14] == "Big"
    assert buckets[17] == "PG"
    assert 18 not in buckets
