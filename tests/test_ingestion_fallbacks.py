"""Box-score source fallback when data.nba.com drops ``pstsg``."""

from __future__ import annotations

import asyncio
from datetime import date

import requests

from src.ingestion.clients import (
    NbaDataClient,
    _nba_request_headers,
    boxscores_from_traditional_rows,
    possessions_from_actions,
)
from src.schemas import GameMeta, PlayerBoxScore

LEGACY = GameMeta(
    game_id="0022200001",
    season="2022-23",
    season_type="Regular Season",
    game_date=date(2022, 10, 18),
    home_team_id=1610612738,
    away_team_id=1610612755,
    status="Final",
)
GAME = GameMeta(
    game_id="0022500001",
    season="2025-26",
    season_type="Regular Season",
    game_date=date(2025, 10, 22),
    home_team_id=1610612738,
    away_team_id=1610612755,
    status="Final",
)
HOME = 1610612738
AWAY = 1610612755


def test_pstsg_keyerror_falls_back_to_stats_nba(monkeypatch) -> None:
    client = NbaDataClient(requests_per_second=1000)
    calls: list[str] = []

    class _Box:
        player_items = [
            {
                "player_id": 17,
                "team_id": HOME,
                "player_name": "Fallback",
                "min": "32:00",
                "pts": 21,
                "reb": 8,
                "ast": 4,
                "to": 2,
                "fg3m": 3,
                "fg3a": 7,
            }
        ]

    def pbp_game(game_id: str, resources: dict[str, str]):
        provider = resources["Boxscore"]
        calls.append(provider)
        if provider == "data_nba":
            raise KeyError("pstsg")
        box = _Box()

        class _Game:
            boxscore = box

        return _Game()

    def explode(game: GameMeta) -> list[PlayerBoxScore]:
        raise AssertionError("traditional v3 is only used after stats_nba fails")

    monkeypatch.setattr(client, "_pbp_game", pbp_game)
    monkeypatch.setattr("src.ingestion.clients.boxscores_from_traditional_v3", explode)
    rows = asyncio.run(client.fetch_player_boxscores(LEGACY))

    assert calls == ["data_nba", "stats_nba"]
    assert rows[0].player_id == 17
    assert rows[0].player_name == "Fallback"
    assert rows[0].points == 21
    assert rows[0].turnovers == 2
    assert rows[0].fg3m == 3
    assert rows[0].minutes == 32.0


def test_pstsg_keyerror_uses_traditional_v3_when_stats_nba_fails(monkeypatch) -> None:
    client = NbaDataClient(requests_per_second=1000)
    calls: list[str] = []

    def pbp_game(game_id: str, resources: dict[str, str]):
        calls.append(resources["Boxscore"])
        raise KeyError("pstsg")

    def traditional(game: GameMeta) -> list[PlayerBoxScore]:
        calls.append("v3")
        return boxscores_from_traditional_rows(
            game,
            [
                {
                    "personId": 44,
                    "teamId": AWAY,
                    "firstName": "Jay",
                    "familyName": "Rook",
                    "position": "G",
                    "minutes": "PT18M30.00S",
                    "points": 9,
                    "reboundsTotal": 2,
                    "reboundsOffensive": 0,
                    "reboundsDefensive": 2,
                    "assists": 1,
                    "steals": 1,
                    "blocks": 0,
                    "turnovers": 1,
                    "foulsPersonal": 2,
                    "fieldGoalsAttempted": 6,
                    "fieldGoalsMade": 3,
                    "threePointersAttempted": 4,
                    "threePointersMade": 2,
                    "freeThrowsAttempted": 2,
                    "freeThrowsMade": 1,
                    "plusMinusPoints": -3,
                }
            ],
        )

    monkeypatch.setattr(client, "_pbp_game", pbp_game)
    monkeypatch.setattr("src.ingestion.clients.boxscores_from_traditional_v3", traditional)
    rows = asyncio.run(client.fetch_player_boxscores(LEGACY))

    assert calls == ["data_nba", "stats_nba", "v3"]
    assert rows[0].player_name == "Jay Rook"
    assert rows[0].minutes == 18.5
    assert rows[0].fg3m == 2
    assert rows[0].plus_minus == -3


def test_possession_keyerror_uses_playbyplay_actions(monkeypatch) -> None:
    client = NbaDataClient(requests_per_second=1000)

    def pbp_game(game_id: str, resources: dict[str, str]):
        raise KeyError("pstsg")

    actions = [
        {
            "period": 1,
            "actionNumber": 1,
            "clock": "PT11M00.00S",
            "teamId": HOME,
            "actionType": "2pt",
            "shotResult": "Made",
            "scoreHome": 2,
            "scoreAway": 0,
        },
        {
            "period": 1,
            "actionNumber": 2,
            "clock": "PT10M20.00S",
            "teamId": AWAY,
            "actionType": "2pt",
            "shotResult": "Made",
            "scoreHome": 2,
            "scoreAway": 2,
        },
    ]
    monkeypatch.setattr(client, "_pbp_game", pbp_game)
    monkeypatch.setattr("src.ingestion.clients._playbyplay_v3_actions", lambda game_id: actions)
    rows = asyncio.run(client.fetch_possessions(LEGACY))

    assert [row.offense_team_id for row in rows] == [HOME, AWAY]
    assert [row.points_scored for row in rows] == [2, 2]
    assert rows[0].field_goals_made == 1
    assert rows[0].start_clock == "11:00"
    assert rows[0].end_clock == "11:00"
    assert rows[1].start_clock == "11:00"
    assert rows[1].end_clock == "10:20"


def test_modern_seasons_skip_pbpstats_v2(monkeypatch) -> None:
    client = NbaDataClient(requests_per_second=1000)
    calls: list[str] = []

    def pbp_game(game_id: str, resources: dict[str, str]):
        raise AssertionError(f"pbpstats should not load {game_id} {resources}")

    def traditional(game: GameMeta) -> list[PlayerBoxScore]:
        calls.append(f"box:{game.game_id}")
        return []

    def actions(game_id: str) -> list[dict[str, object]]:
        calls.append(f"pbp:{game_id}")
        return []

    monkeypatch.setattr(client, "_pbp_game", pbp_game)
    monkeypatch.setattr("src.ingestion.clients.boxscores_from_traditional_v3", traditional)
    monkeypatch.setattr("src.ingestion.clients._playbyplay_v3_actions", actions)
    modern = (
        GAME,
        GameMeta(
            game_id="0022600007",
            season="2026-27",
            season_type="Regular Season",
            game_date=date(2026, 11, 25),
            home_team_id=HOME,
            away_team_id=AWAY,
            status="Final",
        ),
    )
    for game in modern:
        assert asyncio.run(client.fetch_player_boxscores(game)) == []
        assert asyncio.run(client.fetch_possessions(game)) == []
    assert calls == [
        "box:0022500001",
        "pbp:0022500001",
        "box:0022600007",
        "pbp:0022600007",
    ]


def test_read_timeout_falls_back_to_v3_without_the_other_v2_source(monkeypatch) -> None:
    client = NbaDataClient(requests_per_second=1000)
    calls: list[str] = []

    def pbp_game(game_id: str, resources: dict[str, str]):
        calls.append(next(iter(resources.values())))
        raise requests.exceptions.ReadTimeout("stats.nba.com v2")

    def traditional(game: GameMeta) -> list[PlayerBoxScore]:
        calls.append("box-v3")
        return []

    def actions(game_id: str) -> list[dict[str, object]]:
        calls.append("pbp-v3")
        return []

    monkeypatch.setattr(client, "_pbp_game", pbp_game)
    monkeypatch.setattr("src.ingestion.clients.boxscores_from_traditional_v3", traditional)
    monkeypatch.setattr("src.ingestion.clients._playbyplay_v3_actions", actions)
    assert asyncio.run(client.fetch_player_boxscores(LEGACY)) == []
    assert asyncio.run(client.fetch_possessions(LEGACY)) == []
    assert calls == ["data_nba", "box-v3", "data_nba", "pbp-v3"]


def test_session_request_patch_does_not_stack() -> None:
    with _nba_request_headers():
        first = requests.Session.request
        assert getattr(first, "_nba_patched", False)
        with _nba_request_headers():
            assert requests.Session.request is first
    assert requests.Session.request is not first
    assert not getattr(requests.Session.request, "_nba_patched", False)


def test_playbyplay_actions_group_a_miss_and_a_defensive_rebound() -> None:
    actions = [
        {
            "period": 1,
            "actionNumber": 1,
            "clock": "PT09M00.00S",
            "teamId": HOME,
            "actionType": "3pt",
            "shotResult": "Missed",
        },
        {
            "period": 1,
            "actionNumber": 2,
            "clock": "PT08M40.00S",
            "teamId": AWAY,
            "actionType": "rebound",
            "subType": "defensive",
        },
    ]
    rows = possessions_from_actions(GAME, actions)
    assert len(rows) == 1
    assert rows[0].offense_team_id == HOME
    assert rows[0].three_point_attempts == 1
    assert rows[0].points_scored == 0
    assert rows[0].end_clock == "8:40"


def test_v3_rows_keep_the_clock_and_credit_threes_free_throws_and_boards() -> None:
    actions = [
        {
            "period": 1,
            "actionNumber": 1,
            "clock": "PT10M00.00S",
            "teamId": HOME,
            "actionType": "Missed Shot",
            "description": "MISS 3PT",
            "scoreHome": 0,
            "scoreAway": 0,
        },
        {
            "period": 1,
            "actionNumber": 2,
            "clock": "PT09M40.00S",
            "teamId": HOME,
            "actionType": "rebound",
            "description": "Offensive Rebound",
            "scoreHome": 0,
            "scoreAway": 0,
        },
        {
            "period": 1,
            "actionNumber": 3,
            "clock": "PT09M20.00S",
            "teamId": HOME,
            "actionType": "Made Shot",
            "description": "3PT jump shot",
            "scoreHome": 3,
            "scoreAway": 0,
        },
        {
            "period": 1,
            "actionNumber": 4,
            "clock": "PT09M00.00S",
            "teamId": AWAY,
            "actionType": "freethrow",
            "description": "Free Throw 1 of 2",
            "scoreHome": 3,
            "scoreAway": 0,
        },
        {
            "period": 1,
            "actionNumber": 5,
            "clock": "PT09M00.00S",
            "teamId": AWAY,
            "actionType": "freethrow",
            "description": "Free Throw 2 of 2",
            "scoreHome": 3,
            "scoreAway": 1,
        },
    ]
    rows = possessions_from_actions(GAME, actions)
    assert len(rows) == 2
    home, away = rows
    assert home.three_point_attempts == 2
    assert home.three_points_made == 1
    assert home.offensive_rebounds == 1
    assert home.points_scored == 3
    assert home.start_clock == "10:00"
    assert home.end_clock == "9:20"
    assert away.free_throw_attempts == 2
    assert away.free_throws_made == 1
    assert away.points_scored == 1
    assert away.start_clock == "9:20"
    assert away.end_clock == "9:00"
