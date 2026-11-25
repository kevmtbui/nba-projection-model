"""Box-score source fallback when data.nba.com drops ``pstsg``."""

from __future__ import annotations

import asyncio
from datetime import date

from src.ingestion.clients import (
    NbaDataClient,
    boxscores_from_traditional_rows,
    possessions_from_actions,
)
from src.schemas import GameMeta, PlayerBoxScore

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
    rows = asyncio.run(client.fetch_player_boxscores(GAME))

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
    rows = asyncio.run(client.fetch_player_boxscores(GAME))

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
    rows = asyncio.run(client.fetch_possessions(GAME))

    assert [row.offense_team_id for row in rows] == [HOME, AWAY]
    assert [row.points_scored for row in rows] == [2, 2]
    assert rows[0].field_goals_made == 1
    assert rows[0].start_clock == "11:00"
    assert rows[0].end_clock == "11:00"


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
