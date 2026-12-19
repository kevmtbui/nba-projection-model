"""A 2026-27 date missing from the lake still prices from the latest priors."""

from __future__ import annotations

from datetime import date, datetime

import requests

from src.features.schedule import (
    fetch_live_games,
    games_from_odds_events,
    games_from_schedule_rows,
    games_from_scoreboard,
    merge_games,
)
from src.pipeline.runner import run_slate
from src.schemas import GameMeta, PlayerBoxScore, PossessionEvent
from src.storage import ParquetLake

TIP = date(2026, 11, 25)
PRIOR = date(2026, 4, 10)
PRIOR_SEASON = "2025-26"
CELTICS = 1610612738
SIXERS = 1610612755
LAKERS = 1610612747
RETURNER = 1001
NEWCOMER = 1002
ROOKIE = 1003
CUT = 1004
SIXER = 2001
GAME_ID = "0022600123"


def test_scoreboard_timeout_uses_the_odds_matchups() -> None:
    def timed_out(day: date) -> list[GameMeta]:
        raise requests.Timeout("nba_api timed out")

    def odds(day: date) -> list[GameMeta]:
        return games_from_odds_events(
            [
                {
                    "home_team": "Boston Celtics",
                    "away_team": "Philadelphia 76ers",
                    "commence_time": "2026-11-26T00:30:00Z",
                },
                {
                    "home_team": "Los Angeles Lakers",
                    "away_team": "Denver Nuggets",
                    "commence_time": "2026-11-26T03:00:00Z",
                },
            ],
            day,
        )

    games = fetch_live_games(TIP, loaders=(timed_out, timed_out, odds))
    assert [game.game_date for game in games] == [TIP, TIP]
    assert games[0].home_team_id == CELTICS
    assert games[0].away_team_tricode == "PHI"
    assert games[0].season == "2026-27"
    assert games[0].status == "Scheduled"
    assert games[1].home_team_tricode == "LAL"


def test_schedule_rows_keep_unplayed_games_and_played_rows_win() -> None:
    played = [
        GameMeta(
            game_id=GAME_ID,
            season="2026-27",
            game_date=TIP,
            home_team_id=CELTICS,
            away_team_id=SIXERS,
            home_score=110,
            away_score=99,
            status="Final",
        )
    ]
    scheduled = games_from_schedule_rows(
        [
            {
                "gameId": GAME_ID,
                "gameDateEst": "2026-11-25T00:00:00Z",
                "gameStatusText": "Final",
                "homeTeam_teamId": CELTICS,
                "awayTeam_teamId": SIXERS,
                "homeTeam_teamTricode": "BOS",
                "awayTeam_teamTricode": "PHI",
                "homeTeam_score": 1,
                "awayTeam_score": 1,
                "arenaName": "TD Garden",
            },
            {
                "gameId": "0022600456",
                "gameDateEst": "2026-11-26T00:00:00Z",
                "gameStatusText": "7:00 pm ET",
                "homeTeam_teamId": LAKERS,
                "awayTeam_teamId": CELTICS,
                "homeTeam_score": 0,
                "awayTeam_score": 0,
            },
            {
                "gameId": "0012600001",
                "gameDateEst": "2026-10-10T00:00:00Z",
                "gameStatusText": "Final",
                "homeTeam_teamId": CELTICS,
                "awayTeam_teamId": SIXERS,
            },
        ],
        season="2026-27",
        season_type="Regular Season",
    )
    merged = merge_games(played, scheduled)
    by_id = {game.game_id: game for game in merged}
    assert by_id[GAME_ID].home_score == 110
    assert by_id["0022600456"].status == "7:00 pm ET"
    assert by_id["0022600456"].home_score is None
    assert "0012600001" not in by_id


def test_tbd_schedule_rows_with_non_positive_team_ids_are_skipped() -> None:
    games = games_from_schedule_rows(
        [
            {
                "gameId": "0022600900",
                "gameDateEst": "2026-12-16T00:00:00Z",
                "gameStatusText": "TBD",
                "homeTeam_teamId": 0,
                "awayTeam_teamId": 0,
            },
            {
                "gameId": "",
                "gameDateEst": "2026-12-16T00:00:00Z",
                "homeTeam_teamId": CELTICS,
                "awayTeam_teamId": SIXERS,
            },
            {
                "gameId": "0022600901",
                "gameDateEst": "2026-12-16T00:00:00Z",
                "gameStatusText": "7:00 pm ET",
                "homeTeam_teamId": CELTICS,
                "awayTeam_teamId": SIXERS,
            },
        ],
        season="2026-27",
        season_type="Regular Season",
    )
    assert [game.game_id for game in games] == ["0022600901"]
    assert games[0].home_team_id == CELTICS
    assert games[0].away_team_id == SIXERS


def test_scoreboard_headers_build_a_slate_game() -> None:
    games = games_from_scoreboard(
        [
            {
                "GAME_ID": "0022600123",
                "HOME_TEAM_ID": CELTICS,
                "VISITOR_TEAM_ID": SIXERS,
                "GAME_STATUS_ID": 1,
                "GAME_STATUS_TEXT": "7:30 pm ET",
                "ARENA_NAME": "TD Garden",
            }
        ],
        [],
        target_date=TIP,
    )
    assert games[0].home_team_tricode == "BOS"
    assert games[0].away_team_tricode == "PHI"
    assert games[0].home_score is None
    assert games[0].arena == "TD Garden"
    assert games[0].season == "2026-27"


def test_run_slate_builds_a_2026_slate_from_the_latest_priors(
    tmp_path,
    monkeypatch,
) -> None:
    lake = _prior_lake(tmp_path / "lake")
    monkeypatch.setattr(
        "src.pipeline.runner.fetch_live_games",
        lambda target_date: [_scheduled_game()],
    )
    monkeypatch.setattr(
        "src.pipeline.runner.load_rosters",
        lambda team_ids, season: _roster(),
    )

    result = run_slate(
        TIP,
        10_000,
        lake=lake,
        offline=True,
        no_injuries=True,
        n_sims=24,
        seed=1,
        allow_stale_clock=True,
    )

    assert set(result.slate.games) == {GAME_ID}
    matchup = result.slate.games[GAME_ID]
    assert matchup.season == "2026-27"
    assert matchup.home_team_id == CELTICS
    assert matchup.away_team_id == SIXERS
    assert matchup.home.efg is not None
    assert matchup.home.season_games >= 1
    assert matchup.away.efg is not None

    simulation = result.simulations.games[GAME_ID]
    players = {(player.team_id, player.player_id): player.player_name for player in simulation.players}
    assert players[(CELTICS, RETURNER)] == "Returner"
    assert players[(CELTICS, NEWCOMER)] == "Newcomer"
    assert players[(CELTICS, ROOKIE)] == "Rookie"
    assert players[(SIXERS, SIXER)] == "Sixer"
    assert (CELTICS, CUT) not in players
    stored = list(lake.glob("games"))
    assert any("2026-11-25" in str(path) for path in stored)


def _prior_lake(root) -> ParquetLake:
    lake = ParquetLake(root=root)
    lake.write_games(
        [
            GameMeta(
                game_id="0022500007",
                season=PRIOR_SEASON,
                season_type="Regular Season",
                game_date=PRIOR,
                home_team_id=CELTICS,
                away_team_id=SIXERS,
                home_team_tricode="BOS",
                away_team_tricode="PHI",
                home_score=108,
                away_score=101,
                status="Final",
                arena="TD Garden",
                ingested_at=datetime(2026, 4, 10, 3, 0, 0),
            )
        ]
    )
    lake.write_possessions(
        [
            PossessionEvent(
                game_id="0022500007",
                season=PRIOR_SEASON,
                game_date=PRIOR,
                possession_number=1,
                period=1,
                offense_team_id=CELTICS,
                defense_team_id=SIXERS,
                start_clock="12:00",
                end_clock="11:20",
                start_score_margin=0,
                points_scored=2,
                field_goal_attempts=1,
                field_goals_made=1,
            ),
            PossessionEvent(
                game_id="0022500007",
                season=PRIOR_SEASON,
                game_date=PRIOR,
                possession_number=2,
                period=1,
                offense_team_id=SIXERS,
                defense_team_id=CELTICS,
                start_clock="11:20",
                end_clock="10:40",
                start_score_margin=-2,
                points_scored=3,
                field_goal_attempts=1,
                field_goals_made=1,
                three_point_attempts=1,
                three_points_made=1,
            ),
        ]
    )
    lake.write_boxscores(
        [
            _box(RETURNER, CELTICS, "Returner", minutes=34, fga=16, fgm=8),
            _box(CUT, CELTICS, "Cut", minutes=20, fga=8, fgm=3),
            _box(NEWCOMER, LAKERS, "Newcomer", minutes=31, fga=14, fgm=7),
            _box(SIXER, SIXERS, "Sixer", minutes=36, fga=15, fgm=6),
        ]
    )
    return lake


def _box(
    player_id: int,
    team_id: int,
    name: str,
    *,
    minutes: float,
    fga: int,
    fgm: int,
) -> PlayerBoxScore:
    return PlayerBoxScore(
        game_id="0022500007",
        season=PRIOR_SEASON,
        game_date=PRIOR,
        team_id=team_id,
        player_id=player_id,
        player_name=name,
        start_position="G" if minutes >= 30 else None,
        minutes=minutes,
        points=fgm * 2,
        rebounds=5,
        assists=4,
        fg3m=1,
        fg3a=4,
        fga=fga,
        fgm=fgm,
        fta=2,
        ftm=1,
        turnovers=2,
        fouls=2,
    )


def _scheduled_game() -> GameMeta:
    return GameMeta(
        game_id=GAME_ID,
        season="2026-27",
        season_type="Regular Season",
        game_date=TIP,
        home_team_id=CELTICS,
        away_team_id=SIXERS,
        home_team_tricode="BOS",
        away_team_tricode="PHI",
        status="7:30 pm ET",
        arena="TD Garden",
        ingested_at=datetime(2026, 11, 25, 12, 0, 0),
    )


def _roster():
    import polars as pl

    return pl.DataFrame(
        {
            "team_id": [CELTICS, CELTICS, CELTICS, SIXERS],
            "player_id": [RETURNER, NEWCOMER, ROOKIE, SIXER],
            "player_name": ["Returner", "Newcomer", "Rookie", "Sixer"],
        }
    )
