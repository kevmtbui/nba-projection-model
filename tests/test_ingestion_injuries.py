"""Injury-report name matching, parquet schema, and the live slate run."""

from __future__ import annotations

from datetime import date, datetime

import polars as pl
import pytest
from nba_api.stats.static import players as player_static
from nba_api.stats.static import teams as team_static

from src.ingestion.injuries import (
    INJURY_SCHEMA,
    ingest_injuries,
    map_injuries,
    parse_report_name,
    validate_injuries,
)
from src.pipeline.cli import main
from src.pipeline.runner import DEFAULT_SNAPSHOT
from src.schemas.boxscore import PlayerBoxScore
from src.schemas.game import GameMeta
from src.storage import ParquetLake

TIP = date(2024, 11, 20)
PRIOR = date(2024, 11, 18)
NEXT = date(2024, 11, 21)
SEASON = "2024-25"
GAME_ID = "0022400123"
HOME = 1610612738
AWAY = 1610612755
TATUM = 1628369
BROWN = 1627759
WHITE = 1628401
EMBIID = 203954
FALLBACK = 900001


def test_last_comma_first_maps_suffixes_and_lake_names(tmp_path) -> None:
    assert parse_report_name("James, LeBron") == "LeBron James"
    assert parse_report_name("Williams III, Robert") == "Robert Williams III"
    assert parse_report_name("Oubre Jr., Kelly") == "Kelly Oubre Jr."

    report = pl.DataFrame(
        [
            _row("James, LeBron", "Los Angeles Lakers", "Out"),
            _row("Williams III, Robert", "POR", "Doubtful"),
            _row("Oubre Jr., Kelly", "Philadelphia 76ers", "Questionable"),
            _row("Carter Jr., Wendell", "ORL", "Probable"),
            _row("Porter, Kevin", "Houston Rockets", "Out"),
            _row("Fallback Jr., Zzyzx", "BOS", "Out"),
            _row("Available, Guy", "Boston Celtics", "Available"),
        ]
    )
    matched, unmatched = map_injuries(report, target_date=TIP, lake=None)
    by_name = {match.player_name: match for match in matched}
    assert by_name["LeBron James"].player_id == _player_id("LeBron James")
    assert by_name["LeBron James"].team_id == _team_id("LAL")
    assert by_name["LeBron James"].status == "out"
    assert by_name["Robert Williams III"].player_id == _player_id("Robert Williams III")
    assert by_name["Robert Williams III"].status == "doubtful"
    assert by_name["Kelly Oubre Jr."].player_id == _player_id("Kelly Oubre Jr.")
    assert by_name["Wendell Carter Jr."].player_id == _player_id("Wendell Carter Jr.")
    assert by_name["Wendell Carter Jr."].team_id == _team_id("ORL")
    assert by_name["Kevin Porter"].player_id == _player_id("Kevin Porter")
    assert "Guy Available" not in by_name
    assert unmatched == ["Fallback Jr., Zzyzx (BOS)"]

    lake = _porter_lake(tmp_path)
    matched, unmatched = map_injuries(report, target_date=TIP, lake=lake)
    by_name = {match.player_name: match for match in matched}
    assert by_name["Kevin Porter Jr."].player_id == _player_id("Kevin Porter Jr.")
    assert by_name["Kevin Porter Jr."].team_id == _team_id("HOU")
    assert by_name["Zzyzx Fallback Jr."].player_id == FALLBACK
    assert by_name["Zzyzx Fallback Jr."].team_id == HOME
    assert unmatched == []


def test_injury_parquet_keeps_the_consumer_schema(tmp_path, capsys) -> None:
    with pytest.raises(ValueError, match="missing columns"):
        validate_injuries(pl.DataFrame({"team_id": [HOME]}))
    with pytest.raises(ValueError, match="status"):
        validate_injuries(
            pl.DataFrame(
                {
                    "team_id": [HOME],
                    "player_id": [TATUM],
                    "game_date": [TIP],
                    "status": ["available"],
                }
            )
        )

    kept = validate_injuries(
        pl.DataFrame(
            {
                "team_id": [HOME, HOME],
                "player_id": [TATUM, TATUM],
                "game_date": ["2024-11-20", "2024-11-20"],
                "status": [" Out ", "questionable"],
            }
        )
    )
    assert kept.schema == INJURY_SCHEMA
    assert kept.row(0, named=True) == {
        "team_id": HOME,
        "player_id": TATUM,
        "game_date": TIP,
        "status": "out",
    }

    lake = _slate_lake(tmp_path / "lake")
    path = ingest_injuries(TIP, lake=lake, root=tmp_path / "injuries", report=_slate_report())
    assert path == tmp_path / "injuries" / "date=2024-11-20" / "injuries.parquet"
    stored = pl.read_parquet(path)
    assert stored.schema == INJURY_SCHEMA
    assert stored.sort("player_id").rows(named=True) == [
        {"team_id": HOME, "player_id": FALLBACK, "game_date": TIP, "status": "out"},
        {"team_id": HOME, "player_id": BROWN, "game_date": TIP, "status": "questionable"},
        {"team_id": HOME, "player_id": TATUM, "game_date": TIP, "status": "out"},
        {"team_id": HOME, "player_id": WHITE, "game_date": TIP, "status": "probable"},
    ]
    captured = capsys.readouterr()
    assert "injuries date=2024-11-20 out=2" in captured.out
    assert f"{GAME_ID} out=2 Jayson Tatum (BOS), Zzyzx Fallback Jr. (BOS)" in captured.out
    assert "warning: unmatched out player: Notaplayer, Zed (Boston Celtics)" in captured.err


def test_run_applies_a_mocked_injury_report(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    lake = _slate_lake(tmp_path / "lake")
    monkeypatch.setattr("src.ingestion.injuries.INJURIES_DIR", tmp_path / "injuries")
    seen: list[date] = []

    def fake_report(target_date: date) -> pl.DataFrame:
        seen.append(target_date)
        return _slate_report()

    monkeypatch.setattr("src.ingestion.injuries.fetch_official_report", fake_report)
    code = main(
        [
            "run",
            "--date",
            TIP.isoformat(),
            "--bankroll",
            "10000",
            "--snapshot",
            str(DEFAULT_SNAPSHOT),
            "--allow-stale-clock",
            "--n-sims",
            "8",
            "--seed",
            "0",
            "--show-players",
            "--lake",
            str(lake.root),
            "--ledger",
            str(tmp_path / "ledger"),
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert seen == [TIP]
    assert f"{GAME_ID} out=2 Jayson Tatum (BOS), Zzyzx Fallback Jr. (BOS)" in captured.out
    assert "warning: unmatched out player: Notaplayer, Zed (Boston Celtics)" in captured.err
    summary, box = captured.out.split("bets=", 1)
    assert "Jayson Tatum" in summary
    assert "Jayson Tatum" not in box
    assert "Zzyzx Fallback Jr." not in box
    assert "Jaylen Brown" in box
    assert "Joel Embiid" in box

    stored = pl.read_parquet(tmp_path / "injuries" / "date=2024-11-20" / "injuries.parquet")
    assert set(stored.filter(pl.col("status") == "out")["player_id"].to_list()) == {TATUM, FALLBACK}
    from src.features import build_matchup_vectors

    slate = build_matchup_vectors(TIP, lake=lake, injuries=stored)
    assert slate.games[GAME_ID].home.usage_lost > 0.0
    assert slate.games[GAME_ID].away.usage_lost == 0.0


def test_offline_run_fetches_injuries_only_from_an_explicit_path(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    lake = _slate_lake(tmp_path / "lake")

    def boom(_target_date: date) -> pl.DataFrame:
        raise AssertionError("offline run must not fetch the injury report")

    monkeypatch.setattr("src.ingestion.injuries.fetch_official_report", boom)
    offline = [
        "run",
        "--date",
        TIP.isoformat(),
        "--bankroll",
        "10000",
        "--offline",
        "--allow-stale-clock",
        "--n-sims",
        "8",
        "--seed",
        "0",
        "--show-players",
        "--lake",
        str(lake.root),
        "--ledger",
        str(tmp_path / "ledger"),
    ]
    assert main(offline) == 0
    healthy = capsys.readouterr().out.split("bets=", 1)[1]
    assert "Jayson Tatum" in healthy
    assert "Derrick White" in healthy

    path = ingest_injuries(TIP, lake=lake, root=tmp_path / "injuries", report=_slate_report())
    capsys.readouterr()
    assert main([*offline, "--injuries", str(path), "--ledger", str(tmp_path / "ledger-out")]) == 0
    ruled_out = capsys.readouterr().out.split("bets=", 1)[1]
    assert "Jayson Tatum" not in ruled_out
    assert "Jaylen Brown" in ruled_out

    assert main([*offline, "--no-injuries", "--ledger", str(tmp_path / "ledger-skip")]) == 0
    skipped = capsys.readouterr().out.split("bets=", 1)[1]
    assert "Jayson Tatum" in skipped

    live = [arg for arg in offline if arg != "--offline"]
    live[live.index("--ledger") + 1] = str(tmp_path / "ledger-live")
    assert main([*live, "--no-injuries", "--snapshot", str(DEFAULT_SNAPSHOT)]) == 0
    assert "Jayson Tatum" in capsys.readouterr().out


def _row(name: str, team: str, status: str, on: date = TIP) -> dict[str, object]:
    return {
        "game_date": on,
        "team": team,
        "player_name": name,
        "current_status": status,
    }


def _slate_report() -> pl.DataFrame:
    return pl.DataFrame(
        [
            _row("Tatum, Jayson", "Boston Celtics", "Out"),
            _row("Brown, Jaylen", "Boston Celtics", "Questionable"),
            _row("White, Derrick", "Boston Celtics", "Probable"),
            _row("Fallback Jr., Zzyzx", "Boston Celtics", "Out"),
            _row("Notaplayer, Zed", "Boston Celtics", "Out"),
            _row("Embiid, Joel", "Philadelphia 76ers", "Available"),
            _row("White, Derrick", "Boston Celtics", "Out", NEXT),
        ]
    )


def _player_id(full_name: str) -> int:
    found = [row for row in player_static.get_players() if row["full_name"] == full_name]
    assert len(found) == 1
    return int(found[0]["id"])


def _team_id(abbreviation: str) -> int:
    found = [row for row in team_static.get_teams() if row["abbreviation"] == abbreviation]
    assert len(found) == 1
    return int(found[0]["id"])


def _porter_lake(tmp_path) -> ParquetLake:
    lake = ParquetLake(root=tmp_path / "porter")
    houston = _team_id("HOU")
    lake.write_games(
        [
            GameMeta(
                game_id="0022400001",
                season=SEASON,
                game_date=PRIOR,
                home_team_id=houston,
                away_team_id=HOME,
                home_team_tricode="HOU",
                away_team_tricode="BOS",
            )
        ]
    )
    lake.write_boxscores(
        [
            _box("0022400001", houston, _player_id("Kevin Porter Jr."), "Kevin Porter Jr."),
            _box("0022400001", HOME, FALLBACK, "Zzyzx Fallback Jr."),
        ]
    )
    return lake


def _slate_lake(root) -> ParquetLake:
    lake = ParquetLake(root=root)
    lake.write_games(
        [
            _game("0022400100", PRIOR, 110, 104),
            _game(GAME_ID, TIP, None, None),
        ]
    )
    lake.write_boxscores(
        [
            _box("0022400100", HOME, TATUM, "Jayson Tatum", minutes=36, fga=20),
            _box("0022400100", HOME, BROWN, "Jaylen Brown", minutes=32, fga=15),
            _box("0022400100", HOME, WHITE, "Derrick White", minutes=24, fga=10),
            _box("0022400100", HOME, FALLBACK, "Zzyzx Fallback Jr.", minutes=20, fga=8),
            _box("0022400100", AWAY, EMBIID, "Joel Embiid", minutes=34, fga=18),
        ]
    )
    return lake


def _game(game_id: str, on: date, home_score: int | None, away_score: int | None) -> GameMeta:
    return GameMeta(
        game_id=game_id,
        season=SEASON,
        season_type="Regular Season",
        game_date=on,
        home_team_id=HOME,
        away_team_id=AWAY,
        home_team_tricode="BOS",
        away_team_tricode="PHI",
        home_score=home_score,
        away_score=away_score,
        arena="TD Garden",
        ingested_at=datetime(2024, 11, 20, 3, 0, 0),
    )


def _box(
    game_id: str,
    team_id: int,
    player_id: int,
    player_name: str,
    *,
    minutes: float = 20.0,
    fga: int = 8,
) -> PlayerBoxScore:
    return PlayerBoxScore(
        game_id=game_id,
        season=SEASON,
        game_date=PRIOR,
        team_id=team_id,
        player_id=player_id,
        player_name=player_name,
        start_position="F",
        minutes=minutes,
        points=15,
        rebounds=5,
        assists=3,
        fg3m=1,
        fga=fga,
        fgm=6,
        fta=2,
        ftm=1,
        turnovers=1,
        fouls=2,
        plus_minus=4,
    )
