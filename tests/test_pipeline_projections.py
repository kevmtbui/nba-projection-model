"""Simulated box scores, projection PNGs, and chart attachments."""

from __future__ import annotations

import json
import socket
from datetime import date, datetime
from pathlib import Path

import httpx
import pytest

from src.features.schema import MatchupSlate, MatchupVector
from src.markets import load_snapshot, normalize
from src.pipeline.boxscore import format_player_box_scores, game_boxes, market_lines
from src.pipeline.charts import implied_team_scores, percentile_whiskers, top_rotation, write_projection_charts
from src.pipeline.cli import main
from src.pipeline.discord import post_embeds
from src.pipeline.runner import DEFAULT_SNAPSHOT
from src.schemas.boxscore import PlayerBoxScore
from src.schemas.game import GameMeta
from src.simulation.schema import (
    GameSimulation,
    MarginDistribution,
    PlayerStatDistribution,
    QuantileSet,
    SlateSimulation,
    StatSummary,
    TeamTotalDistribution,
    TotalDistribution,
)
from src.storage import ParquetLake

TIP = date(2024, 11, 20)
PRIOR = date(2024, 11, 18)
SEASON = "2024-25"
GAME_ID = "0022400123"
HOME = 1610612738
AWAY = 1610612755
WEBHOOK = "https://discord.test/api/webhooks/1/abc"
PICKS = "https://discord.test/api/webhooks/2/picks"


def test_box_score_sorts_by_minutes_and_keeps_every_player() -> None:
    slate, simulations, pairs = _hand_slate()
    text = format_player_box_scores(simulations, slate, pairs)

    assert f"{GAME_ID}  Philadelphia 76ers @ Boston Celtics" in text
    assert "MIN" in text and "PTS" in text and "REB" in text
    assert "AST" in text and "3PM" in text
    home = _rows(text, "Boston Celtics")
    away = _rows(text, "Philadelphia 76ers")
    assert [name for name, _minutes in home] == [f"M{minutes}" for minutes in (40, 36, 32, 28)]
    assert [minutes for _name, minutes in home] == [40.0, 36.0, 32.0, 28.0]
    assert away == [("Embiid", 35.0)]
    box = game_boxes(simulations, slate, pairs)[0]
    assert [player.player_name for player in top_rotation(box.home.players)] == [
        f"M{minutes}" for minutes in (40, 36, 32, 28, 24, 20, 18, 16)
    ]
    assert len(box.home.players) == 10


def test_market_lines_and_whiskers_follow_the_offline_snapshot() -> None:
    lines = market_lines(normalize(load_snapshot(DEFAULT_SNAPSHOT)), "22400123")
    assert lines.spread == pytest.approx(-6.5)
    assert lines.total == pytest.approx(224.5)
    assert lines.home_name == "Boston Celtics"
    assert lines.away_name == "Philadelphia 76ers"
    home, away = implied_team_scores(lines.spread, lines.total)
    assert home == pytest.approx(115.5)
    assert away == pytest.approx(109.0)
    assert percentile_whiskers(10.0, 6.0, 12.0) == (4.0, 2.0)
    assert percentile_whiskers(10.0, 12.0, 14.0) == (0.0, 4.0)


def test_charts_write_a_png(tmp_path: Path) -> None:
    slate, simulations, pairs = _hand_slate()
    written = write_projection_charts(simulations, slate=slate, pairs=pairs, root=tmp_path / "reports")
    assert written == [tmp_path / "reports" / "date=2024-11-20" / "slate_projections.png"]
    payload = written[0].read_bytes()
    assert payload.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(payload) > 1000


def test_offline_run_prints_players_and_attaches_the_chart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("src.pipeline.cli._posted", list)  # routing only
    _refuse_sockets(monkeypatch)
    monkeypatch.delenv("DISCORD_PICKS_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("DISCORD_BOT_TOKEN", raising=False)
    monkeypatch.delenv("DISCORD_CHANNEL_ID", raising=False)
    lake = _seed(tmp_path / "lake")
    reports = tmp_path / "reports"
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(204)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        code = main(
            [
                "run",
                "--date",
                TIP.isoformat(),
                "--bankroll",
                "10000",
                "--offline",
                "--allow-stale-clock",
                "--n-sims",
                "48",
                "--seed",
                "0",
                "--show-players",
                "--charts",
                "--discord",
                "--discord-url",
                WEBHOOK,
                "--lake",
                str(lake.root),
                "--ledger",
                str(tmp_path / "ledger"),
                "--reports",
                str(reports),
            ],
            client=client,
        )
    captured = capsys.readouterr()
    assert code == 0
    assert captured.err == ""
    output = captured.out
    assert output.index("bets=") < output.index("MIN")
    assert f"{GAME_ID}  Philadelphia 76ers @ Boston Celtics" in output
    for header in ("MIN", "PTS", "REB", "AST", "3PM"):
        assert header in output
    assert "George" not in output
    for team, names in (("Boston Celtics", ("Tatum", "Brown", "White")), ("Philadelphia 76ers", ("Embiid", "Maxey"))):
        rows = _rows(output, team)
        assert [name for name, _minutes in rows] == list(names)
        minutes = [value for _name, value in rows]
        assert minutes == sorted(minutes, reverse=True)
        assert minutes[0] > minutes[-1]

    chart = reports / "date=2024-11-20" / "slate_projections.png"
    assert f"chart={chart}" in output
    assert chart.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert len(seen) == 1
    assert str(seen[0].url) == WEBHOOK
    request = seen[0]
    assert request.headers["content-type"].startswith("application/json")
    assert b"slate_projections.png" not in request.content
    assert b"\x89PNG" not in request.content
    assert b'name="files[0]"' not in request.content
    assert b"files[" not in request.content
    assert b"$10,000.00" not in request.content
    assert b" | Total " not in request.content
    body = json.loads(request.content)
    assert body["files"] == []
    assert len(body["embeds"]) == 1
    description = body["embeds"][0]["description"]
    assert body["embeds"][0]["title"] == "NBA Model Output — 2024-11-20"
    assert description.startswith("**Bets:")
    assert "PRA" not in description
    assert len(description) <= 4096


def test_run_discord_posts_charts_privately_and_picks_publicly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("src.pipeline.cli._posted", list)  # routing only
    _refuse_sockets(monkeypatch)
    monkeypatch.delenv("DISCORD_BOT_TOKEN", raising=False)
    monkeypatch.delenv("DISCORD_CHANNEL_ID", raising=False)
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", WEBHOOK)
    monkeypatch.setenv("DISCORD_PICKS_WEBHOOK_URL", PICKS)
    lake = _seed(tmp_path / "lake")
    reports = tmp_path / "reports"
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(204)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        code = main(
            [
                "run",
                "--date",
                TIP.isoformat(),
                "--bankroll",
                "10000",
                "--offline",
                "--allow-stale-clock",
                "--n-sims",
                "48",
                "--seed",
                "0",
                "--charts",
                "--discord",
                "--lake",
                str(lake.root),
                "--ledger",
                str(tmp_path / "ledger"),
                "--reports",
                str(reports),
            ],
            client=client,
        )
    assert code == 0
    assert [str(request.url) for request in seen] == [WEBHOOK, PICKS]
    private = seen[0]
    public = seen[-1]
    assert private.headers["content-type"].startswith("application/json")
    assert b"\x89PNG" not in private.content
    assert b"slate_projections.png" not in private.content
    assert b"slate_edges.png" not in private.content
    assert b"files[" not in private.content
    private_body = json.loads(private.content)
    assert private_body["files"] == []
    assert len(private_body["embeds"]) == 1
    private_text = private_body["embeds"][0]["description"]
    assert private_text.startswith("**Bets:")
    assert "PRA" not in private_text
    assert len(private_text) <= 4096
    assert " | Total " not in private_text
    assert public.headers["content-type"].startswith("application/json")
    assert "NBA Model Picks — 2024-11-20".encode() in public.content
    assert b"1u = 1% bankroll" in public.content
    assert b"Balance: $100.00" in public.content
    assert b"10,000" not in public.content
    assert b"\x89PNG" not in public.content
    assert b"slate_projections.png" not in public.content

    monkeypatch.delenv("DISCORD_PICKS_WEBHOOK_URL")
    seen.clear()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert main(
            [
                "run",
                "--date",
                TIP.isoformat(),
                "--bankroll",
                "10000",
                "--offline",
                "--allow-stale-clock",
                "--n-sims",
                "48",
                "--seed",
                "0",
                "--charts",
                "--discord",
                "--lake",
                str(lake.root),
                "--ledger",
                str(tmp_path / "ledger"),
                "--reports",
                str(reports),
            ],
            client=client,
        ) == 0
    assert [str(request.url) for request in seen] == [WEBHOOK]
    assert json.loads(seen[0].content)["embeds"][0]["description"].startswith("**Bets:")


def test_empty_offline_slate_stays_a_slip(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    reports = tmp_path / "reports"
    code = main(
        [
            "run",
            "--date",
            TIP.isoformat(),
            "--bankroll",
            "10000",
            "--offline",
            "--allow-stale-clock",
            "--n-sims",
            "8",
            "--show-players",
            "--charts",
            "--lake",
            str(tmp_path / "empty"),
            "--ledger",
            str(tmp_path / "ledger"),
            "--reports",
            str(reports),
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert "bets=0" in captured.out
    assert "Minutes" not in captured.out
    assert "chart=" not in captured.out
    assert list(reports.glob("**/*.png")) == []


def test_chart_attachment_keeps_json_when_there_are_no_files(tmp_path: Path) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(204)

    embeds = [{"title": "Slate 2024-11-20", "description": "0 bets", "fields": []}]
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        post_embeds(embeds, url=WEBHOOK, client=client)
        paths = []
        for index in range(11):
            path = tmp_path / f"game{index:02d}_projections.png"
            path.write_bytes(b"\x89PNG\r\n\x1a\n" + bytes([index]))
            paths.append(path)
        post_embeds(embeds, url=WEBHOOK, client=client, files=paths)

    assert seen[0].headers["content-type"].startswith("application/json")
    assert b"files[0]" not in seen[0].content
    assert len(seen) == 3
    first, second = seen[1], seen[2]
    assert first.headers["content-type"].startswith("multipart/form-data")
    assert second.headers["content-type"].startswith("multipart/form-data")
    assert b"Slate 2024-11-20" in first.content
    assert first.content.count(b'name="files[') == 10
    assert b"projection charts" in second.content
    assert b"Slate 2024-11-20" not in second.content
    assert second.content.count(b'name="files[') == 1


def _rows(text: str, team: str) -> list[tuple[str, float]]:
    lines = text.splitlines()
    start = next(index for index, line in enumerate(lines) if line.strip() == team)
    rows: list[tuple[str, float]] = []
    for line in lines[start + 1 :]:
        if not line.strip():
            break
        if line.startswith("Player") or set(line.replace(" ", "")) <= {"-"}:
            continue
        parts = line.split()
        if len(parts) < 7:
            break
        try:
            minutes = float(parts[1])
        except ValueError:
            break
        rows.append((parts[0], minutes))
    return rows


def _hand_slate() -> tuple[MatchupSlate, SlateSimulation, list]:
    home_players = [
        _player(100 + index, HOME, f"M{minutes}", minutes, points=minutes / 2)
        for index, minutes in enumerate((40, 36, 32, 28, 24, 20, 18, 16, 14, 12))
    ]
    players = [*home_players, _player(200, AWAY, "Embiid", 35, points=28)]
    game = GameSimulation(
        game_id=GAME_ID,
        n_sims=32,
        seed=0,
        margin=_margin(),
        total=_total(),
        home_total=_team_total("home", 112.0),
        away_total=_team_total("away", 108.0),
        players=players,
    )
    slate = MatchupSlate(
        target_date=TIP,
        feature_cutoff=TIP,
        games={
            GAME_ID: MatchupVector(
                game_id=GAME_ID,
                season=SEASON,
                home_team_id=HOME,
                away_team_id=AWAY,
            )
        },
    )
    simulations = SlateSimulation(target_date=TIP, games={GAME_ID: game})
    return slate, simulations, normalize(load_snapshot(DEFAULT_SNAPSHOT))


def _seed(root: Path) -> ParquetLake:
    lake = ParquetLake(root=root)
    lake.write_games(
        [
            _game("0022400100", PRIOR, home_score=110, away_score=104),
            _game(GAME_ID, TIP, home_score=None, away_score=None),
        ]
    )
    boxes = []
    for player_id, team_id, name, minutes in (
        (1, HOME, "Tatum", 36.0),
        (2, HOME, "Brown", 30.0),
        (3, HOME, "White", 22.0),
        (4, AWAY, "Embiid", 35.0),
        (5, AWAY, "Maxey", 28.0),
        (6, AWAY, "George", 18.0),
    ):
        boxes.append(
            PlayerBoxScore(
                game_id="0022400100",
                season=SEASON,
                game_date=PRIOR,
                team_id=team_id,
                player_id=player_id,
                player_name=name,
                start_position="F",
                minutes=minutes,
                points=20,
                rebounds=6,
                assists=4,
                fg3m=2,
                fga=12,
            )
        )
    lake.write_boxscores(boxes)
    return lake


def _game(game_id: str, on: date, *, home_score: int | None, away_score: int | None) -> GameMeta:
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


def _player(player_id: int, team_id: int, name: str, minutes: float, *, points: float) -> PlayerStatDistribution:
    return PlayerStatDistribution(
        player_id=player_id,
        team_id=team_id,
        player_name=name,
        points=_stat(points),
        rebounds=_stat(8.0),
        assists=_stat(4.0),
        fg3m=_stat(2.0),
        pra=_stat(points + 12.0),
        minutes=_stat(minutes),
    )


def _stat(mean: float) -> StatSummary:
    return StatSummary(
        mean=mean,
        quantiles=QuantileSet(
            q=[0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95],
            value=[mean * 0.4, mean * 0.6, mean * 0.8, mean, mean * 1.2, mean * 1.4, mean * 1.6],
        ),
    )


def _margin() -> MarginDistribution:
    return MarginDistribution(
        mean=4.0,
        quantiles=QuantileSet(q=[0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95], value=[-10, -6, -2, 4, 8, 12, 16]),
        median_home_margin=4.0,
        fair_home_spread=-4.0,
        home_win_prob=0.6,
        away_win_prob=0.4,
        tie_prob=0.0,
        margin_points=[-2, 4, 8],
        margin_pmf=[0.2, 0.5, 0.3],
    )


def _total() -> TotalDistribution:
    return TotalDistribution(
        mean=220.0,
        quantiles=_stat(220.0).quantiles,
        total_points=[216, 220, 224],
        over_prob=[1.0, 0.55, 0.2],
    )


def _team_total(side: str, mean: float) -> TeamTotalDistribution:
    return TeamTotalDistribution(
        side=side,
        mean=mean,
        quantiles=_stat(mean).quantiles,
        points=[int(mean) - 2, int(mean), int(mean) + 2],
        pmf=[0.25, 0.5, 0.25],
    )


def _refuse_sockets(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("projection test must not open a socket")

    monkeypatch.setattr(socket, "create_connection", refuse)
