"""Slip and ledger Discord embeds through an httpx mock transport."""

from __future__ import annotations

import json
import socket
from datetime import date

import httpx
import pytest

from src.markets.schema import MarketKey, Side
from src.pipeline.cli import main
from src.pipeline.discord import post_report, post_slip, report_embeds, slip_embeds
from src.pipeline.schema import LedgerReport
from src.sizing import SizingConfig
from src.sizing.schema import BetRecommendation, BetSlip, Exposure, GameExposure

TIP = date(2024, 11, 20)
BANKROLL = 10_000.0
WEBHOOK = "https://discord.test/api/webhooks/1/abc"
GAME_ID = "0022400123"


def test_slip_and_ledger_embeds_post_without_a_socket(monkeypatch: pytest.MonkeyPatch) -> None:
    _refuse_sockets(monkeypatch)
    _clear_env(monkeypatch)
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", WEBHOOK)
    slept: list[float] = []
    monkeypatch.setattr("src.pipeline.discord.time.sleep", slept.append)

    slip = _slip(1)
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if len(seen) == 1:
            return httpx.Response(429, json={"retry_after": 0})
        return httpx.Response(204)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        response = post_slip(slip, client=client)
    assert response.status_code == 204
    assert slept == [0.0]
    assert len(seen) == 2
    assert str(seen[-1].url) == WEBHOOK
    assert "authorization" not in seen[-1].headers
    body = json.loads(seen[-1].content)
    embeds = body["embeds"]
    assert len(embeds) <= 10
    assert _measure(embeds) <= 6000
    blob = json.dumps(embeds)
    assert "2024-11-20" in blob
    assert "$10,000.00" in blob
    assert "$100.00" in blob
    assert "$5.00" in blob
    assert "draftkings" in blob
    assert "player_points" in blob
    assert "over 27.5 Jayson Tatum" in blob
    assert "2.0000" in blob
    assert "5.00%" in blob
    assert "2.00%" in blob

    report = LedgerReport(
        target_date=TIP,
        tickets=4,
        settled=3,
        wins=2,
        pushes=1,
        losses=0,
        unsettled=1,
        staked=150.0,
        pnl=30.0,
        roi=0.2,
        mean_clv=0.012,
        mean_clv_ev=0.025,
    )
    posted = report_embeds(report)
    assert posted[0]["fields"][1] == {"name": "W-L-P", "value": "2-0-1", "inline": True}
    text = json.dumps(posted)
    assert "20.00%" in text
    assert "1.20%" in text
    assert "$150.00" in text
    assert "$30.00" in text

    routed: list[httpx.Request] = []

    def report_handler(request: httpx.Request) -> httpx.Response:
        routed.append(request)
        return httpx.Response(204)

    with httpx.Client(transport=httpx.MockTransport(report_handler)) as client:
        post_report(report, client=client)
    assert str(routed[0].url) == WEBHOOK
    assert "authorization" not in routed[0].headers


def test_bot_token_route_and_url_override(monkeypatch: pytest.MonkeyPatch) -> None:
    _refuse_sockets(monkeypatch)
    _clear_env(monkeypatch)
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", WEBHOOK)
    monkeypatch.setenv("DISCORD_BOT_TOKEN", "secret")
    monkeypatch.setenv("DISCORD_CHANNEL_ID", "42")
    slip = _slip(1)
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"id": "1"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        post_slip(slip, client=client)
        post_slip(slip, url="https://discord.test/override", client=client)
    assert str(seen[0].url) == "https://discord.com/api/v10/channels/42/messages"
    assert seen[0].headers["authorization"] == "Bot secret"
    assert str(seen[1].url) == "https://discord.test/override"
    assert "authorization" not in seen[1].headers


def test_more_than_ten_bets_truncates_embeds() -> None:
    embeds = slip_embeds(_slip(11))
    assert len(embeds) == 10
    assert _measure(embeds) <= 6000
    blob = json.dumps(embeds)
    assert "truncated 2" in blob
    assert "Player 00" in blob
    assert "Player 08" in blob
    assert "Player 09" not in blob
    assert "Player 10" not in blob

    long = slip_embeds(_slip(3, subject_len=5000))
    assert len(long) <= 10
    assert _measure(long) <= 6000


def test_offline_discord_skips_live_http_unless_a_client_is_injected(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _refuse_sockets(monkeypatch)
    _clear_env(monkeypatch)
    live_client = httpx.Client

    def refuse_client(*args: object, **kwargs: object) -> None:
        raise AssertionError("offline discord must not construct a live client")

    monkeypatch.setattr(httpx, "Client", refuse_client)
    offline = [
        "run",
        "--date",
        TIP.isoformat(),
        "--bankroll",
        "10000",
        "--offline",
        "--discord",
        "--n-sims",
        "32",
        "--lake",
        str(tmp_path / "lake"),
        "--ledger",
        str(tmp_path / "ledger"),
    ]
    assert main(offline) == 0
    monkeypatch.setattr(httpx, "Client", live_client)

    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(204)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert main([*offline, "--discord-url", WEBHOOK], client=client) == 0
        assert main(
            ["report", "--discord", "--discord-url", WEBHOOK, "--ledger", str(tmp_path / "ledger")],
            client=client,
        ) == 0
        assert main(
            [
                "grade",
                "--date",
                TIP.isoformat(),
                "--discord",
                "--discord-url",
                WEBHOOK,
                "--lake",
                str(tmp_path / "lake"),
                "--ledger",
                str(tmp_path / "ledger"),
            ],
            client=client,
        ) == 0
    assert [str(request.url) for request in seen] == [WEBHOOK, WEBHOOK, WEBHOOK]
    assert all("authorization" not in request.headers for request in seen)


def _measure(embeds: list[dict]) -> int:
    total = 0
    for embed in embeds:
        total += len(embed.get("title") or "") + len(embed.get("description") or "")
        for field in embed.get("fields") or []:
            total += len(field.get("name") or "") + len(field.get("value") or "")
    return total


def _slip(n: int, *, subject_len: int = 0) -> BetSlip:
    stake_pct = 0.04 / n
    bets = [
        _bet(
            f"P{index:02d}{'x' * subject_len}" if subject_len else (f"Player {index:02d}" if n > 1 else "Jayson Tatum"),
            27.5 + index,
            stake_pct,
        )
        for index in range(n)
    ]
    if n == 1:
        bets = [_bet("Jayson Tatum", 27.5, 0.01)]
    config = SizingConfig(bankroll=BANKROLL)
    return BetSlip(
        target_date=TIP,
        bankroll=BANKROLL,
        config=config,
        bets=bets,
        slate_stake_pct=sum(bet.stake_pct for bet in bets),
        slate_stake_amount=sum(bet.stake_amount for bet in bets),
        expected_profit=sum(bet.expected_profit for bet in bets),
        games=[
            GameExposure(
                game_id=GAME_ID,
                stake_pct=sum(bet.stake_pct for bet in bets),
                n_bets=len(bets),
                exposure=Exposure.independent,
            )
        ],
    )


def _bet(subject: str, line: float, stake_pct: float) -> BetRecommendation:
    amount = stake_pct * BANKROLL
    ev = 0.05
    return BetRecommendation(
        game_id=GAME_ID,
        book="draftkings",
        market=MarketKey.player_points,
        side=Side.over,
        line=line,
        subject=subject,
        decimal_odds=2.0,
        stake_pct=stake_pct,
        stake_amount=amount,
        kelly_full=0.05,
        kelly_fractional=0.0125,
        kelly_sharp=0.01,
        expected_profit=amount * ev,
        ev=ev,
        edge=0.02,
        p_fair=0.48,
        correlation_scale=1.0,
    )


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("DISCORD_WEBHOOK_URL", "DISCORD_BOT_TOKEN", "DISCORD_CHANNEL_ID"):
        monkeypatch.delenv(name, raising=False)


def _refuse_sockets(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("discord test must not open a socket")

    monkeypatch.setattr(socket, "create_connection", refuse)
