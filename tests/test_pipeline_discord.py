"""Slip and ledger Discord embeds through an httpx mock transport."""

from __future__ import annotations

import json
import socket
from datetime import date, datetime, timezone

import httpx
import pytest

from src.markets.odds import american_to_decimal, implied_from_american
from src.markets.schema import BookOutcome, MarketKey, MarketPair, Side
from src.pipeline.cli import main
from src.pipeline.discord import picks_embeds, post_picks, post_report, post_slip, report_embeds, slip_embeds
from src.simulation.schema import (
    GameSimulation,
    MarginDistribution,
    QuantileSet,
    SlateSimulation,
    TeamTotalDistribution,
    TotalDistribution,
)
from src.pipeline.schema import LedgerReport
from src.sizing import SizingConfig
from src.sizing.schema import BetRecommendation, BetSlip, Exposure, GameExposure

TIP = date(2024, 11, 20)
BANKROLL = 10_000.0
WEBHOOK = "https://discord.test/api/webhooks/1/abc"
PICKS = "https://discord.test/api/webhooks/2/picks"
GAME_ID = "0022400123"
PICK_GAME = "0022400991"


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


def test_public_picks_card_hides_the_bankroll_and_prices_in_units() -> None:
    slip, pair, simulations = _member_slate()
    embeds = picks_embeds(slip, pairs=[pair], simulations=simulations)
    assert len(embeds) == 1
    embed = embeds[0]
    assert embed["title"] == "NBA Model Picks — 2024-11-20"
    assert embed["description"] == "Picks: 3 | Total Exposure: 3.45u | Expected Value: +0.12u"
    assert embed["footer"] == {"text": "1u = 1% bankroll • Lines verified at post time"}
    assert len(embed["fields"]) == 3
    assert all(len(item["fields"]) <= 25 for item in embeds)
    featured = embed["fields"][0]
    assert featured["name"] == "DET @ ORL • 7:00 PM EST"
    assert featured["inline"] is False
    text = featured["value"]
    assert "**Detroit Pistons +3.5 (-108 @ FanDuel)**" in text
    assert "**1.45u** • **Confidence:** High" in text
    assert "**Pricing:** Book -108 vs Model -122 • EV 5.00% • Edge 3.00%" in text
    assert "**Sim Proj:** DET 108.4 - ORL 110.1 | Total: 218.5" in text
    assert "**Confidence:** Medium" in embed["fields"][1]["value"]
    assert "**Confidence:** Standard" in embed["fields"][2]["value"]
    blob = json.dumps(embeds)
    assert "$" not in blob
    assert "10,000" not in blob
    assert "Bankroll" not in blob
    assert "0.0145" not in blob


def test_confidence_tier_uses_ev_or_edge() -> None:
    assert "**Confidence:** High" in _tier(0.04, 0.0)
    assert "**Confidence:** High" in _tier(0.01, 0.025)
    assert "**Confidence:** Medium" in _tier(0.025, 0.0)
    assert "**Confidence:** Medium" in _tier(0.01, 0.015)
    assert "**Confidence:** Standard" in _tier(0.024, 0.014)


def test_public_picks_split_after_twenty_bets() -> None:
    one_page = picks_embeds(_slip(20))
    assert len(one_page) == 1
    assert len(one_page[0]["fields"]) == 20
    assert "Part " not in one_page[0]["description"]

    pages = picks_embeds(_slip(21))
    assert [len(page["fields"]) for page in pages] == [20, 1]
    assert pages[0]["title"] == "NBA Model Picks — 2024-11-20"
    assert pages[0]["description"].splitlines()[0].startswith("Picks: 21 |")
    assert "Part 1 of 2" in pages[0]["description"]
    assert "Part 2 of 2" in pages[1]["description"]
    assert all(len(page["fields"]) <= 25 for page in pages)
    assert all(_measure([page]) <= 6000 for page in pages)
    blob = json.dumps(pages)
    assert "Player 00" in blob
    assert "Player 20" in blob
    assert "truncated" not in blob
    assert "$" not in blob

    long = picks_embeds(_slip(8, subject_len=800))
    assert sum(len(page["fields"]) for page in long) == 8
    assert all(len(page["fields"]) <= 20 for page in long)
    assert all(_measure([page]) <= 6000 for page in long)


def test_run_posts_the_public_card_only_when_the_picks_webhook_is_set(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _refuse_sockets(monkeypatch)
    _clear_env(monkeypatch)
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", WEBHOOK)
    monkeypatch.setenv("DISCORD_PICKS_WEBHOOK_URL", PICKS)
    monkeypatch.setenv("DISCORD_BOT_TOKEN", "secret")
    monkeypatch.setenv("DISCORD_CHANNEL_ID", "42")
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(204)

    offline = [
        "run",
        "--date",
        TIP.isoformat(),
        "--bankroll",
        "10000",
        "--offline",
        "--discord",
        "--n-sims",
        "8",
        "--lake",
        str(tmp_path / "lake"),
        "--ledger",
        str(tmp_path / "ledger"),
    ]
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert main(offline, client=client) == 0
        assert main(
            ["report", "--discord", "--ledger", str(tmp_path / "ledger")],
            client=client,
        ) == 0
        assert main(
            [
                "grade",
                "--date",
                TIP.isoformat(),
                "--discord",
                "--lake",
                str(tmp_path / "lake"),
                "--ledger",
                str(tmp_path / "ledger"),
            ],
            client=client,
        ) == 0
    urls = [str(request.url) for request in seen]
    assert urls == [
        "https://discord.com/api/v10/channels/42/messages",
        PICKS,
        "https://discord.com/api/v10/channels/42/messages",
        "https://discord.com/api/v10/channels/42/messages",
    ]
    assert seen[0].headers["authorization"] == "Bot secret"
    assert "authorization" not in seen[1].headers
    public = json.loads(seen[1].content)
    card = public["embeds"][0]
    public_text = json.dumps(public)
    assert card["title"] == "NBA Model Picks — 2024-11-20"
    assert card["description"].startswith("Picks: 0 |")
    assert card["footer"]["text"] == "1u = 1% bankroll • Lines verified at post time"
    assert "$" not in public_text
    assert b"\x89PNG" not in seen[1].content
    private = json.dumps(json.loads(seen[0].content))
    assert "$10,000.00" in private
    ledger = json.dumps(json.loads(seen[2].content))
    assert "Ledger" in ledger
    assert "NBA Model Picks" not in ledger

    monkeypatch.delenv("DISCORD_PICKS_WEBHOOK_URL")
    seen.clear()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert main(offline, client=client) == 0
    assert [str(request.url) for request in seen] == [
        "https://discord.com/api/v10/channels/42/messages"
    ]


def test_post_picks_uses_the_picks_webhook_without_opening_a_socket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _refuse_sockets(monkeypatch)
    _clear_env(monkeypatch)
    monkeypatch.setenv("DISCORD_PICKS_WEBHOOK_URL", PICKS)
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(204)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        post_picks(_slip(21), client=client)
    assert seen
    embeds: list[dict] = []
    for request in seen:
        assert str(request.url) == PICKS
        assert "authorization" not in request.headers
        body = json.loads(request.content)
        assert len(body["embeds"]) <= 10
        assert _measure(body["embeds"]) <= 6000
        embeds.extend(body["embeds"])
    assert [len(embed["fields"]) for embed in embeds] == [20, 1]


def _measure(embeds: list[dict]) -> int:
    total = 0
    for embed in embeds:
        footer = embed.get("footer") or {}
        total += len(embed.get("title") or "") + len(embed.get("description") or "")
        if isinstance(footer, dict):
            total += len(footer.get("text") or "")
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


def _tier(ev: float, edge: float) -> str:
    embeds = picks_embeds(_priced(ev, edge))
    return embeds[0]["fields"][0]["value"]


def _priced(ev: float, edge: float, *, p_fair: float = 0.5) -> BetSlip:
    stake_pct = 0.01
    amount = stake_pct * BANKROLL
    bet = _bet("Jayson Tatum", 27.5, stake_pct)
    bet = bet.model_copy(
        update={
            "ev": ev,
            "edge": edge,
            "p_fair": p_fair,
            "expected_profit": amount * ev,
        }
    )
    config = SizingConfig(bankroll=BANKROLL)
    return BetSlip(
        target_date=TIP,
        bankroll=BANKROLL,
        config=config,
        bets=[bet],
        slate_stake_pct=stake_pct,
        slate_stake_amount=amount,
        expected_profit=amount * ev,
        games=[
            GameExposure(
                game_id=GAME_ID,
                stake_pct=stake_pct,
                n_bets=1,
                exposure=Exposure.independent,
            )
        ],
    )


def _member_slate() -> tuple[BetSlip, MarketPair, SlateSimulation]:
    home = _offer(Side.home, "Orlando Magic", -112, -3.5)
    away = _offer(Side.away, "Detroit Pistons", -108, 3.5)
    pair = MarketPair(
        book="fanduel",
        event_id="evt-det-orl",
        game_id=PICK_GAME,
        market=MarketKey.spreads,
        line=-3.5,
        home_team="Orlando Magic",
        away_team="Detroit Pistons",
        commence_time=datetime(2024, 11, 21, 0, 0, tzinfo=timezone.utc),
        outcomes=[home, away],
        overround=home.p_raw + away.p_raw - 1.0,
    )
    specs = (
        (MarketKey.spreads, Side.away, 3.5, None, "fanduel", away.decimal, 0.0145, 0.05, 0.03, 0.52),
        (MarketKey.player_points, Side.over, 27.5, "Cade Cunningham", "draftkings", 2.0, 0.01, 0.03, 0.01, 0.50),
        (MarketKey.player_points, Side.over, 22.5, "Paolo Banchero", "draftkings", 2.0, 0.01, 0.02, 0.01, 0.50),
    )
    bets = [
        _custom_bet(market, side, line, subject, book, decimal, stake_pct, ev, edge, p_fair)
        for market, side, line, subject, book, decimal, stake_pct, ev, edge, p_fair in specs
    ]
    config = SizingConfig(bankroll=BANKROLL)
    slip = BetSlip(
        target_date=TIP,
        bankroll=BANKROLL,
        config=config,
        bets=bets,
        slate_stake_pct=sum(bet.stake_pct for bet in bets),
        slate_stake_amount=sum(bet.stake_amount for bet in bets),
        expected_profit=sum(bet.expected_profit for bet in bets),
        games=[
            GameExposure(
                game_id=PICK_GAME,
                stake_pct=sum(bet.stake_pct for bet in bets),
                n_bets=len(bets),
                exposure=Exposure.independent,
            )
        ],
    )
    simulations = SlateSimulation(
        target_date=TIP,
        games={
            PICK_GAME: GameSimulation(
                game_id=PICK_GAME,
                n_sims=32,
                seed=0,
                margin=_margin(),
                total=_total(218.5),
                home_total=_team_total("home", 110.1),
                away_total=_team_total("away", 108.4),
                players=[],
            )
        },
    )
    return slip, pair, simulations


def _offer(side: Side, name: str, american: int, line: float) -> BookOutcome:
    return BookOutcome(
        book="fanduel",
        event_id="evt-det-orl",
        market=MarketKey.spreads,
        side=side,
        name=name,
        line=line,
        american=american,
        decimal=american_to_decimal(american),
        p_raw=implied_from_american(american),
    )


def _custom_bet(
    market: MarketKey,
    side: Side,
    line: float | None,
    subject: str | None,
    book: str,
    decimal: float,
    stake_pct: float,
    ev: float,
    edge: float,
    p_fair: float,
) -> BetRecommendation:
    amount = stake_pct * BANKROLL
    return BetRecommendation(
        game_id=PICK_GAME,
        book=book,
        market=market,
        side=side,
        line=line,
        subject=subject,
        decimal_odds=decimal,
        stake_pct=stake_pct,
        stake_amount=amount,
        kelly_full=0.05,
        kelly_fractional=0.0125,
        kelly_sharp=0.01,
        expected_profit=amount * ev,
        ev=ev,
        edge=edge,
        p_fair=p_fair,
        correlation_scale=1.0,
    )


def _margin() -> MarginDistribution:
    return MarginDistribution(
        mean=1.7,
        quantiles=QuantileSet(q=[0.5], value=[1.7]),
        median_home_margin=1.7,
        fair_home_spread=-1.7,
        home_win_prob=0.55,
        away_win_prob=0.45,
        tie_prob=0.0,
        margin_points=[2],
        margin_pmf=[1.0],
    )


def _total(mean: float) -> TotalDistribution:
    return TotalDistribution(
        mean=mean,
        quantiles=QuantileSet(q=[0.5], value=[mean]),
        total_points=[218, 219],
        over_prob=[0.6, 0.4],
    )


def _team_total(side: str, mean: float) -> TeamTotalDistribution:
    return TeamTotalDistribution(
        side=side,
        mean=mean,
        quantiles=QuantileSet(q=[0.5], value=[mean]),
        points=[int(mean)],
        pmf=[1.0],
    )


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "DISCORD_WEBHOOK_URL",
        "DISCORD_PICKS_WEBHOOK_URL",
        "DISCORD_BOT_TOKEN",
        "DISCORD_CHANNEL_ID",
    ):
        monkeypatch.delenv(name, raising=False)


def _refuse_sockets(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("discord test must not open a socket")

    monkeypatch.setattr(socket, "create_connection", refuse)
