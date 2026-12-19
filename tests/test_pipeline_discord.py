"""Slip and ledger Discord embeds through an httpx mock transport."""

from __future__ import annotations

import json
import socket
from datetime import date, datetime, timezone
from pathlib import Path

import httpx
import pytest

from src.features.schema import MatchupSlate, MatchupVector
from src.markets.odds import american_to_decimal, implied_from_american
from src.markets.schema import BookOutcome, MarketKey, MarketPair, Side
from src.pipeline.cli import main
from src.pipeline.discord import (
    picks_embeds,
    post_picks,
    post_pretip_alert,
    post_report,
    post_slip,
    projection_embeds,
    report_embeds,
)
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
    assert seen[-1].headers["content-type"].startswith("application/json")
    bodies = [json.loads(request.content) for request in seen]
    assert bodies[0] == bodies[1]
    body = bodies[-1]
    assert body["embeds"] == []
    assert body["content"] == "NBA Model Output 2024-11-20 | No games scheduled."
    assert "Bets:" not in body["content"]
    assert "$" not in body["content"]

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


def test_slate_posts_every_bet_in_one_message_without_charts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _refuse_sockets(monkeypatch)
    _clear_env(monkeypatch)
    chart = tmp_path / "slate_projections.png"
    chart.write_bytes(b"\x89PNG\r\n\x1a\n")
    edges = tmp_path / "slate_edges.png"
    edges.write_bytes(b"\x89PNG\r\n\x1a\n")
    slip = _slip(11)
    slate, simulations, pairs = _projected_slate()
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(204)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        post_slip(
            slip,
            url=WEBHOOK,
            client=client,
            files=[chart, edges],
            simulations=simulations,
            slate=slate,
            pairs=pairs,
        )
    assert len(seen) == 1
    request = seen[0]
    assert request.headers["content-type"].startswith("application/json")
    assert b"\x89PNG" not in request.content
    assert b"files[" not in request.content
    assert b"slate_projections.png" not in request.content
    assert b"slate_edges.png" not in request.content
    body = json.loads(request.content)
    assert body["files"] == []
    assert len(body["embeds"]) == 1
    embed = body["embeds"][0]
    assert embed["title"] == "NBA Model Output — 2024-11-20"
    description = embed["description"]
    assert len(description) <= 4096
    assert _measure(body["embeds"]) <= 6000
    assert " | Total " not in description
    assert "Spread BOS" not in description
    assert description.startswith("**Bets: 11 |")
    for index in range(11):
        assert f"Player {index:02d} Over" in description
    assert "AWY@HME" not in description
    assert _ten_player_block() in description
    assert "Payton Pritchard" not in description
    assert "Two Way" not in description
    assert "PRA" in description


def test_moneyline_slip_is_one_line_sorted_by_ev(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _refuse_sockets(monkeypatch)
    _clear_env(monkeypatch)
    slip = _moneyline_slip()
    slate = MatchupSlate(
        target_date=TIP,
        feature_cutoff=TIP,
        games={
            "0022400991": MatchupVector(
                game_id="0022400991",
                season="2024-25",
                home_team_id=1610612750,
                away_team_id=1610612763,
            )
        },
    )
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(204)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        post_slip(slip, url=WEBHOOK, client=client, slate=slate)
    assert len(seen) == 1
    assert seen[0].headers["content-type"].startswith("application/json")
    assert b"files[" not in seen[0].content
    body = json.loads(seen[0].content)
    assert body["files"] == []
    assert len(body["embeds"]) == 1
    assert body["embeds"][0]["title"] == "NBA Model Output — 2024-11-20"
    text = body["embeds"][0]["description"]
    lines = text.splitlines()
    assert lines[0] == "**Bets: 2 | Staked: $191 (1.9%) | Exp Profit: +$30**"
    assert lines[1] == "• MEM@MIN | MEM ML @ 3.25 (BetRivers) | $91 (0.9%) | EV +27.0% | Edge +9.2%"
    assert lines[2].startswith("• MEM@MIN | MIN -3.5 @ 1.91 (FanDuel) | $100 (1.0%) | EV +5.0%")
    assert lines[1].index("EV +27.0%") < text.index("EV +5.0%")
    assert len(text) <= 4096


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
        "--allow-stale-clock",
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
    outcomes = []
    for outcome in pair.outcomes:
        american = -112 if outcome.side is Side.away else outcome.american
        decimal = american_to_decimal(american or -110)
        outcomes.append(
            outcome.model_copy(
                update={
                    "book": "betmgm",
                    "american": american,
                    "decimal": decimal,
                    "p_raw": 1.0 / decimal,
                }
            )
        )
    runner = pair.model_copy(
        update={
            "book": "betmgm",
            "outcomes": outcomes,
            "overround": outcomes[0].p_raw + outcomes[1].p_raw - 1.0,
        }
    )
    offshore = [
        _priced_book(pair, book, 140 + offset)
        for offset, book in enumerate(
            ("gtbets", "onexbet", "sport888", "betfair_ex_eu", "unibet_nl")
        )
    ]
    embeds = picks_embeds(slip, pairs=[pair, runner, *offshore], simulations=simulations)
    assert len(embeds) == 1
    embed = embeds[0]
    assert embed["title"] == "NBA Model Picks — 2024-11-20"
    assert embed["description"] == "Picks: 3 | Total Exposure: 3.45u | Expected Value: +0.12u"
    assert embed["footer"] == {"text": "1u = 1% bankroll • Lines verified at post time"}
    assert len(embed["fields"]) == 1
    assert all(len(item["fields"]) <= 25 for item in embeds)
    featured = embed["fields"][0]
    assert featured["name"] == "DET @ ORL • 7:00 PM EST"
    assert featured["inline"] is False
    text = featured["value"]
    assert "**Detroit Pistons +3.5 (-108 @ FanDuel, -112 BetMGM)**" in text
    for book in ("gtbets", "onexbet", "sport888", "betfair_ex_eu", "unibet_nl"):
        assert book not in text.casefold()
    assert "**1.45u** • **Confidence:** High" in text
    assert "EV 5.00%" in text
    assert text.count("**Sim Proj:** DET 108.4 - ORL 110.1 | Total: 218.5") == 1
    assert "**Confidence:** Medium" in text
    assert "**Confidence:** Standard" in text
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


def test_public_picks_group_a_game_into_one_block() -> None:
    one_page = picks_embeds(_slip(20))
    assert len(one_page) == 1
    assert len(one_page[0]["fields"]) < 20
    assert "Part " not in one_page[0]["description"]
    assert all(len(field["value"]) <= 1024 for field in one_page[0]["fields"])
    blob = json.dumps(one_page)
    assert "Player 00" in blob
    assert "Player 19" in blob

    pages = picks_embeds(_slip(21))
    assert len(pages) <= 2
    assert pages[0]["title"] == "NBA Model Picks — 2024-11-20"
    assert pages[0]["description"].splitlines()[0].startswith("Picks: 21 |")
    assert all(len(page["fields"]) <= 25 for page in pages)
    assert all(len(field["value"]) <= 1024 for page in pages for field in page["fields"])
    assert all(_measure([page]) <= 6000 for page in pages)
    posted = json.dumps(pages)
    assert "Player 00" in posted
    assert "Player 20" in posted
    assert "truncated" not in posted
    assert "$" not in posted

    long = picks_embeds(_slip(8, subject_len=800))
    assert sum(len(page["fields"]) for page in long) >= 1
    assert all(len(page["fields"]) <= 20 for page in long)
    assert all(len(field["value"]) <= 1024 for page in long for field in page["fields"])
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
        "--allow-stale-clock",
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
    bot = "https://discord.com/api/v10/channels/42/messages"
    assert urls == [bot, bot, bot]
    assert all(request.headers["authorization"] == "Bot secret" for request in seen)
    private = json.loads(seen[0].content)
    assert private["embeds"] == []
    assert private["content"] == "NBA Model Output 2024-11-20 | No games scheduled."
    assert "NBA Model Picks" not in private["content"]
    assert "Bets:" not in private["content"]
    assert "$" not in private["content"]
    ledger = json.dumps(json.loads(seen[1].content))
    assert "Ledger" in ledger
    assert "NBA Model Picks" not in ledger

    monkeypatch.delenv("DISCORD_PICKS_WEBHOOK_URL")
    seen.clear()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert main(offline, client=client) == 0
    assert [str(request.url) for request in seen] == [
        "https://discord.com/api/v10/channels/42/messages"
    ]


def test_run_discord_posts_one_compact_slip_when_the_webhooks_match(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _refuse_sockets(monkeypatch)
    _clear_env(monkeypatch)
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", WEBHOOK)
    monkeypatch.setenv("DISCORD_PICKS_WEBHOOK_URL", WEBHOOK + "/")
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(204)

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
                "--discord",
                "--charts",
                "--n-sims",
                "8",
                "--lake",
                str(tmp_path / "lake"),
                "--ledger",
                str(tmp_path / "ledger"),
                "--reports",
                str(tmp_path / "reports"),
            ],
            client=client,
        ) == 0
    assert [str(request.url) for request in seen] == [WEBHOOK]
    request = seen[0]
    assert request.headers["content-type"].startswith("application/json")
    assert b"\x89PNG" not in request.content
    assert b"files[" not in request.content
    assert b"slate_projections.png" not in request.content
    assert b"slate_edges.png" not in request.content
    body = json.loads(request.content)
    assert body["embeds"] == []
    assert body["content"] == "NBA Model Output 2024-11-20 | No games scheduled."


def test_private_slip_and_public_picks_stay_on_their_own_webhooks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _refuse_sockets(monkeypatch)
    _clear_env(monkeypatch)
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", WEBHOOK)
    monkeypatch.setenv("DISCORD_PICKS_WEBHOOK_URL", PICKS)
    slip, pair, simulations = _member_slate()
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(204)

    slate, projected, _projected_pairs = _projected_slate()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        post_slip(slip, client=client, pairs=[pair], simulations=projected, slate=slate)
        post_picks(slip, url=PICKS, client=client, pairs=[pair], simulations=simulations)
    assert [str(request.url) for request in seen] == [WEBHOOK, PICKS]
    private = json.loads(seen[0].content)
    assert seen[0].headers["content-type"].startswith("application/json")
    assert b"\x89PNG" not in seen[0].content
    assert b"files[" not in seen[0].content
    assert private["files"] == []
    assert len(private["embeds"]) == 1
    embed = private["embeds"][0]
    assert embed["title"] == "NBA Model Output — 2024-11-20"
    description = embed["description"]
    assert len(description) <= 4096
    assert _measure(private["embeds"]) <= 6000
    assert description.startswith("**Bets: 3 |")
    assert "• DET@ORL | " in description
    assert " | Total " not in description
    assert "Spread ORL" not in description
    assert _ten_player_block() in description
    assert "Payton Pritchard" not in description
    public = json.loads(seen[1].content)
    posted = json.dumps(public)
    assert public["embeds"][0]["title"] == "NBA Model Picks — 2024-11-20"
    assert "1u = 1% bankroll" in posted
    assert "$" not in posted
    assert "Edge" not in posted
    assert "slate_projections.png" not in posted
    assert b"\x89PNG" not in seen[1].content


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
    assert len(seen) <= 2
    assert sum(len(embed["fields"]) for embed in embeds) < 21
    posted = json.dumps(embeds)
    assert "Player 00" in posted
    assert "Player 20" in posted


def test_projection_embeds_show_score_confidence_and_iqr() -> None:
    slate, simulations, pairs = _projected_slate()
    embeds = projection_embeds(simulations, slate=slate, pairs=pairs)
    assert len(embeds) == 1
    embed = embeds[0]
    assert embed["title"] == "PHI @ BOS"
    assert embed["description"] == "\n".join(
        (
            "PHI 109.0 - BOS 115.5",
            "Total 224.5",
            "Spread BOS -6.5",
            "BOS 62.0% vs PHI 35.0%",
        )
    )
    fields = {field["name"]: field["value"] for field in embed["fields"]}
    assert set(fields) == {"PHI", "BOS"}
    assert "Jayson Tatum" in fields["BOS"]
    assert "36.0" in fields["BOS"]
    assert "22.4 (18-27)" in fields["BOS"]
    assert "6.1 (4-8)" in fields["BOS"]
    assert "4.8 (3-6)" in fields["BOS"]
    assert "Joel Embiid" in fields["PHI"]
    assert "Payton Pritchard" not in fields["BOS"]
    assert "Al Horford" not in fields["BOS"]
    assert "Andre Drummond" not in fields["PHI"]
    assert "Two Way" not in fields["PHI"]
    assert fields["BOS"].count("\n") == 5
    for value in fields.values():
        assert value.startswith("```\n")
        assert value.endswith("\n```")
        assert len(value) <= 1024
    assert _measure([embed]) <= 6000


def test_projection_fields_stay_inside_discord_limits() -> None:
    _slate, simulations, pairs = _projected_slate(name="N" * 400)
    embeds = projection_embeds(simulations, slate=_slate, pairs=pairs)
    blob = json.dumps(embeds)
    assert "N" * 400 not in blob
    assert "..." in blob
    for embed in embeds:
        assert _measure([embed]) <= 6000
        for field in embed["fields"]:
            assert len(field["name"]) <= 256
            assert len(field["value"]) <= 1024


def test_zero_bet_slate_posts_one_line_and_keeps_picks_silent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _refuse_sockets(monkeypatch)
    _clear_env(monkeypatch)
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", WEBHOOK)
    monkeypatch.setenv("DISCORD_PICKS_WEBHOOK_URL", PICKS)
    slate, simulations, pairs = _projected_slate()
    slip = _empty_slip()
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(204)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        posted = post_slip(
            slip,
            client=client,
            simulations=simulations,
            slate=slate,
            pairs=pairs,
        )
        assert post_picks(slip, client=client, pairs=pairs, simulations=simulations) is None
    assert posted.status_code == 204
    assert [str(request.url) for request in seen] == [WEBHOOK]
    body = json.loads(seen[0].content)
    assert body["files"] == []
    assert len(body["embeds"]) == 1
    description = body["embeds"][0]["description"]
    assert body["embeds"][0]["title"] == "NBA Model Output — 2024-11-20"
    assert description.startswith("No +EV bets found.")
    assert "NBA Model Picks" not in description
    assert len(description) <= 4096
    assert _measure(body["embeds"]) <= 6000
    assert _ten_player_block() in description
    assert "Payton Pritchard" not in description
    assert "Two Way" not in description
    assert "Spread BOS" not in description


def test_empty_slate_is_one_message_even_with_many_games(monkeypatch: pytest.MonkeyPatch) -> None:
    _refuse_sockets(monkeypatch)
    _clear_env(monkeypatch)
    slate, simulations, pairs = _projected_slate(games=11)
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(204)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        post_slip(
            _empty_slip(),
            url=WEBHOOK,
            client=client,
            simulations=simulations,
            slate=slate,
            pairs=pairs,
        )
    assert len(seen) == 1
    body = json.loads(seen[0].content)
    assert body["files"] == []
    embeds = body["embeds"]
    assert embeds
    description = "\n".join(embed["description"] for embed in embeds)
    assert description.startswith("No +EV bets found.")
    assert all(len(embed["description"]) <= 4096 for embed in embeds)
    assert _measure(embeds) <= 6000
    assert description.count("**PHI @ BOS** (`109.0 - 115.5` | Tot `224.5`)") == 11
    assert _ten_player_block() not in description
    # Percentile bands lengthen each line, so eleven games keep two per team.
    pair = "\n".join(
        (
            "**PHI @ BOS** (`109.0 - 115.5` | Tot `224.5`)",
            _player_line("Joel Embiid", 28.0, 22, 34, 10.0, 8, 12, 4.0, 2, 6),
            _player_line("Tyrese Maxey", 24.0, 18, 30, 4.0, 2, 6, 6.0, 4, 8),
            _player_line("Jayson Tatum", 22.4, 18, 27, 6.1, 4, 8, 4.8, 3, 6),
            _player_line("Jaylen Brown", 20.0, 16, 24, 5.0, 3, 7, 3.0, 2, 4),
        )
    )
    assert pair in description
    assert f"{pair}\n\n**PHI @ BOS**" in description
    assert description.count("`Jaylen Brown`") == 11
    assert "Paul George" not in description
    assert "Jrue Holiday" not in description
    assert "Al Horford" not in description
    assert "Andre Drummond" not in description
    assert "PRA" in description
    assert "Spread " not in description


def test_seven_games_keep_four_per_team_in_one_post(monkeypatch: pytest.MonkeyPatch) -> None:
    _refuse_sockets(monkeypatch)
    _clear_env(monkeypatch)
    slate, simulations, pairs = _projected_slate(games=7)
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(204)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        post_slip(_empty_slip(), url=WEBHOOK, client=client, simulations=simulations, slate=slate, pairs=pairs)
    assert len(seen) == 1
    body = json.loads(seen[0].content)
    assert body["files"] == []
    embeds = body["embeds"]
    assert len(embeds) >= 2
    text = "\n".join(embed["description"] for embed in embeds)
    assert _eight_player_block() in text
    assert text.count("`Jrue Holiday`") == 7
    assert text.count("`Kelly Oubre`") == 7
    assert "Al Horford" not in text
    assert "Andre Drummond" not in text
    assert "Payton Pritchard" not in text
    assert "Two Way" not in text
    assert all(len(embed["description"]) <= 4096 for embed in embeds)
    assert _measure(embeds) <= 6000


def test_fifteen_game_slate_stays_one_message(monkeypatch: pytest.MonkeyPatch) -> None:
    _refuse_sockets(monkeypatch)
    _clear_env(monkeypatch)
    slate, simulations, pairs = _projected_slate(games=15)
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(204)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        post_slip(_empty_slip(), url=WEBHOOK, client=client, simulations=simulations, slate=slate, pairs=pairs)
    assert len(seen) == 1
    body = json.loads(seen[0].content)
    assert body["files"] == []
    embeds = body["embeds"]
    text = "\n".join(embed["description"] for embed in embeds)
    assert text.count("**PHI @ BOS** (`109.0 - 115.5` | Tot `224.5`)") == 15
    assert all(len(embed["description"]) <= 4096 for embed in embeds)
    assert _measure(embeds) <= 6000


def test_chart_files_are_not_uploaded_with_the_slate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _refuse_sockets(monkeypatch)
    _clear_env(monkeypatch)
    slate, simulations, pairs = _projected_slate()
    paths = []
    for index in range(11):
        path = tmp_path / f"game{index:02d}_projections.png"
        path.write_bytes(b"\x89PNG\r\n\x1a\n" + bytes([index]))
        paths.append(path)
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(204)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        post_slip(
            _empty_slip(),
            url=WEBHOOK,
            client=client,
            files=paths,
            simulations=simulations,
            slate=slate,
            pairs=pairs,
        )
    assert len(seen) == 1
    request = seen[0]
    assert request.headers["content-type"].startswith("application/json")
    assert b"payload_json" not in request.content
    assert b"\x89PNG" not in request.content
    assert b'name="files[' not in request.content
    assert b"files[" not in request.content
    assert b"slate_projections.png" not in request.content
    body = json.loads(request.content)
    assert body["files"] == []
    assert len(body["embeds"]) == 1
    description = body["embeds"][0]["description"]
    assert len(description) <= 4096
    assert description.startswith("No +EV bets found.")
    assert _player_line("Jayson Tatum", 22.4, 18, 27, 6.1, 4, 8, 4.8, 3, 6) in description
    assert " | Total " not in description


def test_pretip_alert_posts_only_the_new_bet_and_the_scratched_game(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _refuse_sockets(monkeypatch)
    _clear_env(monkeypatch)
    slate, simulations, pairs = _projected_slate(games=2)
    scratched = f"{int(GAME_ID) + 1:010d}"
    stale = _bet("Already Posted", 22.5, 0.01)
    fresh = _bet("New Wing", 24.5, 0.01).model_copy(update={"game_id": scratched})
    slip = BetSlip(
        target_date=TIP,
        bankroll=BANKROLL,
        config=SizingConfig(bankroll=BANKROLL),
        bets=[stale, fresh],
        slate_stake_pct=stale.stake_pct + fresh.stake_pct,
        slate_stake_amount=stale.stake_amount + fresh.stake_amount,
        expected_profit=stale.expected_profit + fresh.expected_profit,
        games=[
            GameExposure(
                game_id=GAME_ID,
                stake_pct=stale.stake_pct,
                n_bets=1,
                exposure=Exposure.independent,
            ),
            GameExposure(
                game_id=scratched,
                stake_pct=fresh.stake_pct,
                n_bets=1,
                exposure=Exposure.independent,
            ),
        ],
    )
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(204)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert post_pretip_alert(slip, [], [scratched], notice="Jalen Brunson OUT", url=WEBHOOK, client=client) is None
        full = post_slip(slip, url=WEBHOOK, client=client, simulations=simulations, slate=slate, pairs=pairs)
        assert full.status_code == 204
        posted = post_pretip_alert(
            slip,
            [fresh],
            [scratched],
            notice="Jalen Brunson OUT",
            url=WEBHOOK,
            client=client,
            simulations=simulations,
            slate=slate,
            pairs=pairs,
            picks_url=PICKS,
        )
        assert posted is not None
    assert [str(request.url) for request in seen] == [WEBHOOK, WEBHOOK, PICKS]
    afternoon = json.loads(seen[0].content)["embeds"][0]
    assert afternoon["title"] == "NBA Model Output — 2024-11-20"
    assert "Already Posted" in afternoon["description"]
    assert "Jayson Tatum" in afternoon["description"]
    assert "Starter 1" in afternoon["description"]
    alert = json.loads(seen[1].content)
    picks = json.loads(seen[2].content)
    title = f"Late Scratch Alert (Jalen Brunson OUT) — {TIP.isoformat()}"
    assert alert["embeds"][0]["title"] == title
    assert picks["embeds"][0]["title"] == title
    description = alert["embeds"][0]["description"]
    assert description.startswith("**Bets: 1 |")
    assert "New Wing" in description
    assert "Starter 1" in description
    assert _player_line("Starter 1", 22.4, 18, 27, 6.1, 4, 8, 4.8, 3, 6) in description
    assert "Already Posted" not in description
    assert "Jayson Tatum" not in description
    card = json.dumps(picks)
    assert "New Wing" in card
    assert "Already Posted" not in card
    assert "Jayson Tatum" not in card
    assert "Picks: 1 |" in picks["embeds"][0]["description"]


def test_rotation_percentiles_bracket_each_average() -> None:
    players = _rotation(1610612738, 1610612755, "Jayson Tatum")
    for player in players:
        bands = (
            (player.points.mean, player.pts_p25, player.pts_p75),
            (player.rebounds.mean, player.reb_p25, player.reb_p75),
            (player.assists.mean, player.ast_p25, player.ast_p75),
            (player.fg3m.mean, player.threes_p25, player.threes_p75),
            (player.pra.mean, player.pra_p25, player.pra_p75),
        )
        for average, low, high in bands:
            assert low is not None and high is not None
            assert low <= average <= high


def test_model_output_formats_stored_percentiles_and_skips_a_missing_band(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _refuse_sockets(monkeypatch)
    _clear_env(monkeypatch)
    home_id = 1610612738
    stored = _distribution(
        1,
        home_id,
        "Jalen Brunson",
        36.0,
        26.4,
        18.0,
        30.0,
        3.5,
        2.0,
        5.0,
        7.2,
        5.0,
        9.0,
    ).model_copy(update={"pts_p25": 21.0, "pts_p75": 32.0})
    legacy = PlayerStatDistribution(
        player_id=2,
        team_id=home_id,
        player_name="Legacy Guard",
        points=_median_only(10.0),
        rebounds=_median_only(4.0),
        assists=_median_only(3.0),
        fg3m=_median_only(1.0),
        pra=_median_only(17.0),
        minutes=_median_only(30.0),
    )
    assert stored.pts_p25 is not None and stored.pts_p75 is not None
    assert stored.pts_p25 <= stored.points.mean <= stored.pts_p75
    slate, simulations, pairs = _projected_slate()
    game_id = next(iter(simulations.games))
    simulations.games[game_id] = simulations.games[game_id].model_copy(update={"players": [stored, legacy]})
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(204)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        post_slip(_empty_slip(), url=WEBHOOK, client=client, simulations=simulations, slate=slate, pairs=pairs)
    description = json.loads(seen[0].content)["embeds"][0]["description"]
    assert "`Jalen Brunson` 26.4p (21\u201332) / 3.5r (2\u20135) / 7.2a (5\u20139) / 2.0 3m (1\u20133) (**37.1 PRA** (25\u201344))" in description
    assert "(18\u201330)" not in description
    assert "`Legacy Guard` 10.0p / 4.0r / 3.0a / 1.0 3m (**17.0 PRA**)" in description


def test_model_output_prints_monte_carlo_percentiles(monkeypatch: pytest.MonkeyPatch) -> None:
    _refuse_sockets(monkeypatch)
    _clear_env(monkeypatch)
    import numpy as np

    from src.simulation.distributions import player_distributions

    points = np.array([[10.0], [20.0], [30.0], [40.0]])
    rebounds = np.array([[2.0], [4.0], [6.0], [8.0]])
    assists = np.array([[1.0], [3.0], [5.0], [7.0]])
    threes = np.array([[0.0], [1.0], [2.0], [3.0]])
    pra = points + rebounds + assists
    minutes = np.full((4, 1), 32.0)
    player = player_distributions(
        np.array([7]),
        np.array([1610612738]),
        ("Monte Carlo",),
        points,
        rebounds,
        assists,
        threes,
        pra,
        minutes,
    )[0]
    assert player.pts_p25 == pytest.approx(float(np.percentile(points, 25)))
    assert player.pts_p75 == pytest.approx(float(np.percentile(points, 75)))
    assert player.pra_p25 == pytest.approx(float(np.percentile(pra, 25)))
    assert player.pra_p75 == pytest.approx(float(np.percentile(pra, 75)))
    assert player.pts_p25 <= player.points.mean <= player.pts_p75
    assert player.pra_p25 <= player.pra.mean <= player.pra_p75
    slate, simulations, pairs = _projected_slate()
    game_id = next(iter(simulations.games))
    simulations.games[game_id] = simulations.games[game_id].model_copy(update={"players": [player]})
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(204)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        post_slip(_empty_slip(), url=WEBHOOK, client=client, simulations=simulations, slate=slate, pairs=pairs)
    description = json.loads(seen[0].content)["embeds"][0]["description"]
    assert (
        f"`Monte Carlo` {player.points.mean:.1f}p ({int(round(player.pts_p25))}\u2013{int(round(player.pts_p75))}) / "
        f"{player.rebounds.mean:.1f}r ({int(round(player.reb_p25))}\u2013{int(round(player.reb_p75))}) / "
        f"{player.assists.mean:.1f}a ({int(round(player.ast_p25))}\u2013{int(round(player.ast_p75))}) / "
        f"{player.fg3m.mean:.1f} 3m ({int(round(player.threes_p25))}\u2013{int(round(player.threes_p75))}) "
        f"(**{player.pra.mean:.1f} PRA** ({int(round(player.pra_p25))}\u2013{int(round(player.pra_p75))}))"
    ) in description


def _median_only(mean: float) -> StatSummary:
    return StatSummary(mean=mean, quantiles=QuantileSet(q=[0.5], value=[mean]))


def _eight_player_block() -> str:
    """Away four, then home four. Seven games still fit this rotation in one post."""
    return "\n".join(
        (
            "**PHI @ BOS** (`109.0 - 115.5` | Tot `224.5`)",
            _player_line("Joel Embiid", 28.0, 22, 34, 10.0, 8, 12, 4.0, 2, 6),
            _player_line("Tyrese Maxey", 24.0, 18, 30, 4.0, 2, 6, 6.0, 4, 8),
            _player_line("Paul George", 18.0, 14, 22, 5.0, 3, 7, 4.0, 2, 6),
            _player_line("Kelly Oubre", 14.0, 10, 18, 5.0, 3, 7, 1.0, 0, 2),
            _player_line("Jayson Tatum", 22.4, 18, 27, 6.1, 4, 8, 4.8, 3, 6),
            _player_line("Jaylen Brown", 20.0, 16, 24, 5.0, 3, 7, 3.0, 2, 4),
            _player_line("Derrick White", 15.0, 11, 19, 4.0, 3, 5, 5.0, 3, 7),
            _player_line("Jrue Holiday", 12.0, 8, 16, 5.0, 3, 7, 4.0, 2, 6),
        )
    )


def _ten_player_block() -> str:
    """Away five, then home five, at 15 minutes or more, highest PRA first."""
    return "\n".join(
        (
            "**PHI @ BOS** (`109.0 - 115.5` | Tot `224.5`)",
            _player_line("Joel Embiid", 28.0, 22, 34, 10.0, 8, 12, 4.0, 2, 6),
            _player_line("Tyrese Maxey", 24.0, 18, 30, 4.0, 2, 6, 6.0, 4, 8),
            _player_line("Paul George", 18.0, 14, 22, 5.0, 3, 7, 4.0, 2, 6),
            _player_line("Kelly Oubre", 14.0, 10, 18, 5.0, 3, 7, 1.0, 0, 2),
            _player_line("Andre Drummond", 8.0, 4, 12, 8.0, 6, 10, 1.0, 0, 2),
            _player_line("Jayson Tatum", 22.4, 18, 27, 6.1, 4, 8, 4.8, 3, 6),
            _player_line("Jaylen Brown", 20.0, 16, 24, 5.0, 3, 7, 3.0, 2, 4),
            _player_line("Derrick White", 15.0, 11, 19, 4.0, 3, 5, 5.0, 3, 7),
            _player_line("Jrue Holiday", 12.0, 8, 16, 5.0, 3, 7, 4.0, 2, 6),
            _player_line("Al Horford", 9.0, 6, 12, 7.0, 5, 9, 2.0, 1, 3),
        )
    )


def _player_line(
    name: str,
    points: float,
    points_lo: float,
    points_hi: float,
    rebounds: float,
    rebounds_lo: float,
    rebounds_hi: float,
    assists: float,
    assists_lo: float,
    assists_hi: float,
) -> str:
    """The model-output line: average and the integer 25th–75th band."""
    pra = points + rebounds + assists
    pra_lo = points_lo + rebounds_lo + assists_lo
    pra_hi = points_hi + rebounds_hi + assists_hi
    return (
        f"`{name}` "
        f"{points:.1f}p ({int(round(points_lo))}\u2013{int(round(points_hi))}) / "
        f"{rebounds:.1f}r ({int(round(rebounds_lo))}\u2013{int(round(rebounds_hi))}) / "
        f"{assists:.1f}a ({int(round(assists_lo))}\u2013{int(round(assists_hi))}) / "
        f"2.0 3m (1\u20133) "
        f"(**{pra:.1f} PRA** ({int(round(pra_lo))}\u2013{int(round(pra_hi))}))"
    )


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


def _empty_slip() -> BetSlip:
    config = SizingConfig(bankroll=BANKROLL)
    return BetSlip(
        target_date=TIP,
        bankroll=BANKROLL,
        config=config,
        bets=[],
        slate_stake_pct=0.0,
        slate_stake_amount=0.0,
        expected_profit=0.0,
        games=[],
    )


def _projected_slate(
    *,
    games: int = 1,
    name: str = "Jayson Tatum",
) -> tuple[MatchupSlate, SlateSimulation, list[MarketPair]]:
    home_id = 1610612738
    away_id = 1610612755
    vectors: dict[str, MatchupVector] = {}
    simulated: dict[str, GameSimulation] = {}
    for index in range(games):
        game_id = f"{int(GAME_ID) + index:010d}"
        vectors[game_id] = MatchupVector(
            game_id=game_id,
            season="2024-25",
            home_team_id=home_id,
            away_team_id=away_id,
        )
        simulated[game_id] = GameSimulation(
            game_id=game_id,
            n_sims=32,
            seed=index,
            margin=MarginDistribution(
                mean=6.5,
                quantiles=QuantileSet(q=[0.5], value=[6.5]),
                median_home_margin=6.5,
                fair_home_spread=-6.5,
                home_win_prob=0.62,
                away_win_prob=0.35,
                tie_prob=0.03,
                margin_points=[6],
                margin_pmf=[1.0],
            ),
            total=_total(224.5),
            home_total=_team_total("home", 115.5),
            away_total=_team_total("away", 109.0),
            players=_rotation(home_id, away_id, name if index == 0 else f"Starter {index}"),
        )
    slate = MatchupSlate(target_date=TIP, feature_cutoff=TIP, games=vectors)
    return slate, SlateSimulation(target_date=TIP, games=simulated), []


def _rotation(home_id: int, away_id: int, star: str) -> list[PlayerStatDistribution]:
    home = [
        (star, 36.0, 22.4, 18.0, 27.0, 6.1, 4.0, 8.0, 4.8, 3.0, 6.0),
        ("Jaylen Brown", 34.0, 20.0, 16.0, 24.0, 5.0, 3.0, 7.0, 3.0, 2.0, 4.0),
        ("Derrick White", 32.0, 15.0, 11.0, 19.0, 4.0, 3.0, 5.0, 5.0, 3.0, 7.0),
        ("Jrue Holiday", 30.0, 12.0, 8.0, 16.0, 5.0, 3.0, 7.0, 4.0, 2.0, 6.0),
        ("Al Horford", 28.0, 9.0, 6.0, 12.0, 7.0, 5.0, 9.0, 2.0, 1.0, 3.0),
        ("Payton Pritchard", 8.0, 6.0, 2.0, 10.0, 2.0, 1.0, 3.0, 1.0, 0.0, 2.0),
    ]
    away = [
        ("Joel Embiid", 34.0, 28.0, 22.0, 34.0, 10.0, 8.0, 12.0, 4.0, 2.0, 6.0),
        ("Tyrese Maxey", 36.0, 24.0, 18.0, 30.0, 4.0, 2.0, 6.0, 6.0, 4.0, 8.0),
        ("Paul George", 32.0, 18.0, 14.0, 22.0, 5.0, 3.0, 7.0, 4.0, 2.0, 6.0),
        ("Kelly Oubre", 28.0, 14.0, 10.0, 18.0, 5.0, 3.0, 7.0, 1.0, 0.0, 2.0),
        ("Andre Drummond", 18.0, 8.0, 4.0, 12.0, 8.0, 6.0, 10.0, 1.0, 0.0, 2.0),
        ("Two Way", 4.0, 3.0, 0.0, 6.0, 2.0, 1.0, 3.0, 1.0, 0.0, 2.0),
    ]
    players: list[PlayerStatDistribution] = []
    for team_id, rows in ((home_id, home), (away_id, away)):
        for offset, row in enumerate(rows):
            person, minutes, points, p25, p75, reb, reb_lo, reb_hi, ast, ast_lo, ast_hi = row
            players.append(
                _distribution(
                    1000 + team_id % 1000 + offset,
                    team_id,
                    person,
                    minutes,
                    points,
                    p25,
                    p75,
                    reb,
                    reb_lo,
                    reb_hi,
                    ast,
                    ast_lo,
                    ast_hi,
                )
            )
    return players


def _distribution(
    player_id: int,
    team_id: int,
    name: str,
    minutes: float,
    points: float,
    points_p25: float,
    points_p75: float,
    rebounds: float,
    rebounds_p25: float,
    rebounds_p75: float,
    assists: float,
    assists_p25: float,
    assists_p75: float,
    *,
    store_percentiles: bool = True,
) -> PlayerStatDistribution:
    pra = points + rebounds + assists
    pra_p25 = points_p25 + rebounds_p25 + assists_p25
    pra_p75 = points_p75 + rebounds_p75 + assists_p75
    stored = {
        "pts_p25": points_p25,
        "pts_p75": points_p75,
        "reb_p25": rebounds_p25,
        "reb_p75": rebounds_p75,
        "ast_p25": assists_p25,
        "ast_p75": assists_p75,
        "pra_p25": pra_p25,
        "pra_p75": pra_p75,
        "threes_p25": 1.0,
        "threes_p75": 3.0,
    }
    return PlayerStatDistribution(
        player_id=player_id,
        team_id=team_id,
        player_name=name,
        points=_range(points, points_p25, points_p75),
        rebounds=_range(rebounds, rebounds_p25, rebounds_p75),
        assists=_range(assists, assists_p25, assists_p75),
        fg3m=_range(2.0, 1.0, 3.0),
        pra=_range(pra, pra_p25, pra_p75),
        minutes=_range(minutes, max(0.0, minutes - 4.0), minutes),
        **(stored if store_percentiles else {}),
    )


def _range(mean: float, low: float, high: float) -> StatSummary:
    return StatSummary(
        mean=mean,
        quantiles=QuantileSet(q=[0.25, 0.50, 0.75], value=[low, mean, high]),
    )


def _moneyline_slip() -> BetSlip:
    """A higher-EV moneyline listed after a spread, so the post must sort."""
    ml_pct = 0.0091
    spread_pct = 0.01
    ml_amount = ml_pct * BANKROLL
    spread_amount = spread_pct * BANKROLL
    moneyline = _custom_bet(
        MarketKey.h2h,
        Side.away,
        None,
        None,
        "betrivers",
        3.25,
        ml_pct,
        0.27,
        0.092,
        0.40,
    )
    spread = _custom_bet(
        MarketKey.spreads,
        Side.home,
        -3.5,
        None,
        "fanduel",
        1.91,
        spread_pct,
        0.05,
        0.02,
        0.52,
    )
    config = SizingConfig(bankroll=BANKROLL)
    return BetSlip(
        target_date=TIP,
        bankroll=BANKROLL,
        config=config,
        bets=[spread, moneyline],
        slate_stake_pct=ml_pct + spread_pct,
        slate_stake_amount=ml_amount + spread_amount,
        expected_profit=spread.expected_profit + moneyline.expected_profit,
        games=[
            GameExposure(
                game_id="0022400991",
                stake_pct=ml_pct + spread_pct,
                n_bets=2,
                exposure=Exposure.independent,
            )
        ],
    )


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


def _priced_book(pair: MarketPair, book: str, away_american: int) -> MarketPair:
    """Same spread at ``book``, with the away price replaced."""
    outcomes = []
    for outcome in pair.outcomes:
        american = away_american if outcome.side is Side.away else outcome.american
        decimal = american_to_decimal(american or -110)
        outcomes.append(
            outcome.model_copy(
                update={
                    "book": book,
                    "american": american,
                    "decimal": decimal,
                    "p_raw": 1.0 / decimal,
                }
            )
        )
    return pair.model_copy(
        update={
            "book": book,
            "outcomes": outcomes,
            "overround": outcomes[0].p_raw + outcomes[1].p_raw - 1.0,
        }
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
