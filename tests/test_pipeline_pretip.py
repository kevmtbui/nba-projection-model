"""Pre-tip injury delta: rerun only for a rotation player who is newly Out."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone

import httpx
import polars as pl
import pytest

from src.features.schema import MatchupSlate, MatchupVector
from src.ingestion.injuries import afternoon_snapshot_path, write_injuries
from src.markets import american_to_decimal, expected_value, model_edge
from src.markets.schema import DevigMethod, Edge, EdgeBook, MarketKey, ProbabilitySource, Side
from src.pipeline.cli import main
from src.pipeline.discord import picks_embeds, post_slip
from src.pipeline.ledger import record_slip
from src.pipeline.runner import PretipCheck, SlateRun, pretip_check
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
from src.sizing.schema import BetRecommendation, BetSlip, Exposure, GameExposure, SizingConfig
from src.storage import ParquetLake

TIP = date(2026, 11, 28)
HOME = 1610612747
HEAT = 1610612748
CELTICS = 1610612738
SIXERS = 1610612755
GAME_ID = "0022600123"
OTHER_GAME = "0022600456"
BANKROLL = 10_000.0
PLACED = datetime(2026, 11, 28, 19, 0, tzinfo=timezone.utc)
WEBHOOK = "https://discord.test/api/webhooks/1/abc"
PICKS = "https://discord.test/api/webhooks/2/picks"


def test_pretip_check_reruns_only_for_a_new_out(tmp_path) -> None:
    root = tmp_path / "injuries"
    lake = ParquetLake(root=tmp_path / "lake")
    _write_afternoon(root, (10,))
    calls: list[date] = []
    recorded: list[int] = []

    rotation = _rotation((10, "Kept", 30.0, 0.22), (20, "New Starter", 28.0, 0.18))

    def runner(target_date, bankroll, **kwargs):
        calls.append(target_date)
        assert bankroll == 10_000.0
        assert kwargs["injuries"] is not None
        return _empty_run(target_date)

    def persist(slip, book, **kwargs):
        inserted = record_slip(slip, book, **kwargs)
        recorded.append(len(inserted))
        return inserted

    same = pretip_check(
        TIP,
        10_000.0,
        lake=lake,
        injuries_root=root,
        current=_report((10,)),
        record=True,
        ledger=tmp_path / "ledger",
        runner=runner,
        persist=persist,
        rotation=rotation,
    )
    assert same == PretipCheck(target_date=TIP, new_outs=(), reran=False, recorded=0, run=None)
    assert calls == []
    assert recorded == []

    changed = pretip_check(
        TIP,
        10_000.0,
        lake=lake,
        injuries_root=root,
        current=_report((10, 20)),
        record=True,
        ledger=tmp_path / "ledger",
        runner=runner,
        persist=persist,
        rotation=rotation,
    )
    assert changed.reran is True
    assert changed.new_outs == (20,)
    assert changed.recorded == 0
    assert changed.notify is False
    assert changed.notice is None
    assert changed.run is not None
    assert calls == [TIP]
    assert recorded == [0]

    again = pretip_check(
        TIP,
        10_000.0,
        lake=lake,
        injuries_root=root,
        current=_report((10, 20)),
        record=True,
        ledger=tmp_path / "ledger",
        runner=runner,
        persist=persist,
        rotation=rotation,
    )
    assert again.reran is False
    assert again.new_outs == ()
    assert calls == [TIP]
    assert recorded == [0]


def _write_afternoon(root, player_ids: tuple[int, ...]) -> None:
    path = write_injuries(_report(player_ids), TIP, root)
    afternoon_snapshot_path(TIP, root).write_bytes(path.read_bytes())


def _report(player_ids: tuple[int, ...]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "team_id": [HOME] * len(player_ids),
            "player_id": list(player_ids),
            "game_date": [TIP] * len(player_ids),
            "status": ["Out"] * len(player_ids),
        }
    )


def _empty_run(target: date) -> SlateRun:
    config = SizingConfig(bankroll=10_000.0)
    slip = BetSlip(
        target_date=target,
        bankroll=10_000.0,
        config=config,
        bets=[],
        slate_stake_pct=0.0,
        slate_stake_amount=0.0,
        expected_profit=0.0,
        games=[],
    )
    book = EdgeBook(
        target_date=target,
        edges=[],
        threshold=0.0,
        method=DevigMethod.multiplicative,
    )
    return SlateRun(slip=slip, edge_book=book)


def test_pretip_check_ignores_a_zero_minute_bench_scratch(tmp_path) -> None:
    root = tmp_path / "injuries"
    lake = ParquetLake(root=tmp_path / "lake")
    _write_afternoon(root, (1,))
    calls: list[date] = []

    def runner(target_date, bankroll, **kwargs):
        calls.append(target_date)
        return _empty_run(target_date)

    # Season minutes sit above 18 for everyone. Projected minutes are mpg.
    # Player 99 is the two-way: 0 projected minutes and 7th in usage.
    rotation = pl.DataFrame(
        {
            "team_id": [HOME] * 7,
            "player_id": [1, 2, 3, 4, 5, 6, 99],
            "player_name": ["Star", "Two", "Three", "Four", "Five", "Six", "Two-Way"],
            "minutes": [1400.0, 1200.0, 1100.0, 1000.0, 900.0, 800.0, 40.0],
            "mpg": [34.0, 32.0, 30.0, 28.0, 24.0, 20.0, 0.0],
            "usage": [0.28, 0.18, 0.14, 0.12, 0.10, 0.09, 0.02],
        }
    )
    result = pretip_check(
        TIP,
        10_000.0,
        lake=lake,
        injuries_root=root,
        current=_report((1, 99)),
        record=True,
        ledger=tmp_path / "ledger",
        runner=runner,
        rotation=rotation,
    )
    assert result.reran is False
    assert result.notify is False
    assert result.notice is None
    assert result.new_outs == ()
    assert calls == []


def test_pretip_check_reruns_for_top_six_usage_under_the_minute_floor(tmp_path) -> None:
    root = tmp_path / "injuries"
    lake = ParquetLake(root=tmp_path / "lake")
    _write_afternoon(root, (1,))
    calls: list[date] = []

    def runner(target_date, bankroll, **kwargs):
        calls.append(target_date)
        return _prop_run("Bench Creator")

    rotation = pl.DataFrame(
        {
            "team_id": [HOME] * 7,
            "player_id": [50, 2, 3, 4, 5, 6, 99],
            "player_name": ["Bench Creator", "Two", "Three", "Four", "Five", "Six", "Two-Way"],
            "mpg": [12.0, 32.0, 30.0, 28.0, 24.0, 20.0, 0.0],
            "usage": [0.31, 0.16, 0.13, 0.11, 0.09, 0.08, 0.02],
        }
    )
    result = pretip_check(
        TIP,
        10_000.0,
        lake=lake,
        injuries_root=root,
        current=_report((1, 50)),
        record=True,
        ledger=tmp_path / "ledger",
        runner=runner,
        persist=record_slip,
        rotation=rotation,
    )
    assert calls == [TIP]
    assert result.reran is True
    assert result.new_outs == (50,)
    assert result.notify is True
    assert result.notice == "Bench Creator OUT"
    assert result.recorded == 1


def test_pretip_check_does_not_notify_when_the_bet_is_already_in_the_ledger(tmp_path) -> None:
    root = tmp_path / "injuries"
    ledger = tmp_path / "ledger"
    lake = ParquetLake(root=tmp_path / "lake")
    _write_afternoon(root, (1,))
    priced = _prop_run("Jalen Brunson")
    assert record_slip(priced.slip, priced.edge_book, placed_at=PLACED, root=ledger)

    def runner(target_date, bankroll, **kwargs):
        return priced

    result = pretip_check(
        TIP,
        10_000.0,
        lake=lake,
        injuries_root=root,
        current=_report((1, 20)),
        record=True,
        ledger=ledger,
        runner=runner,
        persist=record_slip,
        rotation=_rotation((20, "Jalen Brunson", 33.0, 0.29)),
    )
    assert result.reran is True
    assert result.recorded == 0
    assert result.notify is False
    assert result.notice is None


def test_pretip_cli_skips_discord_unless_a_new_bet_is_unlocked(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("src.pipeline.cli._posted", list)  # routing only
    monkeypatch.delenv("DISCORD_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("DISCORD_PICKS_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("DISCORD_BOT_TOKEN", raising=False)
    monkeypatch.delenv("DISCORD_CHANNEL_ID", raising=False)
    quiet = PretipCheck(
        target_date=TIP,
        new_outs=(20,),
        reran=True,
        recorded=0,
        run=_empty_run(TIP),
        notify=False,
    )
    loud_run = _prop_run("Jalen Brunson")
    loud = PretipCheck(
        target_date=TIP,
        new_outs=(20,),
        reran=True,
        recorded=1,
        run=loud_run,
        notify=True,
        notice="Jalen Brunson OUT",
        unlocked=tuple(loud_run.slip.bets),
        affected_games=(GAME_ID,),
    )
    responses = [quiet, loud]

    def fake(*args, **kwargs):
        return responses.pop(0)

    monkeypatch.setattr("src.pipeline.cli.pretip_check", fake)
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(204)

    argv = [
        "pretip-check",
        "--date",
        TIP.isoformat(),
        "--offline",
        "--discord",
        "--discord-url",
        WEBHOOK,
        "--lake",
        str(tmp_path / "lake"),
        "--ledger",
        str(tmp_path / "ledger"),
    ]
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert main(argv, client=client) == 0
        assert seen == []
        assert main(argv, client=client) == 0
    assert len(seen) == 1
    body = json.loads(seen[0].content)
    assert body["content"].startswith("Jalen Brunson OUT")
    assert body["embeds"][0]["title"] == f"Late Scratch Alert (Jalen Brunson OUT) — {TIP.isoformat()}"
    embeds = picks_embeds(loud_run.slip, notice="Jalen Brunson OUT")
    assert embeds[0]["title"] == f"Late Scratch Alert (Jalen Brunson OUT) — {TIP.isoformat()}"


def test_pretip_check_discord_alert_is_only_the_new_bets_and_scratched_game(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("src.pipeline.cli._posted", list)  # routing only
    monkeypatch.delenv("DISCORD_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("DISCORD_BOT_TOKEN", raising=False)
    monkeypatch.delenv("DISCORD_CHANNEL_ID", raising=False)
    monkeypatch.setenv("DISCORD_PICKS_WEBHOOK_URL", PICKS)
    root = tmp_path / "injuries"
    ledger = tmp_path / "ledger"
    _write_afternoon(root, (1,))
    stored = [
        _ticket(OTHER_GAME, "Old Star", 0.05),
        _ticket(GAME_ID, "Flat Wing", 0.04),
        _ticket(GAME_ID, "Jump Wing", 0.02),
        _ticket(GAME_ID, "Alt Wing", 0.02),
    ]
    record_slip(
        _slip_of([bet for bet, _edge in stored]),
        _book_of([edge for _bet, edge in stored]),
        placed_at=PLACED,
        root=ledger,
    )
    rerun = [
        _ticket(OTHER_GAME, "Old Star", 0.05),
        _ticket(GAME_ID, "Flat Wing", 0.06),
        _ticket(GAME_ID, "Jump Wing", 0.05),
        _ticket(GAME_ID, "Alt Wing", 0.03, book="fanduel"),
        _ticket(GAME_ID, "New Wing", 0.05),
    ]
    priced = _slate_run([bet for bet, _edge in rerun])
    rotation = _rotation((20, "Jalen Brunson", 33.0, 0.29))

    def runner(target_date, bankroll, **kwargs):
        return priced

    captured: list[PretipCheck] = []

    def wrapped(target_date, bankroll, **kwargs):
        result = pretip_check(
            target_date,
            bankroll,
            runner=runner,
            current=_report((1, 20)),
            rotation=rotation,
            injuries_root=root,
            **kwargs,
        )
        captured.append(result)
        return result

    monkeypatch.setattr("src.pipeline.cli.pretip_check", wrapped)
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(204)

    argv = [
        "pretip-check",
        "--date",
        TIP.isoformat(),
        "--offline",
        "--discord",
        "--discord-url",
        WEBHOOK,
        "--lake",
        str(tmp_path / "lake"),
        "--ledger",
        str(ledger),
    ]
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert main(argv, client=client) == 0
    assert len(captured) == 1
    result = captured[0]
    assert result.notify is True
    assert result.notice == "Jalen Brunson OUT"
    assert [bet.subject for bet in result.unlocked] == ["Jump Wing", "New Wing"]
    assert result.affected_games == (GAME_ID,)
    assert [str(request.url) for request in seen] == [WEBHOOK, PICKS]
    model = json.loads(seen[0].content)
    picks = json.loads(seen[1].content)
    title = f"Late Scratch Alert (Jalen Brunson OUT) — {TIP.isoformat()}"
    assert model["embeds"][0]["title"] == title
    assert picks["embeds"][0]["title"] == title
    description = model["embeds"][0]["description"]
    posted = json.dumps(picks)
    assert description.startswith("**Bets: 2 |")
    for name in ("Jump Wing", "New Wing"):
        assert name in description
    for name in ("Old Star", "Flat Wing", "Alt Wing", "Other Star"):
        assert name not in description
        assert name not in posted
    assert "Jump Wing" in posted
    assert "New Wing" in posted
    assert "Picks: 2 |" in picks["embeds"][0]["description"]


def test_post_slip_labels_a_scratch_update_on_the_embed_title() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(204)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        post_slip(_empty_run(TIP).slip, url=WEBHOOK, client=client, notice="Jalen Brunson OUT")
    body = json.loads(seen[0].content)
    assert "Jalen Brunson OUT" in body["content"]
    assert body["embeds"] == []


def _rotation(*players: tuple[int, str, float, float]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "team_id": [HOME] * len(players),
            "player_id": [player[0] for player in players],
            "player_name": [player[1] for player in players],
            "minutes": [player[2] for player in players],
            "usage": [player[3] for player in players],
        }
    )


def _prop_run(subject: str) -> SlateRun:
    decimal = american_to_decimal(-110)
    p_win, p_push, p_loss = 0.55, 0.0, 0.45
    p_fair = 0.50
    ev = expected_value(p_win, p_loss, decimal)
    edge_value = model_edge(p_win, p_push, p_fair)
    assert edge_value is not None
    edge = Edge(
        game_id=GAME_ID,
        book="betmgm",
        market=MarketKey.player_points,
        side=Side.over,
        line=24.5,
        subject=subject,
        decimal_odds=decimal,
        p_raw=1.0 / decimal,
        p_fair=p_fair,
        p_win=p_win,
        p_push=p_push,
        p_loss=p_loss,
        ev=ev,
        edge=edge_value,
        method=DevigMethod.multiplicative,
        source=ProbabilitySource.quantiles,
    )
    stake_pct = 0.01
    amount = stake_pct * BANKROLL
    bet = BetRecommendation(
        game_id=edge.game_id,
        book=edge.book,
        market=edge.market,
        side=edge.side,
        line=edge.line,
        subject=edge.subject,
        decimal_odds=edge.decimal_odds,
        stake_pct=stake_pct,
        stake_amount=amount,
        kelly_full=0.055,
        kelly_fractional=0.01375,
        kelly_sharp=0.01,
        expected_profit=amount * edge.ev,
        ev=edge.ev,
        edge=edge.edge,
        p_fair=edge.p_fair,
        correlation_scale=1.0,
    )
    config = SizingConfig(bankroll=BANKROLL)
    slip = BetSlip(
        target_date=TIP,
        bankroll=BANKROLL,
        config=config,
        bets=[bet],
        slate_stake_pct=stake_pct,
        slate_stake_amount=amount,
        expected_profit=bet.expected_profit,
        games=[
            GameExposure(
                game_id=GAME_ID,
                stake_pct=stake_pct,
                n_bets=1,
                exposure=Exposure.independent,
            )
        ],
    )
    book = EdgeBook(
        target_date=TIP,
        edges=[edge],
        threshold=0.0,
        method=DevigMethod.multiplicative,
    )
    return SlateRun(slip=slip, edge_book=book)


def _ticket(
    game_id: str,
    subject: str,
    ev: float,
    *,
    book: str = "betmgm",
) -> tuple[BetRecommendation, Edge]:
    base = _prop_run(subject)
    edge = base.edge_book.edges[0].model_copy(update={"game_id": game_id, "book": book})
    amount = 0.01 * BANKROLL
    bet = base.slip.bets[0].model_copy(
        update={
            "game_id": game_id,
            "book": book,
            "ev": ev,
            "expected_profit": amount * ev,
        }
    )
    return bet, edge


def _slip_of(bets: list[BetRecommendation]) -> BetSlip:
    grouped: dict[str, list[BetRecommendation]] = {}
    for bet in bets:
        grouped.setdefault(bet.game_id, []).append(bet)
    config = SizingConfig(bankroll=BANKROLL)
    return BetSlip(
        target_date=TIP,
        bankroll=BANKROLL,
        config=config,
        bets=list(bets),
        slate_stake_pct=sum(bet.stake_pct for bet in bets),
        slate_stake_amount=sum(bet.stake_amount for bet in bets),
        expected_profit=sum(bet.expected_profit for bet in bets),
        games=[
            GameExposure(
                game_id=game_id,
                stake_pct=sum(bet.stake_pct for bet in rows),
                n_bets=len(rows),
                exposure=Exposure.independent,
            )
            for game_id, rows in grouped.items()
        ],
    )


def _book_of(edges: list[Edge]) -> EdgeBook:
    return EdgeBook(
        target_date=TIP,
        edges=list(edges),
        threshold=0.0,
        method=DevigMethod.multiplicative,
    )


def _slate_run(bets: list[BetRecommendation]) -> SlateRun:
    slate = MatchupSlate(
        target_date=TIP,
        feature_cutoff=TIP,
        games={
            OTHER_GAME: MatchupVector(
                game_id=OTHER_GAME,
                season="2026-27",
                home_team_id=CELTICS,
                away_team_id=SIXERS,
            ),
            GAME_ID: MatchupVector(
                game_id=GAME_ID,
                season="2026-27",
                home_team_id=HOME,
                away_team_id=HEAT,
            ),
        },
    )
    simulations = SlateSimulation(
        target_date=TIP,
        games={
            OTHER_GAME: _simulated(OTHER_GAME, CELTICS, "Other Star"),
            GAME_ID: _simulated(GAME_ID, HOME, "Scratch Teammate"),
        },
    )
    return SlateRun(
        slip=_slip_of(bets),
        edge_book=_book_of([]),
        simulations=simulations,
        slate=slate,
    )


def _simulated(game_id: str, team_id: int, name: str) -> GameSimulation:
    return GameSimulation(
        game_id=game_id,
        n_sims=32,
        seed=0,
        margin=MarginDistribution(
            mean=4.0,
            quantiles=QuantileSet(q=[0.5], value=[4.0]),
            median_home_margin=4.0,
            fair_home_spread=-4.0,
            home_win_prob=0.6,
            away_win_prob=0.4,
            tie_prob=0.0,
            margin_points=[4],
            margin_pmf=[1.0],
        ),
        total=TotalDistribution(
            mean=220.0,
            quantiles=QuantileSet(q=[0.5], value=[220.0]),
            total_points=[220, 221],
            over_prob=[0.6, 0.4],
        ),
        home_total=_side_total("home", 112.0),
        away_total=_side_total("away", 108.0),
        players=[
            PlayerStatDistribution(
                player_id=team_id,
                team_id=team_id,
                player_name=name,
                points=_mean(20.0),
                rebounds=_mean(6.0),
                assists=_mean(4.0),
                fg3m=_mean(2.0),
                pra=_mean(30.0),
                minutes=_mean(32.0),
            )
        ],
    )


def _side_total(side: str, mean: float) -> TeamTotalDistribution:
    return TeamTotalDistribution(
        side=side,
        mean=mean,
        quantiles=QuantileSet(q=[0.5], value=[mean]),
        points=[int(mean)],
        pmf=[1.0],
    )


def _mean(value: float) -> StatSummary:
    low = max(0.0, value - 2.0)
    return StatSummary(mean=value, quantiles=QuantileSet(q=[0.25, 0.5, 0.75], value=[low, value, value + 2.0]))
