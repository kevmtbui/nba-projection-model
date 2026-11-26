"""Symmetric +5% EV, asymmetric solver order, and an offline Ontario slate."""

from __future__ import annotations

import socket
from datetime import date
from pathlib import Path

import httpx
import pytest

from src.markets import (
    ONTARIO_BOOKS,
    BookOutcome,
    DevigMethod,
    MarketKey,
    MarketPair,
    Side,
    american_to_decimal,
    consensus,
    devig,
    filter_edges,
    implied_from_american,
    load_snapshot,
    normalize,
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

FIXTURE = Path(__file__).parent / "fixtures" / "odds" / "slate.json"
GAME_ID = "0022400123"
TIP = date(2024, 11, 20)
_GRID = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
EVEN = [implied_from_american(-110), implied_from_american(-110)]
ASYMMETRIC = [implied_from_american(-250), implied_from_american(210)]


def _quantiles(values: list[float]) -> QuantileSet:
    return QuantileSet(q=_GRID, value=values)


def _stat(mean: float, values: list[float]) -> StatSummary:
    return StatSummary(mean=mean, quantiles=_quantiles(values))


def _player(player_id: int, name: str) -> PlayerStatDistribution:
    # Half-point props sit below the grid, so the over is the long quantile tail.
    counting = _stat(34.0, [28, 30, 32, 34, 36, 38, 40])
    return PlayerStatDistribution(
        player_id=player_id,
        team_id=1,
        player_name=name,
        points=counting,
        rebounds=counting,
        assists=counting,
        fg3m=counting,
        pra=counting,
        minutes=_stat(32.0, [20, 24, 28, 32, 36, 38, 40]),
    )


def _slate() -> SlateSimulation:
    margin = MarginDistribution(
        mean=5.75,
        quantiles=_quantiles([-1, -1, -1, 8, 8, 8, 8]),
        median_home_margin=8.0,
        fair_home_spread=-8.0,
        home_win_prob=0.75,
        away_win_prob=0.25,
        tie_prob=0.0,
        margin_points=[-1, 8],
        margin_pmf=[0.25, 0.75],
    )
    game = GameSimulation(
        game_id=GAME_ID,
        n_sims=4,
        seed=0,
        margin=margin,
        total=TotalDistribution(
            mean=226.0,
            quantiles=_quantiles([220, 222, 224, 226, 228, 230, 232]),
            total_points=[224, 225],
            over_prob=[1.0, 0.75],
        ),
        home_total=TeamTotalDistribution(
            side="home",
            mean=118.0,
            quantiles=_quantiles([110, 112, 116, 118, 120, 122, 124]),
            points=[110, 120],
            pmf=[0.2, 0.8],
        ),
        away_total=TeamTotalDistribution(
            side="away",
            mean=108.0,
            quantiles=_quantiles([100, 104, 106, 108, 110, 112, 114]),
            points=[100, 110],
            pmf=[0.5, 0.5],
        ),
        players=[
            _player(0, "Jayson Tatum"),
            _player(1, "Joel Embiid"),
            _player(2, "Tyrese Maxey"),
        ],
    )
    return SlateSimulation(target_date=TIP, games={GAME_ID: game})


def _refuse_network(*args: object, **kwargs: object) -> None:
    raise AssertionError("slate acceptance must not open a socket")


def _moneyline(american_home: int, american_away: int) -> MarketPair:
    def offer(side: Side, name: str, american: int) -> BookOutcome:
        return BookOutcome(
            book="pinnacle",
            event_id="evt",
            market=MarketKey.h2h,
            side=side,
            name=name,
            american=american,
            decimal=american_to_decimal(american),
            p_raw=implied_from_american(american),
        )

    home = offer(Side.home, "Home", american_home)
    away = offer(Side.away, "Away", american_away)
    return MarketPair(
        book="pinnacle",
        event_id="evt",
        game_id=GAME_ID,
        market=MarketKey.h2h,
        home_team="Home",
        away_team="Away",
        outcomes=[home, away],
        overround=home.p_raw + away.p_raw - 1.0,
    )


def test_even_money_ev_is_five_percent() -> None:
    # -110/-110 is a fair 1/2. A 0.55 win probability with no push is EV +0.05.
    simulation = _slate().games[GAME_ID].model_copy(
        update={
            "margin": MarginDistribution(
                mean=0.1,
                quantiles=_quantiles([-1, -1, -1, 1, 1, 1, 1]),
                median_home_margin=1.0,
                fair_home_spread=-1.0,
                home_win_prob=0.55,
                away_win_prob=0.45,
                tie_prob=0.0,
                margin_points=[-1, 1],
                margin_pmf=[0.45, 0.55],
            )
        }
    )
    pair = _moneyline(-110, -110)
    assert [outcome.p_raw for outcome in pair.outcomes] == pytest.approx(EVEN)
    decimal = pair.outcomes[0].decimal
    assert decimal == 21.0 / 11.0
    for method in DevigMethod:
        fair = devig(EVEN, method, book="pinnacle")
        assert fair.p_fair == [0.5, 0.5]
        assert sum(fair.p_fair) == 1.0
        board = filter_edges(simulation, [pair], method=method, market_blend=0.0)
        assert len(board.edges) == 1
        edge = board.edges[0]
        assert edge.side is Side.home
        assert edge.p_fair == 0.5
        assert edge.p_win == 0.55
        assert edge.p_push == 0.0
        assert edge.p_loss == pytest.approx(0.45)
        assert edge.p_win + edge.p_push + edge.p_loss == pytest.approx(1.0)
        assert edge.ev == edge.p_win * (edge.decimal_odds - 1.0) - edge.p_loss
        assert edge.edge == edge.p_win / (1.0 - edge.p_push) - edge.p_fair
        assert edge.ev == pytest.approx(0.05, abs=1e-12)
        assert edge.edge == pytest.approx(0.05, abs=1e-12)


def test_asymmetric_solvers_keep_favorite_order() -> None:
    # On -250/+210 the favorite ranks power, Shin equal to additive, then multiplicative.
    fair = {method: devig(ASYMMETRIC, method, book="pinnacle") for method in DevigMethod}
    favorite = {method: priced.p_fair[0] for method, priced in fair.items()}
    assert favorite[DevigMethod.power] > favorite[DevigMethod.shin]
    assert favorite[DevigMethod.shin] == pytest.approx(favorite[DevigMethod.additive], abs=1e-12)
    assert favorite[DevigMethod.additive] > favorite[DevigMethod.multiplicative]
    booksum = sum(ASYMMETRIC)
    shift = (booksum - 1.0) / 2.0
    assert fair[DevigMethod.multiplicative].p_fair == pytest.approx(
        [probability / booksum for probability in ASYMMETRIC],
        abs=1e-12,
    )
    assert fair[DevigMethod.additive].p_fair == pytest.approx(
        [probability - shift for probability in ASYMMETRIC],
        abs=1e-12,
    )
    delta = ASYMMETRIC[0] - ASYMMETRIC[1]
    clarke_z = ((booksum - 1.0) * (delta * delta - booksum)) / (booksum * (delta * delta - 1.0))
    assert fair[DevigMethod.shin].parameter == pytest.approx(clarke_z, abs=1e-12)
    for method in (DevigMethod.power, DevigMethod.shin):
        bracket = devig(ASYMMETRIC, method, book="pinnacle", solver="brentq")
        stepped = devig(ASYMMETRIC, method, book="pinnacle", solver="newton")
        assert bracket.p_fair == pytest.approx(stepped.p_fair, abs=1e-12)
        assert bracket.parameter == pytest.approx(stepped.parameter, abs=1e-12)
    for priced in fair.values():
        assert sum(priced.p_fair) == pytest.approx(1.0)
        assert all(0.0 < probability < 1.0 for probability in priced.p_fair)


def test_offline_slate_prices_ontario_books_off_the_sharp_consensus(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(httpx, "Client", _refuse_network)
    monkeypatch.setattr(httpx, "request", _refuse_network)
    monkeypatch.setattr(socket, "create_connection", _refuse_network)

    pairs = normalize(load_snapshot(FIXTURE))
    assert len(pairs) == 15
    assert {pair.game_id for pair in pairs} == {GAME_ID}
    grouped: dict[tuple[str | None, MarketKey, float | None, str | None], list] = {}
    for pair in pairs:
        subject = None if pair.subject is None else pair.subject.casefold()
        grouped.setdefault((pair.game_id, pair.market, pair.line, subject), []).append(pair)

    sharp: dict[tuple[str | None, MarketKey, float | None, str | None], object] = {}
    for key, bucket in grouped.items():
        seen: set[str] = set()
        books = []
        for pair in bucket:
            if pair.book in seen:
                continue
            seen.add(pair.book)
            books.append(devig([outcome.p_raw for outcome in pair.outcomes], book=pair.book))
        fair = consensus(books)
        assert fair.books == ["pinnacle"]
        assert fair.used_fallback is False
        assert sum(fair.p_fair) == pytest.approx(1.0)
        sharp[key] = fair

    slate = _slate()
    board = filter_edges(slate, pairs, books=ONTARIO_BOOKS, market_blend=0.0)
    opened = filter_edges(slate, pairs, market_blend=0.0)
    assert board.target_date == TIP
    assert board.method is DevigMethod.multiplicative
    assert board.edges
    offered = {edge.book for edge in board.edges}
    assert offered <= set(ONTARIO_BOOKS)
    assert offered == {"draftkings"}
    assert "pinnacle" in {edge.book for edge in opened.edges}
    assert any(edge.market is MarketKey.player_points for edge in opened.edges)
    assert all(edge.market not in {MarketKey.player_points, MarketKey.player_rebounds, MarketKey.player_assists, MarketKey.player_threes, MarketKey.player_points_rebounds_assists} for edge in board.edges)

    for edge in board.edges:
        subject = None if edge.subject is None else edge.subject.casefold()
        line = edge.line if edge.market is not MarketKey.spreads else (-edge.line if edge.side is Side.away else edge.line)
        fair = sharp[(edge.game_id, edge.market, line, subject)]
        index = 0 if edge.side in {Side.home, Side.over} else 1
        assert edge.p_fair == pytest.approx(fair.p_fair[index])
        assert edge.ev > 0.0

    moneyline = next(edge for edge in board.edges if edge.market is MarketKey.h2h and edge.side is Side.home)
    pinnacle = next(pair for pair in pairs if pair.book == "pinnacle" and pair.market is MarketKey.h2h)
    draftkings = next(pair for pair in pairs if pair.book == "draftkings" and pair.market is MarketKey.h2h)
    sharp_home = devig([outcome.p_raw for outcome in pinnacle.outcomes], book="pinnacle").p_fair[0]
    soft_home = devig([outcome.p_raw for outcome in draftkings.outcomes], book="draftkings").p_fair[0]
    assert moneyline.p_fair == pytest.approx(sharp_home)
    assert moneyline.p_fair != pytest.approx(soft_home)

    total = next(edge for edge in board.edges if edge.market is MarketKey.totals and edge.side is Side.over)
    soft_total = next(pair for pair in pairs if pair.book == "draftkings" and pair.market is MarketKey.totals)
    assert total.p_fair == pytest.approx(sharp[(GAME_ID, MarketKey.totals, 224.5, None)].p_fair[0])
    assert total.p_fair != pytest.approx(devig([outcome.p_raw for outcome in soft_total.outcomes], book="draftkings").p_fair[0])
