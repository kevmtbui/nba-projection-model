"""HCA calibration, away-dog filters, pre-tip cutoff, and open-exposure caps."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.features.schema import ContextBlock, MatchupVector, PaceBlock
from src.markets.config import AWAY_H2H_MAX_DECIMAL_ODDS, AWAY_H2H_MIN_EDGE, PRETIP_BUFFER_MINUTES
from src.markets.ev import filter_edges
from src.markets.odds import american_to_decimal, implied_from_american
from src.markets.schema import BookOutcome, MarketKey, MarketPair, Side
from src.pipeline.exposure import apply_open_exposure
from src.pipeline.ledger import Ledger, record_slip
from src.pipeline.runner import run_slate
from src.simulation.engine import run_game, summarize
from src.simulation.parameters import ensure_home_court, prepare_game
from src.simulation.priors import home_court_points
from src.simulation.schema import (
    GameSimulation,
    MarginDistribution,
    QuantileSet,
    TeamTotalDistribution,
    TotalDistribution,
)
from src.sizing import size_book
from src.storage import ParquetLake
from tests.sizing_support import make_book, make_edge

HOME = 1610612738
AWAY = 1610612755
GAME_ID = "0022400123"
TIP = date(2024, 11, 20)
COMMENCE = datetime(2024, 11, 20, 0, 30, tzinfo=timezone.utc)
BANKROLL = 10_000.0
_GRID = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]


def test_hca_increase_preserves_totals_and_shifts_win_probability() -> None:
    assert home_court_points() == pytest.approx(3.0)
    filled = ensure_home_court(_matchup())
    assert filled.context.hca_pts_per_100 == pytest.approx(3.0)

    previous = prepare_game(
        _matchup(pace=PaceBlock(expected_pace=100.0), context=ContextBlock(hca_pts_per_100=2.0))
    )
    raised = prepare_game(
        _matchup(pace=PaceBlock(expected_pace=100.0), context=ContextBlock(hca_pts_per_100=3.0))
    )
    assert previous.home.ortg + previous.away.ortg == pytest.approx(raised.home.ortg + raised.away.ortg)
    assert raised.home.ortg - raised.away.ortg == pytest.approx(
        (previous.home.ortg - previous.away.ortg) + 1.0
    )

    before = summarize(run_game(previous, n_sims=4_000, seed=0))
    after = summarize(run_game(raised, n_sims=4_000, seed=0))
    assert after.total.mean == pytest.approx(before.total.mean, abs=0.75)
    assert after.margin.home_win_prob > before.margin.home_win_prob
    assert after.margin.mean > before.margin.mean


def test_away_underdog_filter_keeps_home_longshots_and_totals() -> None:
    away_dog = filter_edges(
        _priced_game(home_win=0.58, away_win=0.42, total_mean=221.0),
        [_h2h(-350, 290)],
        market_blend=0.0,
    )
    assert all(edge.side is not Side.away for edge in away_dog.edges)
    assert american_to_decimal(290) > AWAY_H2H_MAX_DECIMAL_ODDS

    home_dog = filter_edges(
        _priced_game(home_win=0.42, away_win=0.58, total_mean=221.0),
        [_h2h(290, -350)],
        market_blend=0.0,
    )
    home = next(edge for edge in home_dog.edges if edge.side is Side.home)
    assert home.decimal_odds == pytest.approx(american_to_decimal(290))
    assert home.decimal_odds > AWAY_H2H_MAX_DECIMAL_ODDS
    assert home.ev > 0.0

    totals = filter_edges(
        _priced_game(home_win=0.55, away_win=0.45, total_mean=224.0, over_prob=0.62),
        [_total_pair(220.5, over=290, under=-350)],
        market_blend=0.0,
    )
    over = next(edge for edge in totals.edges if edge.market is MarketKey.totals and edge.side is Side.over)
    assert over.decimal_odds == pytest.approx(american_to_decimal(290))
    assert over.ev > 0.0

    low_edge_away = filter_edges(
        _priced_game(home_win=0.62, away_win=0.38, total_mean=220.0),
        [_h2h(-150, 140)],
        market_blend=0.0,
    )
    assert all(not (edge.market is MarketKey.h2h and edge.side is Side.away) for edge in low_edge_away.edges)
    assert AWAY_H2H_MIN_EDGE == pytest.approx(0.045)


def test_pretip_cutoff_blocks_games_already_underway() -> None:
    simulation = _priced_game(home_win=0.62, away_win=0.38, total_mean=220.0)
    pair = _h2h(-110, -110).model_copy(update={"commence_time": COMMENCE})
    late = COMMENCE - timedelta(minutes=PRETIP_BUFFER_MINUTES) + timedelta(seconds=1)
    tipped = COMMENCE + timedelta(minutes=8)
    early = COMMENCE - timedelta(minutes=15)

    blocked_late = filter_edges(simulation, [pair], market_blend=0.0, now=late)
    blocked_live = filter_edges(simulation, [pair], market_blend=0.0, now=tipped)
    open_board = filter_edges(simulation, [pair], market_blend=0.0, now=early)
    assert blocked_late.edges == []
    assert blocked_live.edges == []
    assert open_board.edges


def test_late_scratch_rerun_does_not_price_in_play_odds(tmp_path: Path) -> None:
    slate_games = {
        GAME_ID: MatchupVector(
            game_id=GAME_ID,
            season="2024-25",
            home_team_id=HOME,
            away_team_id=AWAY,
        )
    }
    from src.features.schema import MatchupSlate

    slate = MatchupSlate(target_date=TIP, feature_cutoff=TIP, games=slate_games)
    snapshot = Path("tests/fixtures/odds/slate.json")
    live = run_slate(
        TIP,
        BANKROLL,
        lake=ParquetLake(root=tmp_path / "lake"),
        offline=True,
        snapshot_path=snapshot,
        slate=slate,
        n_sims=200,
        seed=0,
        now=COMMENCE + timedelta(minutes=12),
    )
    pretip = run_slate(
        TIP,
        BANKROLL,
        lake=ParquetLake(root=tmp_path / "lake-open"),
        offline=True,
        snapshot_path=snapshot,
        slate=slate,
        n_sims=200,
        seed=0,
        now=COMMENCE - timedelta(minutes=20),
    )
    assert live.edge_book.edges == []
    assert live.slip.bets == []
    assert pretip.pairs
    assert all(
        pair.commence_time is None or pair.commence_time > COMMENCE - timedelta(minutes=20)
        for pair in pretip.pairs
    )


def test_line_tick_does_not_stack_a_second_total(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger"
    first_edge = make_edge(
        GAME_ID,
        market=MarketKey.totals,
        side=Side.over,
        line=210.5,
        decimal_odds=1.91,
        p_win=0.58,
        p_fair=0.50,
    )
    first_book = make_book([first_edge], target_date=TIP)
    first_slip = size_book(first_book, bankroll=BANKROLL)
    assert first_slip.bets
    recorded = record_slip(
        first_slip,
        first_book,
        placed_at=datetime(2024, 11, 20, 20, 30, tzinfo=timezone.utc),
        root=ledger,
    )
    assert recorded
    open_stake = recorded[0].stake_amount

    moved = make_edge(
        GAME_ID,
        market=MarketKey.totals,
        side=Side.over,
        line=211.5,
        decimal_odds=1.91,
        p_win=0.58,
        p_fair=0.50,
    )
    moved_book = make_book([moved], target_date=TIP)
    raw = size_book(moved_book, bankroll=BANKROLL)
    assert raw.bets
    resized = apply_open_exposure(raw, ledger=ledger)
    added = sum(bet.stake_amount for bet in resized.bets)
    assert added == pytest.approx(max(0.0, raw.bets[0].stake_amount - open_stake))
    assert open_stake + added == pytest.approx(max(open_stake, raw.bets[0].stake_amount))
    assert open_stake + added < open_stake + raw.bets[0].stake_amount - 1e-6

    if resized.bets:
        record_slip(
            resized,
            moved_book,
            placed_at=datetime(2024, 11, 20, 23, 49, tzinfo=timezone.utc),
            root=ledger,
        )
    rows = Ledger(ledger).records(TIP)
    totals = [row for row in rows if row.market is MarketKey.totals and row.side is Side.over]
    assert sum(row.stake_amount for row in totals) == pytest.approx(open_stake + added)
    assert sum(row.stake_amount for row in totals) < open_stake + raw.bets[0].stake_amount - 1e-6


def _matchup(**overrides: object) -> MatchupVector:
    payload: dict[str, object] = {
        "game_id": GAME_ID,
        "season": "2024-25",
        "home_team_id": HOME,
        "away_team_id": AWAY,
    }
    payload.update(overrides)
    return MatchupVector(**payload)


def _quantiles(values: list[float]) -> QuantileSet:
    return QuantileSet(q=_GRID, value=values)


def _priced_game(
    *,
    home_win: float,
    away_win: float,
    total_mean: float,
    over_prob: float = 0.48,
) -> GameSimulation:
    margin = MarginDistribution(
        mean=4.0 if home_win >= away_win else -4.0,
        quantiles=_quantiles([-12, -8, -4, 0, 4, 8, 12]),
        median_home_margin=4.0 if home_win >= away_win else -4.0,
        fair_home_spread=-4.0 if home_win >= away_win else 4.0,
        home_win_prob=home_win,
        away_win_prob=away_win,
        tie_prob=max(0.0, 1.0 - home_win - away_win),
        margin_points=[-1, 1],
        margin_pmf=[away_win, home_win],
    )
    total = TotalDistribution(
        mean=total_mean,
        quantiles=_quantiles([200, 208, 214, total_mean, 228, 234, 242]),
        total_points=[219, 220, 221, 222],
        over_prob=[over_prob, over_prob - 0.04, over_prob - 0.08, over_prob - 0.12],
    )
    return GameSimulation(
        game_id="15",
        n_sims=100,
        seed=0,
        margin=margin,
        total=total,
        home_total=_team("home"),
        away_total=_team("away"),
        players=[],
    )


def _team(side: str) -> TeamTotalDistribution:
    return TeamTotalDistribution(
        side=side,
        mean=110.0,
        quantiles=_quantiles([96, 102, 106, 110, 114, 118, 124]),
        points=[109, 110, 111],
        pmf=[0.3, 0.4, 0.3],
    )


def _offer(
    market: MarketKey,
    side: Side,
    name: str,
    american: int,
    *,
    line: float | None = None,
) -> BookOutcome:
    return BookOutcome(
        book="fanduel",
        event_id="evt",
        market=market,
        side=side,
        name=name,
        line=line,
        american=american,
        decimal=american_to_decimal(american),
        p_raw=implied_from_american(american),
    )


def _pair(market: MarketKey, left: BookOutcome, right: BookOutcome) -> MarketPair:
    return MarketPair(
        book=left.book,
        event_id="evt",
        game_id="15",
        market=market,
        line=None if market is MarketKey.h2h else left.line,
        home_team="Home",
        away_team="Away",
        commence_time=COMMENCE,
        outcomes=[left, right],
        overround=left.p_raw + right.p_raw - 1.0,
    )


def _h2h(home_price: int, away_price: int) -> MarketPair:
    return _pair(
        MarketKey.h2h,
        _offer(MarketKey.h2h, Side.home, "Home", home_price),
        _offer(MarketKey.h2h, Side.away, "Away", away_price),
    )


def _total_pair(line: float, *, over: int, under: int) -> MarketPair:
    return _pair(
        MarketKey.totals,
        _offer(MarketKey.totals, Side.over, "Over", over, line=line),
        _offer(MarketKey.totals, Side.under, "Under", under, line=line),
    )
