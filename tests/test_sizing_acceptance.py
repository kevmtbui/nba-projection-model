"""Quarter-Kelly benchmark, sharp anchor, caps, and same-game haircuts."""

from __future__ import annotations

import pytest

from src.markets.schema import MarketKey, Side
from src.sizing import Anchor, Exposure, SizingConfig, full_kelly, sharp_kelly, size_book, size_edge
from tests.sizing_support import make_book, make_draws, make_edge

D = 21 / 11
BANKROLL = 10_000


def test_quarter_kelly_benchmark():
    assert full_kelly(0.55, 0.45, D) == pytest.approx(0.055, abs=1e-12)
    edge = make_edge("0022400300", decimal_odds=D, p_win=0.55, p_loss=0.45, p_fair=0.55)
    sized = size_edge(edge, bankroll=BANKROLL, config=SizingConfig(bankroll=BANKROLL, unit=1))
    assert sized.kelly_full == pytest.approx(0.055, abs=1e-12)
    assert sized.kelly_fractional == pytest.approx(0.01375, abs=1e-12)
    assert sized.stake_pct == pytest.approx(0.01375, abs=1e-12)
    assert sized.stake_amount == pytest.approx(137.50, abs=1e-9)
    assert sized.book == "fanduel"


def test_push_identity_is_ev_over_net_odds():
    # p_push = 0.2 is absent from the denominator. f* = 0.2, not 0.2 / 0.8.
    assert full_kelly(0.5, 0.3, 2.0) == pytest.approx(0.2, abs=1e-12)


def test_min_anchor_stakes_the_sharp_fraction():
    edge = make_edge("0022400300", decimal_odds=D, p_win=0.55, p_loss=0.45, p_fair=0.53)
    config = SizingConfig(bankroll=BANKROLL, anchor=Anchor.min)
    sized = size_edge(edge, bankroll=BANKROLL, config=config)
    sharp = sharp_kelly(0.53, 0.0, D)
    assert sized.kelly_fractional == pytest.approx(0.01375, abs=1e-12)
    assert sized.stake_pct == pytest.approx(0.25 * sharp, abs=1e-12)
    assert sized.stake_pct < 0.01375


def test_same_game_penalty_and_game_cap_leave_a_single_bet():
    game_a = "0022400301"
    game_b = "0022400302"
    shared = dict(decimal_odds=2.0, p_win=0.60, p_loss=0.40, p_fair=0.60)
    legs = [
        make_edge(game_a, book="fanduel", market=MarketKey.spreads, side=Side.home, line=-3.5, **shared),
        make_edge(game_a, book="draftkings", market=MarketKey.totals, side=Side.over, line=220.5, **shared),
        make_edge(
            game_a,
            book="betmgm",
            market=MarketKey.player_points,
            side=Side.over,
            line=24.5,
            subject="Jalen Brunson",
            **shared,
        ),
    ]
    single = make_edge(game_b, book="caesars", decimal_odds=D, p_win=0.55, p_loss=0.45, p_fair=0.55)
    slip = size_book(
        make_book([*legs, single]),
        bankroll=BANKROLL,
        config=SizingConfig(bankroll=BANKROLL, max_bets_per_game=None),
    )
    grouped = {bet.market: bet for bet in slip.bets if bet.game_id == game_a}
    for leg in legs:
        assert grouped[leg.market].stake_pct < size_edge(leg, bankroll=BANKROLL).stake_pct
    game = next(row for row in slip.games if row.game_id == game_a)
    assert game.exposure is Exposure.penalty
    assert game.stake_pct <= 0.05 + 1e-12
    assert game.n_bets == 3
    lone = next(bet for bet in slip.bets if bet.game_id == game_b)
    assert lone.stake_pct == pytest.approx(size_edge(single, bankroll=BANKROLL).stake_pct, abs=1e-12)
    assert next(row for row in slip.games if row.game_id == game_b).exposure is Exposure.independent


def test_slate_cap_scales_the_book():
    edges = [
        make_edge(
            f"002240031{index}",
            decimal_odds=2.0,
            p_win=0.9,
            p_loss=0.1,
            p_fair=0.9,
        )
        for index in range(4)
    ]
    config = SizingConfig(bankroll=BANKROLL, max_side_pct=0.03)
    slip = size_book(make_book(edges), bankroll=BANKROLL, config=config)
    assert slip.slate_stake_pct == pytest.approx(0.10, abs=1e-12)
    assert all(bet.stake_pct == pytest.approx(0.025, abs=1e-12) for bet in slip.bets)


def test_comoving_draws_share_one_fractional_budget():
    game_id = "0022400320"
    home = [110.0] * 11 + [90.0] * 9
    away = [100.0] * 20
    edge_a = make_edge(
        game_id,
        book="fanduel",
        market=MarketKey.spreads,
        side=Side.home,
        line=-0.5,
        decimal_odds=D,
        p_win=0.55,
        p_loss=0.45,
        p_fair=0.55,
    )
    edge_b = make_edge(
        game_id,
        book="draftkings",
        market=MarketKey.totals,
        side=Side.over,
        line=200.5,
        decimal_odds=D,
        p_win=0.55,
        p_loss=0.45,
        p_fair=0.55,
    )
    solo = size_edge(edge_a, bankroll=BANKROLL)
    draws = {game_id: make_draws(game_id, home, away)}
    slip = size_book(make_book([edge_a, edge_b]), bankroll=BANKROLL, draws=draws)
    game = slip.games[0]
    assert game.exposure is Exposure.monte_carlo
    assert game.stake_pct == pytest.approx(solo.stake_pct, rel=0.05)
    assert game.stake_pct < solo.stake_pct * 1.5
    assert all(bet.stake_pct <= solo.stake_pct + 1e-12 for bet in slip.bets)


def test_unsettled_player_falls_back_to_the_penalty():
    game_id = "0022400321"
    spread = make_edge(
        game_id,
        book="fanduel",
        market=MarketKey.spreads,
        side=Side.home,
        line=-3.5,
        decimal_odds=2.0,
        p_win=0.60,
        p_loss=0.40,
        p_fair=0.60,
    )
    missing = make_edge(
        game_id,
        book="draftkings",
        market=MarketKey.player_points,
        side=Side.over,
        line=24.5,
        subject="Missing Player",
        decimal_odds=2.0,
        p_win=0.60,
        p_loss=0.40,
        p_fair=0.60,
    )
    draws = make_draws(game_id, [110.0, 90.0], [100.0, 100.0], names=("Jalen Brunson",))
    slip = size_book(make_book([spread, missing]), bankroll=BANKROLL, draws={game_id: draws})
    assert slip.games[0].exposure is Exposure.penalty
    assert slip.games[0].n_bets == 2
    by_book = {bet.book: bet for bet in slip.bets}
    assert by_book["fanduel"].stake_pct < size_edge(spread, bankroll=BANKROLL).stake_pct
    assert by_book["draftkings"].stake_pct < size_edge(missing, bankroll=BANKROLL).stake_pct
