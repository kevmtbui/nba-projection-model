"""Correlation sign, dollar rounding, and the slate peel."""

from __future__ import annotations

import numpy as np
import pytest

from src.markets.schema import MarketKey, Side
from src.sizing import Exposure, SizingConfig, size_book, size_edge
from tests.sizing_support import make_book, make_draws, make_edge

GAME = "0022400200"


def test_opposite_sides_are_not_increased():
    home = make_edge(GAME, book="fanduel", market=MarketKey.h2h, side=Side.home)
    away = make_edge(GAME, book="draftkings", market=MarketKey.h2h, side=Side.away)
    solo_home = size_edge(home, bankroll=10_000)
    slip = size_book(make_book([home, away]), bankroll=10_000)
    assert len(slip.bets) == 1
    assert slip.bets[0].side is Side.home
    assert slip.bets[0].stake_pct == pytest.approx(solo_home.stake_pct, abs=1e-12)
    assert slip.games[0].n_bets == 1


def test_best_price_and_per_game_cap_keep_two_bets():
    game = "0022400340"
    shared = dict(p_win=0.55, p_loss=0.45, p_fair=0.55)
    short = make_edge(
        game,
        book="betmgm",
        market=MarketKey.spreads,
        side=Side.home,
        line=-3.5,
        decimal_odds=1.91,
        **shared,
    )
    priced = make_edge(
        game,
        book="fanduel",
        market=MarketKey.spreads,
        side=Side.home,
        line=-3.5,
        decimal_odds=2.05,
        **shared,
    )
    money = make_edge(
        game,
        book="draftkings",
        market=MarketKey.h2h,
        side=Side.home,
        decimal_odds=1.95,
        **shared,
    )
    total = make_edge(
        game,
        book="betrivers",
        market=MarketKey.totals,
        side=Side.over,
        line=224.5,
        decimal_odds=1.95,
        **shared,
    )
    prop = make_edge(
        game,
        book="caesars",
        market=MarketKey.player_points,
        side=Side.over,
        line=24.5,
        subject="Cade Cunningham",
        decimal_odds=2.10,
        **shared,
    )
    slip = size_book(make_book([short, priced, money, total, prop]), bankroll=10_000)
    assert len(slip.bets) == 2
    by_market = {bet.market: bet for bet in slip.bets}
    assert set(by_market) == {MarketKey.player_points, MarketKey.spreads}
    assert by_market[MarketKey.spreads].book == "fanduel"
    assert by_market[MarketKey.spreads].decimal_odds == pytest.approx(2.05)


def test_one_total_and_one_side_line_per_game():
    game = "0022400400"
    other = "0022400401"
    over_short = make_edge(
        game,
        book="fanduel",
        market=MarketKey.totals,
        side=Side.over,
        line=218.5,
        decimal_odds=1.95,
        p_win=0.54,
        p_loss=0.46,
        p_fair=0.50,
    )
    over_long = make_edge(
        game,
        book="draftkings",
        market=MarketKey.totals,
        side=Side.over,
        line=219.5,
        decimal_odds=2.05,
        p_win=0.56,
        p_loss=0.44,
        p_fair=0.50,
    )
    spread_chalk = make_edge(
        game,
        book="betmgm",
        market=MarketKey.spreads,
        side=Side.home,
        line=-1.5,
        decimal_odds=1.91,
        p_win=0.55,
        p_loss=0.45,
        p_fair=0.50,
    )
    spread_dog = make_edge(
        game,
        book="betrivers",
        market=MarketKey.spreads,
        side=Side.home,
        line=0.5,
        decimal_odds=2.10,
        p_win=0.60,
        p_loss=0.40,
        p_fair=0.50,
    )
    money = make_edge(
        game,
        book="caesars",
        market=MarketKey.h2h,
        side=Side.home,
        decimal_odds=1.80,
        p_win=0.58,
        p_loss=0.42,
        p_fair=0.50,
    )
    prop = make_edge(
        game,
        book="fanduel",
        market=MarketKey.player_points,
        side=Side.over,
        line=22.5,
        subject="Lead Guard",
        decimal_odds=1.90,
        p_win=0.55,
        p_loss=0.45,
        p_fair=0.50,
    )
    other_total = make_edge(
        other,
        book="fanduel",
        market=MarketKey.totals,
        side=Side.under,
        line=230.5,
        decimal_odds=1.95,
        p_win=0.56,
        p_loss=0.44,
        p_fair=0.50,
    )
    slip = size_book(
        make_book([over_short, over_long, spread_chalk, spread_dog, money, prop, other_total]),
        bankroll=10_000,
        config=SizingConfig(bankroll=10_000, max_bets_per_game=None),
    )
    by_game: dict[str, list] = {}
    for bet in slip.bets:
        by_game.setdefault(bet.game_id, []).append(bet)
    featured = by_game[game]
    totals = [bet for bet in featured if bet.market is MarketKey.totals]
    sides = [bet for bet in featured if bet.market in {MarketKey.spreads, MarketKey.h2h}]
    assert len(totals) == 1
    assert totals[0].line == pytest.approx(219.5)
    assert len(sides) == 1
    assert sides[0].market is MarketKey.spreads
    assert sides[0].line == pytest.approx(0.5)
    assert any(bet.market is MarketKey.player_points for bet in featured)
    assert len([bet for bet in by_game[other] if bet.market is MarketKey.totals]) == 1


def test_half_unit_rounds_away_from_zero():
    # f* = 0.0402, quarter-Kelly cash on 10_000 is 100.50, nearest dollar is 101.
    edge = make_edge(
        GAME,
        decimal_odds=2.0,
        p_win=0.5201,
        p_loss=0.4799,
        p_fair=0.5201,
    )
    slip = size_book(make_book([edge]), bankroll=10_000, config=SizingConfig(bankroll=10_000, unit=1))
    assert slip.bets[0].stake_amount == pytest.approx(101.0, abs=1e-9)
    assert slip.bets[0].stake_pct == pytest.approx(0.0101, abs=1e-12)


def test_settled_legs_share_one_monte_carlo_budget():
    game_id = "0022400330"
    home = [110.0] * 11 + [90.0] * 9
    away = [100.0] * 20
    price = dict(decimal_odds=21 / 11, p_win=0.55, p_loss=0.45, p_fair=0.55)
    spread = make_edge(
        game_id, book="fanduel", market=MarketKey.spreads, side=Side.home, line=-0.5, **price
    )
    total = make_edge(
        game_id, book="draftkings", market=MarketKey.totals, side=Side.over, line=200.5, **price
    )
    team = make_edge(
        game_id,
        book="betmgm",
        market=MarketKey.team_totals,
        side=Side.over,
        line=100.5,
        subject="Home Team",
        **price,
    )
    player = make_edge(
        game_id,
        book="caesars",
        market=MarketKey.player_points,
        side=Side.over,
        line=0.5,
        subject="Jalen Brunson",
        **price,
    )
    points = np.array([[20.0]] * 11 + [[0.0]] * 9)
    draws = make_draws(game_id, home, away, names=("Jalen Brunson",), points=points)
    slip = size_book(
        make_book([spread, total, team, player]),
        bankroll=10_000,
        config=SizingConfig(bankroll=10_000, max_bets_per_game=None),
        draws={game_id: draws},
        teams={game_id: ("Home Team", "Away Team")},
    )
    solo = size_edge(spread, bankroll=10_000)
    assert slip.games[0].exposure is Exposure.monte_carlo
    assert slip.games[0].n_bets == 4
    assert slip.games[0].stake_pct == pytest.approx(solo.stake_pct, rel=0.05)
    assert slip.slate_stake_pct < solo.stake_pct * 1.5


def test_rounding_peels_back_onto_the_slate_cap():
    config = SizingConfig(
        bankroll=1_000,
        unit=1,
        max_bet_pct=0.03,
        max_game_pct=0.03,
        max_slate_pct=0.05,
    )
    edges = [
        make_edge(f"002240020{index}", book="fanduel", decimal_odds=2.0, p_win=0.9, p_loss=0.1, p_fair=0.9)
        for index in range(3)
    ]
    slip = size_book(make_book(edges), bankroll=1_000, config=config)
    assert slip.slate_stake_amount == pytest.approx(50.0, abs=1e-9)
    assert slip.slate_stake_pct == pytest.approx(0.05, abs=1e-12)
    assert sum(bet.stake_amount for bet in slip.bets) == pytest.approx(50.0, abs=1e-9)
