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
    solo_away = size_edge(away, bankroll=10_000)
    slip = size_book(make_book([home, away]), bankroll=10_000)
    by_book = {bet.book: bet for bet in slip.bets}
    assert by_book["fanduel"].stake_pct == pytest.approx(solo_home.stake_pct, abs=1e-12)
    assert by_book["draftkings"].stake_pct == pytest.approx(solo_away.stake_pct, abs=1e-12)
    assert slip.games[0].exposure.value == "penalty"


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
