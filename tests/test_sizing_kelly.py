"""Closed-form Kelly, the push identity, and the per-bet bounds."""

from __future__ import annotations

import pytest

from src.sizing import SizingConfig, full_kelly, sharp_kelly, size_edge
from tests.sizing_support import make_edge

D = 21 / 11
GAME = "0022400100"


def test_full_kelly_matches_ev_over_net_odds():
    assert full_kelly(0.55, 0.45, D) == pytest.approx(0.055, abs=1e-12)
    assert full_kelly(0.40, 0.60, D) == 0.0


def test_push_mass_is_not_divided_out_again():
    # EV = 0.5 * 1 - 0.3 = 0.2. Dividing by 1 - p_push would stake 0.25.
    assert full_kelly(0.5, 0.3, 2.0) == pytest.approx(0.2, abs=1e-12)


def test_sharp_kelly_splits_the_push_mass():
    assert sharp_kelly(0.55, 0.0, D) == pytest.approx(0.055, abs=1e-12)
    assert sharp_kelly(0.50, 0.0, D) == 0.0
    # p_win' = 0.6 * 0.9, p_loss' = 0.4 * 0.9, EV' = 0.18, f* = 0.18.
    assert sharp_kelly(0.6, 0.1, 2.0) == pytest.approx(0.18, abs=1e-12)


def test_quarter_kelly_stake_and_profit():
    edge = make_edge(GAME, decimal_odds=D, p_win=0.55, p_loss=0.45, p_fair=0.55)
    sized = size_edge(edge, bankroll=10_000, config=SizingConfig(bankroll=10_000, unit=1))
    assert sized.kelly_full == pytest.approx(0.055, abs=1e-12)
    assert sized.kelly_fractional == pytest.approx(0.01375, abs=1e-12)
    assert sized.kelly_sharp == pytest.approx(0.055, abs=1e-12)
    assert sized.stake_pct == pytest.approx(0.01375, abs=1e-12)
    assert sized.stake_amount == pytest.approx(137.5, abs=1e-9)
    assert sized.expected_profit == pytest.approx(137.5 * 0.05, abs=1e-9)
    assert sized.book == "fanduel"
    assert sized.correlation_scale == 1.0


def test_min_stake_drops_and_max_stake_clips():
    edge = make_edge(GAME, decimal_odds=D, p_win=0.55, p_loss=0.45, p_fair=0.55)
    floored = size_edge(
        edge,
        bankroll=10_000,
        config=SizingConfig(bankroll=10_000, min_bet_pct=0.02),
    )
    assert floored.kelly_fractional == pytest.approx(0.01375, abs=1e-12)
    assert floored.stake_pct == 0.0
    assert floored.stake_amount == 0.0

    favorite = make_edge(GAME, decimal_odds=2.0, p_win=0.9, p_loss=0.1, p_fair=0.9)
    clipped = size_edge(favorite, bankroll=10_000)
    assert clipped.kelly_full == pytest.approx(0.8, abs=1e-12)
    assert clipped.stake_pct == pytest.approx(0.03, abs=1e-12)


def test_inverted_caps_are_rejected():
    with pytest.raises(ValueError, match="max_bet_pct"):
        SizingConfig(bankroll=100.0, max_bet_pct=0.20, max_game_pct=0.10, max_slate_pct=0.50)
