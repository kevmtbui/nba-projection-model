"""Settlement and closing-line identities.

A spread covers when the side's handicap plus the home margin, signed toward
that side, is positive. Totals and props use the same sign on ``actual - line``.
An integer tie is a push. ``clv_prob`` compares the close with the taken price.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from src.markets.config import LINE_ATOL, STAT_BY_MARKET
from src.markets.schema import MarketKey, Side
from src.pipeline.schema import Grade


@dataclass(frozen=True)
class PlayerLine:
    """Counting stats used to grade one player prop."""

    points: float
    rebounds: float
    assists: float
    fg3m: float

    @property
    def pra(self) -> float:
        return self.points + self.rebounds + self.assists


@dataclass(frozen=True)
class FinalScore:
    """One game's final numbers. Labels are casefolded team names and tricodes."""

    home_score: int
    away_score: int
    home_labels: frozenset[str]
    away_labels: frozenset[str]
    players: dict[str, PlayerLine]
    ambiguous_players: frozenset[str]


@dataclass(frozen=True)
class Settlement:
    """Cover, the statistic that decided it, and the dollar pnl."""

    result: Grade
    actual: float
    pnl: float


def closing_value(p_close_fair: float, p_open_fair: float, decimal_odds: float) -> tuple[float, float, float]:
    """``clv_prob``, ``clv_ev``, and ``sharp_move`` for one taken price."""
    clv_prob = p_close_fair - (1.0 / decimal_odds)
    clv_ev = p_close_fair * decimal_odds - 1.0
    sharp_move = p_close_fair - p_open_fair
    return clv_prob, clv_ev, sharp_move


def settlement_pnl(result: Grade, stake_amount: float, decimal_odds: float) -> float:
    """Win pays the net decimal price. A push returns the stake. A loss loses it."""
    if result is Grade.win:
        return stake_amount * (decimal_odds - 1.0)
    if result is Grade.push:
        return 0.0
    if result is Grade.loss:
        return -stake_amount
    raise ValueError("unknown grade")


def settle(
    *,
    market: MarketKey,
    side: Side,
    line: float | None,
    subject: str | None,
    score: FinalScore,
    stake_amount: float,
    decimal_odds: float,
) -> Settlement | None:
    """Grade one ticket. Missing scores, names, or lines stay unsettled."""
    priced = _actual(market, side, line, subject, score)
    if priced is None:
        return None
    actual, signed = priced
    if not math.isfinite(actual) or not math.isfinite(signed):
        return None
    if abs(signed) <= LINE_ATOL:
        result = Grade.push
    elif signed > 0.0:
        result = Grade.win
    else:
        result = Grade.loss
    return Settlement(
        result=result,
        actual=actual,
        pnl=settlement_pnl(result, stake_amount, decimal_odds),
    )


def _actual(
    market: MarketKey,
    side: Side,
    line: float | None,
    subject: str | None,
    score: FinalScore,
) -> tuple[float, float] | None:
    margin = float(score.home_score - score.away_score)
    if market is MarketKey.h2h:
        if side is Side.home:
            return margin, margin
        if side is Side.away:
            return margin, -margin
        return None
    if line is None or not math.isfinite(line):
        return None
    if market is MarketKey.spreads:
        if side is Side.home:
            return margin, margin + line
        if side is Side.away:
            return margin, -margin + line
        return None
    if market is MarketKey.totals:
        total = float(score.home_score + score.away_score)
        return _with_side(total, line, side)
    if market is MarketKey.team_totals:
        points = _team_points(score, subject)
        if points is None:
            return None
        return _with_side(points, line, side)
    stat = _player_stat(score, market, subject)
    if stat is None:
        return None
    return _with_side(stat, line, side)


def _with_side(actual: float, line: float, side: Side) -> tuple[float, float] | None:
    if side is Side.over:
        return actual, actual - line
    if side is Side.under:
        return actual, line - actual
    return None


def _team_points(score: FinalScore, subject: str | None) -> float | None:
    key = _label(subject)
    if key is None:
        return None
    home = key in score.home_labels
    away = key in score.away_labels
    if home == away:
        return None
    return float(score.home_score if home else score.away_score)


def _player_stat(score: FinalScore, market: MarketKey, subject: str | None) -> float | None:
    key = _label(subject)
    stat_name = STAT_BY_MARKET.get(market.value)
    if key is None or stat_name is None or key in score.ambiguous_players:
        return None
    player = score.players.get(key)
    if player is None:
        return None
    if stat_name == "pra":
        return player.pra
    value = getattr(player, stat_name)
    return float(value)


def _label(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip().casefold()
    return cleaned or None
