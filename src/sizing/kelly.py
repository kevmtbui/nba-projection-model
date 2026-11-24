"""Push-adjusted fractional Kelly for one offered side.

``f* = (p_win * (d - 1) - p_loss) / (d - 1) = EV / (d - 1)``.
Push mass is already out of EV. It is not divided out a second time.
"""

from __future__ import annotations

import math

from src.markets.schema import Edge
from src.sizing.schema import Anchor, BetRecommendation, SizingConfig


def full_kelly(p_win: float, p_loss: float, decimal_odds: float) -> float:
    """Full Kelly stake. Non-positive EV returns 0."""
    b = float(decimal_odds) - 1.0
    if not math.isfinite(b) or b <= 0.0:
        return 0.0
    ev = float(p_win) * b - float(p_loss)
    if not math.isfinite(ev) or ev <= 0.0:
        return 0.0
    return ev / b


def sharp_kelly(p_fair: float, p_push: float, decimal_odds: float) -> float:
    """Full Kelly at the sharp no-push price, with the same push mass."""
    fair = float(p_fair)
    push = float(p_push)
    if not math.isfinite(fair) or not math.isfinite(push):
        return 0.0
    if push < 0.0 or push >= 1.0 or not 0.0 < fair < 1.0:
        return 0.0
    cover = 1.0 - push
    return full_kelly(fair * cover, (1.0 - fair) * cover, decimal_odds)


def size_edge(
    edge: Edge,
    *,
    bankroll: float,
    config: SizingConfig | None = None,
) -> BetRecommendation:
    """Fractional Kelly for one edge. No same-game haircut and no rounding."""
    sizing = resolve_config(bankroll, config)
    kelly_full = full_kelly(edge.p_win, edge.p_loss, edge.decimal_odds)
    kelly_sharp = sharp_kelly(edge.p_fair, edge.p_push, edge.decimal_odds)
    if sizing.anchor == Anchor.sharp:
        chosen = kelly_sharp
    elif sizing.anchor == Anchor.min:
        chosen = min(kelly_full, kelly_sharp)
    else:
        chosen = kelly_full
    fractional = sizing.kelly_fraction * kelly_full
    raw = sizing.kelly_fraction * chosen
    if raw < sizing.min_bet_pct:
        stake = 0.0
    else:
        stake = min(raw, sizing.max_bet_pct)
    amount = stake * sizing.bankroll
    return BetRecommendation(
        game_id=edge.game_id,
        book=edge.book,
        market=edge.market,
        side=edge.side,
        line=edge.line,
        subject=edge.subject,
        decimal_odds=edge.decimal_odds,
        stake_pct=stake,
        stake_amount=amount,
        kelly_full=kelly_full,
        kelly_fractional=fractional,
        kelly_sharp=kelly_sharp,
        expected_profit=amount * edge.ev,
        ev=edge.ev,
        edge=edge.edge,
        p_fair=edge.p_fair,
        correlation_scale=1.0,
    )


def resolve_config(bankroll: float, config: SizingConfig | None) -> SizingConfig:
    """Use ``bankroll`` as the cash balance. Other knobs come from ``config``."""
    if not math.isfinite(bankroll) or bankroll <= 0.0:
        raise ValueError("bankroll must be positive")
    if config is None:
        return SizingConfig(bankroll=bankroll)
    if config.bankroll == bankroll:
        return config
    return config.model_copy(update={"bankroll": bankroll})
