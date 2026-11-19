"""Garbage-time and low-leverage possession tagging."""

from __future__ import annotations

from src.config import (
    GARBAGE_TIME_MARGIN,
    GARBAGE_TIME_PERIOD,
    LOW_LEVERAGE_WP_THRESHOLD,
)
from src.schemas import PossessionEvent


def is_garbage_time(
    *,
    period: int,
    score_margin: int,
    margin_threshold: int = GARBAGE_TIME_MARGIN,
    period_threshold: int = GARBAGE_TIME_PERIOD,
) -> bool:
    """True when late-game margin makes remaining minutes low leverage."""
    return period >= period_threshold and abs(score_margin) > margin_threshold


def is_low_leverage(
    win_prob_offense: float | None,
    threshold: float = LOW_LEVERAGE_WP_THRESHOLD,
) -> bool:
    """True when offense win probability is outside the competitive band."""
    if win_prob_offense is None:
        return False
    return win_prob_offense < threshold or win_prob_offense > (1.0 - threshold)


def tag_possession_leverage(possession: PossessionEvent) -> PossessionEvent:
    """Return a copy of the possession with leverage flags applied."""
    garbage = is_garbage_time(
        period=possession.period,
        score_margin=possession.start_score_margin,
    )
    low = is_low_leverage(possession.win_prob_offense) or garbage
    return possession.model_copy(
        update={
            "is_garbage_time": garbage,
            "is_low_leverage": low,
        }
    )