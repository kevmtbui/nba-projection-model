"""Paper-trading tickets and the CLV ledger summaries.

``p_open_fair`` is the sharp price at the stake. ``clv_prob`` is the closing
sharp price minus the taken raw implied probability ``1 / decimal_odds``.
A win pays ``stake_amount * (decimal_odds - 1)``, a push pays ``0``, and a
loss pays ``-stake_amount``.
"""

from __future__ import annotations

import math
from datetime import date, datetime
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.markets.schema import Aggregation, DevigMethod, MarketKey, Side


class TicketStatus(str, Enum):
    """How far a stored ticket has been filled."""

    open = "open"
    closed = "closed"
    settled = "settled"


class Grade(str, Enum):
    """Realized cover against the taken line."""

    win = "win"
    push = "push"
    loss = "loss"


class BetRecord(BaseModel):
    """One persisted ticket. Stakes are copied from the slip and not resized."""

    model_config = ConfigDict(str_strip_whitespace=True)

    target_date: date
    game_id: str
    book: str = Field(min_length=1)
    market: MarketKey
    side: Side
    line: float | None = None
    subject: str | None = None
    decimal_odds: float = Field(gt=1.0)
    stake_amount: float = Field(ge=0.0)
    stake_pct: float = Field(ge=0.0, le=1.0)
    ev: float
    edge: float
    p_open_fair: float = Field(gt=0.0, lt=1.0)
    expected_profit: float
    bankroll: float = Field(gt=0.0)
    p_win: float = Field(ge=0.0, le=1.0)
    p_push: float = Field(ge=0.0, le=1.0)
    p_loss: float = Field(ge=0.0, le=1.0)
    placed_at: datetime
    status: TicketStatus
    is_delta: bool = False
    p_close_fair: float | None = None
    clv_prob: float | None = None
    clv_ev: float | None = None
    sharp_move: float | None = None
    close_method: DevigMethod | None = None
    close_aggregation: Aggregation | None = None
    closed_at: datetime | None = None
    result: Grade | None = None
    pnl: float | None = None
    actual: float | None = None
    graded_at: datetime | None = None

    @field_validator("game_id")
    @classmethod
    def normalize_game_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned.isdigit():
            raise ValueError("game_id must be numeric")
        return cleaned.zfill(10)

    @field_validator("subject")
    @classmethod
    def blank_subject_is_missing(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @model_validator(mode="after")
    def lifecycle_is_consistent(self) -> BetRecord:
        _aware(self.placed_at, "placed_at")
        _finite(self.decimal_odds, "decimal_odds")
        _finite(self.stake_amount, "stake_amount")
        _finite(self.stake_pct, "stake_pct")
        _finite(self.ev, "ev")
        _finite(self.edge, "edge")
        _finite(self.p_open_fair, "p_open_fair")
        _finite(self.expected_profit, "expected_profit")
        _finite(self.bankroll, "bankroll")
        if self.line is not None and not math.isfinite(self.line):
            raise ValueError("line must be finite")
        if self.p_push >= 1.0:
            raise ValueError("a certain push has no ticket")
        total = self.p_win + self.p_push + self.p_loss
        if abs(total - 1.0) > 1e-6:
            raise ValueError("win, push, and loss must sum to 1")
        profit = self.stake_amount * self.ev
        if abs(self.expected_profit - profit) > _money_tol(self.stake_amount):
            raise ValueError("expected_profit must equal stake_amount * ev")
        cash = self.stake_pct * self.bankroll
        if abs(self.stake_amount - cash) > _money_tol(self.bankroll):
            raise ValueError("stake_amount must equal stake_pct * bankroll")
        closed = _closed_together(self)
        graded = _graded_together(self)
        if self.status is TicketStatus.open and (closed or graded):
            raise ValueError("an open ticket has no close and no grade")
        if self.status is TicketStatus.closed and (not closed or graded):
            raise ValueError("a closed ticket has a close and no grade")
        if self.status is TicketStatus.settled and not graded:
            raise ValueError("a settled ticket has a grade")
        if closed:
            _check_close(self)
        if graded:
            _check_grade(self)
        return self


class CloseReport(BaseModel):
    """How many open rows a closing snapshot could stamp."""

    model_config = ConfigDict(str_strip_whitespace=True)

    target_date: date
    stamped: int = Field(ge=0)
    already_stamped: int = Field(ge=0)
    unmatched: int = Field(ge=0)


class LedgerReport(BaseModel):
    """Settled stake, realized profit, and mean closing-line value.

    ``staked`` and ``pnl`` cover settled tickets only. ``roi`` is ``pnl / staked``.
    ``mean_clv`` is the mean ``clv_prob`` over rows that have a close.
    """

    model_config = ConfigDict(str_strip_whitespace=True)

    target_date: date | None = None
    tickets: int = Field(ge=0)
    settled: int = Field(ge=0)
    wins: int = Field(ge=0)
    pushes: int = Field(ge=0)
    losses: int = Field(ge=0)
    unsettled: int = Field(ge=0)
    staked: float = Field(ge=0.0)
    pnl: float
    roi: float | None = None
    mean_clv: float | None = None
    mean_clv_ev: float | None = None

    @model_validator(mode="after")
    def totals_match_the_rows(self) -> LedgerReport:
        if self.settled != self.wins + self.pushes + self.losses:
            raise ValueError("settled must count wins, pushes, and losses")
        if self.tickets != self.settled + self.unsettled:
            raise ValueError("tickets must count settled and unsettled rows")
        _finite(self.staked, "staked")
        _finite(self.pnl, "pnl")
        if self.staked == 0.0:
            if self.roi is not None:
                raise ValueError("roi is null when nothing is staked")
        elif self.roi is None or abs(self.roi - self.pnl / self.staked) > 1e-9:
            raise ValueError("roi must equal pnl / staked")
        if self.mean_clv is not None and not math.isfinite(self.mean_clv):
            raise ValueError("mean_clv must be finite")
        if self.mean_clv_ev is not None and not math.isfinite(self.mean_clv_ev):
            raise ValueError("mean_clv_ev must be finite")
        return self


def _closed_together(record: BetRecord) -> bool:
    present = (
        record.p_close_fair is not None,
        record.clv_prob is not None,
        record.clv_ev is not None,
        record.sharp_move is not None,
        record.close_method is not None,
        record.close_aggregation is not None,
        record.closed_at is not None,
    )
    if any(present) and not all(present):
        raise ValueError("close fields fill together")
    return all(present)


def _graded_together(record: BetRecord) -> bool:
    present = (
        record.result is not None,
        record.pnl is not None,
        record.actual is not None,
        record.graded_at is not None,
    )
    if any(present) and not all(present):
        raise ValueError("grade fields fill together")
    return all(present)


def _check_close(record: BetRecord) -> None:
    assert record.p_close_fair is not None
    assert record.clv_prob is not None
    assert record.clv_ev is not None
    assert record.sharp_move is not None
    assert record.closed_at is not None
    _aware(record.closed_at, "closed_at")
    if not 0.0 < record.p_close_fair < 1.0:
        raise ValueError("p_close_fair must lie in (0, 1)")
    _finite(record.clv_prob, "clv_prob")
    _finite(record.clv_ev, "clv_ev")
    _finite(record.sharp_move, "sharp_move")
    raw = 1.0 / record.decimal_odds
    if abs(record.clv_prob - (record.p_close_fair - raw)) > 1e-9:
        raise ValueError("clv_prob must equal p_close_fair - 1 / decimal_odds")
    if abs(record.clv_ev - (record.p_close_fair * record.decimal_odds - 1.0)) > 1e-9:
        raise ValueError("clv_ev must equal p_close_fair * decimal_odds - 1")
    if abs(record.sharp_move - (record.p_close_fair - record.p_open_fair)) > 1e-9:
        raise ValueError("sharp_move must equal p_close_fair - p_open_fair")


def _check_grade(record: BetRecord) -> None:
    assert record.result is not None
    assert record.pnl is not None
    assert record.actual is not None
    assert record.graded_at is not None
    _aware(record.graded_at, "graded_at")
    if not math.isfinite(record.actual):
        raise ValueError("actual must be finite")
    if record.result is Grade.win:
        expected = record.stake_amount * (record.decimal_odds - 1.0)
    elif record.result is Grade.push:
        expected = 0.0
    else:
        expected = -record.stake_amount
    if abs(record.pnl - expected) > _money_tol(record.stake_amount):
        raise ValueError("pnl must match the grade")


def _aware(value: datetime, label: str) -> None:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{label} must be timezone-aware")


def _finite(value: float, label: str) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{label} must be finite")


def _money_tol(amount: float) -> float:
    return 1e-6 + 1e-9 * abs(amount)
