"""Stake tickets and the bankroll caps that bind them.

``kelly_full`` is the model fraction EV / (decimal_odds - 1).
``kelly_fractional`` is that fraction times the configured multiplier.
``stake_pct`` is the executable bankroll share after the anchor, haircut, and caps.
"""

from __future__ import annotations

import math
from datetime import date
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.markets.schema import MarketKey, Side
from src.sizing.config import (
    KELLY_FRACTION,
    MAX_BET_PCT,
    MAX_BETS_PER_GAME,
    MAX_GAME_PCT,
    MAX_SIDE_PCT,
    MAX_SLATE_PCT,
    MIN_BET_PCT,
    MIN_STAKE_AMOUNT,
    UNIT,
)


class Anchor(str, Enum):
    """Which full-Kelly fraction is scaled into a stake."""

    model = "model"
    sharp = "sharp"
    min = "min"


class Exposure(str, Enum):
    """How a game's stakes were haircut."""

    independent = "independent"
    monte_carlo = "monte_carlo"
    penalty = "penalty"


class SizingConfig(BaseModel):
    """Bankroll and the caps applied after fractional Kelly."""

    model_config = ConfigDict(str_strip_whitespace=True)

    bankroll: float = Field(gt=0)
    kelly_fraction: float = Field(default=KELLY_FRACTION, gt=0, le=1)
    max_bet_pct: float = Field(default=MAX_BET_PCT, gt=0, le=1)
    min_bet_pct: float = Field(default=MIN_BET_PCT, ge=0, le=1)
    max_game_pct: float = Field(default=MAX_GAME_PCT, gt=0, le=1)
    max_slate_pct: float = Field(default=MAX_SLATE_PCT, gt=0, le=1)
    max_side_pct: float = Field(default=MAX_SIDE_PCT, gt=0, le=1)
    min_stake_amount: float = Field(default=MIN_STAKE_AMOUNT, ge=0)
    max_bets_per_game: int | None = MAX_BETS_PER_GAME
    unit: float | None = UNIT
    anchor: Anchor = Anchor.model

    @field_validator("max_bets_per_game")
    @classmethod
    def bet_cap_is_positive(cls, value: int | None) -> int | None:
        if value is None:
            return None
        if value < 1:
            raise ValueError("max_bets_per_game must be at least 1")
        return int(value)

    @field_validator("unit")
    @classmethod
    def unit_is_positive(cls, value: float | None) -> float | None:
        if value is None:
            return None
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("unit must be positive")
        return float(value)

    @model_validator(mode="after")
    def caps_nest(self) -> SizingConfig:
        if not math.isfinite(self.bankroll):
            raise ValueError("bankroll must be finite")
        if self.min_bet_pct > self.max_bet_pct:
            raise ValueError("min_bet_pct cannot exceed max_bet_pct")
        if self.max_bet_pct > self.max_game_pct:
            raise ValueError("max_bet_pct cannot exceed max_game_pct")
        if self.max_game_pct > self.max_slate_pct:
            raise ValueError("max_game_pct cannot exceed max_slate_pct")
        return self


class BetRecommendation(BaseModel):
    """One executable ticket. ``expected_profit`` is stake dollars times EV."""

    model_config = ConfigDict(str_strip_whitespace=True)

    game_id: str
    book: str = Field(min_length=1)
    market: MarketKey
    side: Side
    line: float | None = None
    subject: str | None = None
    decimal_odds: float = Field(gt=1.0)
    stake_pct: float = Field(ge=0.0, le=1.0)
    stake_amount: float = Field(ge=0.0)
    kelly_full: float = Field(ge=0.0)
    kelly_fractional: float = Field(ge=0.0)
    kelly_sharp: float = Field(ge=0.0)
    expected_profit: float
    ev: float
    edge: float
    p_fair: float = Field(gt=0.0, lt=1.0)
    correlation_scale: float = Field(ge=0.0, le=1.0)

    @field_validator("game_id")
    @classmethod
    def normalize_game_id(cls, value: str) -> str:
        return _game_id(value)

    @model_validator(mode="after")
    def profit_matches_the_stake(self) -> BetRecommendation:
        _finite(self.stake_pct, "stake_pct")
        _finite(self.stake_amount, "stake_amount")
        _finite(self.kelly_full, "kelly_full")
        _finite(self.kelly_fractional, "kelly_fractional")
        _finite(self.kelly_sharp, "kelly_sharp")
        _finite(self.expected_profit, "expected_profit")
        _finite(self.ev, "ev")
        _finite(self.edge, "edge")
        _finite(self.correlation_scale, "correlation_scale")
        if self.line is not None and not math.isfinite(self.line):
            raise ValueError("line must be finite")
        profit = self.stake_amount * self.ev
        if abs(self.expected_profit - profit) > _money_tol(self.stake_amount):
            raise ValueError("expected_profit must equal stake_amount * ev")
        return self


class GameExposure(BaseModel):
    """Bankroll share staked on one game after haircuts and caps."""

    model_config = ConfigDict(str_strip_whitespace=True)

    game_id: str
    stake_pct: float = Field(ge=0.0, le=1.0)
    n_bets: int = Field(gt=0)
    exposure: Exposure

    @field_validator("game_id")
    @classmethod
    def normalize_game_id(cls, value: str) -> str:
        return _game_id(value)

    @model_validator(mode="after")
    def stake_is_finite(self) -> GameExposure:
        _finite(self.stake_pct, "game stake")
        return self


class BetSlip(BaseModel):
    """Sized tickets for one ``EdgeBook``. Zeros are omitted."""

    model_config = ConfigDict(str_strip_whitespace=True)

    target_date: date | None = None
    bankroll: float = Field(gt=0)
    config: SizingConfig
    bets: list[BetRecommendation] = Field(default_factory=list)
    slate_stake_pct: float = Field(ge=0.0, le=1.0)
    slate_stake_amount: float = Field(ge=0.0)
    expected_profit: float
    games: list[GameExposure] = Field(default_factory=list)

    @model_validator(mode="after")
    def caps_and_cash_identity(self) -> BetSlip:
        if not math.isfinite(self.bankroll):
            raise ValueError("bankroll must be finite")
        if abs(self.bankroll - self.config.bankroll) > _money_tol(self.bankroll):
            raise ValueError("slip bankroll must match the sizing config")
        _finite(self.slate_stake_pct, "slate stake")
        _finite(self.slate_stake_amount, "slate amount")
        _finite(self.expected_profit, "slate profit")
        cap_tol = _cap_tol(self.config.unit, self.bankroll)
        money_tol = 0.01 if self.config.unit is not None else 1e-6
        if abs(self.slate_stake_pct - sum(bet.stake_pct for bet in self.bets)) > cap_tol:
            raise ValueError("slate stake must equal the sum of the tickets")
        if abs(self.slate_stake_amount - sum(bet.stake_amount for bet in self.bets)) > money_tol:
            raise ValueError("slate amount must equal the sum of the tickets")
        profit = sum(bet.expected_profit for bet in self.bets)
        if abs(self.expected_profit - profit) > max(money_tol, 1e-6):
            raise ValueError("slate profit must equal the sum of the tickets")
        if self.slate_stake_pct > self.config.max_slate_pct + cap_tol:
            raise ValueError("slate stake exceeds max_slate_pct")
        grouped: dict[str, list[BetRecommendation]] = {}
        for bet in self.bets:
            if abs(bet.stake_amount - bet.stake_pct * self.bankroll) > money_tol:
                raise ValueError("stake_amount must match stake_pct * bankroll")
            if bet.stake_pct > self.config.max_bet_pct + cap_tol:
                raise ValueError("ticket exceeds max_bet_pct")
            grouped.setdefault(bet.game_id, []).append(bet)
        if {game.game_id for game in self.games} != set(grouped):
            raise ValueError("game exposures must match the tickets")
        for game in self.games:
            rows = grouped[game.game_id]
            if game.n_bets != len(rows):
                raise ValueError("n_bets must count the game's tickets")
            total = sum(bet.stake_pct for bet in rows)
            if abs(game.stake_pct - total) > cap_tol:
                raise ValueError("game stake must equal the sum of its tickets")
            if game.stake_pct > self.config.max_game_pct + cap_tol:
                raise ValueError("game stake exceeds max_game_pct")
        return self


def _game_id(value: str) -> str:
    cleaned = value.strip()
    if not cleaned.isdigit():
        raise ValueError("game_id must be numeric")
    return cleaned.zfill(10)


def _finite(value: float, label: str) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{label} must be finite")


def _money_tol(amount: float) -> float:
    return 1e-6 + 1e-9 * abs(amount)


def _cap_tol(unit: float | None, bankroll: float) -> float:
    if unit is None:
        return 1e-9
    return max(1e-9, unit / bankroll)
