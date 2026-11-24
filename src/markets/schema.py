"""Two-way prices and the fair-probability contracts those prices feed.

A pair is one book, event, market, line, and subject. Moneyline and spread
outcomes are ordered home, away. Totals and props are ordered over, under.
Overround is the sum of the two raw implied probabilities minus one.
"""

from __future__ import annotations

import math
from datetime import date, datetime
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.markets.config import LINE_ATOL


class OddsFormat(str, Enum):
    american = "american"
    decimal = "decimal"


class MarketKey(str, Enum):
    h2h = "h2h"
    spreads = "spreads"
    totals = "totals"
    team_totals = "team_totals"
    player_points = "player_points"
    player_rebounds = "player_rebounds"
    player_assists = "player_assists"
    player_threes = "player_threes"
    player_points_rebounds_assists = "player_points_rebounds_assists"


class Side(str, Enum):
    home = "home"
    away = "away"
    over = "over"
    under = "under"


class DevigMethod(str, Enum):
    multiplicative = "multiplicative"
    additive = "additive"
    power = "power"
    shin = "shin"


class Aggregation(str, Enum):
    weighted = "weighted"
    median = "median"
    trimmed_mean = "trimmed_mean"


class ProbabilitySource(str, Enum):
    pmf = "pmf"
    over_curve = "over_curve"
    draws = "draws"
    quantiles = "quantiles"


_SIDE_MARKETS = {MarketKey.h2h, MarketKey.spreads}
_TOTAL_MARKETS = {
    MarketKey.totals,
    MarketKey.team_totals,
    MarketKey.player_points,
    MarketKey.player_rebounds,
    MarketKey.player_assists,
    MarketKey.player_threes,
    MarketKey.player_points_rebounds_assists,
}
_SUBJECT_MARKETS = _TOTAL_MARKETS - {MarketKey.totals}


class OddsOutcome(BaseModel):
    """One raw Odds API outcome. ``price`` is American or decimal."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    name: str = Field(min_length=1)
    price: float
    point: float | None = None
    description: str | None = None


class OddsMarket(BaseModel):
    """One book market. Unknown keys are ignored by the normalizer."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    key: str = Field(min_length=1)
    outcomes: list[OddsOutcome] = Field(default_factory=list)


class OddsBookmaker(BaseModel):
    """One book's markets for an event."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    key: str = Field(min_length=1)
    title: str | None = None
    markets: list[OddsMarket] = Field(default_factory=list)


class OddsEvent(BaseModel):
    """One Odds API event. ``game_id`` is optional and is not part of the API."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    id: str = Field(min_length=1)
    sport_key: str | None = None
    commence_time: datetime | None = None
    home_team: str = Field(min_length=1)
    away_team: str = Field(min_length=1)
    bookmakers: list[OddsBookmaker] = Field(default_factory=list)
    game_id: str | None = None

    @field_validator("game_id")
    @classmethod
    def normalize_game_id(cls, value: str | None) -> str | None:
        return _optional_game_id(value)


class OddsSnapshot(BaseModel):
    """One payload. ``odds_format`` selects the price conversion."""

    model_config = ConfigDict(str_strip_whitespace=True)

    events: list[OddsEvent] = Field(default_factory=list)
    odds_format: OddsFormat = OddsFormat.american
    fetched_at: datetime | None = None


class BookOutcome(BaseModel):
    """One offered price and its raw implied probability ``1 / decimal``."""

    model_config = ConfigDict(str_strip_whitespace=True)

    book: str = Field(min_length=1)
    event_id: str = Field(min_length=1)
    market: MarketKey
    side: Side
    name: str = Field(min_length=1)
    description: str | None = None
    line: float | None = None
    american: int | None = None
    decimal: float = Field(gt=1.0)
    p_raw: float = Field(gt=0.0, lt=1.0)

    @field_validator("american")
    @classmethod
    def american_is_a_price(cls, value: int | None) -> int | None:
        if value is None:
            return None
        if value == 0 or abs(value) < 100:
            raise ValueError("american odds must be at or beyond +/-100")
        return value

    @model_validator(mode="after")
    def raw_is_the_reciprocal(self) -> BookOutcome:
        if not math.isfinite(self.decimal) or not math.isfinite(self.p_raw):
            raise ValueError("price and raw probability must be finite")
        if self.line is not None and not math.isfinite(self.line):
            raise ValueError("line must be finite")
        if abs(self.decimal * self.p_raw - 1.0) > 1e-9:
            raise ValueError("raw implied probability must be the reciprocal of the decimal price")
        return self


class MarketPair(BaseModel):
    """Two complementary prices at one book, event, market, line, and subject."""

    model_config = ConfigDict(str_strip_whitespace=True)

    book: str = Field(min_length=1)
    event_id: str = Field(min_length=1)
    game_id: str | None = None
    market: MarketKey
    line: float | None = None
    subject: str | None = None
    home_team: str = Field(min_length=1)
    away_team: str = Field(min_length=1)
    commence_time: datetime | None = None
    outcomes: list[BookOutcome] = Field(min_length=2, max_length=2)
    overround: float

    @field_validator("game_id")
    @classmethod
    def normalize_game_id(cls, value: str | None) -> str | None:
        return _optional_game_id(value)

    @model_validator(mode="after")
    def pair_is_two_way(self) -> MarketPair:
        if not math.isfinite(self.overround):
            raise ValueError("overround must be finite")
        if self.line is not None and not math.isfinite(self.line):
            raise ValueError("line must be finite")
        ordered = self.outcomes
        for outcome in ordered:
            if outcome.book != self.book or outcome.event_id != self.event_id or outcome.market != self.market:
                raise ValueError("paired outcomes must share book, event, and market")
        total = ordered[0].p_raw + ordered[1].p_raw
        if abs(total - 1.0 - self.overround) > 1e-9:
            raise ValueError("overround must equal the sum of raw prices minus 1")
        sides = [outcome.side for outcome in ordered]
        if self.market in _SIDE_MARKETS:
            if sides != [Side.home, Side.away]:
                raise ValueError("moneyline and spread pairs are ordered home, away")
            if self.subject is not None:
                raise ValueError("moneyline and spread have no subject")
        elif self.market in _TOTAL_MARKETS:
            if sides != [Side.over, Side.under]:
                raise ValueError("total and prop pairs are ordered over, under")
        else:
            raise ValueError("unsupported market")
        _lines_match(self)
        _subject_matches(self)
        return self


class FairBook(BaseModel):
    """One book's fair probabilities, aligned to its pair."""

    model_config = ConfigDict(str_strip_whitespace=True)

    method: DevigMethod
    p_fair: list[float]
    parameter: float | None = None
    book: str = Field(min_length=1)

    @model_validator(mode="after")
    def fair_simplex(self) -> FairBook:
        _simplex(self.p_fair, "fair")
        if self.parameter is not None and not math.isfinite(self.parameter):
            raise ValueError("devig parameter must be finite")
        return self


class ConsensusFair(BaseModel):
    """Sharp-book aggregate. ``used_fallback`` marks an equal-weight median."""

    model_config = ConfigDict(str_strip_whitespace=True)

    method: DevigMethod
    aggregation: Aggregation
    p_fair: list[float]
    n_books: int = Field(gt=0)
    books: list[str]
    used_fallback: bool = False

    @model_validator(mode="after")
    def books_match_the_simplex(self) -> ConsensusFair:
        _simplex(self.p_fair, "consensus")
        if self.n_books != len(self.books):
            raise ValueError("n_books must count the books")
        if any(not book.strip() for book in self.books):
            raise ValueError("book key is empty")
        return self


class OutcomeProbability(BaseModel):
    """Model win, push, and loss for one offered side."""

    model_config = ConfigDict(str_strip_whitespace=True)

    p_win: float = Field(ge=0.0, le=1.0)
    p_push: float = Field(ge=0.0, le=1.0)
    p_loss: float = Field(ge=0.0, le=1.0)
    source: ProbabilitySource
    extrapolated: bool = False

    @model_validator(mode="after")
    def partition(self) -> OutcomeProbability:
        total = self.p_win + self.p_push + self.p_loss
        if abs(total - 1.0) > 1e-6:
            raise ValueError("win, push, and loss must sum to 1")
        return self


class Edge(BaseModel):
    """One offered side. EV is ``p_win * (decimal_odds - 1) - p_loss``."""

    model_config = ConfigDict(str_strip_whitespace=True)

    game_id: str
    book: str = Field(min_length=1)
    market: MarketKey
    side: Side
    line: float | None = None
    subject: str | None = None
    decimal_odds: float = Field(gt=1.0)
    p_raw: float = Field(gt=0.0, lt=1.0)
    p_fair: float = Field(gt=0.0, lt=1.0)
    p_win: float = Field(ge=0.0, le=1.0)
    p_push: float = Field(ge=0.0, le=1.0)
    p_loss: float = Field(ge=0.0, le=1.0)
    ev: float
    edge: float
    method: DevigMethod
    source: ProbabilitySource

    @field_validator("game_id")
    @classmethod
    def normalize_game_id(cls, value: str) -> str:
        return _require_game_id(value)

    @model_validator(mode="after")
    def ev_matches_the_price(self) -> Edge:
        if not math.isfinite(self.decimal_odds) or abs(self.decimal_odds * self.p_raw - 1.0) > 1e-9:
            raise ValueError("raw implied probability must be the reciprocal of the decimal price")
        total = self.p_win + self.p_push + self.p_loss
        if abs(total - 1.0) > 1e-6:
            raise ValueError("win, push, and loss must sum to 1")
        if self.p_push >= 1.0:
            raise ValueError("a certain push has no edge")
        expected_ev = self.p_win * (self.decimal_odds - 1.0) - self.p_loss
        if not math.isfinite(self.ev) or abs(self.ev - expected_ev) > 1e-9:
            raise ValueError("ev must equal p_win * (decimal_odds - 1) - p_loss")
        no_push = 1.0 - self.p_push
        expected_edge = self.p_win / no_push - self.p_fair
        if not math.isfinite(self.edge) or abs(self.edge - expected_edge) > 1e-9:
            raise ValueError("edge must equal p_win / (1 - p_push) - p_fair")
        return self


class EdgeBook(BaseModel):
    """Rows whose EV is strictly above ``threshold``."""

    model_config = ConfigDict(str_strip_whitespace=True)

    target_date: date | None = None
    edges: list[Edge] = Field(default_factory=list)
    threshold: float
    method: DevigMethod

    @model_validator(mode="after")
    def rows_clear_the_threshold(self) -> EdgeBook:
        if not math.isfinite(self.threshold):
            raise ValueError("threshold must be finite")
        if any(edge.ev <= self.threshold or edge.method != self.method for edge in self.edges):
            raise ValueError("every edge must clear the threshold under the same method")
        return self


def _require_game_id(value: str) -> str:
    cleaned = value.strip()
    if not cleaned.isdigit():
        raise ValueError("game_id must be numeric")
    return cleaned.zfill(10)


def _optional_game_id(value: str | None) -> str | None:
    if value is None:
        return None
    return _require_game_id(value)


def _simplex(values: list[float], label: str) -> None:
    if len(values) < 2:
        raise ValueError(f"{label} prices need at least two probabilities")
    if any(not math.isfinite(probability) or not 0.0 < probability < 1.0 for probability in values):
        raise ValueError(f"{label} probability must lie in (0, 1)")
    if abs(sum(values) - 1.0) > 1e-8:
        raise ValueError(f"{label} probabilities must sum to 1")


def _lines_match(pair: MarketPair) -> None:
    home, away = pair.outcomes
    if pair.market is MarketKey.h2h:
        if pair.line is not None or home.line is not None or away.line is not None:
            raise ValueError("moneyline has no line")
        return
    if pair.line is None or home.line is None or away.line is None:
        raise ValueError("this market requires a line")
    if pair.market is MarketKey.spreads:
        if abs(home.line - pair.line) > LINE_ATOL:
            raise ValueError("pair line is the home spread")
        if abs(home.line + away.line) > LINE_ATOL:
            raise ValueError("spread points must sum to 0")
        return
    if abs(home.line - pair.line) > LINE_ATOL or abs(away.line - pair.line) > LINE_ATOL:
        raise ValueError("paired outcomes must share the line")


def _subject_matches(pair: MarketPair) -> None:
    if pair.market not in _SUBJECT_MARKETS:
        if pair.market is MarketKey.totals and pair.subject is not None:
            raise ValueError("game total has no subject")
        return
    if pair.subject is None or not pair.subject.strip():
        raise ValueError("this market requires a subject")
    for outcome in pair.outcomes:
        if (outcome.description or "").casefold() != pair.subject.casefold():
            raise ValueError("outcome description must match the pair subject")
