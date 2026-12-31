"""Odds API snapshots normalized to two-way raw implied probabilities.

American ``a > 0`` has decimal ``1 + a/100`` and raw ``100/(a+100)``.
American ``a < 0`` has decimal ``1 + 100/|a|`` and raw ``|a|/(|a|+100)``.
Decimal ``d > 1`` has raw ``1/d``. ``load_snapshot`` does not open a socket.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

from src.markets.config import (
    EVENT_MARKETS,
    FEATURED_MARKETS,
    LINE_ATOL,
    MARKET_ALIASES,
    ODDS_API_BACKUP_KEY_ENV,
    ODDS_API_BASE_URL,
    ODDS_API_KEY_ENV,
    ODDS_API_REGIONS,
    ODDS_API_SPORT,
    ODDS_API_TIMEOUT,
)
from src.markets.schema import (
    BookOutcome,
    MarketKey,
    MarketPair,
    OddsEvent,
    OddsFormat,
    OddsOutcome,
    OddsSnapshot,
    Side,
)


# One try plus two retries. Backoff is 0.25s, then 0.5s.
_TIMEOUT_RETRIES = 2
_TIMEOUT_BACKOFF_SECONDS = 0.25
_RETRYABLE_TIMEOUTS = (httpx.ReadTimeout, httpx.ConnectTimeout)
# The API answers 401 for a bad key or spent quota, and 429 when throttled.
_KEY_REJECTED = (401, 429)


@dataclass(frozen=True)
class QuotedPrice:
    """Decimal price, raw implied probability, and the American price when the source was American."""

    american: int | None
    decimal: float
    p_raw: float


@dataclass
class _Bucket:
    market: MarketKey
    subject: str | None
    sides: dict[Side, BookOutcome] = field(default_factory=dict)


def american_to_decimal(american: int) -> float:
    """Decimal price of an American quote at or beyond +/-100."""
    _require_american(american)
    if american > 0:
        return 1.0 + american / 100.0
    return 1.0 + 100.0 / abs(american)


def implied_from_american(american: int) -> float:
    """Raw implied probability of an American quote."""
    _require_american(american)
    if american > 0:
        return 100.0 / (american + 100.0)
    magnitude = abs(american)
    return magnitude / (magnitude + 100.0)


def decimal_to_raw(decimal: float) -> float:
    """Raw implied probability ``1 / d`` for decimal odds ``d > 1``."""
    if not math.isfinite(decimal) or decimal <= 1.0:
        raise ValueError("decimal odds must be finite and greater than 1")
    return 1.0 / decimal


def quote_price(price: float, odds_format: OddsFormat | str) -> QuotedPrice:
    """Convert one API price. American prices must be integer values."""
    fmt = OddsFormat(odds_format)
    if fmt is OddsFormat.american:
        if not math.isfinite(price) or abs(price - round(price)) > 1e-9:
            raise ValueError("american odds must be an integer price")
        american = int(round(price))
        return QuotedPrice(
            american,
            american_to_decimal(american),
            implied_from_american(american),
        )
    decimal = float(price)
    return QuotedPrice(None, decimal, decimal_to_raw(decimal))


def parse_snapshot(payload: Any, *, odds_format: OddsFormat | str = OddsFormat.american) -> OddsSnapshot:
    """Accept a list of events, one event, or ``{"events": [...]}``.

    A wrapped payload's ``odds_format`` selects the conversion. The featured
    endpoint returns a list. The event-odds endpoint returns one event.
    """
    fmt = OddsFormat(odds_format)
    if isinstance(payload, list):
        return OddsSnapshot(
            events=[OddsEvent.model_validate(item) for item in payload],
            odds_format=fmt,
        )
    if isinstance(payload, dict):
        if "events" in payload:
            if payload.get("odds_format") is not None:
                fmt = OddsFormat(payload["odds_format"])
            return OddsSnapshot(
                events=[OddsEvent.model_validate(item) for item in payload["events"]],
                odds_format=fmt,
                fetched_at=payload.get("fetched_at"),
            )
        if "id" in payload and "bookmakers" in payload:
            return OddsSnapshot(events=[OddsEvent.model_validate(payload)], odds_format=fmt)
    raise ValueError("odds payload must be an event, a list of events, or an events object")


def load_snapshot(path: str | Path, *, odds_format: OddsFormat | str = OddsFormat.american) -> OddsSnapshot:
    """Read a local Odds API payload. This path performs no network I/O."""
    text = Path(path).read_text(encoding="utf-8")
    return parse_snapshot(json.loads(text), odds_format=odds_format)


def normalize(
    snapshot: OddsSnapshot,
    *,
    game_ids: Mapping[str, str] | None = None,
) -> list[MarketPair]:
    """Pair two-way outcomes per book, event, market, line, and subject.

    Home ``-L`` and away ``+L`` share one spread. The stored line is the home
    point. The first listed price wins when the same side is repeated. Period
    markets and outcomes with no complement are dropped.
    """
    pairs: list[MarketPair] = []
    for event in snapshot.events:
        game_id = _game_id(event, game_ids)
        for book in event.bookmakers:
            buckets: dict[tuple[MarketKey, float | None, str | None], _Bucket] = {}
            for market in book.markets:
                canonical = MARKET_ALIASES.get(market.key)
                if canonical is None:
                    continue
                market_key = MarketKey(canonical)
                for raw in market.outcomes:
                    _offer(buckets, snapshot.odds_format, event, book.key, market_key, raw)
            for bucket in buckets.values():
                pair = _assemble(event, book.key, game_id, bucket)
                if pair is not None:
                    pairs.append(pair)
    return pairs


class OddsClient:
    """The Odds API v4. Pass an ``httpx.Client`` to keep tests off the network."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = ODDS_API_BASE_URL,
        timeout: float = ODDS_API_TIMEOUT,
        client: httpx.Client | None = None,
    ) -> None:
        self.api_key = _api_key(api_key)
        # A key passed by the caller is used alone. Keys from the environment get the backup.
        backup = os.environ.get(ODDS_API_BACKUP_KEY_ENV, "").strip() if api_key is None else ""
        self._backup_key = backup if backup != self.api_key else ""
        self.base_url = base_url.rstrip("/")
        if client is None:
            self._client = httpx.Client(base_url=self.base_url, timeout=timeout)
            self._owns_client = True
        else:
            self._client = client
            self._owns_client = False

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> OddsClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def fetch_snapshot(
        self,
        *,
        sport: str = ODDS_API_SPORT,
        regions: str = ODDS_API_REGIONS,
        markets: Sequence[str] = FEATURED_MARKETS,
        odds_format: OddsFormat | str = OddsFormat.american,
    ) -> OddsSnapshot:
        """Featured markets for upcoming events. The response is a list."""
        snapshot = self._get(f"/sports/{sport}/odds", regions=regions, markets=markets, odds_format=odds_format)
        return _stamp_fetched_at(snapshot)

    def fetch_event(
        self,
        event_id: str,
        *,
        sport: str = ODDS_API_SPORT,
        regions: str = ODDS_API_REGIONS,
        markets: Sequence[str] = EVENT_MARKETS,
        odds_format: OddsFormat | str = OddsFormat.american,
    ) -> OddsSnapshot:
        """One event, including team totals and player props."""
        event = quote(event_id, safe="")
        path = f"/sports/{sport}/events/{event}/odds"
        return self._get(path, regions=regions, markets=markets, odds_format=odds_format)

    def _get(
        self,
        path: str,
        *,
        regions: str,
        markets: Sequence[str],
        odds_format: OddsFormat | str,
    ) -> OddsSnapshot:
        fmt = OddsFormat(odds_format)
        if not markets:
            raise ValueError("at least one market is required")
        params = {
            "apiKey": self.api_key,
            "regions": regions,
            "markets": ",".join(markets),
            "oddsFormat": fmt.value,
        }
        response = self._get_with_retries(path, params=params)
        if response.status_code in _KEY_REJECTED and self._backup_key:
            print(f"Odds API key rejected ({response.status_code}); using the backup key.", file=sys.stderr)
            # Stay on the backup for the rest of this client's requests.
            self.api_key, self._backup_key = self._backup_key, ""
            response = self._get_with_retries(path, params={**params, "apiKey": self.api_key})
        response.raise_for_status()
        return parse_snapshot(response.json(), odds_format=fmt)

    def _get_with_retries(self, path: str, *, params: dict[str, str]) -> httpx.Response:
        """Retry read and connect timeouts twice, with a short exponential pause."""
        for attempt in range(_TIMEOUT_RETRIES + 1):
            try:
                return self._client.get(path, params=params)
            except _RETRYABLE_TIMEOUTS:
                if attempt >= _TIMEOUT_RETRIES:
                    raise
                time.sleep(_TIMEOUT_BACKOFF_SECONDS * (2**attempt))
        raise RuntimeError("odds retry loop exited without a response")


def _require_american(american: int) -> None:
    if american == 0 or abs(american) < 100:
        raise ValueError("american odds must be at or beyond +/-100")


def _api_key(api_key: str | None) -> str:
    key = api_key if api_key is not None else os.environ.get(ODDS_API_KEY_ENV, "")
    cleaned = key.strip()
    if not cleaned:
        raise ValueError("odds API key is required")
    return cleaned


def _stamp_fetched_at(snapshot: OddsSnapshot) -> OddsSnapshot:
    """Record when the board was pulled so a later close can require pre-tip quotes."""
    if snapshot.fetched_at is not None:
        return snapshot
    return snapshot.model_copy(update={"fetched_at": datetime.now(timezone.utc)})


def _game_id(event: OddsEvent, game_ids: Mapping[str, str] | None) -> str | None:
    if game_ids is not None and event.id in game_ids:
        return game_ids[event.id]
    return event.game_id


def _offer(
    buckets: dict[tuple[MarketKey, float | None, str | None], _Bucket],
    odds_format: OddsFormat,
    event: OddsEvent,
    book: str,
    market: MarketKey,
    raw: OddsOutcome,
) -> None:
    classified = _classify(market, raw, event)
    if classified is None:
        return
    side, subject = classified
    # Moneyline prices have no handicap. A stray point is not a line.
    if market is MarketKey.h2h:
        line = None
    else:
        if raw.point is None:
            return
        if not math.isfinite(raw.point):
            raise ValueError("line must be finite")
        line = float(raw.point)
    quoted = quote_price(raw.price, odds_format)
    outcome = BookOutcome(
        book=book,
        event_id=event.id,
        market=market,
        side=side,
        name=raw.name,
        description=raw.description,
        line=line,
        american=quoted.american,
        decimal=quoted.decimal,
        p_raw=quoted.p_raw,
    )
    key = _bucket_key(market, line, subject)
    bucket = buckets.get(key)
    if bucket is None:
        bucket = _Bucket(market=market, subject=subject)
        buckets[key] = bucket
    # Same book, line, and subject: the first listed price is the pair.
    if side not in bucket.sides:
        bucket.sides[side] = outcome


def _classify(
    market: MarketKey,
    raw: OddsOutcome,
    event: OddsEvent,
) -> tuple[Side, str | None] | None:
    if market in {MarketKey.h2h, MarketKey.spreads}:
        if _same_name(raw.name, event.home_team):
            return Side.home, None
        if _same_name(raw.name, event.away_team):
            return Side.away, None
        return None
    label = raw.name.casefold()
    if label == "over":
        side = Side.over
    elif label == "under":
        side = Side.under
    else:
        return None
    if market is MarketKey.totals:
        return side, None
    description = raw.description or ""
    if not description:
        return None
    if market is MarketKey.team_totals and not (
        _same_name(description, event.home_team) or _same_name(description, event.away_team)
    ):
        return None
    return side, description


def _bucket_key(market: MarketKey, line: float | None, subject: str | None) -> tuple[MarketKey, float | None, str | None]:
    if market is MarketKey.h2h:
        return (market, None, None)
    if line is None:
        return (market, None, None)
    rounded = round(line, 6)
    # Home -L and away +L are one spread.
    if market is MarketKey.spreads:
        return (market, abs(rounded), None)
    if market is MarketKey.totals:
        return (market, rounded, None)
    return (market, rounded, subject.casefold() if subject is not None else None)


def _assemble(
    event: OddsEvent,
    book: str,
    game_id: str | None,
    bucket: _Bucket,
) -> MarketPair | None:
    market = bucket.market
    if market in {MarketKey.h2h, MarketKey.spreads}:
        required = (Side.home, Side.away)
    else:
        required = (Side.over, Side.under)
    if any(side not in bucket.sides for side in required):
        return None
    ordered = [bucket.sides[side] for side in required]
    if market is MarketKey.h2h:
        line = None
    elif market is MarketKey.spreads:
        home_line = ordered[0].line
        away_line = ordered[1].line
        if home_line is None or away_line is None or abs(home_line + away_line) > LINE_ATOL:
            return None
        line = home_line
    else:
        over_line = ordered[0].line
        under_line = ordered[1].line
        if over_line is None or under_line is None or abs(over_line - under_line) > LINE_ATOL:
            return None
        line = over_line
    subject = None if market in {MarketKey.h2h, MarketKey.spreads, MarketKey.totals} else bucket.subject
    return MarketPair(
        book=book,
        event_id=event.id,
        game_id=game_id,
        market=market,
        line=line,
        subject=subject,
        home_team=event.home_team,
        away_team=event.away_team,
        commence_time=event.commence_time,
        outcomes=ordered,
        overround=ordered[0].p_raw + ordered[1].p_raw - 1.0,
    )


def _same_name(left: str, right: str) -> bool:
    return left.casefold() == right.casefold()
