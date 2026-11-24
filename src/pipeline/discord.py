"""Discord embeds for a sized slip and a settled ledger.

``DISCORD_WEBHOOK_URL`` is the default POST. ``DISCORD_BOT_TOKEN`` together
with ``DISCORD_CHANNEL_ID`` posts to the channel messages endpoint instead.
A message holds at most 10 embeds and 6,000 characters. HTTP 429 waits
``retry_after`` seconds, then tries again. PNG attachments ride along as
``multipart/form-data`` on that same post, ten files at a time.

``DISCORD_PICKS_WEBHOOK_URL`` is optional. ``run --discord`` posts a second,
unit-sized card there. ``grade`` and ``report`` stay on the tracking route.
That card pages at 20 bets so it stays under Discord's 25-field cap, and a
message still stops at 10 embeds and 6,000 characters.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from src.markets.schema import MarketKey, MarketPair, Side
from src.pipeline.schema import LedgerReport
from src.simulation.schema import SlateSimulation
from src.sizing.schema import BetRecommendation, BetSlip

WEBHOOK_ENV = "DISCORD_WEBHOOK_URL"
PICKS_WEBHOOK_ENV = "DISCORD_PICKS_WEBHOOK_URL"
BOT_TOKEN_ENV = "DISCORD_BOT_TOKEN"
CHANNEL_ENV = "DISCORD_CHANNEL_ID"
API_MESSAGES = "https://discord.com/api/v10/channels/{channel_id}/messages"

_MAX_EMBEDS = 10
_MAX_CHARS = 6000
_MAX_FILES = 10
_ATTEMPTS = 3
_COLOR = 0x2F6F4E
# Discord allows 25 fields. Twenty bets leaves the summary in the description.
_PICKS_PER_EMBED = 20
_PICKS_FOOTER = "1u = 1% bankroll • Lines verified at post time"
_PART_RESERVE = "\nPart 99 of 99"
_EASTERN = ZoneInfo("America/New_York")
_LINE_ATOL = 1e-6


class DiscordError(RuntimeError):
    """No Discord route is configured, or the post is still rate limited."""


def slip_embeds(slip: BetSlip) -> list[dict[str, Any]]:
    """Summary embed plus one embed per bet, clipped to Discord's limits."""
    bet_embeds = [_bet_embed(bet) for bet in slip.bets]
    packed = _fit([_slip_summary(slip), *bet_embeds[: _MAX_EMBEDS - 1]])
    return _note_hidden(packed, len(bet_embeds))


def report_embeds(report: LedgerReport) -> list[dict[str, Any]]:
    """One ledger embed. W-L-P is wins, losses, then pushes."""
    return _fit([_report_embed(report)])


def post_slip(
    slip: BetSlip,
    *,
    url: str | None = None,
    client: httpx.Client | None = None,
    files: Sequence[Path] | None = None,
) -> httpx.Response:
    """POST the slip embeds. ``files`` are PNG charts sent with the embed."""
    return post_embeds(slip_embeds(slip), url=url, client=client, files=files)


def post_report(
    report: LedgerReport,
    *,
    url: str | None = None,
    client: httpx.Client | None = None,
) -> httpx.Response:
    """POST the ledger embed. ``client`` is the only HTTP transport."""
    return post_embeds(report_embeds(report), url=url, client=client)


def picks_webhook() -> str | None:
    """Public picks webhook, or None when that channel is not configured."""
    value = os.environ.get(PICKS_WEBHOOK_ENV, "").strip()
    return value or None


def picks_embeds(
    slip: BetSlip,
    *,
    pairs: Sequence[MarketPair] = (),
    simulations: SlateSimulation | None = None,
) -> list[dict[str, Any]]:
    """Member card. Stakes are units (1u = 1% of bankroll), not dollars.

    More than 20 bets continue on the next embed. A long field value starts
    a new embed before the 6,000-character message budget.
    """
    cards = _game_cards(pairs, simulations)
    fields = [_pick_field(bet, cards.get(bet.game_id, _GameCard()), pairs) for bet in slip.bets]
    title = _picks_title(slip)
    summary = _picks_summary(slip)
    chunks = _chunk_picks(title, summary, fields)
    total = len(chunks)
    embeds: list[dict[str, Any]] = []
    for index, chunk in enumerate(chunks, start=1):
        description = summary if total == 1 else f"{summary}\nPart {index} of {total}"
        embeds.append(_picks_embed(title, description, chunk))
    return embeds


def post_picks(
    slip: BetSlip,
    *,
    url: str | None = None,
    client: httpx.Client | None = None,
    pairs: Sequence[MarketPair] = (),
    simulations: SlateSimulation | None = None,
) -> httpx.Response:
    """POST the member card. Charts and the ledger stay on the tracking route.

    ``url`` defaults to ``DISCORD_PICKS_WEBHOOK_URL``. The bot token is not
    used: this post is the picks webhook only.
    """
    embeds = picks_embeds(slip, pairs=pairs, simulations=simulations)
    if not embeds:
        raise DiscordError("nothing to post")
    target = (url or picks_webhook() or "").strip()
    if not target:
        raise DiscordError("DISCORD_PICKS_WEBHOOK_URL is not set")
    owns = client is None
    http = client if client is not None else httpx.Client(timeout=10.0)
    try:
        first: httpx.Response | None = None
        for batch in _message_batches(embeds):
            response = _send(http, target, {"embeds": batch}, {})
            if first is None:
                first = response
        if first is None:
            raise DiscordError("nothing to post")
        return first
    finally:
        if owns:
            http.close()


def post_embeds(
    embeds: list[dict[str, Any]],
    *,
    url: str | None = None,
    client: httpx.Client | None = None,
    files: Sequence[Path] | None = None,
) -> httpx.Response:
    """POST ``embeds``. A 429 sleeps for ``retry_after`` and tries again.

    With ``files``, the body is multipart: ``payload_json`` keeps the embeds
    and ``files[n]`` carries each PNG. More than ten files continue on the
    next message. With no files the body stays JSON.
    """
    if not embeds:
        raise DiscordError("nothing to post")
    paths = [Path(path) for path in files] if files else []
    target, headers = _route(url)
    owns = client is None
    http = client if client is not None else httpx.Client(timeout=10.0)
    try:
        if not paths:
            return _send(http, target, {"embeds": embeds}, headers)
        first: httpx.Response | None = None
        for index, chunk in enumerate(_chunks(paths, _MAX_FILES)):
            payload = _file_payload(embeds if index == 0 else None, chunk)
            response = _send(http, target, payload, headers, files=chunk)
            if first is None:
                first = response
        if first is None:
            raise DiscordError("nothing to post")
        return first
    finally:
        if owns:
            http.close()


def _slip_summary(slip: BetSlip) -> dict[str, Any]:
    day = "n/a" if slip.target_date is None else slip.target_date.isoformat()
    return {
        "title": f"Slate {day}",
        "description": f"{len(slip.bets)} bets",
        "color": _COLOR,
        "fields": [
            _field("Date", day),
            _field("Bankroll", _dollars(slip.bankroll)),
            _field("Slate stake", _dollars(slip.slate_stake_amount)),
            _field("Expected profit", _dollars(slip.expected_profit)),
        ],
    }


def _bet_embed(bet: BetRecommendation) -> dict[str, Any]:
    return {
        "title": _clip(bet.book, 256),
        "description": _clip(_selection(bet), 4096),
        "color": _COLOR,
        "fields": [
            _field("Book", bet.book),
            _field("Market", bet.market.value),
            _field("Side", _selection(bet)),
            _field("Odds", f"{bet.decimal_odds:.4f}"),
            _field("EV", _pct(bet.ev)),
            _field("Edge", _pct(bet.edge)),
            _field("Stake", _dollars(bet.stake_amount)),
        ],
    }


def _report_embed(report: LedgerReport) -> dict[str, Any]:
    day = "n/a" if report.target_date is None else report.target_date.isoformat()
    return {
        "title": f"Ledger {day}",
        "description": f"{report.settled} settled",
        "color": _COLOR,
        "fields": [
            _field("Date", day),
            _field("W-L-P", f"{report.wins}-{report.losses}-{report.pushes}"),
            _field("Staked", _dollars(report.staked)),
            _field("PnL", _dollars(report.pnl)),
            _field("ROI", _pct(report.roi)),
            _field("Mean CLV", _pct(report.mean_clv)),
        ],
    }


def _selection(bet: BetRecommendation) -> str:
    parts = [bet.side.value]
    if bet.line is not None:
        parts.append(f"{bet.line:.4g}")
    if bet.subject:
        parts.append(bet.subject)
    return " ".join(parts)


def _field(name: str, value: str, *, inline: bool = True) -> dict[str, Any]:
    return {"name": _clip(name, 256), "value": _clip(value, 1024), "inline": inline}


def _fit(embeds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    used = 0
    for embed in embeds[:_MAX_EMBEDS]:
        fitted = _shrink(embed, _MAX_CHARS - used)
        if fitted is None:
            break
        kept.append(fitted)
        used += _chars(fitted)
    return kept


def _shrink(embed: dict[str, Any], budget: int) -> dict[str, Any] | None:
    if budget <= 0:
        return None
    title = _clip(str(embed.get("title") or ""), min(256, budget))
    budget -= len(title)
    description = _clip(str(embed.get("description") or ""), min(4096, max(budget, 0)))
    budget -= len(description)
    fields: list[dict[str, Any]] = []
    for field in embed.get("fields") or []:
        if budget <= 0:
            break
        name = _clip(str(field.get("name") or ""), min(256, budget))
        budget -= len(name)
        value = _clip(str(field.get("value") or ""), min(1024, max(budget, 0)))
        budget -= len(value)
        if not name or not value:
            break
        fields.append({"name": name, "value": value, "inline": bool(field.get("inline", True))})
    if not title and not description and not fields:
        return None
    fitted: dict[str, Any] = {"title": title, "color": embed.get("color", _COLOR), "fields": fields}
    if description:
        fitted["description"] = description
    return fitted


def _note_hidden(embeds: list[dict[str, Any]], bet_count: int) -> list[dict[str, Any]]:
    """Say how many bets were dropped, and drop another embed if the note overflows."""
    if not embeds:
        return embeds
    while True:
        hidden = bet_count - max(0, len(embeds) - 1)
        _write_note(embeds[0], hidden)
        overflow = _total_chars(embeds) - _MAX_CHARS
        if overflow <= 0:
            return embeds
        if len(embeds) == 1:
            description = str(embeds[0].get("description") or "")
            embeds[0]["description"] = description[: max(0, len(description) - overflow)]
            return embeds
        embeds.pop()


def _write_note(embed: dict[str, Any], hidden: int) -> None:
    body = str(embed.get("description") or "")
    if body.startswith("truncated "):
        body = body.split("\n", 1)[1] if "\n" in body else ""
    if hidden <= 0:
        if body:
            embed["description"] = body
        else:
            embed.pop("description", None)
        return
    note = f"truncated {hidden}"
    embed["description"] = f"{note}\n{body}" if body else note


def _route(url: str | None) -> tuple[str, dict[str, str]]:
    explicit = (url or "").strip()
    if explicit:
        return explicit, {}
    token = os.environ.get(BOT_TOKEN_ENV, "").strip()
    channel = os.environ.get(CHANNEL_ENV, "").strip()
    if token and channel:
        return API_MESSAGES.format(channel_id=channel), {"Authorization": f"Bot {token}"}
    webhook = os.environ.get(WEBHOOK_ENV, "").strip()
    if not webhook:
        raise DiscordError("DISCORD_WEBHOOK_URL is not set")
    return webhook, {}


def _file_payload(embeds: list[dict[str, Any]] | None, files: Sequence[Path]) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "attachments": [{"id": index, "filename": path.name} for index, path in enumerate(files)],
    }
    if embeds is not None:
        payload["embeds"] = embeds
    else:
        payload["content"] = "projection charts"
    return payload


def _chunks(paths: Sequence[Path], size: int) -> list[list[Path]]:
    return [list(paths[index : index + size]) for index in range(0, len(paths), size)]


def _send(
    client: httpx.Client,
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    *,
    files: Sequence[Path] | None = None,
) -> httpx.Response:
    uploads = _uploads(files) if files else None
    response: httpx.Response | None = None
    for attempt in range(_ATTEMPTS):
        response = _post(client, url, payload, headers, uploads)
        if response.status_code != 429:
            response.raise_for_status()
            return response
        if attempt == _ATTEMPTS - 1:
            break
        time.sleep(_retry_after(response))
    raise DiscordError("discord rate limit")


def _uploads(files: Sequence[Path]) -> list[tuple[str, tuple[str, bytes, str]]]:
    return [
        (f"files[{index}]", (path.name, path.read_bytes(), "image/png"))
        for index, path in enumerate(files)
    ]


def _post(
    client: httpx.Client,
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    uploads: list[tuple[str, tuple[str, bytes, str]]] | None,
) -> httpx.Response:
    if uploads is None:
        return client.post(url, json=payload, headers=headers)
    return client.post(url, data={"payload_json": json.dumps(payload)}, files=uploads, headers=headers)


def _retry_after(response: httpx.Response) -> float:
    raw: Any = None
    try:
        body = response.json()
    except ValueError:
        body = None
    if isinstance(body, dict):
        raw = body.get("retry_after")
    if raw is None:
        raw = response.headers.get("Retry-After")
    try:
        seconds = float(raw)
    except (TypeError, ValueError):
        seconds = 1.0
    if seconds < 0.0:
        return 0.0
    return min(seconds, 60.0)


def _chars(embed: dict[str, Any]) -> int:
    footer = embed.get("footer") or {}
    footer_text = footer.get("text") if isinstance(footer, dict) else ""
    total = (
        len(str(embed.get("title") or ""))
        + len(str(embed.get("description") or ""))
        + len(str(footer_text or ""))
    )
    for field in embed.get("fields") or []:
        total += len(str(field.get("name") or "")) + len(str(field.get("value") or ""))
    return total


def _total_chars(embeds: list[dict[str, Any]]) -> int:
    return sum(_chars(embed) for embed in embeds)


def _pct(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.2f}%"


def _dollars(value: float) -> str:
    sign = "-" if value < 0.0 else ""
    return f"{sign}${abs(value):,.2f}"


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    if limit <= 3:
        return text[:limit]
    return text[: limit - 3] + "..."


@dataclass(frozen=True)
class _GameCard:
    """Names, tip, and simulated scores for one game. Missing pieces stay unset."""

    away_name: str | None = None
    home_name: str | None = None
    tip: datetime | None = None
    away_score: float | None = None
    home_score: float | None = None
    total_score: float | None = None


# Odds API full names. Unmapped names stay as written on the card.
_TRICODES = {
    "atlanta hawks": "ATL",
    "boston celtics": "BOS",
    "brooklyn nets": "BKN",
    "charlotte hornets": "CHA",
    "chicago bulls": "CHI",
    "cleveland cavaliers": "CLE",
    "dallas mavericks": "DAL",
    "denver nuggets": "DEN",
    "detroit pistons": "DET",
    "golden state warriors": "GSW",
    "houston rockets": "HOU",
    "indiana pacers": "IND",
    "la clippers": "LAC",
    "los angeles clippers": "LAC",
    "la lakers": "LAL",
    "los angeles lakers": "LAL",
    "memphis grizzlies": "MEM",
    "miami heat": "MIA",
    "milwaukee bucks": "MIL",
    "minnesota timberwolves": "MIN",
    "new orleans pelicans": "NOP",
    "new york knicks": "NYK",
    "oklahoma city thunder": "OKC",
    "orlando magic": "ORL",
    "philadelphia 76ers": "PHI",
    "phoenix suns": "PHX",
    "portland trail blazers": "POR",
    "sacramento kings": "SAC",
    "san antonio spurs": "SAS",
    "toronto raptors": "TOR",
    "utah jazz": "UTA",
    "washington wizards": "WAS",
}

_BOOK_NAMES = {
    "bet365": "bet365",
    "betcris": "Betcris",
    "betmgm": "BetMGM",
    "bookmaker": "Bookmaker",
    "caesars": "Caesars",
    "circa": "Circa",
    "draftkings": "DraftKings",
    "fanduel": "FanDuel",
    "northstarbets": "NorthStar Bets",
    "pinnacle": "Pinnacle",
    "pointsbetus": "PointsBet",
    "thescorebet": "theScore",
}


def _picks_title(slip: BetSlip) -> str:
    day = "n/a" if slip.target_date is None else slip.target_date.isoformat()
    return f"NBA Model Picks — {day}"


def _picks_summary(slip: BetSlip) -> str:
    exposure = slip.slate_stake_pct * 100.0
    expected = slip.expected_profit / slip.bankroll * 100.0
    return (
        f"Picks: {len(slip.bets)} | Total Exposure: {exposure:.2f}u | "
        f"Expected Value: {expected:+.2f}u"
    )


def _picks_embed(title: str, description: str, fields: list[dict[str, Any]]) -> dict[str, Any]:
    embed: dict[str, Any] = {
        "title": _clip(title, 256),
        "color": _COLOR,
        "footer": {"text": _PICKS_FOOTER},
        "fields": fields,
    }
    if description:
        embed["description"] = _clip(description, 4096)
    return embed


def _chunk_picks(title: str, summary: str, fields: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    if not fields:
        return [[]]
    chunks: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for field in fields:
        trial = [*current, field]
        overflow = len(trial) > _PICKS_PER_EMBED or _draft_chars(title, summary, trial) > _MAX_CHARS
        if current and overflow:
            chunks.append(current)
            current = [field]
        else:
            current = trial
    if current:
        chunks.append(current)
    return chunks


def _draft_chars(title: str, summary: str, fields: list[dict[str, Any]]) -> int:
    """Budget the longest part label so a split embed still fits in 6,000 characters."""
    return _chars(_picks_embed(title, summary + _PART_RESERVE, fields))


def _message_batches(embeds: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    batches: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    used = 0
    for embed in embeds:
        cost = _chars(embed)
        if current and (len(current) >= _MAX_EMBEDS or used + cost > _MAX_CHARS):
            batches.append(current)
            current = []
            used = 0
        current.append(embed)
        used += cost
    if current:
        batches.append(current)
    return batches


def _game_cards(
    pairs: Sequence[MarketPair],
    simulations: SlateSimulation | None,
) -> dict[str, _GameCard]:
    cards: dict[str, _GameCard] = {}
    for pair in pairs:
        if pair.game_id is None:
            continue
        card = cards.get(pair.game_id, _GameCard())
        cards[pair.game_id] = _GameCard(
            away_name=card.away_name or pair.away_team,
            home_name=card.home_name or pair.home_team,
            tip=card.tip or pair.commence_time,
            away_score=card.away_score,
            home_score=card.home_score,
            total_score=card.total_score,
        )
    if simulations is None:
        return cards
    for game_id, game in simulations.games.items():
        key = game_id.strip().zfill(10) if game_id.strip().isdigit() else game_id
        card = cards.get(key, _GameCard())
        cards[key] = _GameCard(
            away_name=card.away_name,
            home_name=card.home_name,
            tip=card.tip,
            away_score=game.away_total.mean,
            home_score=game.home_total.mean,
            total_score=game.total.mean,
        )
    return cards


def _pick_field(bet: BetRecommendation, card: _GameCard, pairs: Sequence[MarketPair]) -> dict[str, Any]:
    american = _format_american(_book_american(bet, pairs))
    lines = [
        f"**{_pick_text(bet, card, american)}**",
        f"**{_units(bet.stake_pct)}** • **Confidence:** {_confidence(bet.ev, bet.edge)}",
        (
            f"**Pricing:** Book {american} vs Model {_model_american(bet)} • "
            f"EV {_pct(bet.ev)} • Edge {_pct(bet.edge)}"
        ),
    ]
    projected = _sim_proj(card)
    if projected:
        lines.append(f"**Sim Proj:** {projected}")
    return _field(_matchup_label(bet, card), "\n".join(lines), inline=False)


def _pick_text(bet: BetRecommendation, card: _GameCard, american: str) -> str:
    price = f"({american} @ {_book_name(bet.book)})"
    if bet.market in {MarketKey.h2h, MarketKey.spreads}:
        team = _side_team(bet, card)
        if bet.market is MarketKey.spreads and bet.line is not None:
            return f"{team} {_signed_number(bet.line)} {price}"
        return f"{team} {price}"
    side = "Over" if bet.side is Side.over else "Under"
    line = "" if bet.line is None else f" {_plain_number(bet.line)}"
    if bet.market is MarketKey.totals or not bet.subject:
        return f"{side}{line} {price}".strip()
    return f"{bet.subject} {side}{line} {price}".strip()


def _side_team(bet: BetRecommendation, card: _GameCard) -> str:
    if bet.side is Side.home and card.home_name:
        return card.home_name
    if bet.side is Side.away and card.away_name:
        return card.away_name
    if bet.subject:
        return bet.subject
    return bet.side.value.title()


def _matchup_label(bet: BetRecommendation, card: _GameCard) -> str:
    away = _tricode(card.away_name)
    home = _tricode(card.home_name)
    label = f"{away} @ {home}" if away and home else bet.game_id
    if card.tip is None:
        return label
    return f"{label} • {_tip_label(card.tip)}"


def _sim_proj(card: _GameCard) -> str | None:
    if card.away_score is None or card.home_score is None or card.total_score is None:
        return None
    away = _tricode(card.away_name) or "Away"
    home = _tricode(card.home_name) or "Home"
    return (
        f"{away} {card.away_score:.1f} - {home} {card.home_score:.1f} | "
        f"Total: {card.total_score:.1f}"
    )


def _book_american(bet: BetRecommendation, pairs: Sequence[MarketPair]) -> int | None:
    subject = _subject_key(bet.subject)
    for pair in pairs:
        if pair.game_id != bet.game_id or pair.book.casefold() != bet.book.casefold():
            continue
        if pair.market != bet.market or _subject_key(pair.subject) != subject:
            continue
        for outcome in pair.outcomes:
            if outcome.side != bet.side or not _line_eq(outcome.line, bet.line):
                continue
            if outcome.american is not None:
                return outcome.american
    return _american_from_decimal(bet.decimal_odds)


def _model_american(bet: BetRecommendation) -> str:
    price = _american_from_probability(bet.p_fair + bet.edge)
    if price is None:
        return "n/a"
    return _format_american(price)


def _confidence(ev: float, edge: float) -> str:
    if ev >= 0.04 or edge >= 0.025:
        return "High"
    if ev >= 0.025 or edge >= 0.015:
        return "Medium"
    return "Standard"


def _tip_label(moment: datetime) -> str:
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    local = moment.astimezone(_EASTERN)
    clock = local.strftime("%I:%M %p").lstrip("0")
    zone = local.tzname() or "EST"
    return f"{clock} {zone}"


def _tricode(name: str | None) -> str | None:
    if not name:
        return None
    mapped = _TRICODES.get(name.casefold())
    if mapped:
        return mapped
    if 2 <= len(name) <= 4 and name.isalpha() and name.isupper():
        return name
    return name


def _book_name(book: str) -> str:
    return _BOOK_NAMES.get(book.casefold(), book)


def _units(stake_pct: float) -> str:
    return f"{stake_pct * 100:.2f}u"


def _format_american(price: int | None) -> str:
    if price is None:
        return "n/a"
    if price > 0:
        return f"+{price}"
    return str(price)


def _american_from_decimal(decimal: float) -> int | None:
    if not math.isfinite(decimal) or decimal <= 1.0:
        return None
    if decimal >= 2.0:
        return _round_half_away((decimal - 1.0) * 100.0)
    return _round_half_away(-100.0 / (decimal - 1.0))


def _american_from_probability(probability: float) -> int | None:
    if not math.isfinite(probability) or not 0.0 < probability < 1.0:
        return None
    return _american_from_decimal(1.0 / probability)


def _round_half_away(value: float) -> int:
    if value >= 0:
        return int(math.floor(value + 0.5))
    return int(math.ceil(value - 0.5))


def _signed_number(value: float) -> str:
    text = _plain_number(abs(value))
    if value > 0:
        return f"+{text}"
    if value < 0:
        return f"-{text}"
    return "PK"


def _plain_number(value: float) -> str:
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _line_eq(left: float | None, right: float | None) -> bool:
    if left is None or right is None:
        return left is None and right is None
    return abs(left - right) <= _LINE_ATOL


def _subject_key(value: str | None) -> str:
    return (value or "").casefold()
