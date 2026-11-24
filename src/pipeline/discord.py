"""Discord embeds for a sized slip and a settled ledger.

``DISCORD_WEBHOOK_URL`` is the default POST. ``DISCORD_BOT_TOKEN`` together
with ``DISCORD_CHANNEL_ID`` posts to the channel messages endpoint instead.
A message holds at most 10 embeds and 6,000 characters. HTTP 429 waits
``retry_after`` seconds, then tries again.
"""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

from src.pipeline.schema import LedgerReport
from src.sizing.schema import BetRecommendation, BetSlip

WEBHOOK_ENV = "DISCORD_WEBHOOK_URL"
BOT_TOKEN_ENV = "DISCORD_BOT_TOKEN"
CHANNEL_ENV = "DISCORD_CHANNEL_ID"
API_MESSAGES = "https://discord.com/api/v10/channels/{channel_id}/messages"

_MAX_EMBEDS = 10
_MAX_CHARS = 6000
_ATTEMPTS = 3
_COLOR = 0x2F6F4E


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
) -> httpx.Response:
    """POST the slip embeds. ``client`` is the only HTTP transport."""
    return post_embeds(slip_embeds(slip), url=url, client=client)


def post_report(
    report: LedgerReport,
    *,
    url: str | None = None,
    client: httpx.Client | None = None,
) -> httpx.Response:
    """POST the ledger embed. ``client`` is the only HTTP transport."""
    return post_embeds(report_embeds(report), url=url, client=client)


def post_embeds(
    embeds: list[dict[str, Any]],
    *,
    url: str | None = None,
    client: httpx.Client | None = None,
) -> httpx.Response:
    """POST ``embeds``. A 429 sleeps for ``retry_after`` and tries again."""
    if not embeds:
        raise DiscordError("nothing to post")
    target, headers = _route(url)
    owns = client is None
    http = client if client is not None else httpx.Client(timeout=10.0)
    try:
        return _send(http, target, {"embeds": embeds}, headers)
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


def _send(client: httpx.Client, url: str, payload: dict[str, Any], headers: dict[str, str]) -> httpx.Response:
    response: httpx.Response | None = None
    for attempt in range(_ATTEMPTS):
        response = client.post(url, json=payload, headers=headers)
        if response.status_code != 429:
            response.raise_for_status()
            return response
        if attempt == _ATTEMPTS - 1:
            break
        time.sleep(_retry_after(response))
    raise DiscordError("discord rate limit")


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
    total = len(str(embed.get("title") or "")) + len(str(embed.get("description") or ""))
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
