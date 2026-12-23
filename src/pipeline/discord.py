"""Discord posts for a sized slip, the public picks card, and a settled ledger.

``DISCORD_WEBHOOK_URL`` is the default POST. ``DISCORD_BOT_TOKEN`` together
with ``DISCORD_CHANNEL_ID`` posts to the channel messages endpoint instead.
``DISCORD_WEBHOOK_URL`` gets one message: the recommended bets, then each
simulated game with five players per team (points, rebounds, assists, threes,
and PRA). Each counting stat prints its mean and the integer 25th–75th
percentile band when that band is on the player record. Those games are
packed into as many embeds as the message needs.
Each description stays at or under 3,900 characters and the message stays at
or under 5,850. A slate that still does not fit shortens the rotation, first
to four per team. The post is never split into a second message. A slate with
no games is one plain-text line. Chart PNGs stay on disk. HTTP 429 waits
``retry_after`` seconds, then tries again.

``DISCORD_PICKS_WEBHOOK_URL`` is optional. ``run --discord`` posts the
unit-sized member card there only when that URL is set, differs from
``DISCORD_WEBHOOK_URL``, and the slip has at least one bet. ``grade`` and
``report`` stay on the tracking route. That card pages at 20 bets under
Discord's 25-field cap.

A pre-tip scratch does not post that slate again. ``post_pretip_alert``
sends only the unlocked tickets, and the model-output message keeps the PRA
block for the scratched matchup. The embed title is
``Late Scratch Alert ({player} OUT) — {date}``.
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

from src.features.schema import MatchupSlate
from src.markets.config import ONTARIO_BOOKS
from src.markets.schema import MarketKey, MarketPair, Side
from src.pipeline.boxscore import (
    DISPLAY_MINUTES,
    PlayerAverage,
    compact_player_line,
    display_rotation,
    game_boxes,
)
from src.pipeline.schema import LedgerReport
from src.simulation.schema import GameSimulation, SlateSimulation
from src.sizing.schema import BetRecommendation, BetSlip, Exposure, GameExposure

WEBHOOK_ENV = "DISCORD_WEBHOOK_URL"
PICKS_WEBHOOK_ENV = "DISCORD_PICKS_WEBHOOK_URL"
BOT_TOKEN_ENV = "DISCORD_BOT_TOKEN"
CHANNEL_ENV = "DISCORD_CHANNEL_ID"
API_MESSAGES = "https://discord.com/api/v10/channels/{channel_id}/messages"

_MAX_EMBEDS = 10
_MAX_CHARS = 6000
# Model output packs several embeds into one message. 3,900 leaves room under
# the 4,096 description cap. 5,850 leaves room under the 6,000 message cap.
_OUTPUT_DESC_BUDGET = 3900
_OUTPUT_MESSAGE_BUDGET = 5850
_OUTPUT_MINUTES = 15.0
_OUTPUT_LIMITS = (5, 4, 3, 2, 1)
_MAX_FIELD = 1024
_MAX_FILES = 10
_NAME_WIDTH = 22
_ATTEMPTS = 3
_COLOR = 0x2F6F4E
# Discord allows 25 fields. Twenty bets leaves the summary in the description.
_PICKS_PER_EMBED = 20
_PICKS_FOOTER = "1u = 1% bankroll • Lines verified at post time"
_PART_RESERVE = "\nPart 99 of 99"
_EASTERN = ZoneInfo("America/New_York")
_LINE_ATOL = 1e-6
_HIGH_EDGE = 0.045
_MEDIUM_EDGE = 0.03
_ONTARIO_BOOKS = {book.casefold() for book in ONTARIO_BOOKS}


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


def projection_embeds(
    simulations: SlateSimulation | None,
    *,
    slate: MatchupSlate | None = None,
    pairs: Sequence[MarketPair] = (),
) -> list[dict[str, Any]]:
    """One embed per simulated game. An empty slate returns no embeds.

    Win rates are the draw frequencies stored on the margin distribution
    (``summarize`` counts them off ``GameDraws``). Each team field is a
    monospace block of the four highest-minute players at 20 minutes or
    more, and stays within Discord's 1,024-character field cap.
    """
    if simulations is None or not simulations.games:
        return []
    boxes = {box.game_id: box for box in game_boxes(simulations, slate, pairs)}
    embeds: list[dict[str, Any]] = []
    for game_id in sorted(simulations.games):
        game = simulations.games[game_id]
        box = boxes[game_id]
        away = _side_abbr(box.away.label, box.away.team_id)
        home = _side_abbr(box.home.label, box.home.team_id)
        fields = [
            field
            for field in (
                _player_field(away, box.away.players),
                _player_field(home, box.home.players),
            )
            if field is not None
        ]
        embeds.append(
            {
                "title": _clip(f"{away} @ {home}", 256),
                "description": _clip(_projection_summary(game, away, home), 4096),
                "color": _COLOR,
                "fields": fields,
            }
        )
    return embeds


def tracking_embeds(
    slip: BetSlip,
    *,
    simulations: SlateSimulation | None = None,
    slate: MatchupSlate | None = None,
    pairs: Sequence[MarketPair] = (),
) -> list[dict[str, Any]]:
    """Slip card plus one projection embed per simulated game."""
    return [
        *slip_embeds(slip),
        *projection_embeds(simulations, slate=slate, pairs=pairs),
    ]


def post_slip(
    slip: BetSlip,
    *,
    url: str | None = None,
    client: httpx.Client | None = None,
    files: Sequence[Path] | None = None,
    simulations: SlateSimulation | None = None,
    slate: MatchupSlate | None = None,
    pairs: Sequence[MarketPair] = (),
    notice: str | None = None,
    game_ids: Sequence[str] | None = None,
) -> httpx.Response:
    """POST one model-output message: recommended bets, then player lines.

    ``files`` is accepted and ignored, so chart PNGs are never uploaded.
    The body is one JSON payload, ``NBA Model Output — {date}``, with as
    many embeds as the slate needs. Each team shows five players at 15
    minutes or more, highest PRA first, away then home. A slate that would
    pass 5,850 characters shortens that list, starting at four per team.
    A slate with no games is one plain-text line. The post is a single message.
    ``notice`` titles a pre-tip scratch update
    ``Late Scratch Alert ({notice}) — {date}``, for example
    ``Jalen Brunson OUT``. ``game_ids`` keeps the PRA block to those matchups.
    """
    del files
    payload = _model_output_payload(
        slip,
        simulations=simulations,
        slate=slate,
        pairs=pairs,
        notice=notice,
        game_ids=game_ids,
    )
    target, headers = _route(url)
    owns = client is None
    http = client if client is not None else httpx.Client(timeout=10.0)
    try:
        return _send(http, target, payload, headers)
    finally:
        if owns:
            http.close()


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


def extra_picks_webhook(main_url: str | None = None) -> str | None:
    """Picks URL when it is set and is not the main webhook.

    An unset picks URL, or one that matches ``main_url`` or
    ``DISCORD_WEBHOOK_URL``, returns None so the slate is posted once.
    """
    picks = picks_webhook()
    if not picks:
        return None
    main = _normalize_webhook(main_url) or _normalize_webhook(os.environ.get(WEBHOOK_ENV))
    if main and _normalize_webhook(picks) == main:
        return None
    return picks


def _normalize_webhook(url: str | None) -> str:
    return (url or "").strip().rstrip("/")


def narrow_slip(slip: BetSlip, bets: Sequence[BetRecommendation]) -> BetSlip:
    """A slip that carries ``bets`` and nothing else. Totals are rebuilt from them."""
    chosen = list(bets)
    grouped: dict[str, list[BetRecommendation]] = {}
    for bet in chosen:
        grouped.setdefault(bet.game_id, []).append(bet)
    prior = {game.game_id: game.exposure for game in slip.games}
    games = [
        GameExposure(
            game_id=game_id,
            stake_pct=sum(bet.stake_pct for bet in rows),
            n_bets=len(rows),
            exposure=prior.get(game_id, Exposure.independent),
        )
        for game_id, rows in grouped.items()
    ]
    return BetSlip(
        target_date=slip.target_date,
        bankroll=slip.bankroll,
        config=slip.config,
        bets=chosen,
        slate_stake_pct=sum(bet.stake_pct for bet in chosen),
        slate_stake_amount=sum(bet.stake_amount for bet in chosen),
        expected_profit=sum(bet.expected_profit for bet in chosen),
        games=games,
    )


def post_pretip_alert(
    slip: BetSlip,
    unlocked: Sequence[BetRecommendation],
    affected_games: Sequence[str],
    *,
    notice: str | None = None,
    url: str | None = None,
    client: httpx.Client | None = None,
    simulations: SlateSimulation | None = None,
    slate: MatchupSlate | None = None,
    pairs: Sequence[MarketPair] = (),
    picks_url: str | None = None,
) -> httpx.Response | None:
    """POST the late-scratch delta. An empty ``unlocked`` list sends nothing.

    The model-output webhook gets the new tickets and the PRA block for
    ``affected_games`` only. The picks webhook, when ``picks_url`` is set,
    gets those same tickets and no other game.
    """
    if not unlocked:
        return None
    posted = narrow_slip(slip, unlocked)
    limited_sims = _limit_simulations(simulations, affected_games)
    limited_slate = _limit_slate(slate, affected_games)
    response = post_slip(
        posted,
        url=url,
        client=client,
        simulations=limited_sims,
        slate=limited_slate,
        pairs=pairs,
        notice=notice,
        game_ids=affected_games,
    )
    if picks_url:
        post_picks(
            posted,
            url=picks_url,
            client=client,
            pairs=pairs,
            simulations=limited_sims,
            notice=notice,
        )
    return response


def picks_embeds(
    slip: BetSlip,
    *,
    pairs: Sequence[MarketPair] = (),
    simulations: SlateSimulation | None = None,
    notice: str | None = None,
) -> list[dict[str, Any]]:
    """Member card. Stakes are units (1u = 1% of bankroll), not dollars.

    One field is one game: the matchup, the sim score once, then a bullet per
    pick with the best book and the next-best prices. A game that does not fit
    in 1,024 characters continues in the next field. A message that does not
    fit in 6,000 characters continues in the next embed.
    """
    cards = _game_cards(pairs, simulations)
    fields = _slate_fields(slip, cards, pairs)
    title = _picks_title(slip, notice)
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
    notice: str | None = None,
) -> httpx.Response | None:
    """POST the member card. Charts and the ledger stay on the tracking route.

    ``url`` defaults to ``DISCORD_PICKS_WEBHOOK_URL``. The bot token is not
    used: this post is the picks webhook only. A slip with no bets returns
    without a request.
    """
    if not slip.bets:
        return None
    embeds = picks_embeds(slip, pairs=pairs, simulations=simulations, notice=notice)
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
    embed_batches = _message_batches(embeds)
    file_chunks = _chunks(paths, _MAX_FILES)
    try:
        first: httpx.Response | None = None
        posts = max(len(embed_batches), len(file_chunks), 1)
        for index in range(posts):
            batch = embed_batches[index] if index < len(embed_batches) else None
            chunk = file_chunks[index] if index < len(file_chunks) else None
            if chunk:
                payload = _file_payload(batch, chunk)
                response = _send(http, target, payload, headers, files=chunk)
            else:
                response = _send(http, target, {"embeds": batch or []}, headers)
            if first is None:
                first = response
        if first is None:
            raise DiscordError("nothing to post")
        return first
    finally:
        if owns:
            http.close()


def _model_output_payload(
    slip: BetSlip,
    *,
    simulations: SlateSimulation | None,
    slate: MatchupSlate | None,
    pairs: Sequence[MarketPair],
    notice: str | None = None,
    game_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """One message when games are scheduled, otherwise one plain-text line.

    ``game_ids`` drops every other matchup before the PRA blocks are built.
    A scratch notice that still has bets posts those bets even when the
    remaining slate has no simulated game.
    """
    simulations = _limit_simulations(simulations, game_ids)
    slate = _limit_slate(slate, game_ids)
    day = _output_day(slip, simulations, slate)
    label = _notice_text(notice)
    if not _has_scheduled_games(simulations, slate):
        if label and slip.bets:
            payload: dict[str, Any] = {
                "embeds": _model_output_embeds(
                    slip,
                    simulations=simulations,
                    slate=slate,
                    pairs=pairs,
                    notice=label,
                ),
                "files": [],
                "content": label,
            }
            return payload
        content = f"NBA Model Output {day} | No games scheduled."
        if label:
            content = f"{label}\n{content}"
        return {"content": content, "embeds": []}
    payload = {
        "embeds": _model_output_embeds(
            slip,
            simulations=simulations,
            slate=slate,
            pairs=pairs,
            notice=label,
        ),
        "files": [],
    }
    if label:
        payload["content"] = label
    return payload


def _limit_simulations(
    simulations: SlateSimulation | None,
    game_ids: Sequence[str] | None,
) -> SlateSimulation | None:
    """Keep ``game_ids``. ``None`` leaves the full slate in place."""
    if simulations is None or game_ids is None:
        return simulations
    allowed = {_game_key(game_id) for game_id in game_ids}
    allowed.discard(None)
    games = {
        game_id: game
        for game_id, game in simulations.games.items()
        if _game_key(game_id) in allowed
    }
    if len(games) == len(simulations.games):
        return simulations
    return simulations.model_copy(update={"games": games})


def _limit_slate(slate: MatchupSlate | None, game_ids: Sequence[str] | None) -> MatchupSlate | None:
    """Keep ``game_ids``. ``None`` leaves the full slate in place."""
    if slate is None or game_ids is None:
        return slate
    allowed = {_game_key(game_id) for game_id in game_ids}
    allowed.discard(None)
    games = {
        game_id: matchup
        for game_id, matchup in slate.games.items()
        if _game_key(game_id) in allowed or _game_key(matchup.game_id) in allowed
    }
    if len(games) == len(slate.games):
        return slate
    return slate.model_copy(update={"games": games})


def _output_day(
    slip: BetSlip,
    simulations: SlateSimulation | None,
    slate: MatchupSlate | None,
) -> str:
    day = slip.target_date
    if day is None and simulations is not None:
        day = simulations.target_date
    if day is None and slate is not None:
        day = slate.target_date
    return "n/a" if day is None else day.isoformat()


def _has_scheduled_games(
    simulations: SlateSimulation | None,
    slate: MatchupSlate | None,
) -> bool:
    if simulations is not None and simulations.games:
        return True
    return slate is not None and bool(slate.games)


def _notice_text(notice: str | None) -> str | None:
    if notice is None:
        return None
    text = " ".join(notice.split())
    return text or None


def _model_output_embeds(
    slip: BetSlip,
    *,
    simulations: SlateSimulation | None,
    slate: MatchupSlate | None,
    pairs: Sequence[MarketPair],
    notice: str | None = None,
) -> list[dict[str, Any]]:
    """Bets, then each game. Shorten the rotation until one message can hold it."""
    day = _output_day(slip, simulations, slate)
    title = _scratch_title(day, notice) if notice else f"NBA Model Output — {day}"
    bets = _bets_block(slip, pairs=pairs, slate=slate)
    if simulations is None or not simulations.games:
        return [_output_embed(title, _clip_lines(bets, _OUTPUT_DESC_BUDGET))]
    for limit in _OUTPUT_LIMITS:
        blocks = _game_blocks(simulations, pairs=pairs, slate=slate, limit=limit)
        packed = _pack_output(title, bets, blocks)
        if packed is not None:
            return packed
    blocks = _game_blocks(simulations, pairs=pairs, slate=slate, limit=1)
    packed = _pack_output(title, bets, blocks, allow_drop=True)
    if packed is not None:
        return packed
    return [_output_embed(title, _clip_lines(bets, _OUTPUT_DESC_BUDGET))]


def _game_blocks(
    simulations: SlateSimulation,
    *,
    pairs: Sequence[MarketPair],
    slate: MatchupSlate | None,
    limit: int,
) -> list[str]:
    """One block per game: the score header, away players, then home players."""
    boxes = {box.game_id: box for box in game_boxes(simulations, slate, pairs)}
    matchups = _slate_matchups(pairs, slate)
    blocks: list[str] = []
    for game_id in sorted(simulations.games):
        game = simulations.games[game_id]
        box = boxes.get(game_id)
        if box is None:
            continue
        key = _game_key(game_id) or game_id
        away, home = matchups.get(key, ("AWY", "HME"))
        lines = [_matchup_header(game, away, home)]
        for side in (box.away, box.home):
            lines.extend(
                _player_stat_line(player)
                for player in _rotation_by_pra(side.players, limit, minutes=_OUTPUT_MINUTES)
            )
        blocks.append("\n".join(lines))
    return blocks


def _pack_output(
    title: str,
    bets: str,
    blocks: list[str],
    *,
    allow_drop: bool = False,
) -> list[dict[str, Any]] | None:
    """Split whole games across embeds. ``None`` means this rotation does not fit."""
    lead = bets if len(bets) <= _OUTPUT_DESC_BUDGET else _clip_lines(bets, _OUTPUT_DESC_BUDGET)
    kept = list(blocks)
    if allow_drop:
        while kept and _assemble_output(title, lead, kept) is None:
            kept.pop()
    return _assemble_output(title, lead, kept)


def _assemble_output(
    title: str,
    bets: str,
    blocks: list[str],
) -> list[dict[str, Any]] | None:
    if any(len(block) > _OUTPUT_DESC_BUDGET for block in blocks):
        return None
    pending = list(blocks)
    first: list[str] = []
    while pending and len(_join_output(bets, [*first, pending[0]])) <= _OUTPUT_DESC_BUDGET:
        first.append(pending.pop(0))
    texts = [_join_output(bets, first)]
    while pending:
        group: list[str] = []
        while pending and len(_join_output(None, [*group, pending[0]])) <= _OUTPUT_DESC_BUDGET:
            group.append(pending.pop(0))
        if not group:
            return None
        texts.append(_join_output(None, group))
    embeds = [_output_embed(title, text) for text in texts if text]
    if not embeds or len(embeds) > _MAX_EMBEDS:
        return None
    if _total_chars(embeds) > _OUTPUT_MESSAGE_BUDGET:
        return None
    return embeds


def _join_output(lead: str | None, blocks: list[str]) -> str:
    """A blank line between the bets and each game, and between games."""
    parts = [lead] if lead else []
    parts.extend(blocks)
    return "\n\n".join(parts)


def _output_embed(title: str, description: str) -> dict[str, Any]:
    embed: dict[str, Any] = {"title": _clip(title, 256), "color": _COLOR}
    if description:
        embed["description"] = description
    return embed


def _matchup_header(game: GameSimulation, away: str, home: str) -> str:
    away_score = f"{game.away_total.mean:.1f}"
    home_score = f"{game.home_total.mean:.1f}"
    total = f"{game.total.mean:.1f}"
    return f"**{away} @ {home}** (`{away_score} - {home_score}` | Tot `{total}`)"


def _rotation_by_pra(
    players: Sequence[PlayerAverage],
    limit: int,
    *,
    minutes: float = DISPLAY_MINUTES,
) -> tuple[PlayerAverage, ...]:
    """Players at ``minutes`` or more, highest PRA first, clipped to ``limit``."""
    kept = [player for player in players if player.minutes + 1e-9 >= minutes]
    kept.sort(key=lambda player: (-player.pra, -player.points, player.player_name.casefold(), player.player_id))
    return tuple(kept[:limit])


def _player_stat_line(player: PlayerAverage) -> str:
    """Mean and, when present, the integer-rounded 25th–75th band.

    A legacy player with no ``p25``/``p75`` fields keeps the average-only line.
    """
    points_lo, points_hi = _ends(player, (("pts_p25", "pts_p75"), ("points_p25", "points_p75")))
    rebounds_lo, rebounds_hi = _ends(player, (("reb_p25", "reb_p75"), ("rebounds_p25", "rebounds_p75")))
    assists_lo, assists_hi = _ends(player, (("ast_p25", "ast_p75"), ("assists_p25", "assists_p75")))
    threes_lo, threes_hi = _ends(player, (("threes_p25", "threes_p75"), ("fg3m_p25", "fg3m_p75")))
    pra_lo, pra_hi = _ends(player, (("pra_p25", "pra_p75"),))
    return (
        f"`{player.player_name}` "
        f"{player.points:.1f}p{_iqr(points_lo, points_hi)} / "
        f"{player.rebounds:.1f}r{_iqr(rebounds_lo, rebounds_hi)} / "
        f"{player.assists:.1f}a{_iqr(assists_lo, assists_hi)} / "
        f"{player.fg3m:.1f} 3m{_iqr(threes_lo, threes_hi)} "
        f"(**{player.pra:.1f} PRA**{_iqr(pra_lo, pra_hi)})"
    )


def _ends(player: object, pairs: tuple[tuple[str, str], ...]) -> tuple[float | None, float | None]:
    """First complete percentile pair on ``player``. Missing fields stay blank."""
    for low_name, high_name in pairs:
        low = _number(getattr(player, low_name, None))
        high = _number(getattr(player, high_name, None))
        if low is not None and high is not None:
            return low, high
    return None, None


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return number


def _iqr(low: float | None, high: float | None) -> str:
    if low is None or high is None:
        return ""
    return f" ({int(round(low))}\u2013{int(round(high))})"


def _bets_block(
    slip: BetSlip,
    *,
    pairs: Sequence[MarketPair] = (),
    slate: MatchupSlate | None = None,
) -> str:
    """Bold stake header and one bullet per bet, or the empty-slate sentence."""
    if not slip.bets:
        return "No +EV bets found."
    header = (
        f"**Bets: {len(slip.bets)} | "
        f"Staked: {_compact_dollars(slip.slate_stake_amount)} ({_compact_pct(slip.slate_stake_pct)}) | "
        f"Exp Profit: {_compact_dollars(slip.expected_profit, signed=True)}**"
    )
    matchups = _slate_matchups(pairs, slate)
    ordered = sorted(enumerate(slip.bets), key=lambda item: (-item[1].ev, -item[1].edge, item[0]))
    lines: list[str] = []
    for _index, bet in ordered:
        teams = matchups.get(bet.game_id)
        if teams is None:
            teams = matchups.get(_game_key(bet.game_id) or "", ("AWY", "HME"))
        lines.append(_bet_line(bet, teams))
    return "\n".join([header, *lines])


def _clip_lines(text: str, limit: int) -> str:
    """Keep whole lines inside ``limit`` so one embed never becomes a second post."""
    if len(text) <= limit:
        return text
    clipped = text[:limit]
    if "\n" in clipped:
        clipped = clipped.rsplit("\n", 1)[0]
    return clipped


def _slate_matchups(
    pairs: Sequence[MarketPair],
    slate: MatchupSlate | None,
) -> dict[str, tuple[str, str]]:
    found: dict[str, tuple[str, str]] = {}
    for pair in pairs:
        key = _game_key(pair.game_id)
        if key is None:
            continue
        away = _tricode(pair.away_team) or "AWY"
        home = _tricode(pair.home_team) or "HME"
        found[key] = (away, home)
    if slate is None:
        return found
    for game_id, vector in slate.games.items():
        key = _game_key(game_id)
        if key is None or key in found:
            continue
        away = _abbr_for_id(vector.away_team_id) or "AWY"
        home = _abbr_for_id(vector.home_team_id) or "HME"
        found[key] = (away, home)
    return found


def _game_key(game_id: str | None) -> str | None:
    if not game_id:
        return None
    text = game_id.strip()
    if text.isdigit():
        return text.zfill(10)
    return text


def _bet_line(bet: BetRecommendation, teams: tuple[str, str]) -> str:
    away, home = teams
    return (
        f"• {away}@{home} | {_market_label(bet, away, home)} @ {bet.decimal_odds:.2f} "
        f"({_book_name(bet.book)}) | {_compact_dollars(bet.stake_amount)} "
        f"({_compact_pct(bet.stake_pct)}) | EV {_compact_pct(bet.ev, signed=True)} | "
        f"Edge {_compact_pct(bet.edge, signed=True)}"
    )


def _market_label(bet: BetRecommendation, away: str, home: str) -> str:
    if bet.market is MarketKey.h2h:
        return f"{_bet_team(bet, away, home)} ML"
    if bet.market is MarketKey.spreads:
        line = "" if bet.line is None else f" {_signed_number(bet.line)}"
        return f"{_bet_team(bet, away, home)}{line}"
    side = "Over" if bet.side is Side.over else "Under"
    line = "" if bet.line is None else f" {_plain_number(bet.line)}"
    if bet.market is MarketKey.totals:
        return f"{side}{line}".strip()
    if bet.market is MarketKey.team_totals:
        return f"{_bet_team(bet, away, home)} {side}{line}".strip()
    subject = bet.subject or side
    return f"{subject} {side}{line}".strip()


def _bet_team(bet: BetRecommendation, away: str, home: str) -> str:
    if bet.side is Side.home:
        return home
    if bet.side is Side.away:
        return away
    coded = _tricode(bet.subject)
    return coded or (bet.subject or bet.side.value.title())


def _compact_dollars(value: float, *, signed: bool = False) -> str:
    rounded = _round_half_away(value)
    if signed:
        sign = "+" if rounded >= 0 else "-"
        return f"{sign}${abs(rounded)}"
    if rounded < 0:
        return f"-${abs(rounded)}"
    return f"${rounded}"


def _compact_pct(value: float, *, signed: bool = False) -> str:
    number = value * 100.0
    if signed:
        return f"{number:+.1f}%"
    return f"{number:.1f}%"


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


def _projection_summary(game: GameSimulation, away: str, home: str) -> str:
    spread = _signed_number(game.margin.fair_home_spread)
    return "\n".join(
        (
            f"{away} {game.away_total.mean:.1f} - {home} {game.home_total.mean:.1f}",
            f"Total {game.total.mean:.1f}",
            f"Spread {home} {spread}",
            (
                f"{home} {game.margin.home_win_prob:.1%} vs "
                f"{away} {game.margin.away_win_prob:.1%}"
            ),
        )
    )


def _player_field(label: str, players: Sequence[PlayerAverage]) -> dict[str, Any] | None:
    shown = list(display_rotation(players))
    if not shown:
        return None
    width = min(_NAME_WIDTH, max(len(player.player_name) for player in shown))
    lines = [compact_player_line(player, name_width=width) for player in shown]
    return _field(label, _code_block(lines), inline=False)


def _code_block(lines: list[str]) -> str:
    kept: list[str] = []
    for line in lines:
        if len(_fence([*kept, line])) > _MAX_FIELD:
            break
        kept.append(line)
    if kept:
        return _fence(kept)
    room = _MAX_FIELD - len("```\n\n```")
    return _fence([_clip(lines[0], max(room, 0))]) if lines else "```\n```"


def _fence(lines: list[str]) -> str:
    return "```\n" + "\n".join(lines) + "\n```"


def _side_abbr(label: str, team_id: int | None) -> str:
    mapped = _tricode(label)
    if mapped and mapped != label:
        return mapped
    if mapped and 2 <= len(mapped) <= 4 and mapped.isalpha() and mapped.isupper():
        return mapped
    by_id = _abbr_for_id(team_id)
    if by_id:
        return by_id
    return mapped or "TEAM"


def _abbr_for_id(team_id: int | None) -> str | None:
    if team_id is None:
        return None
    return _team_abbreviations().get(int(team_id))


def _team_abbreviations() -> dict[int, str]:
    global _ABBR_BY_ID
    if _ABBR_BY_ID is None:
        from nba_api.stats.static import teams as team_static

        _ABBR_BY_ID = {int(row["id"]): str(row["abbreviation"]) for row in team_static.get_teams()}
    return _ABBR_BY_ID


_ABBR_BY_ID: dict[int, str] | None = None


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
    if value is None or not math.isfinite(value):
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
    "betonlineag": "BetOnline",
    "betrivers": "BetRivers",
    "circa": "Circa",
    "draftkings": "DraftKings",
    "fanduel": "FanDuel",
    "lowvig": "LowVig",
    "northstarbets": "NorthStar Bets",
    "pinnacle": "Pinnacle",
    "pointsbetus": "PointsBet",
    "thescorebet": "theScore",
}


def _scratch_title(day: str, notice: str | None) -> str:
    """Late-scratch embed title. ``notice`` is already ``{Player} OUT``."""
    label = _notice_text(notice)
    if label:
        return f"Late Scratch Alert ({label}) — {day}"
    return f"Late Scratch Alert — {day}"


def _picks_title(slip: BetSlip, notice: str | None = None) -> str:
    day = "n/a" if slip.target_date is None else slip.target_date.isoformat()
    label = _notice_text(notice)
    if label:
        return _scratch_title(day, label)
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


def _slate_fields(
    slip: BetSlip,
    cards: dict[str, _GameCard],
    pairs: Sequence[MarketPair],
) -> list[dict[str, Any]]:
    order: list[str] = []
    grouped: dict[str, list[BetRecommendation]] = {}
    for bet in slip.bets:
        grouped.setdefault(bet.game_id, []).append(bet)
        if bet.game_id not in order:
            order.append(bet.game_id)
    fields: list[dict[str, Any]] = []
    for game_id in order:
        fields.extend(_game_fields(grouped[game_id], cards.get(game_id, _GameCard()), pairs))
    return fields


def _game_fields(
    bets: Sequence[BetRecommendation],
    card: _GameCard,
    pairs: Sequence[MarketPair],
) -> list[dict[str, Any]]:
    name = _matchup_label(bets[0], card)
    header = _sim_proj(card)
    bullets = [_pick_bullet(bet, card, pairs) for bet in bets]
    chunks: list[list[str]] = []
    current: list[str] = []
    for bullet in bullets:
        trial = [*current, bullet]
        if current and len(_block_text(header if not chunks else None, trial)) > _MAX_FIELD:
            chunks.append(current)
            current = [bullet]
        else:
            current = trial
    if current:
        chunks.append(current)
    fields: list[dict[str, Any]] = []
    for index, chunk in enumerate(chunks):
        label = name if index == 0 else f"{name} (cont.)"
        text = _block_text(header if index == 0 else None, chunk)
        fields.append(_field(label, text, inline=False))
    return fields


def _block_text(header: str | None, bullets: Sequence[str]) -> str:
    lines: list[str] = []
    if header:
        lines.append(f"**Sim Proj:** {header}")
    lines.extend(bullets)
    return "\n".join(lines)


def _pick_bullet(bet: BetRecommendation, card: _GameCard, pairs: Sequence[MarketPair]) -> str:
    american = _format_american(_book_american(bet, pairs))
    pick = _pick_text(bet, card, _price_label(bet, american, pairs))
    return (
        f"• **{pick}** — **{_units(bet.stake_pct)}** • "
        f"**Confidence:** {_confidence(bet.edge)} • EV {_pct(bet.ev)}"
    )


def _price_label(bet: BetRecommendation, american: str, pairs: Sequence[MarketPair]) -> str:
    books = f"{american} @ {_book_name(bet.book)}"
    runners = [
        f"{_format_american(price)} {_book_name(book)}" for book, price in _runner_ups(bet, pairs)
    ]
    if runners:
        books = f"{books}, {', '.join(runners)}"
    return f"({books})"


def _pick_text(bet: BetRecommendation, card: _GameCard, price: str) -> str:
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


def _runner_ups(
    bet: BetRecommendation,
    pairs: Sequence[MarketPair],
    *,
    limit: int = 2,
) -> list[tuple[str, int]]:
    """Other books on this contract, best decimal price first."""
    found: list[tuple[str, int, float]] = []
    subject = _subject_key(bet.subject)
    for pair in pairs:
        if pair.book.casefold() not in _ONTARIO_BOOKS:
            continue
        if pair.game_id != bet.game_id or pair.book.casefold() == bet.book.casefold():
            continue
        if pair.market != bet.market or _subject_key(pair.subject) != subject:
            continue
        for outcome in pair.outcomes:
            if outcome.side != bet.side or not _line_eq(outcome.line, bet.line):
                continue
            american = outcome.american
            if american is None:
                american = _american_from_decimal(outcome.decimal)
            if american is None:
                continue
            found.append((pair.book, american, outcome.decimal))
    found.sort(key=lambda item: item[2], reverse=True)
    return [(book, american) for book, american, _decimal in found[:limit]]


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


def _confidence(edge: float) -> str:
    """Tiers sit above the 2.5% qualifying floor, so they still separate picks."""
    if edge + 1e-12 >= _HIGH_EDGE:
        return "High"
    if edge + 1e-12 >= _MEDIUM_EDGE:
        return "Medium"
    return "Low"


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
