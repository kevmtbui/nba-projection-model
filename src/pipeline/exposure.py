"""Keep a later run from restacking a selection the ledger already holds.

Open stake is summed by ``(game_id, market, side, subject)``. The posted line
is not part of that key, so ``Over 210.5`` and a later ``Over 211.5`` are the
same position. Featured ``h2h`` and ``totals`` use a blank subject, so those
slips still match. Distinct team-total or player subjects cannot collide. A
new ticket stakes only the positive Kelly delta, dust below ``min_bet_pct`` is
dropped, and the day's open stake plus the new tickets stay inside the slate
and game caps. Spread and moneyline stake on one team also shares a single
``max_side_pct`` cap, so a later run cannot stack one market on the other.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from src.markets.schema import MarketKey, Side
from src.pipeline.ledger import Ledger
from src.pipeline.schema import BetRecord, TicketStatus
from src.sizing.schema import BetRecommendation, BetSlip, Exposure, GameExposure

_OPEN = {TicketStatus.open, TicketStatus.closed}
_SIDE_MARKETS = {MarketKey.h2h, MarketKey.spreads}


def apply_open_exposure(
    slip: BetSlip,
    *,
    ledger: Path | None = None,
    records: Sequence[BetRecord] | None = None,
) -> BetSlip:
    """Replace each ticket with the unused Kelly delta against open ledger stake."""
    if slip.target_date is None:
        return slip
    rows = list(records) if records is not None else Ledger(ledger).records(slip.target_date)
    open_rows = [row for row in rows if row.status in _OPEN and row.result is None]
    if not open_rows:
        return slip
    by_selection: dict[tuple[str, MarketKey, Side, str], float] = defaultdict(float)
    by_game: dict[str, float] = defaultdict(float)
    by_side: dict[tuple[str, Side], float] = defaultdict(float)
    open_total = 0.0
    for row in open_rows:
        by_selection[_selection(row.game_id, row.market, row.side, row.subject)] += row.stake_amount
        by_game[row.game_id] += row.stake_amount
        open_total += row.stake_amount
        if row.market in _SIDE_MARKETS:
            by_side[(_game_key(row.game_id), row.side)] += row.stake_amount
    bankroll = slip.bankroll
    min_stake = max(slip.config.min_stake_amount, slip.config.min_bet_pct * bankroll)
    side_cap = slip.config.max_side_pct * bankroll
    game_cap = slip.config.max_game_pct * bankroll
    slate_room = max(0.0, slip.config.max_slate_pct * bankroll - open_total)
    kept: list[BetRecommendation] = []
    for bet in slip.bets:
        existing = by_selection[_selection(bet.game_id, bet.market, bet.side, bet.subject)]
        delta = bet.stake_amount - existing
        game_room = max(0.0, game_cap - by_game[bet.game_id])
        stake = min(delta, game_room, bet.stake_amount)
        side = (_game_key(bet.game_id), bet.side)
        if bet.market in _SIDE_MARKETS:
            stake = min(stake, max(0.0, side_cap - by_side[side]))
        if not _clears_floor(stake, min_stake):
            continue
        if bet.market in _SIDE_MARKETS:
            by_side[side] += stake
        kept.append(_resize(bet, stake, bankroll))
        by_game[bet.game_id] += stake
    kept = _fit_slate(kept, slate_room, bankroll, min_stake)
    return _rebuild(slip, kept)


def _selection(
    game_id: str,
    market: MarketKey,
    side: Side,
    subject: str | None,
) -> tuple[str, MarketKey, Side, str]:
    return (_game_key(game_id), market, side, _subject_key(subject))


def _game_key(game_id: str) -> str:
    cleaned = game_id.strip()
    return cleaned.zfill(10) if cleaned.isdigit() else cleaned


def _subject_key(subject: str | None) -> str:
    if subject is None:
        return ""
    return subject.strip().casefold()


def _clears_floor(stake: float, min_stake: float) -> bool:
    return stake > 1e-8 and stake + 1e-8 >= min_stake


def _resize(bet: BetRecommendation, stake_amount: float, bankroll: float) -> BetRecommendation:
    stake_pct = stake_amount / bankroll
    return bet.model_copy(
        update={
            "stake_amount": stake_amount,
            "stake_pct": stake_pct,
            "expected_profit": stake_amount * bet.ev,
        }
    )


def _fit_slate(
    bets: list[BetRecommendation],
    room: float,
    bankroll: float,
    min_stake: float,
) -> list[BetRecommendation]:
    total = sum(bet.stake_amount for bet in bets)
    if total <= room + 1e-8:
        return bets
    if room <= 1e-8 or total <= 0.0:
        return []
    scale = room / total
    fitted: list[BetRecommendation] = []
    for bet in bets:
        stake = bet.stake_amount * scale
        if not _clears_floor(stake, min_stake):
            continue
        fitted.append(_resize(bet, stake, bankroll))
    return fitted


def _rebuild(slip: BetSlip, bets: list[BetRecommendation]) -> BetSlip:
    previous = {game.game_id: game.exposure for game in slip.games}
    grouped: dict[str, list[BetRecommendation]] = {}
    order: list[str] = []
    for bet in bets:
        grouped.setdefault(bet.game_id, []).append(bet)
        if bet.game_id not in order:
            order.append(bet.game_id)
    games = [
        GameExposure(
            game_id=game_id,
            stake_pct=sum(bet.stake_pct for bet in grouped[game_id]),
            n_bets=len(grouped[game_id]),
            exposure=previous.get(game_id, Exposure.independent),
        )
        for game_id in order
    ]
    return slip.model_copy(
        update={
            "bets": bets,
            "games": games,
            "slate_stake_pct": sum(bet.stake_pct for bet in bets),
            "slate_stake_amount": sum(bet.stake_amount for bet in bets),
            "expected_profit": sum(bet.expected_profit for bet in bets),
        }
    )
