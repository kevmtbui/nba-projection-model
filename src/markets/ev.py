"""Model win, push, and loss against a two-way price.

``EV = p_win * (decimal_odds - 1) - p_loss``.
``edge = p_win / (1 - p_push) - p_fair``.
Consensus is fit on every book. ``books`` only chooses which offers are returned.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np

from src.markets.config import (
    AGGREGATION,
    AWAY_H2H_MAX_DECIMAL_ODDS,
    AWAY_H2H_MIN_EDGE,
    DEVIG_METHOD,
    FLOOR_EXEMPT_MARKETS,
    LINE_ATOL,
    LOGIT_DAMP_SPAN,
    MARKET_BLEND,
    MIN_EDGE,
    MIN_EV,
    PRETIP_BUFFER_MINUTES,
    SHARP_WEIGHTS,
    STAT_BY_MARKET,
)
from src.markets.devig import DevigError, consensus, devig
from src.markets.schema import (
    Aggregation,
    BookOutcome,
    DevigMethod,
    FairBook,
    Edge,
    EdgeBook,
    MarketKey,
    MarketPair,
    OutcomeProbability,
    ProbabilitySource,
    Side,
)
from src.simulation.engine import GameDraws
from src.simulation.schema import (
    GameSimulation,
    MarginDistribution,
    PlayerStatDistribution,
    QuantileSet,
    SlateSimulation,
    StatSummary,
    TeamTotalDistribution,
    TotalDistribution,
)

_SLATE_TZ = ZoneInfo("America/New_York")

_PLAYER_MARKETS = {
    MarketKey.player_points,
    MarketKey.player_rebounds,
    MarketKey.player_assists,
    MarketKey.player_threes,
    MarketKey.player_points_rebounds_assists,
}


def outcome_probabilities(
    simulation: GameSimulation,
    pair: MarketPair,
    outcome: BookOutcome,
    *,
    draws: GameDraws | None = None,
) -> OutcomeProbability | None:
    """Win, push, and loss for one offered side. ``None`` is unpriced."""
    market = outcome.market
    side = outcome.side
    if market is MarketKey.h2h:
        return _moneyline(simulation.margin, side)
    if outcome.line is None:
        return None
    if market is MarketKey.spreads:
        return _spread(simulation.margin, side, outcome.line)
    if market is MarketKey.totals:
        return _count_line(
            _over_tail(simulation.total),
            outcome.line,
            above=side is Side.over,
            source=ProbabilitySource.over_curve,
        )
    if market is MarketKey.team_totals:
        team = _team_total(simulation, pair, outcome)
        if team is None:
            return None
        return _count_line(
            _pmf_tail_of(team.points, team.pmf),
            outcome.line,
            above=side is Side.over,
            source=ProbabilitySource.pmf,
        )
    if market in _PLAYER_MARKETS:
        return _player(simulation, pair, outcome, draws)
    return None


def expected_value(p_win: float, p_loss: float, decimal_odds: float) -> float:
    """Stake-fraction EV. A push returns the stake and drops out of the sum."""
    return p_win * (decimal_odds - 1.0) - p_loss


def blend_toward_market(
    p_win: float,
    p_push: float,
    p_loss: float,
    p_fair: float,
    blend: float,
) -> tuple[float, float, float]:
    """Shrink model log-odds toward the sharp fair price, then invert.

    ``blend`` is the base weight on ``logit(p_fair)``. ``0`` returns the
    simulation probabilities. The model keeps ``1 - blend`` of its own
    log-odds, and a large ``|logit(p_model) - logit(p_fair)|`` damps that
    share further. A +290 underdog (``p_fair`` 0.256) the sim prices at
    0.468 lands near 0.29. The push rate stays put.
    """
    fair_weight = min(max(float(blend), 0.0), 1.0)
    if fair_weight <= 0.0 or p_push >= 1.0:
        return p_win, p_push, p_loss
    conditional = p_win / (1.0 - p_push)
    model_logit = _logit(conditional)
    fair_logit = _logit(p_fair)
    gap = abs(model_logit - fair_logit)
    span = LOGIT_DAMP_SPAN if LOGIT_DAMP_SPAN > 0.0 else 1.0
    model_weight = (1.0 - fair_weight) / (1.0 + (gap / span) ** 2)
    shrunk = _sigmoid(model_weight * model_logit + (1.0 - model_weight) * fair_logit)
    shrunk = min(max(shrunk, 0.0), 1.0)
    live = 1.0 - p_push
    return shrunk * live, p_push, (1.0 - shrunk) * live


def _logit(probability: float) -> float:
    """``log(p / (1 - p))`` with both tails clipped off 0 and 1."""
    clipped = min(max(float(probability), 1e-6), 1.0 - 1e-6)
    return math.log(clipped / (1.0 - clipped))


def _sigmoid(value: float) -> float:
    """Inverse of :func:`_logit`."""
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    exp = math.exp(value)
    return exp / (1.0 + exp)


def model_edge(p_win: float, p_push: float, p_fair: float) -> float | None:
    """No-push win probability minus the consensus fair price."""
    if p_push >= 1.0:
        return None
    edge = p_win / (1.0 - p_push) - p_fair
    if not math.isfinite(edge):
        return None
    return edge


def filter_edges(
    simulations: GameSimulation | SlateSimulation | Mapping[str, GameSimulation],
    pairs: Sequence[MarketPair],
    *,
    draws: GameDraws | Mapping[str, GameDraws] | None = None,
    method: DevigMethod | str = DEVIG_METHOD,
    aggregation: Aggregation | str = AGGREGATION,
    weights: Mapping[str, float] | None = None,
    threshold: float | None = None,
    min_edge: float | None = None,
    books: Collection[str] | None = None,
    target_date: date | None = None,
    market_blend: float = MARKET_BLEND,
    now: datetime | None = None,
    pretip_buffer_minutes: float = PRETIP_BUFFER_MINUTES,
    away_h2h_min_edge: float = AWAY_H2H_MIN_EDGE,
    away_h2h_max_decimal_odds: float = AWAY_H2H_MAX_DECIMAL_ODDS,
) -> EdgeBook:
    """Keep offers with ``ev >= threshold`` and ``edge >= min_edge``.

    Left as ``None``, the floors are ``MIN_EV`` and ``MIN_EDGE``, and zero for
    ``FLOOR_EXEMPT_MARKETS``. A passed value applies to every market. A
    non-positive EV is dropped whatever the floors are.

    Sharp books set ``p_fair``. A pair none of them quoted is de-vigged from
    the books that did, so a retail-only market is not dropped. ``books``
    limits the offers that are returned, so an offshore sharp price can set
    ``p_fair`` without being emitted. ``market_blend`` shrinks the model
    win probability toward that fair price before EV is computed.

    Away moneylines also need ``edge >= away_h2h_min_edge`` and
    ``decimal_odds <= away_h2h_max_decimal_odds``. When ``now`` is set, a pair whose
    ``commence_time`` is at or before ``now + pretip_buffer_minutes`` is
    dropped, including games already in progress. A missing tip time is
    rejected while that cutoff clock is active.
    """
    chosen = DevigMethod(method)
    sims, slate_date = _simulations(simulations)
    if target_date is None:
        target_date = slate_date
    draw_map = _draws(draws)
    allowed = None if books is None else {book.casefold() for book in books}
    edges: list[Edge] = []
    groups: dict[tuple[str, MarketKey, float | None, str | None], list[MarketPair]] = {}
    cutoff = None if now is None else _aware_utc(now) + timedelta(minutes=float(pretip_buffer_minutes))
    for pair in pairs:
        if cutoff is not None and not _quoted_before_cutoff(pair, cutoff):
            continue
        groups.setdefault(_market_key(pair), []).append(pair)
    for grouped in groups.values():
        edges.extend(
            _price_group(
                grouped,
                sims,
                draw_map,
                chosen,
                aggregation,
                weights,
                threshold,
                min_edge,
                allowed,
                market_blend,
                away_h2h_min_edge,
                away_h2h_max_decimal_odds,
            )
        )
    # The book only promises positive EV: exempt markets sit under ``MIN_EV``.
    return EdgeBook(target_date=target_date, edges=edges, threshold=0.0, method=chosen)


def narrow_edges(
    edges: Sequence[Edge],
    *,
    max_per_game: int | None = 2,
) -> list[Edge]:
    """One price per contract, then the bets that belong on the card.

    Identical ``(game_id, market, side, line, subject)`` offers keep the best
    decimal odds. A team that is priced on both the moneyline and the spread
    keeps the higher-EV market. ``max_per_game`` then keeps that many bets,
    highest EV first. ``None`` leaves every remaining contract.
    """
    priced = _best_price(list(edges))
    chosen = _prefer_side_market(priced)
    if max_per_game is None:
        return chosen
    return _cap_per_game(chosen, max_per_game)


def _best_price(edges: Sequence[Edge]) -> list[Edge]:
    best: dict[tuple[str, MarketKey, Side, float | None, str | None], Edge] = {}
    for edge in edges:
        key = _contract(edge)
        current = best.get(key)
        if current is None or _better_price(edge, current):
            best[key] = edge
    return list(best.values())


def _contract(
    edge: Edge,
) -> tuple[str, MarketKey, Side, float | None, str | None]:
    line = None if edge.line is None else round(float(edge.line), 6)
    subject = None if edge.subject is None else edge.subject.casefold()
    return (edge.game_id, edge.market, edge.side, line, subject)


def _better_price(candidate: Edge, incumbent: Edge) -> bool:
    if candidate.decimal_odds > incumbent.decimal_odds + 1e-9:
        return True
    if incumbent.decimal_odds > candidate.decimal_odds + 1e-9:
        return False
    if candidate.ev > incumbent.ev + 1e-12:
        return True
    if incumbent.ev > candidate.ev + 1e-12:
        return False
    return candidate.book.casefold() < incumbent.book.casefold()


def _prefer_side_market(edges: Sequence[Edge]) -> list[Edge]:
    """Drop the moneyline when the spread is the better bet on that team.

    Alternate spread lines stay. A side quoted on only one of the two markets
    is unchanged.
    """
    sides: dict[tuple[str, Side], list[Edge]] = {}
    rest: list[Edge] = []
    for edge in edges:
        if edge.market in {MarketKey.h2h, MarketKey.spreads}:
            sides.setdefault((edge.game_id, edge.side), []).append(edge)
        else:
            rest.append(edge)
    kept = list(rest)
    for group in sides.values():
        moneylines = [edge for edge in group if edge.market is MarketKey.h2h]
        spreads = [edge for edge in group if edge.market is MarketKey.spreads]
        if not moneylines or not spreads:
            kept.extend(group)
            continue
        best_money = max(moneylines, key=lambda edge: (edge.ev, edge.decimal_odds))
        best_spread = max(spreads, key=lambda edge: (edge.ev, edge.decimal_odds))
        if (best_spread.ev, best_spread.decimal_odds) >= (best_money.ev, best_money.decimal_odds):
            kept.extend(spreads)
        else:
            kept.append(best_money)
    return kept


def _cap_per_game(edges: Sequence[Edge], limit: int) -> list[Edge]:
    grouped: dict[str, list[Edge]] = {}
    for edge in edges:
        grouped.setdefault(edge.game_id, []).append(edge)
    kept: list[Edge] = []
    for group in grouped.values():
        ranked = sorted(group, key=lambda edge: (edge.ev, edge.decimal_odds), reverse=True)
        kept.extend(ranked[:limit])
    return kept


def _price_group(
    grouped: list[MarketPair],
    sims: dict[str, GameSimulation],
    draw_map: dict[str, GameDraws],
    method: DevigMethod,
    aggregation: Aggregation | str,
    weights: Mapping[str, float] | None,
    threshold: float | None,
    min_edge: float | None,
    allowed: set[str] | None,
    market_blend: float,
    away_h2h_min_edge: float,
    away_h2h_max_decimal_odds: float,
) -> list[Edge]:
    unique: dict[str, MarketPair] = {}
    for pair in grouped:
        unique.setdefault(pair.book, pair)
    ordered = list(unique.values())
    game_id = next((pair.game_id for pair in ordered if pair.game_id), None)
    simulation = sims.get(game_id) if game_id is not None else None
    if simulation is None or game_id is None:
        return []
    fair_books = []
    for pair in ordered:
        try:
            fair_books.append(devig([outcome.p_raw for outcome in pair.outcomes], method, book=pair.book))
        except DevigError:
            continue
    if not fair_books:
        return []
    try:
        fair = consensus(
            fair_books,
            aggregation=aggregation,
            weights=_consensus_weights(fair_books, weights),
        )
    except DevigError:
        return []
    game_draws = draw_map.get(game_id)
    edges: list[Edge] = []
    for pair in ordered:
        if allowed is not None and pair.book.casefold() not in allowed:
            continue
        for index, outcome in enumerate(pair.outcomes):
            if index >= len(fair.p_fair):
                continue
            priced = outcome_probabilities(simulation, pair, outcome, draws=game_draws)
            if priced is None:
                continue
            p_win, p_push, p_loss = blend_toward_market(
                priced.p_win,
                priced.p_push,
                priced.p_loss,
                fair.p_fair[index],
                market_blend,
            )
            edge = model_edge(p_win, p_push, fair.p_fair[index])
            ev = expected_value(p_win, p_loss, outcome.decimal)
            if edge is None or not math.isfinite(ev):
                continue
            exempt = outcome.market.value in FLOOR_EXEMPT_MARKETS
            ev_floor = threshold if threshold is not None else (0.0 if exempt else MIN_EV)
            edge_floor = min_edge if min_edge is not None else (None if exempt else MIN_EDGE)
            if ev <= 0.0 or ev + 1e-12 < ev_floor:
                continue
            if edge_floor is not None and edge + 1e-12 < edge_floor:
                continue
            if not _away_h2h_clears(
                outcome.market,
                outcome.side,
                edge,
                outcome.decimal,
                away_h2h_min_edge,
                away_h2h_max_decimal_odds,
            ):
                continue
            edges.append(
                Edge(
                    game_id=game_id,
                    book=pair.book,
                    market=outcome.market,
                    side=outcome.side,
                    line=outcome.line,
                    subject=pair.subject,
                    decimal_odds=outcome.decimal,
                    p_raw=outcome.p_raw,
                    p_fair=fair.p_fair[index],
                    p_win=p_win,
                    p_push=p_push,
                    p_loss=p_loss,
                    ev=ev,
                    edge=edge,
                    method=method,
                    source=priced.source,
                )
            )
    return edges


def _consensus_weights(
    fair_books: Sequence[FairBook],
    weights: Mapping[str, float] | None,
) -> Mapping[str, float] | None:
    """Sharp weights when one of those books quoted the pair.

    A pair that only has retail books (DraftKings, FanDuel, BetMGM, BetRivers)
    is de-vigged from those books at equal weight. The market is not dropped.
    """
    active = SHARP_WEIGHTS if weights is None else weights
    if any(float(active.get(book.book, 0.0)) > 0.0 for book in fair_books):
        return weights
    return {book.book: 1.0 for book in fair_books}


def _away_h2h_clears(
    market: MarketKey,
    side: Side,
    edge: float,
    decimal_odds: float,
    min_edge: float,
    max_decimal_odds: float,
) -> bool:
    """Home moneylines and every non-h2h market skip the away-dog floors."""
    if market is not MarketKey.h2h or side is not Side.away:
        return True
    if decimal_odds > max_decimal_odds + 1e-12:
        return False
    return edge + 1e-12 >= min_edge


def _quoted_before_cutoff(pair: MarketPair, cutoff: datetime) -> bool:
    """True when tip is still after the pre-tip cutoff.

    A pair with no ``commence_time`` is rejected. A live board that omitted
    the clock cannot prove the game is still pre-tip.
    """
    commence = pair.commence_time
    if commence is None:
        return False
    return _commence_utc(commence) > cutoff


def _commence_utc(value: datetime) -> datetime:
    """Odds tip times are UTC when aware. A naive stamp is Eastern slate time."""
    if value.tzinfo is None or value.utcoffset() is None:
        value = value.replace(tzinfo=_SLATE_TZ)
    return value.astimezone(timezone.utc)


def _aware_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _moneyline(margin: MarginDistribution, side: Side) -> OutcomeProbability:
    # A tie is not a moneyline win. The NBA price has no push leg.
    if side is Side.home:
        p_win = margin.home_win_prob
    elif side is Side.away:
        p_win = margin.away_win_prob
    else:
        raise ValueError("moneyline side must be home or away")
    return _probability(p_win, 0.0, ProbabilitySource.pmf)


def _spread(margin: MarginDistribution, side: Side, line: float) -> OutcomeProbability:
    # Home line L covers when margin + L > 0 and pushes when margin + L == 0.
    tail = _pmf_tail_of(margin.margin_points, margin.margin_pmf)
    if side is Side.home:
        return _count_line(tail, -line, above=True, source=ProbabilitySource.pmf)
    if side is Side.away:
        return _count_line(tail, line, above=False, source=ProbabilitySource.pmf)
    raise ValueError("spread side must be home or away")


def _count_line(tail, line: float, *, above: bool, source: ProbabilitySource) -> OutcomeProbability:
    # ``tail(k)`` is P(X >= k). A half-point x.5 resolves at floor(x) + 1.
    if _integer(line):
        level = int(round(line))
        at_or_above = tail(level)
        strictly_above = tail(level + 1)
        p_push = max(0.0, at_or_above - strictly_above)
        p_win = strictly_above if above else 1.0 - at_or_above
        return _probability(p_win, p_push, source)
    cover = tail(math.floor(line) + 1)
    return _probability(cover if above else 1.0 - cover, 0.0, source)


def _player(
    simulation: GameSimulation,
    pair: MarketPair,
    outcome: BookOutcome,
    draws: GameDraws | None,
) -> OutcomeProbability | None:
    if pair.subject is None or outcome.line is None:
        return None
    player = _find_player(simulation, pair.subject)
    if player is None:
        return None
    stat_name = STAT_BY_MARKET[outcome.market.value]
    if draws is not None:
        sample = _player_sample(draws, player, stat_name)
        if sample is None:
            return None
        priced = _from_sample(sample, outcome.line)
        if priced is None:
            return None
    elif _integer(outcome.line):
        # The quantile grid does not identify the atom at an integer line.
        return None
    else:
        summary: StatSummary = getattr(player, stat_name)
        priced = _from_quantiles(summary.quantiles, outcome.line)
    if outcome.side is Side.under:
        return _flip(priced)
    if outcome.side is Side.over:
        return priced
    return None


def _flip(priced: OutcomeProbability) -> OutcomeProbability:
    return OutcomeProbability(
        p_win=priced.p_loss,
        p_push=priced.p_push,
        p_loss=priced.p_win,
        source=priced.source,
        extrapolated=priced.extrapolated,
    )


def _from_sample(sample: np.ndarray, line: float) -> OutcomeProbability | None:
    values = np.asarray(sample, dtype=np.float64).ravel()
    count = int(values.size)
    if count == 0:
        return None
    if np.all(np.abs(values - np.rint(values)) <= 1e-6):
        values = np.rint(values)
    if _integer(line):
        level = round(line)
        p_win = float(np.count_nonzero(values > level) / count)
        p_push = float(np.count_nonzero(values == level) / count)
        return _probability(p_win, p_push, ProbabilitySource.draws)
    cutoff = math.floor(line) + 1
    p_win = float(np.count_nonzero(values >= cutoff) / count)
    return _probability(p_win, 0.0, ProbabilitySource.draws)


def _from_quantiles(quantiles: QuantileSet, line: float) -> OutcomeProbability:
    # Over x.5 wins on stat >= floor(x) + 1, so the price is 1 - F(floor(x)).
    level = math.floor(line)
    cdf, extrapolated = _quantile_cdf(quantiles, float(level))
    return _probability(1.0 - cdf, 0.0, ProbabilitySource.quantiles, extrapolated=extrapolated)


def _quantile_cdf(quantiles: QuantileSet, point: float) -> tuple[float, bool]:
    probabilities = quantiles.q
    values = quantiles.value
    if not values:
        return 0.0, True
    if point < values[0]:
        return probabilities[0], True
    if point > values[-1]:
        return probabilities[-1], True
    right = 0
    for index, value in enumerate(values):
        if value <= point:
            right = index
    if values[right] == point or right == len(values) - 1:
        return probabilities[right], False
    span = values[right + 1] - values[right]
    if span <= 0.0:
        return probabilities[right + 1], False
    weight = (point - values[right]) / span
    return probabilities[right] + weight * (probabilities[right + 1] - probabilities[right]), False


def _player_sample(draws: GameDraws, player: PlayerStatDistribution, stat_name: str) -> np.ndarray | None:
    ids = np.asarray(draws.players.player_id)
    matches = np.flatnonzero(ids == player.player_id)
    if matches.size != 1:
        return None
    values = np.asarray(getattr(draws.players, stat_name))
    if values.ndim == 1:
        return values
    return values[:, int(matches[0])]


def _find_player(simulation: GameSimulation, name: str) -> PlayerStatDistribution | None:
    folded = name.casefold()
    for player in simulation.players:
        if player.player_name.casefold() == folded:
            return player
    return None


def _team_total(
    simulation: GameSimulation,
    pair: MarketPair,
    outcome: BookOutcome,
) -> TeamTotalDistribution | None:
    subject = (outcome.description or pair.subject or "").casefold()
    if subject == pair.home_team.casefold():
        return simulation.home_total
    if subject == pair.away_team.casefold():
        return simulation.away_total
    return None


def _over_tail(total: TotalDistribution):
    points = total.total_points
    curve = total.over_prob

    def tail(level: int) -> float:
        if not points or level > points[-1]:
            return 0.0
        if level < points[0]:
            return 1.0
        for point, probability in zip(points, curve):
            if point >= level:
                return float(probability)
        return 0.0

    return tail


def _pmf_tail_of(points: list[int], pmf: list[float]):
    def tail(level: int) -> float:
        if not points or level > points[-1]:
            return 0.0
        if level <= points[0]:
            return float(sum(pmf))
        return float(sum(mass for point, mass in zip(points, pmf) if point >= level))

    return tail


def _probability(
    p_win: float,
    p_push: float,
    source: ProbabilitySource,
    *,
    extrapolated: bool = False,
) -> OutcomeProbability:
    p_win = min(max(float(p_win), 0.0), 1.0)
    p_push = min(max(float(p_push), 0.0), 1.0)
    if p_win + p_push > 1.0:
        scale = p_win + p_push
        p_win /= scale
        p_push /= scale
    p_loss = 1.0 - p_win - p_push
    return OutcomeProbability(
        p_win=p_win,
        p_push=p_push,
        p_loss=p_loss,
        source=source,
        extrapolated=extrapolated,
    )


def _integer(line: float) -> bool:
    return abs(line - round(line)) <= LINE_ATOL


def _market_key(pair: MarketPair) -> tuple[str, MarketKey, float | None, str | None]:
    anchor = pair.game_id or pair.event_id
    line = None if pair.line is None else round(float(pair.line), 6)
    subject = None if pair.subject is None else pair.subject.casefold()
    return (anchor, pair.market, line, subject)


def _simulations(
    simulations: GameSimulation | SlateSimulation | Mapping[str, GameSimulation],
) -> tuple[dict[str, GameSimulation], date | None]:
    if isinstance(simulations, GameSimulation):
        return {_game_key(simulations.game_id): simulations}, None
    if isinstance(simulations, SlateSimulation):
        return {_game_key(key): game for key, game in simulations.games.items()}, simulations.target_date
    return {_game_key(key): game for key, game in simulations.items()}, None


def _draws(draws: GameDraws | Mapping[str, GameDraws] | None) -> dict[str, GameDraws]:
    if draws is None:
        return {}
    if isinstance(draws, GameDraws):
        return {_game_key(draws.game_id): draws}
    mapped: dict[str, GameDraws] = {}
    for key, game in draws.items():
        mapped[_game_key(key) if key else _game_key(game.game_id)] = game
    return mapped


def _game_key(value: str) -> str:
    cleaned = value.strip()
    if cleaned.isdigit():
        return cleaned.zfill(10)
    return cleaned
