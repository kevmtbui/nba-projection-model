"""Same-game haircut, then per-bet, per-side, per-game, and slate caps.

Draws settle every leg: maximize mean log wealth on the unscaled stake and
multiply by ``kelly_fraction``, so comoving legs share one fractional budget.
Otherwise a correlation scalar discounts the marginal stakes. Neither path
raises a stake. Dollar rounding, when requested, is last.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP

import numpy as np
from scipy.optimize import minimize

from src.markets.config import LINE_ATOL, STAT_BY_MARKET
from src.markets.ev import narrow_edges
from src.markets.schema import Edge, EdgeBook, MarketKey, Side
from src.simulation.engine import GameDraws
from src.sizing.config import FAMILY_RHO, PLAYER_CROSS_TEAM_RHO, PLAYER_SAME_RHO
from src.sizing.kelly import resolve_config, size_edge
from src.sizing.schema import (
    BetRecommendation,
    BetSlip,
    Exposure,
    GameExposure,
    SizingConfig,
)

_SIDE_MARKETS = {MarketKey.h2h, MarketKey.spreads}
_RIDGE = 1e-8
_RUIN = 1e-12


@dataclass
class _Ticket:
    edge: Edge
    stake_pct: float
    kelly_full: float
    kelly_fractional: float
    kelly_sharp: float
    correlation_scale: float = 1.0
    exposure: Exposure = Exposure.independent
    stake_amount: float | None = None


def size_book(
    book: EdgeBook,
    *,
    bankroll: float,
    config: SizingConfig | None = None,
    draws: GameDraws | Mapping[str, GameDraws] | None = None,
    teams: Mapping[str, tuple[str, str]] | None = None,
) -> BetSlip:
    """Keep the best price on each contract, size it, then enforce the caps.

    Each game keeps one total and one side (spread or moneyline) before the
    per-game count cap, so adjacent lines are not stacked.
    """
    sizing = resolve_config(bankroll, config)
    book = book.model_copy(update={"edges": _eligible_edges(book.edges, sizing.max_bets_per_game)})
    draw_map = _draw_map(draws)
    team_map = _team_map(teams)
    tickets = [_from_edge(edge, sizing) for edge in book.edges]
    for game_id, group in _group(tickets).items():
        _haircut_game(group, draw_map.get(game_id), team_map.get(game_id), sizing)
    _apply_caps(tickets, sizing)
    _round_and_peel(tickets, sizing)
    live = [ticket for ticket in tickets if _cash(ticket, sizing.bankroll) > 0.0 and ticket.stake_pct > 0.0]
    live.sort(key=_sort_key)
    return _slip(book, sizing, live)


def _eligible_edges(edges: Sequence[Edge], max_per_game: int | None) -> list[Edge]:
    """One total and one side per game, then the per-game count cap."""
    priced = narrow_edges(edges, max_per_game=None)
    collapsed = _collapse_main_markets(priced)
    if max_per_game is None:
        return collapsed
    return _cap_edges(collapsed, max_per_game)


def _collapse_main_markets(edges: Sequence[Edge]) -> list[Edge]:
    """Highest-EV total, and the single best spread or moneyline, per game."""
    grouped: dict[str, list[Edge]] = defaultdict(list)
    for edge in edges:
        grouped[edge.game_id].append(edge)
    kept: list[Edge] = []
    for group in grouped.values():
        totals = [edge for edge in group if edge.market is MarketKey.totals]
        sides = [edge for edge in group if edge.market in _SIDE_MARKETS]
        rest = [edge for edge in group if edge.market not in _SIDE_MARKETS and edge.market is not MarketKey.totals]
        kept.extend(rest)
        if totals:
            kept.append(max(totals, key=_market_rank))
        if sides:
            kept.append(max(sides, key=_market_rank))
    return kept


def _market_rank(edge: Edge) -> tuple[float, float, int, float]:
    favored = 1 if edge.side in {Side.home, Side.over} else 0
    line = 0.0 if edge.line is None else abs(float(edge.line))
    return (edge.ev, edge.decimal_odds, favored, -line)


def _cap_edges(edges: Sequence[Edge], limit: int) -> list[Edge]:
    grouped: dict[str, list[Edge]] = defaultdict(list)
    for edge in edges:
        grouped[edge.game_id].append(edge)
    kept: list[Edge] = []
    for group in grouped.values():
        ranked = sorted(group, key=lambda edge: (edge.ev, edge.decimal_odds), reverse=True)
        kept.extend(ranked[:limit])
    return kept


def _from_edge(edge: Edge, config: SizingConfig) -> _Ticket:
    sized = size_edge(edge, bankroll=config.bankroll, config=config)
    return _Ticket(
        edge=edge,
        stake_pct=sized.stake_pct,
        kelly_full=sized.kelly_full,
        kelly_fractional=sized.kelly_fractional,
        kelly_sharp=sized.kelly_sharp,
    )


def _haircut_game(
    tickets: Sequence[_Ticket],
    draws: GameDraws | None,
    teams: tuple[str, str] | None,
    config: SizingConfig,
) -> None:
    positive = [ticket for ticket in tickets if ticket.stake_pct > 0.0]
    if len(positive) < 2:
        return
    if draws is not None and _apply_monte_carlo(positive, draws, teams, config):
        return
    _apply_penalty(positive, draws)


def _apply_penalty(tickets: Sequence[_Ticket], draws: GameDraws | None) -> None:
    rho = _correlation_matrix(tickets, _player_teams(draws))
    variance = np.array([_variance(ticket.edge) for ticket in tickets], dtype=np.float64)
    stakes = np.array([ticket.stake_pct for ticket in tickets], dtype=np.float64)
    sigma = np.sqrt(variance)
    covariance = rho * np.outer(sigma, sigma)
    diagonal = float(np.sum(stakes * stakes * variance))
    quadratic = float(stakes @ covariance @ stakes)
    if not math.isfinite(quadratic) or quadratic <= diagonal:
        scale = 1.0
    else:
        scale = diagonal / quadratic
    for ticket in tickets:
        ticket.stake_pct *= scale
        ticket.correlation_scale = scale
        ticket.exposure = Exposure.penalty


def _apply_monte_carlo(
    tickets: Sequence[_Ticket],
    draws: GameDraws,
    teams: tuple[str, str] | None,
    config: SizingConfig,
) -> bool:
    columns: list[np.ndarray] = []
    for ticket in tickets:
        settled = _settle(ticket.edge, draws, teams)
        if settled is None:
            return False
        columns.append(settled)
    returns = np.column_stack(columns)
    if not np.all(np.isfinite(returns)):
        return False
    marginal = np.array([ticket.stake_pct for ticket in tickets], dtype=np.float64)
    upper = marginal / config.kelly_fraction
    total_cap = config.max_game_pct / config.kelly_fraction
    start = _feasible(upper.copy(), returns, upper, total_cap)
    solved = _maximize_log_wealth(returns, start, upper, total_cap)
    if solved is None:
        return False
    stakes = np.minimum(marginal, config.kelly_fraction * solved)
    for ticket, stake in zip(tickets, stakes):
        previous = ticket.stake_pct
        ticket.stake_pct = float(max(stake, 0.0))
        ticket.correlation_scale = 1.0 if previous <= 0.0 else min(1.0, ticket.stake_pct / previous)
        ticket.exposure = Exposure.monte_carlo
    return True


def _maximize_log_wealth(
    returns: np.ndarray,
    start: np.ndarray,
    upper: np.ndarray,
    total_cap: float,
) -> np.ndarray | None:
    n_bets = int(start.shape[0])
    bounds = [(0.0, float(limit)) for limit in upper]

    def objective(stake: np.ndarray) -> float:
        wealth = 1.0 + returns @ stake
        if np.any(wealth <= _RUIN) or not np.all(np.isfinite(wealth)):
            return 1e6
        return float(-np.mean(np.log(wealth)) + _RIDGE * np.dot(stake, stake))

    def gradient(stake: np.ndarray) -> np.ndarray:
        wealth = 1.0 + returns @ stake
        if np.any(wealth <= _RUIN) or not np.all(np.isfinite(wealth)):
            return np.zeros(n_bets, dtype=np.float64)
        slope = -(returns / wealth[:, None]).mean(axis=0)
        return slope + 2.0 * _RIDGE * stake

    result = minimize(
        objective,
        start,
        method="SLSQP",
        jac=gradient,
        bounds=bounds,
        constraints={
            "type": "ineq",
            "fun": lambda stake: float(total_cap - np.sum(stake)),
            "jac": lambda stake: -np.ones(n_bets, dtype=np.float64),
        },
        tol=1e-12,
        options={"ftol": 1e-12, "maxiter": 200, "disp": False},
    )
    if not result.success or not np.all(np.isfinite(result.x)):
        return None
    solved = np.clip(np.asarray(result.x, dtype=np.float64), 0.0, upper)
    if float(np.sum(solved)) > total_cap:
        solved *= total_cap / float(np.sum(solved))
    wealth = 1.0 + returns @ solved
    if np.any(wealth <= _RUIN) or not np.all(np.isfinite(wealth)):
        return None
    return solved


def _feasible(
    start: np.ndarray,
    returns: np.ndarray,
    upper: np.ndarray,
    total_cap: float,
) -> np.ndarray:
    stake = np.clip(start, 0.0, upper)
    if float(np.sum(stake)) > total_cap > 0.0:
        stake *= total_cap / float(np.sum(stake))
    for _ in range(40):
        wealth = 1.0 + returns @ stake
        if np.all(wealth > 1e-6):
            return stake
        stake *= 0.5
    return stake


def _apply_caps(tickets: Sequence[_Ticket], config: SizingConfig) -> None:
    for ticket in tickets:
        if ticket.stake_pct < config.min_bet_pct:
            ticket.stake_pct = 0.0
        else:
            ticket.stake_pct = min(ticket.stake_pct, config.max_bet_pct)
    for group in _side_groups(tickets):
        _scale_to(group, config.max_side_pct)
    for group in _group(tickets).values():
        _scale_to(group, config.max_game_pct)
    _scale_to(tickets, config.max_slate_pct)


def _scale_to(tickets: Sequence[_Ticket], cap: float) -> None:
    total = sum(ticket.stake_pct for ticket in tickets)
    if total <= cap or total <= 0.0:
        return
    factor = cap / total
    for ticket in tickets:
        ticket.stake_pct *= factor
    excess = sum(ticket.stake_pct for ticket in tickets) - cap
    if excess > 0.0:
        largest = max(tickets, key=lambda ticket: ticket.stake_pct)
        largest.stake_pct = max(0.0, largest.stake_pct - excess)


def _round_and_peel(tickets: Sequence[_Ticket], config: SizingConfig) -> None:
    if config.unit is None:
        return
    for ticket in tickets:
        raw = ticket.stake_pct * config.bankroll
        ticket.stake_amount = _round_unit(raw, config.unit)
        ticket.stake_pct = ticket.stake_amount / config.bankroll
    _peel(tickets, config)


def _peel(tickets: Sequence[_Ticket], config: SizingConfig) -> None:
    unit = config.unit
    if unit is None:
        return
    bankroll = config.bankroll
    bet_cap = config.max_bet_pct * bankroll
    game_cap = config.max_game_pct * bankroll
    slate_cap = config.max_slate_pct * bankroll
    for _ in range(int(bankroll / unit) + len(tickets) + 2):
        offender = _over_bet(tickets, bet_cap)
        if offender is None:
            offender = _over_group(_side_groups(tickets), config.max_side_pct * bankroll)
        if offender is None:
            offender = _over_group(_group(tickets).values(), game_cap)
        if offender is None and _amount_sum(tickets) > slate_cap + 1e-6:
            offender = _largest(tickets)
        if offender is None:
            return
        amount = offender.stake_amount or 0.0
        offender.stake_amount = max(0.0, amount - unit)
        offender.stake_pct = offender.stake_amount / bankroll
    for ticket in tickets:
        ticket.stake_amount = 0.0
        ticket.stake_pct = 0.0


def _slip(book: EdgeBook, config: SizingConfig, tickets: Sequence[_Ticket]) -> BetSlip:
    bets: list[BetRecommendation] = []
    grouped: dict[str, list[_Ticket]] = {}
    order: list[str] = []
    for ticket in tickets:
        amount = _cash(ticket, config.bankroll)
        if amount <= 0.0 or ticket.stake_pct <= 0.0:
            continue
        if amount + 1e-8 < max(config.min_stake_amount, config.min_bet_pct * config.bankroll):
            continue
        bets.append(_recommendation(ticket, config.bankroll, amount))
        grouped.setdefault(ticket.edge.game_id, []).append(ticket)
        if ticket.edge.game_id not in order:
            order.append(ticket.edge.game_id)
    games = [
        GameExposure(
            game_id=game_id,
            stake_pct=sum(ticket.stake_pct for ticket in grouped[game_id]),
            n_bets=len(grouped[game_id]),
            exposure=grouped[game_id][0].exposure,
        )
        for game_id in order
    ]
    return BetSlip(
        target_date=book.target_date,
        bankroll=config.bankroll,
        config=config,
        bets=bets,
        slate_stake_pct=sum(bet.stake_pct for bet in bets),
        slate_stake_amount=sum(bet.stake_amount for bet in bets),
        expected_profit=sum(bet.expected_profit for bet in bets),
        games=games,
    )


def _recommendation(ticket: _Ticket, bankroll: float, amount: float) -> BetRecommendation:
    return BetRecommendation(
        game_id=ticket.edge.game_id,
        book=ticket.edge.book,
        market=ticket.edge.market,
        side=ticket.edge.side,
        line=ticket.edge.line,
        subject=ticket.edge.subject,
        decimal_odds=ticket.edge.decimal_odds,
        stake_pct=ticket.stake_pct,
        stake_amount=amount,
        kelly_full=ticket.kelly_full,
        kelly_fractional=ticket.kelly_fractional,
        kelly_sharp=ticket.kelly_sharp,
        expected_profit=amount * ticket.edge.ev,
        ev=ticket.edge.ev,
        edge=ticket.edge.edge,
        p_fair=ticket.edge.p_fair,
        correlation_scale=ticket.correlation_scale,
    )


def _settle(
    edge: Edge,
    draws: GameDraws,
    teams: tuple[str, str] | None,
) -> np.ndarray | None:
    b = edge.decimal_odds - 1.0
    if b <= 0.0:
        return None
    if edge.market is MarketKey.h2h:
        margin = _margin(draws)
        if margin is None:
            return None
        if edge.side is Side.home:
            win = margin > 0.0
        elif edge.side is Side.away:
            win = margin < 0.0
        else:
            return None
        # A tie loses the moneyline. There is no push leg.
        return np.where(win, b, -1.0)
    if edge.line is None:
        return None
    if edge.market is MarketKey.spreads:
        margin = _margin(draws)
        if margin is None:
            return None
        if edge.side is Side.home:
            return _count_returns(margin, -edge.line, above=True, net_odds=b)
        if edge.side is Side.away:
            return _count_returns(margin, edge.line, above=False, net_odds=b)
        return None
    if edge.market is MarketKey.totals:
        total = _total(draws)
        if total is None:
            return None
        if edge.side is Side.over:
            return _count_returns(total, edge.line, above=True, net_odds=b)
        if edge.side is Side.under:
            return _count_returns(total, edge.line, above=False, net_odds=b)
        return None
    if edge.market is MarketKey.team_totals:
        sample = _team_points(edge, draws, teams)
        if sample is None or edge.side not in (Side.over, Side.under):
            return None
        return _count_returns(sample, edge.line, above=edge.side is Side.over, net_odds=b)
    stat_name = STAT_BY_MARKET.get(edge.market.value)
    if stat_name is None or edge.subject is None or edge.side not in (Side.over, Side.under):
        return None
    sample = _player_stat(draws, edge.subject, stat_name)
    if sample is None:
        return None
    return _count_returns(sample, edge.line, above=edge.side is Side.over, net_odds=b)


def _count_returns(sample: np.ndarray, line: float, *, above: bool, net_odds: float) -> np.ndarray:
    values = np.asarray(sample, dtype=np.float64).reshape(-1)
    returns = np.empty(values.shape[0], dtype=np.float64)
    if abs(line - round(line)) <= LINE_ATOL:
        level = round(line)
        push = np.abs(values - level) <= LINE_ATOL
        win = values > level + LINE_ATOL if above else values < level - LINE_ATOL
    else:
        push = np.zeros(values.shape[0], dtype=bool)
        cutoff = math.floor(line) + 1.0
        win = values >= cutoff - LINE_ATOL if above else values < cutoff - LINE_ATOL
    returns[win] = net_odds
    returns[push] = 0.0
    returns[~(win | push)] = -1.0
    return returns


def _margin(draws: GameDraws) -> np.ndarray | None:
    home = np.asarray(draws.scoring.home_pts, dtype=np.float64).reshape(-1)
    away = np.asarray(draws.scoring.away_pts, dtype=np.float64).reshape(-1)
    if home.shape != away.shape or home.shape[0] != draws.n_sims:
        return None
    return home - away


def _total(draws: GameDraws) -> np.ndarray | None:
    home = np.asarray(draws.scoring.home_pts, dtype=np.float64).reshape(-1)
    away = np.asarray(draws.scoring.away_pts, dtype=np.float64).reshape(-1)
    if home.shape != away.shape or home.shape[0] != draws.n_sims:
        return None
    return home + away


def _team_points(
    edge: Edge,
    draws: GameDraws,
    teams: tuple[str, str] | None,
) -> np.ndarray | None:
    if teams is None or edge.subject is None:
        return None
    home_name, away_name = teams
    subject = edge.subject.casefold()
    if subject == home_name.casefold():
        sample = draws.scoring.home_pts
    elif subject == away_name.casefold():
        sample = draws.scoring.away_pts
    else:
        return None
    values = np.asarray(sample, dtype=np.float64).reshape(-1)
    if values.shape[0] != draws.n_sims:
        return None
    return values


def _player_stat(draws: GameDraws, subject: str, stat_name: str) -> np.ndarray | None:
    folded = subject.casefold()
    index = next((i for i, name in enumerate(draws.player_names) if name.casefold() == folded), None)
    if index is None:
        return None
    values = np.asarray(getattr(draws.players, stat_name))
    if values.ndim == 1:
        sample = values
    elif values.ndim == 2 and index < values.shape[1]:
        sample = values[:, index]
    else:
        return None
    sample = np.asarray(sample, dtype=np.float64).reshape(-1)
    if sample.shape[0] != draws.n_sims:
        return None
    return sample


def _correlation_matrix(tickets: Sequence[_Ticket], player_teams: Mapping[str, int]) -> np.ndarray:
    n_bets = len(tickets)
    rho = np.eye(n_bets, dtype=np.float64)
    for i in range(n_bets):
        for j in range(i + 1, n_bets):
            paired = _pair_rho(tickets[i].edge, tickets[j].edge, player_teams)
            rho[i, j] = rho[j, i] = paired
    return rho


def _pair_rho(left: Edge, right: Edge, player_teams: Mapping[str, int]) -> float:
    if _same_contract(left, right) and left.side is not right.side:
        return -1.0
    magnitude = _magnitude(left, right, player_teams)
    if _aligned(left, right):
        return magnitude
    return -magnitude


def _magnitude(left: Edge, right: Edge, player_teams: Mapping[str, int]) -> float:
    left_family = _family(left)
    right_family = _family(right)
    if left_family == "player" and right_family == "player":
        left_name = (left.subject or "").casefold()
        right_name = (right.subject or "").casefold()
        if left_name and left_name == right_name:
            return PLAYER_SAME_RHO
        left_team = player_teams.get(left_name)
        right_team = player_teams.get(right_name)
        if left_team is not None and right_team is not None and left_team != right_team:
            return PLAYER_CROSS_TEAM_RHO
    key = tuple(sorted((left_family, right_family)))
    return FAMILY_RHO[key]


def _aligned(left: Edge, right: Edge) -> bool:
    left_side = _family(left) == "side"
    right_side = _family(right) == "side"
    if left_side and right_side:
        return left.side is right.side
    if left_side or right_side:
        side_edge = left if left_side else right
        points_edge = right if left_side else left
        return (side_edge.side is Side.home) == (points_edge.side is Side.over)
    return left.side is right.side


def _same_contract(left: Edge, right: Edge) -> bool:
    if left.market is not right.market:
        return False
    if (left.subject or "").casefold() != (right.subject or "").casefold():
        return False
    if left.line is None or right.line is None:
        return left.line is None and right.line is None
    return abs(left.line - right.line) <= LINE_ATOL


def _family(edge: Edge) -> str:
    if edge.market in _SIDE_MARKETS:
        return "side"
    if edge.market is MarketKey.totals:
        return "total"
    if edge.market is MarketKey.team_totals:
        return "team_total"
    return "player"


def _variance(edge: Edge) -> float:
    b = edge.decimal_odds - 1.0
    ev = edge.p_win * b - edge.p_loss
    second = edge.p_win * b * b + edge.p_loss
    return max(second - ev * ev, 0.0)


def _player_teams(draws: GameDraws | None) -> dict[str, int]:
    if draws is None:
        return {}
    team_ids = np.asarray(draws.players.team_id).reshape(-1)
    found: dict[str, int] = {}
    for index, name in enumerate(draws.player_names):
        if index >= team_ids.size:
            break
        found[name.casefold()] = int(team_ids[index])
    return found


def _group(tickets: Sequence[_Ticket]) -> dict[str, list[_Ticket]]:
    grouped: dict[str, list[_Ticket]] = defaultdict(list)
    for ticket in tickets:
        grouped[ticket.edge.game_id].append(ticket)
    return grouped


def _draw_map(draws: GameDraws | Mapping[str, GameDraws] | None) -> dict[str, GameDraws]:
    if draws is None:
        return {}
    if isinstance(draws, GameDraws):
        return {_game_key(draws.game_id): draws}
    mapped: dict[str, GameDraws] = {}
    for key, game in draws.items():
        mapped[_game_key(key) if str(key).strip() else _game_key(game.game_id)] = game
    return mapped


def _team_map(teams: Mapping[str, tuple[str, str]] | None) -> dict[str, tuple[str, str]]:
    if not teams:
        return {}
    return {_game_key(key): pair for key, pair in teams.items()}


def _game_key(value: str) -> str:
    cleaned = str(value).strip()
    if cleaned.isdigit():
        return cleaned.zfill(10)
    return cleaned


def _round_unit(amount: float, unit: float) -> float:
    if amount <= 0.0 or not math.isfinite(amount):
        return 0.0
    quantum = Decimal(str(unit))
    steps = (Decimal(str(amount)) / quantum).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    return float(steps * quantum)


def _cash(ticket: _Ticket, bankroll: float) -> float:
    if ticket.stake_amount is not None:
        return ticket.stake_amount
    return ticket.stake_pct * bankroll


def _amount_sum(tickets: Sequence[_Ticket]) -> float:
    return sum(ticket.stake_amount or 0.0 for ticket in tickets)


def _over_bet(tickets: Sequence[_Ticket], cap: float) -> _Ticket | None:
    offenders = [ticket for ticket in tickets if (ticket.stake_amount or 0.0) > cap + 1e-6]
    if not offenders:
        return None
    return _largest(offenders)


def _side_groups(tickets: Sequence[_Ticket]) -> list[list[_Ticket]]:
    """Spread and moneyline tickets grouped by the team they back."""
    grouped: dict[tuple[str, Side], list[_Ticket]] = defaultdict(list)
    for ticket in tickets:
        if ticket.edge.market in _SIDE_MARKETS:
            grouped[(ticket.edge.game_id, ticket.edge.side)].append(ticket)
    return list(grouped.values())


def _over_group(groups: Iterable[Sequence[_Ticket]], cap: float) -> _Ticket | None:
    worst: tuple[float, _Ticket] | None = None
    for group in groups:
        total = sum(ticket.stake_amount or 0.0 for ticket in group)
        if total > cap + 1e-6:
            candidate = _largest(group)
            excess = total - cap
            if worst is None or excess > worst[0]:
                worst = (excess, candidate)
    return None if worst is None else worst[1]


def _largest(tickets: Sequence[_Ticket]) -> _Ticket:
    return max(tickets, key=_amount_key)


def _amount_key(ticket: _Ticket) -> tuple[float, str, float, str, str, str]:
    return (
        ticket.stake_amount or 0.0,
        ticket.edge.game_id,
        -ticket.edge.ev,
        ticket.edge.book,
        ticket.edge.market.value,
        ticket.edge.side.value,
    )


def _sort_key(ticket: _Ticket) -> tuple[str, float, str, str, str, str, float]:
    return (
        ticket.edge.game_id,
        -ticket.edge.ev,
        ticket.edge.book,
        ticket.edge.market.value,
        ticket.edge.side.value,
        ticket.edge.subject or "",
        -1.0 if ticket.edge.line is None else ticket.edge.line,
    )
