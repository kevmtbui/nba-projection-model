"""Simulated player box scores from a slate's empirical distributions.

Each ``StatSummary.mean`` is the average of that stat across every draw in
``n_sims``. PRA uses the mean of the per-draw sum. Quantiles stay on the
same grid the simulator stored (0.25 and 0.75 are the interquartile range).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from src.features.schema import MatchupSlate, MatchupVector
from src.markets.schema import MarketKey, MarketPair
from src.simulation.schema import GameSimulation, PlayerStatDistribution, SlateSimulation, StatSummary

_SHARP_BOOKS = ("pinnacle", "bookmaker", "circa", "betcris")
_HEADERS = ("Player", "Minutes", "PTS", "REB", "AST", "3PM", "PRA")
_NUMERIC = {1, 2, 3, 4, 5, 6}


@dataclass(frozen=True)
class PlayerAverage:
    """One player's simulation averages and the points, rebounds, and assists IQR."""

    player_id: int
    team_id: int
    player_name: str
    minutes: float
    points: float
    rebounds: float
    assists: float
    fg3m: float
    pra: float
    points_p25: float
    points_p75: float
    rebounds_p25: float
    rebounds_p75: float
    assists_p25: float
    assists_p75: float


@dataclass(frozen=True)
class TeamBox:
    """One side, highest projected minutes first."""

    team_id: int | None
    label: str
    players: tuple[PlayerAverage, ...]


@dataclass(frozen=True)
class MarketLines:
    """Featured home spread and game total for one game, when a book posted them."""

    spread: float | None
    total: float | None
    home_name: str | None
    away_name: str | None


@dataclass(frozen=True)
class GameBox:
    """Both teams on one matchup, visitor listed before the home side."""

    game_id: str
    away: TeamBox
    home: TeamBox
    spread: float | None
    total: float | None


def player_average(player: PlayerStatDistribution) -> PlayerAverage:
    """Copy one player's means and the 25th and 75th percentiles."""
    return PlayerAverage(
        player_id=player.player_id,
        team_id=player.team_id,
        player_name=player.player_name,
        minutes=player.minutes.mean,
        points=player.points.mean,
        rebounds=player.rebounds.mean,
        assists=player.assists.mean,
        fg3m=player.fg3m.mean,
        pra=player.pra.mean,
        points_p25=_quantile(player.points, 0.25),
        points_p75=_quantile(player.points, 0.75),
        rebounds_p25=_quantile(player.rebounds, 0.25),
        rebounds_p75=_quantile(player.rebounds, 0.75),
        assists_p25=_quantile(player.assists, 0.25),
        assists_p75=_quantile(player.assists, 0.75),
    )


def market_lines(pairs: Sequence[MarketPair], game_id: str) -> MarketLines:
    """Pinnacle's spread and total when that book is in the snapshot, else the median line."""
    gid = game_id.strip().zfill(10)
    matched = [pair for pair in pairs if pair.game_id == gid]
    home_name = matched[0].home_team if matched else None
    away_name = matched[0].away_team if matched else None
    return MarketLines(
        spread=_preferred_line(matched, MarketKey.spreads),
        total=_preferred_line(matched, MarketKey.totals),
        home_name=home_name,
        away_name=away_name,
    )


def game_boxes(
    simulations: SlateSimulation,
    slate: MatchupSlate | None = None,
    pairs: Sequence[MarketPair] = (),
) -> list[GameBox]:
    """One box per simulated game, players sorted by minutes descending."""
    matchups = slate.games if slate is not None else {}
    boxes: list[GameBox] = []
    for game_id in sorted(simulations.games):
        game = simulations.games[game_id]
        matchup = matchups.get(game_id)
        lines = market_lines(pairs, game_id)
        boxes.append(_game_box(game, matchup, lines))
    return boxes


def format_player_box_scores(
    simulations: SlateSimulation | None,
    slate: MatchupSlate | None = None,
    pairs: Sequence[MarketPair] = (),
) -> str:
    """Aligned tables grouped by game, then by team. An empty slate is an empty string."""
    if simulations is None or not simulations.games:
        return ""
    blocks = [_render_game(box) for box in game_boxes(simulations, slate, pairs)]
    return "\n\n".join(blocks)


def _game_box(game: GameSimulation, matchup: MatchupVector | None, lines: MarketLines) -> GameBox:
    grouped: dict[int, list[PlayerAverage]] = {}
    for player in game.players:
        grouped.setdefault(player.team_id, []).append(player_average(player))
    for rows in grouped.values():
        rows.sort(key=_minutes_key)

    home_id = matchup.home_team_id if matchup is not None else None
    away_id = matchup.away_team_id if matchup is not None else None
    if home_id is None or away_id is None:
        home_id, away_id = _infer_sides(grouped, home_id, away_id)

    away = TeamBox(
        team_id=away_id,
        label=_team_label(lines.away_name, away_id),
        players=tuple(grouped.get(away_id, [])) if away_id is not None else (),
    )
    home = TeamBox(
        team_id=home_id,
        label=_team_label(lines.home_name, home_id),
        players=tuple(grouped.get(home_id, [])) if home_id is not None else (),
    )
    return GameBox(
        game_id=game.game_id,
        away=away,
        home=home,
        spread=lines.spread,
        total=lines.total,
    )


def _infer_sides(
    grouped: dict[int, list[PlayerAverage]],
    home_id: int | None,
    away_id: int | None,
) -> tuple[int | None, int | None]:
    """Keep a known side. A two-team roster with no matchup lists the lower team id as the visitor."""
    if home_id is not None and away_id is not None:
        return home_id, away_id
    remaining = [team_id for team_id in sorted(grouped) if team_id not in {home_id, away_id}]
    if away_id is None and remaining:
        away_id = remaining.pop(0)
    if home_id is None and remaining:
        home_id = remaining.pop(0)
    return home_id, away_id


def _minutes_key(player: PlayerAverage) -> tuple[float, str, int]:
    return (-player.minutes, player.player_name.casefold(), player.player_id)


def _team_label(name: str | None, team_id: int | None) -> str:
    if name:
        return name
    if team_id is None:
        return "Team"
    return f"Team {team_id}"


def _preferred_line(pairs: Sequence[MarketPair], market: MarketKey) -> float | None:
    chosen = [pair for pair in pairs if pair.market is market and pair.line is not None]
    if not chosen:
        return None
    for book in _SHARP_BOOKS:
        for pair in chosen:
            if pair.book == book:
                return float(pair.line)
    ordered = sorted(float(pair.line) for pair in chosen)
    return ordered[len(ordered) // 2]


def _render_game(box: GameBox) -> str:
    sections = [f"{box.game_id}  {box.away.label} @ {box.home.label}"]
    for team in (box.away, box.home):
        sections.append(f"{team.label}\n{_render_team(team)}")
    return "\n\n".join(sections)


def _render_team(team: TeamBox) -> str:
    rows = [
        [
            player.player_name,
            _num(player.minutes),
            _num(player.points),
            _num(player.rebounds),
            _num(player.assists),
            _num(player.fg3m),
            _num(player.pra),
        ]
        for player in team.players
    ]
    return _align(list(_HEADERS), rows)


def _align(headers: list[str], rows: list[list[str]]) -> str:
    widths = [len(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))

    def render(row: list[str]) -> str:
        cells = []
        for index, cell in enumerate(row):
            cells.append(cell.rjust(widths[index]) if index in _NUMERIC else cell.ljust(widths[index]))
        return "  ".join(cells)

    lines = [render(headers), render(["-" * width for width in widths])]
    lines.extend(render(row) for row in rows)
    return "\n".join(lines)


def _num(value: float) -> str:
    return f"{value:.1f}"


def _quantile(stat: StatSummary, probability: float) -> float:
    for grid, value in zip(stat.quantiles.q, stat.quantiles.value):
        if abs(grid - probability) < 1e-9:
            return value
    raise ValueError(f"quantile grid has no {probability}")
