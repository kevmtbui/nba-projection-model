"""Simulated player box scores from a slate's empirical distributions.

Each ``StatSummary.mean`` is the average of that stat across every draw in
``n_sims``. PRA uses the mean of the per-draw sum. Quantiles stay on the
same grid the simulator stored (0.25 and 0.75 are the interquartile range).
Printed 3PM is that simulated make total. It is not a fraction of points:
the simulator shares the team three pool by minutes times ``fg3m_per_min``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from src.features.schema import MatchupSlate, MatchupVector
from src.markets.schema import MarketKey, MarketPair
from src.simulation.players import three_make_weight
from src.simulation.schema import GameSimulation, PlayerStatDistribution, SlateSimulation, StatSummary

_SHARP_BOOKS = ("pinnacle", "bookmaker", "circa", "betcris")

# Printed and posted lines keep the top of the rotation. Bench minutes under
# this floor, and anyone past the first four, stay in the simulation only.
DISPLAY_LIMIT = 4
DISPLAY_MINUTES = 20.0


@dataclass(frozen=True)
class PlayerAverage:
    """One player's simulation averages and the 25th–75th percentile band.

    ``pts_p25`` through ``threes_p75`` are the stored Monte Carlo percentiles.
    The ``points_p25`` names are the same numbers, kept for the box-score line.
    A missing percentile stays ``None`` so a legacy record still prints.
    """

    player_id: int
    team_id: int
    player_name: str
    minutes: float
    points: float
    rebounds: float
    assists: float
    fg3m: float
    pra: float
    pts_p25: float | None = None
    pts_p75: float | None = None
    reb_p25: float | None = None
    reb_p75: float | None = None
    ast_p25: float | None = None
    ast_p75: float | None = None
    pra_p25: float | None = None
    pra_p75: float | None = None
    threes_p25: float | None = None
    threes_p75: float | None = None

    @property
    def points_p25(self) -> float | None:
        return self.pts_p25

    @property
    def points_p75(self) -> float | None:
        return self.pts_p75

    @property
    def rebounds_p25(self) -> float | None:
        return self.reb_p25

    @property
    def rebounds_p75(self) -> float | None:
        return self.reb_p75

    @property
    def assists_p25(self) -> float | None:
        return self.ast_p25

    @property
    def assists_p75(self) -> float | None:
        return self.ast_p75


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


def projected_threes(minutes: float, fg3m_per_min: float) -> float:
    """Expected threes from minutes and make rate, before the team pool.

    A player with ``fg3m_per_min == 0`` projects 0 threes at any point total.
    """
    return float(three_make_weight(minutes, fg3m_per_min))


def player_average(player: PlayerStatDistribution) -> PlayerAverage:
    """Copy one player's means and the 25th and 75th percentiles.

    Stored ``pts_p25`` fields win. A record that only has the quantile grid
    uses 0.25 and 0.75 from that grid. A grid without those probabilities
    leaves the band unset.
    """
    pts_p25 = _percentile(player, "pts_p25", player.points, 0.25)
    pts_p75 = _percentile(player, "pts_p75", player.points, 0.75)
    reb_p25 = _percentile(player, "reb_p25", player.rebounds, 0.25)
    reb_p75 = _percentile(player, "reb_p75", player.rebounds, 0.75)
    ast_p25 = _percentile(player, "ast_p25", player.assists, 0.25)
    ast_p75 = _percentile(player, "ast_p75", player.assists, 0.75)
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
        pts_p25=pts_p25,
        pts_p75=pts_p75,
        reb_p25=reb_p25,
        reb_p75=reb_p75,
        ast_p25=ast_p25,
        ast_p75=ast_p75,
        pra_p25=_percentile(player, "pra_p25", player.pra, 0.25),
        pra_p75=_percentile(player, "pra_p75", player.pra, 0.75),
        threes_p25=_percentile(player, "threes_p25", player.fg3m, 0.25),
        threes_p75=_percentile(player, "threes_p75", player.fg3m, 0.75),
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


def display_rotation(players: Sequence[PlayerAverage]) -> tuple[PlayerAverage, ...]:
    """Top ``DISPLAY_LIMIT`` players at or above ``DISPLAY_MINUTES``."""
    ordered = sorted(players, key=_minutes_key)
    kept = [player for player in ordered if player.minutes + 1e-9 >= DISPLAY_MINUTES]
    return tuple(kept[:DISPLAY_LIMIT])


def compact_player_line(player: PlayerAverage, *, name_width: int | None = None) -> str:
    """One player, one line: minutes, points, rebounds, assists, threes."""
    name = player.player_name if name_width is None else _fit_name(player.player_name, name_width)
    return (
        f"{name}  {player.minutes:.1f}  "
        f"{player.points:.1f}{_span(player.points_p25, player.points_p75)}  "
        f"{player.rebounds:.1f}{_span(player.rebounds_p25, player.rebounds_p75)}  "
        f"{player.assists:.1f}{_span(player.assists_p25, player.assists_p75)}  "
        f"{player.fg3m:.1f}"
    )


def format_player_box_scores(
    simulations: SlateSimulation | None,
    slate: MatchupSlate | None = None,
    pairs: Sequence[MarketPair] = (),
) -> str:
    """One compact line per rotation player. An empty slate is an empty string."""
    if simulations is None or not simulations.games:
        return ""
    blocks = [_render_game(box) for box in game_boxes(simulations, slate, pairs)]
    return "\n\n".join(block for block in blocks if block)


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
    sections = [f"{box.game_id}  {box.away.label} @ {box.home.label}", "Player  MIN  PTS  REB  AST  3PM"]
    for team in (box.away, box.home):
        shown = display_rotation(team.players)
        if not shown:
            continue
        sections.append(team.label)
        sections.extend(compact_player_line(player) for player in shown)
    if len(sections) == 2:
        return ""
    return "\n".join(sections)


def _fit_name(name: str, width: int) -> str:
    if len(name) <= width:
        return name.ljust(width)
    if width <= 3:
        return name[:width]
    return name[: width - 3] + "..."


def _span(low: float | None, high: float | None) -> str:
    if low is None or high is None:
        return ""
    return f" ({_bound(low)}-{_bound(high)})"


def _bound(value: float) -> str:
    return str(int(round(value)))


def _percentile(
    player: PlayerStatDistribution,
    field: str,
    stat: StatSummary,
    probability: float,
) -> float | None:
    """Stored percentile, otherwise the matching quantile, otherwise nothing."""
    explicit = getattr(player, field, None)
    if explicit is not None:
        return float(explicit)
    return _quantile(stat, probability)


def _quantile(stat: StatSummary, probability: float) -> float | None:
    for grid, value in zip(stat.quantiles.q, stat.quantiles.value):
        if abs(grid - probability) < 1e-9:
            return float(value)
    return None
