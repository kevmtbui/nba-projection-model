"""Dark-mode projection charts for one slate.

matplotlib stays on the non-interactive Agg backend so ``run --charts`` can
write PNGs from a terminal or a test without opening a window. One slate
writes a single multi-panel figure, plus an edge bar chart when the slip
has bets.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from src.config import REPORTS_DIR
from src.features.schema import MatchupSlate
from src.markets.schema import MarketPair
from src.pipeline.boxscore import GameBox, PlayerAverage, game_boxes
from src.simulation.schema import GameSimulation, SlateSimulation, TotalDistribution

TOP_ROTATION = 8

_BG = "#0f1115"
_PANEL = "#181c24"
_TEXT = "#f2f4f8"
_MUTED = "#a7b0be"
_GRID = "#2c3340"
_HOME = "#6ea8fe"
_AWAY = "#e2b340"


def top_rotation(
    players: Sequence[PlayerAverage],
    limit: int = TOP_ROTATION,
) -> tuple[PlayerAverage, ...]:
    """Highest-minute players. ``players`` is already sorted minutes descending."""
    if limit < 1:
        raise ValueError("limit must be positive")
    return tuple(players[:limit])


def implied_team_scores(spread: float, total: float) -> tuple[float, float]:
    """Home and away points implied by a home spread and a game total.

    Home spread ``-6.5`` with total ``224.5`` is home ``115.5``, away ``109.0``.
    """
    return (total - spread) / 2.0, (total + spread) / 2.0


def percentile_whiskers(mean: float, low: float, high: float) -> tuple[float, float]:
    """Error-bar lengths that cover the 25th–75th range around ``mean``."""
    left = min(mean, low)
    right = max(mean, high)
    return mean - left, right - mean


def write_projection_charts(
    simulations: SlateSimulation | None,
    *,
    slate: MatchupSlate | None = None,
    pairs: Sequence[MarketPair] = (),
    bets: Sequence[object] | None = None,
    root: Path | None = None,
) -> list[Path]:
    """Write ``slate_projections.png`` under ``root/date=YYYY-MM-DD``.

    Active bets add ``slate_edges.png``. The default root is ``data/reports``.
    A slate with zero games writes nothing and does not create the date folder.
    """
    if simulations is None or not simulations.games:
        return []
    if slate is not None and not slate.games:
        return []
    directory = (root or REPORTS_DIR) / f"date={simulations.target_date.isoformat()}"
    directory.mkdir(parents=True, exist_ok=True)
    boxes = {box.game_id: box for box in game_boxes(simulations, slate, pairs)}
    ordered = [
        (simulations.games[game_id], boxes[game_id])
        for game_id in sorted(simulations.games)
    ]
    overview = directory / "slate_projections.png"
    _draw_slate(ordered, simulations.target_date.isoformat(), overview)
    written = [overview]
    active = [bet for bet in bets or () if bet is not None]
    if active:
        edges = directory / "slate_edges.png"
        _draw_edges(active, edges)
        written.append(edges)
    return written


def _draw_slate(
    games: Sequence[tuple[GameSimulation, GameBox]],
    day: str,
    path: Path,
) -> None:
    count = len(games)
    cols = 3
    rows = max(1, math.ceil(count / cols))
    fig = plt.figure(figsize=(4.8 * cols, 3.15 * rows + 0.45), facecolor=_BG)
    try:
        fig.suptitle(f"Slate {day}", color=_TEXT, fontsize=16, y=0.98)
        for index, (game, box) in enumerate(games):
            ax = fig.add_subplot(rows, cols, index + 1)
            _style(ax)
            _game_panel(ax, game, box)
        for index in range(count, rows * cols):
            ax = fig.add_subplot(rows, cols, index + 1)
            ax.set_facecolor(_BG)
            ax.axis("off")
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
        fig.savefig(path, dpi=140, facecolor=fig.get_facecolor())
    finally:
        plt.close(fig)


def _game_panel(ax: Axes, game: GameSimulation, box: GameBox) -> None:
    away = _short(box.away.label, 16)
    home = _short(box.home.label, 16)
    win = max(game.margin.home_win_prob, game.margin.away_win_prob)
    leader = home if game.margin.home_win_prob >= game.margin.away_win_prob else away
    ax.set_title(
        f"{away} @ {home}\n"
        f"{game.away_total.mean:.1f}–{game.home_total.mean:.1f}   {leader} {win:.0%}",
        color=_TEXT,
        fontsize=9,
        loc="left",
        pad=6,
    )
    points, pmf = _total_pmf(game.total)
    if points.size == 0:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(0.5, 0.5, "No total", ha="center", va="center", color=_MUTED, fontsize=9)
        return
    width = 0.9
    if points.size > 1:
        width = max(0.8, float(np.min(np.diff(points))) * 0.8)
    ax.bar(points, pmf, width=width, color=_HOME, alpha=0.8, zorder=2)
    if box.total is not None:
        ax.axvline(box.total, color=_AWAY, linestyle="--", linewidth=1.1, zorder=3)
    ax.set_xlabel("Total", color=_MUTED, fontsize=8)
    ax.set_ylabel("Share", color=_MUTED, fontsize=8)
    ax.tick_params(labelsize=7)


def _total_pmf(dist: TotalDistribution) -> tuple[np.ndarray, np.ndarray]:
    """Implied mass from the stored survival curve ``P(total >= point)``."""
    points = np.asarray(dist.total_points, dtype=np.float64)
    over = np.asarray(dist.over_prob, dtype=np.float64)
    if points.size == 0:
        return points, over
    pmf = np.empty_like(over)
    if points.size == 1:
        pmf[0] = over[0]
        return points, pmf
    pmf[:-1] = np.maximum(over[:-1] - over[1:], 0.0)
    pmf[-1] = max(float(over[-1]), 0.0)
    return points, pmf


def _draw_edges(bets: Sequence[object], path: Path) -> None:
    ranked = sorted(bets, key=lambda bet: float(getattr(bet, "edge")), reverse=True)[:12]
    labels = [_bet_label(bet) for bet in ranked]
    values = [100.0 * float(getattr(bet, "edge")) for bet in ranked]
    colors = [_HOME if value >= 0.0 else "#e06c75" for value in values]
    fig = plt.figure(figsize=(10.5, max(3.2, 0.42 * len(ranked) + 1.3)), facecolor=_BG)
    try:
        ax = fig.add_subplot(1, 1, 1)
        _style(ax)
        positions = np.arange(len(ranked), dtype=np.float64)
        ax.barh(positions, values, color=colors, zorder=2)
        ax.set_yticks(positions)
        ax.set_yticklabels(labels, fontsize=8, color=_TEXT)
        ax.invert_yaxis()
        ax.axvline(0.0, color=_GRID, linewidth=0.8, zorder=1)
        ax.set_xlabel("Edge %", color=_MUTED, fontsize=9)
        ax.set_title("Active bets", color=_TEXT, fontsize=13, loc="left", pad=8)
        fig.tight_layout()
        fig.savefig(path, dpi=140, facecolor=fig.get_facecolor())
    finally:
        plt.close(fig)


def _bet_label(bet: object) -> str:
    market = getattr(getattr(bet, "market", ""), "value", getattr(bet, "market", ""))
    side = getattr(getattr(bet, "side", ""), "value", getattr(bet, "side", ""))
    line = getattr(bet, "line", None)
    subject = getattr(bet, "subject", None) or ""
    game_id = str(getattr(bet, "game_id", ""))
    number = "" if line is None else f" {float(line):.4g}"
    who = f" {subject}" if subject else ""
    text = f"{game_id}  {side}{number}{who}  {market}"
    return _short(text, 48)


def _style(ax: Axes) -> None:
    ax.set_facecolor(_PANEL)
    ax.tick_params(colors=_TEXT)
    ax.grid(axis="x", color=_GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color(_GRID)
    ax.yaxis.label.set_color(_MUTED)
    ax.xaxis.label.set_color(_MUTED)


def _short(name: str, limit: int = 18) -> str:
    if len(name) <= limit:
        return name
    return name[: limit - 1] + "…"
