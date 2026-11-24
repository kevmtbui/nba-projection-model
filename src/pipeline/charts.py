"""Dark-mode projection charts for one slate.

matplotlib stays on the non-interactive Agg backend so ``run --charts`` can
write PNGs from a terminal or a test without opening a window.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from src.config import REPORTS_DIR
from src.features.schema import MatchupSlate
from src.markets.schema import MarketPair
from src.pipeline.boxscore import GameBox, PlayerAverage, TeamBox, game_boxes
from src.simulation.schema import GameSimulation, SlateSimulation, TeamTotalDistribution

TOP_ROTATION = 8

_BG = "#0f1115"
_PANEL = "#181c24"
_TEXT = "#f2f4f8"
_MUTED = "#a7b0be"
_GRID = "#2c3340"
_HOME = "#6ea8fe"
_AWAY = "#e2b340"
_PTS = "#e2b340"
_REB = "#3dbebf"
_AST = "#8eb6ff"

_SERIES = (
    ("points", "points_p25", "points_p75", _PTS, "PTS"),
    ("rebounds", "rebounds_p25", "rebounds_p75", _REB, "REB"),
    ("assists", "assists_p25", "assists_p75", _AST, "AST"),
)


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
    root: Path | None = None,
) -> list[Path]:
    """Write ``<game_id>_projections.png`` under ``root/date=YYYY-MM-DD``.

    The default root is ``data/reports``. An empty slate writes nothing.
    """
    if simulations is None or not simulations.games:
        return []
    directory = (root or REPORTS_DIR) / f"date={simulations.target_date.isoformat()}"
    directory.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    boxes = {box.game_id: box for box in game_boxes(simulations, slate, pairs)}
    for game_id in sorted(simulations.games):
        path = directory / f"{game_id}_projections.png"
        _draw(simulations.games[game_id], boxes[game_id], path)
        written.append(path)
    return written


def _draw(game: GameSimulation, box: GameBox, path: Path) -> None:
    fig = plt.figure(figsize=(14.0, 9.4), facecolor=_BG)
    try:
        fig.suptitle(
            f"{box.away.label} @ {box.home.label}",
            color=_TEXT,
            fontsize=16,
            y=0.975,
        )
        fig.text(0.5, 0.935, _subtitle(game, box), ha="center", va="center", color=_MUTED, fontsize=10)
        grid = fig.add_gridspec(
            2,
            2,
            height_ratios=[1.35, 1.0],
            hspace=0.42,
            wspace=0.28,
            left=0.09,
            right=0.98,
            top=0.84,
            bottom=0.07,
        )
        away_ax = fig.add_subplot(grid[0, 0])
        home_ax = fig.add_subplot(grid[0, 1])
        score_ax = fig.add_subplot(grid[1, :])
        _style(away_ax)
        _style(home_ax)
        _style(score_ax)
        limit = _stat_limit(box)
        _team_panel(away_ax, box.away, _AWAY, limit)
        _team_panel(home_ax, box.home, _HOME, limit)
        _series_legend(fig, away_ax, home_ax)
        _score_panel(score_ax, game, box)
        fig.savefig(path, dpi=140, facecolor=fig.get_facecolor())
    finally:
        plt.close(fig)


def _subtitle(game: GameSimulation, box: GameBox) -> str:
    parts = [game.game_id, f"n={game.n_sims}"]
    if box.spread is not None:
        parts.append(f"spread {box.spread:.4g}")
    if box.total is not None:
        parts.append(f"total {box.total:.4g}")
    return "   ".join(parts)


def _team_panel(ax: Axes, team: TeamBox, color: str, limit: float) -> None:
    ax.set_title(team.label, color=_TEXT, fontsize=12, loc="left", pad=8)
    ax.spines["left"].set_color(color)
    players = list(reversed(top_rotation(team.players)))
    if not players:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(0.5, 0.5, "No rotation", ha="center", va="center", color=_MUTED, fontsize=11)
        return
    positions = np.arange(len(players), dtype=np.float64)
    offsets = (-0.26, 0.0, 0.26)
    for offset, (mean_name, low_name, high_name, series_color, label) in zip(offsets, _SERIES):
        means = np.array([getattr(player, mean_name) for player in players], dtype=np.float64)
        lows = np.array([getattr(player, low_name) for player in players], dtype=np.float64)
        highs = np.array([getattr(player, high_name) for player in players], dtype=np.float64)
        whiskers = [
            percentile_whiskers(float(mean), float(low), float(high))
            for mean, low, high in zip(means, lows, highs)
        ]
        lower = np.array([pair[0] for pair in whiskers], dtype=np.float64)
        upper = np.array([pair[1] for pair in whiskers], dtype=np.float64)
        ax.barh(
            positions + offset,
            means,
            height=0.24,
            color=series_color,
            label=label,
            xerr=np.vstack([lower, upper]),
            error_kw={"ecolor": "#d5dbe6", "capsize": 2, "elinewidth": 0.8, "capthick": 0.8},
            zorder=2,
        )
    ax.set_yticks(positions)
    ax.set_yticklabels([_short(player.player_name) for player in players], fontsize=8, color=_TEXT)
    ax.set_xlabel("Mean", color=_MUTED, fontsize=8)
    ax.set_xlim(0.0, limit)
    ax.set_ylim(-0.65, max(len(players) - 0.35, 4.35))
    ax.tick_params(axis="x", labelsize=8)


def _series_legend(fig: Figure, away_ax: Axes, home_ax: Axes) -> None:
    handles, labels = away_ax.get_legend_handles_labels()
    if not handles:
        handles, labels = home_ax.get_legend_handles_labels()
    if not handles:
        return
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.905),
        ncol=3,
        frameon=False,
        fontsize=8,
        labelcolor=_TEXT,
    )


def _score_panel(ax: Axes, game: GameSimulation, box: GameBox) -> None:
    ax.set_title("Simulated scores", color=_TEXT, fontsize=12, loc="left", pad=8)
    _histogram(ax, game.away_total, _AWAY, box.away.label)
    _histogram(ax, game.home_total, _HOME, box.home.label)
    if box.spread is not None and box.total is not None:
        home_score, away_score = implied_team_scores(box.spread, box.total)
        ax.axvline(
            away_score,
            color=_AWAY,
            linestyle="--",
            linewidth=1.2,
            label=f"Market away {away_score:.1f} (spread {box.spread:.4g})",
            zorder=3,
        )
        ax.axvline(
            home_score,
            color=_HOME,
            linestyle="--",
            linewidth=1.2,
            label=f"Market home {home_score:.1f} (total {box.total:.4g})",
            zorder=3,
        )
    elif box.spread is not None or box.total is not None:
        note = []
        if box.spread is not None:
            note.append(f"spread {box.spread:.4g}")
        if box.total is not None:
            note.append(f"total {box.total:.4g}")
        ax.text(0.99, 0.95, "  ".join(note), transform=ax.transAxes, ha="right", va="top", color=_TEXT, fontsize=9)
    ax.set_xlabel("Points", color=_MUTED, fontsize=8)
    ax.set_ylabel("Share of sims", color=_MUTED, fontsize=8)
    ax.tick_params(labelsize=8)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        legend = ax.legend(frameon=False, fontsize=8, loc="upper right")
        for text in legend.get_texts():
            text.set_color(_TEXT)


def _histogram(ax: Axes, dist: TeamTotalDistribution, color: str, label: str) -> None:
    if not dist.points:
        return
    ax.bar(
        dist.points,
        dist.pmf,
        width=1.0,
        color=color,
        alpha=0.55,
        align="center",
        label=label,
        zorder=2,
    )


def _stat_limit(box: GameBox) -> float:
    peak = 1.0
    for team in (box.away, box.home):
        for player in top_rotation(team.players):
            for name in ("points", "points_p75", "rebounds", "rebounds_p75", "assists", "assists_p75"):
                peak = max(peak, float(getattr(player, name)))
    return peak * 1.12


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
