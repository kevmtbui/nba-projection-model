"""Empirical margin, total, and player distributions.

Integer PMFs cover every point from the sample minimum to the maximum.
Quantiles are the linear estimates at 0.05, 0.10, 0.25, 0.50, 0.75, 0.90,
and 0.95. The fair home spread negates the 0.50 home-margin quantile.
``over_prob`` is P(total >= k) on that integer total grid.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from src.simulation.config import QUANTILE_GRID
from src.simulation.schema import (
    MarginDistribution,
    PlayerStatDistribution,
    QuantileSet,
    StatSummary,
    TeamTotalDistribution,
    TotalDistribution,
)

_GRID = np.asarray(QUANTILE_GRID, dtype=np.float64)


def margin_distribution(home_pts: np.ndarray, away_pts: np.ndarray) -> MarginDistribution:
    """Home margin, win frequencies, and the complementary fair spread."""
    margin = np.asarray(home_pts, dtype=np.int64) - np.asarray(away_pts, dtype=np.int64)
    quantiles = _quantiles(margin)
    median = _at(quantiles, 0.50)
    home_win, away_win, tie = _outcome_probs(margin)
    support, mass = _histogram(margin)
    return MarginDistribution(
        mean=float(margin.mean()),
        quantiles=quantiles,
        median_home_margin=median,
        fair_home_spread=-median,
        home_win_prob=home_win,
        away_win_prob=away_win,
        tie_prob=tie,
        margin_points=support,
        margin_pmf=mass,
    )


def total_distribution(home_pts: np.ndarray, away_pts: np.ndarray) -> TotalDistribution:
    """Game total and P(total >= k) from the observed minimum through the maximum."""
    total = np.asarray(home_pts, dtype=np.int64) + np.asarray(away_pts, dtype=np.int64)
    support, over = _over_curve(total)
    return TotalDistribution(
        mean=float(total.mean()),
        quantiles=_quantiles(total),
        total_points=support,
        over_prob=over,
    )


def team_total_distribution(
    points: np.ndarray,
    side: Literal["home", "away"],
) -> TeamTotalDistribution:
    """One side's points PMF."""
    sample = np.asarray(points, dtype=np.int64)
    support, mass = _histogram(sample)
    return TeamTotalDistribution(
        side=side,
        mean=float(sample.mean()),
        quantiles=_quantiles(sample),
        points=support,
        pmf=mass,
    )


def player_distributions(
    player_id: np.ndarray,
    team_id: np.ndarray,
    player_names: tuple[str, ...],
    points: np.ndarray,
    rebounds: np.ndarray,
    assists: np.ndarray,
    fg3m: np.ndarray,
    pra: np.ndarray,
    minutes: np.ndarray,
) -> list[PlayerStatDistribution]:
    """Per-player marginals. PRA quantiles use the per-draw sum."""
    n_players = int(np.asarray(player_id).shape[0])
    if n_players == 0:
        return []
    if len(player_names) != n_players:
        raise ValueError("player names must align with the roster")
    rows: list[PlayerStatDistribution] = []
    for index in range(n_players):
        rows.append(
            PlayerStatDistribution(
                player_id=int(player_id[index]),
                team_id=int(team_id[index]),
                player_name=player_names[index],
                points=_stat(points[:, index]),
                rebounds=_stat(rebounds[:, index]),
                assists=_stat(assists[:, index]),
                fg3m=_stat(fg3m[:, index]),
                pra=_stat(pra[:, index]),
                minutes=_stat(minutes[:, index]),
            )
        )
    return rows


def _stat(values: np.ndarray) -> StatSummary:
    sample = np.asarray(values, dtype=np.float64)
    return StatSummary(mean=float(sample.mean()), quantiles=_quantiles(sample))


def _quantiles(values: np.ndarray) -> QuantileSet:
    estimated = np.quantile(np.asarray(values, dtype=np.float64), _GRID, method="linear")
    return QuantileSet(q=[float(q) for q in _GRID], value=[float(v) for v in np.atleast_1d(estimated)])


def _at(quantiles: QuantileSet, probability: float) -> float:
    for grid, value in zip(quantiles.q, quantiles.value):
        if grid == probability:
            return value
    raise ValueError(f"quantile grid has no {probability}")


def _histogram(values: np.ndarray) -> tuple[list[int], list[float]]:
    sample = np.asarray(values, dtype=np.int64).ravel()
    if sample.size == 0:
        raise ValueError("distribution sample is empty")
    lowest = int(sample.min())
    counts = np.bincount(sample - lowest)
    support = (np.arange(counts.size, dtype=np.int64) + lowest).tolist()
    return support, _mass(counts)


def _over_curve(total: np.ndarray) -> tuple[list[int], list[float]]:
    sample = np.asarray(total, dtype=np.int64).ravel()
    if sample.size == 0:
        raise ValueError("distribution sample is empty")
    lowest = int(sample.min())
    counts = np.bincount(sample - lowest)
    tail = np.cumsum(counts[::-1], dtype=np.int64)[::-1]
    probs = np.clip(tail.astype(np.float64) / float(sample.size), 0.0, 1.0)
    probs = np.minimum.accumulate(probs)
    probs[0] = 1.0
    probs = np.minimum.accumulate(probs)
    support = (np.arange(counts.size, dtype=np.int64) + lowest).tolist()
    return support, [float(p) for p in probs]


def _outcome_probs(margin: np.ndarray) -> tuple[float, float, float]:
    n = int(margin.size)
    counts = np.array(
        [
            np.count_nonzero(margin > 0),
            np.count_nonzero(margin < 0),
            np.count_nonzero(margin == 0),
        ],
        dtype=np.int64,
    )
    return _mass_array(counts, n)


def _mass(counts: np.ndarray) -> list[float]:
    return list(_mass_array(counts.astype(np.int64, copy=False), int(counts.sum())))


def _mass_array(counts: np.ndarray, total: int) -> tuple[float, ...]:
    if total <= 0:
        raise ValueError("distribution sample is empty")
    shares = counts.astype(np.float64) / float(total)
    shares[int(np.argmax(counts))] += 1.0 - float(shares.sum())
    return tuple(float(share) for share in shares)
