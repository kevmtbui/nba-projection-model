"""Empirical margin, total, and player distributions.

Integer PMFs cover every point from the sample minimum to the maximum.
Quantiles are the linear estimates at 0.05, 0.10, 0.25, 0.50, 0.75, 0.90,
and 0.95. The fair home spread negates the 0.50 home-margin quantile.
``over_prob`` is P(total >= k) on that integer total grid.

Player projections also store the 25th and 75th percentiles of each counting
stat. Those two numbers come from ``np.percentile`` on the simulation axis,
next to the draw mean.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import polars as pl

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


_PROJECTION_SCHEMA = {
    "player_id": pl.Int64,
    "team_id": pl.Int64,
    "player_name": pl.String,
    "pts": pl.Float64,
    "pts_p25": pl.Float64,
    "pts_p75": pl.Float64,
    "reb": pl.Float64,
    "reb_p25": pl.Float64,
    "reb_p75": pl.Float64,
    "ast": pl.Float64,
    "ast_p25": pl.Float64,
    "ast_p75": pl.Float64,
    "threes": pl.Float64,
    "threes_p25": pl.Float64,
    "threes_p75": pl.Float64,
    "pra": pl.Float64,
    "pra_p25": pl.Float64,
    "pra_p75": pl.Float64,
}


def player_projection_frame(
    player_id: np.ndarray,
    team_id: np.ndarray,
    player_names: tuple[str, ...],
    points: np.ndarray,
    rebounds: np.ndarray,
    assists: np.ndarray,
    threes: np.ndarray,
    pra: np.ndarray,
) -> pl.DataFrame:
    """One row per player: draw mean plus the 25th and 75th percentiles.

    Percentiles use ``np.percentile(samples, [25, 75], axis=0)`` so each
    column of a ``(n_sims, n_players)`` array stays aligned with that player.
    """
    ids = np.asarray(player_id)
    n_players = int(ids.shape[0])
    if len(player_names) != n_players:
        raise ValueError("player names must align with the roster")
    if n_players == 0:
        return pl.DataFrame(schema=_PROJECTION_SCHEMA)
    samples = {
        "pts": points,
        "reb": rebounds,
        "ast": assists,
        "threes": threes,
        "pra": pra,
    }
    columns: dict[str, object] = {
        "player_id": np.asarray(ids, dtype=np.int64),
        "team_id": np.asarray(team_id, dtype=np.int64),
        "player_name": list(player_names),
    }
    for name, values in samples.items():
        average, low, high = _avg_and_percentiles(values, n_players)
        columns[name] = average
        columns[f"{name}_p25"] = low
        columns[f"{name}_p75"] = high
    return pl.DataFrame(columns, schema=_PROJECTION_SCHEMA)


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
    projected = player_projection_frame(
        player_id,
        team_id,
        player_names,
        points,
        rebounds,
        assists,
        fg3m,
        pra,
    )
    rows: list[PlayerStatDistribution] = []
    for index, record in enumerate(projected.iter_rows(named=True)):
        rows.append(
            PlayerStatDistribution(
                player_id=int(record["player_id"]),
                team_id=int(record["team_id"]),
                player_name=str(record["player_name"]),
                points=_stat(points[:, index]),
                rebounds=_stat(rebounds[:, index]),
                assists=_stat(assists[:, index]),
                fg3m=_stat(fg3m[:, index]),
                pra=_stat(pra[:, index]),
                minutes=_stat(minutes[:, index]),
                pts_p25=float(record["pts_p25"]),
                pts_p75=float(record["pts_p75"]),
                reb_p25=float(record["reb_p25"]),
                reb_p75=float(record["reb_p75"]),
                ast_p25=float(record["ast_p25"]),
                ast_p75=float(record["ast_p75"]),
                pra_p25=float(record["pra_p25"]),
                pra_p75=float(record["pra_p75"]),
                threes_p25=float(record["threes_p25"]),
                threes_p75=float(record["threes_p75"]),
            )
        )
    return rows


def _avg_and_percentiles(
    samples: np.ndarray,
    n_players: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean and ``np.percentile(samples, [25, 75], axis=0)`` for one stat."""
    values = np.asarray(samples, dtype=np.float64)
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    if values.shape[1] != n_players:
        raise ValueError("stat draws must have one column per player")
    if values.shape[0] == 0:
        raise ValueError("distribution sample is empty")
    average = np.ravel(values.mean(axis=0))
    low, high = np.percentile(values, [25, 75], axis=0)
    return (
        average.astype(np.float64, copy=False),
        np.ravel(low).astype(np.float64, copy=False),
        np.ravel(high).astype(np.float64, copy=False),
    )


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
