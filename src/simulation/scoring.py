"""Shared-pace quarter scoring and overtime.

One normal draw sets the game pace. Regulation possessions are that pace,
split across four quarters. Home adds a fourth-quarter possession with
probability 1/2. Points are negative binomial with mean ``poss * ortg / 100``
and variance ``1.15 * mean``, then each quarter's residual is scaled toward
that mean so game totals and spreads land on NBA spreads. A non-positive
mean scores 0. Exact ties add overtime periods of ``pace * 300/2880``
possessions, at most four.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from src.features.config import REGULATION_SECONDS
from src.simulation.config import (
    ENV_CORR,
    LOG_EFFICIENCY_SIGMA,
    MAX_OT,
    N_SIMS,
    OT_SECONDS,
    PACE_MAX,
    PACE_MIN,
    SCORE_OVERDISPERSION,
    SCORE_RESIDUAL_SCALE,
)
from src.simulation.parameters import GameParameters

_QUARTER_P = np.full(4, 0.25)
_OT_FRACTION = OT_SECONDS / REGULATION_SECONDS


@dataclass(frozen=True)
class ScoringDraws:
    """One seeded batch of game scores. Points and possessions are integers."""

    pace: np.ndarray
    ppp_home: np.ndarray
    ppp_away: np.ndarray
    quarter_poss: np.ndarray
    home_extra: np.ndarray
    home_quarter_pts: np.ndarray
    away_quarter_pts: np.ndarray
    home_pts: np.ndarray
    away_pts: np.ndarray
    home_poss: np.ndarray
    away_poss: np.ndarray
    ot_periods: np.ndarray


def simulate_scoring(
    params: GameParameters,
    *,
    n_sims: int = N_SIMS,
    seed: int = 0,
) -> ScoringDraws:
    """Draw ``n_sims`` games from one PCG64 stream.

    Stream order is pace shock, environment shock, quarter split, fourth-quarter
    extra possession, idiosyncratic efficiency, regulation points, overtime.
    """
    if n_sims < 1:
        raise ValueError("n_sims must be positive")
    rng = np.random.Generator(np.random.PCG64(seed))
    pace_shock = rng.standard_normal(n_sims)
    environment = rng.standard_normal(n_sims)
    pace = np.clip(params.pace_mu + params.pace_sigma * pace_shock, PACE_MIN, PACE_MAX)
    quarter_poss = _split_quarters(rng, pace)
    home_extra = rng.binomial(1, 0.5, size=n_sims).astype(np.int64)
    home_shock, away_shock = efficiency_shocks(
        environment,
        rng.standard_normal(n_sims),
        rng.standard_normal(n_sims),
    )
    ppp_home = _game_ppp(params.home.ortg, home_shock)
    ppp_away = _game_ppp(params.away.ortg, away_shock)
    home_quarter_pts, away_quarter_pts = _regulation_points(
        rng,
        quarter_poss,
        home_extra,
        ppp_home,
        ppp_away,
    )
    home_pts = home_quarter_pts.sum(axis=1)
    away_pts = away_quarter_pts.sum(axis=1)
    ot_each = np.maximum(1, np.rint(pace * _OT_FRACTION).astype(np.int64))
    home_pts, away_pts, ot_poss, ot_periods = resolve_overtime(
        home_pts,
        away_pts,
        ot_each,
        ppp_home,
        ppp_away,
        rng,
    )
    shared = quarter_poss.sum(axis=1)
    return ScoringDraws(
        pace=pace,
        ppp_home=ppp_home,
        ppp_away=ppp_away,
        quarter_poss=quarter_poss,
        home_extra=home_extra,
        home_quarter_pts=home_quarter_pts,
        away_quarter_pts=away_quarter_pts,
        home_pts=home_pts,
        away_pts=away_pts,
        home_poss=shared + home_extra + ot_poss,
        away_poss=shared + ot_poss,
        ot_periods=ot_periods,
    )


def efficiency_shocks(
    environment: np.ndarray,
    home_idio: np.ndarray,
    away_idio: np.ndarray,
    *,
    rho: float = ENV_CORR,
) -> tuple[np.ndarray, np.ndarray]:
    """``z = sqrt(rho) * z_e + sqrt(1 - rho) * epsilon``. Correlation is ``rho``."""
    if not 0.0 <= rho <= 1.0:
        raise ValueError("rho must be inside [0, 1]")
    shared = math.sqrt(rho)
    idiosyncratic = math.sqrt(1.0 - rho)
    return (
        shared * environment + idiosyncratic * home_idio,
        shared * environment + idiosyncratic * away_idio,
    )


def overdispersed_points(rng: np.random.Generator, mean: np.ndarray) -> np.ndarray:
    """Negative binomial with variance ``1.15 * mean``. A non-positive mean is 0."""
    mean = np.asarray(mean, dtype=np.float64)
    points = np.zeros(mean.shape, dtype=np.int64)
    live = mean > 0.0
    if not np.any(live):
        return points
    mu = mean[live]
    dispersion = mu / (SCORE_OVERDISPERSION - 1.0)
    probability = 1.0 / SCORE_OVERDISPERSION
    points[live] = rng.negative_binomial(dispersion, probability)
    return points


def resolve_overtime(
    home_pts: np.ndarray,
    away_pts: np.ndarray,
    ot_poss: np.ndarray,
    ppp_home: np.ndarray,
    ppp_away: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Add tied periods until the score separates or ``MAX_OT`` is reached.

    Each overtime gives both teams the same possession count. Returns final
    points, possessions added, and the number of overtime periods.
    """
    home = np.array(home_pts, dtype=np.int64, copy=True)
    away = np.array(away_pts, dtype=np.int64, copy=True)
    added = np.zeros(home.shape, dtype=np.int64)
    periods = np.zeros(home.shape, dtype=np.int64)
    possessions = np.asarray(ot_poss, dtype=np.int64)
    for _period in range(MAX_OT):
        tied = home == away
        if not np.any(tied):
            break
        periods[tied] += 1
        trip = possessions[tied]
        home[tied] += _dispersed_points(rng, trip * ppp_home[tied])
        away[tied] += _dispersed_points(rng, trip * ppp_away[tied])
        added[tied] += trip
    return home, away, added, periods


def _split_quarters(rng: np.random.Generator, pace: np.ndarray) -> np.ndarray:
    possessions = np.maximum(1, np.rint(pace).astype(np.int64))
    return rng.multinomial(possessions, _QUARTER_P)


def _game_ppp(ortg: float, shock: np.ndarray) -> np.ndarray:
    base = max(float(ortg), 0.0) / 100.0
    multiplier = np.exp(LOG_EFFICIENCY_SIGMA * shock - 0.5 * LOG_EFFICIENCY_SIGMA**2)
    return base * multiplier


def _regulation_points(
    rng: np.random.Generator,
    quarter_poss: np.ndarray,
    home_extra: np.ndarray,
    ppp_home: np.ndarray,
    ppp_away: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    n_sims = quarter_poss.shape[0]
    home_pts = np.empty((n_sims, 4), dtype=np.int64)
    away_pts = np.empty((n_sims, 4), dtype=np.int64)
    for quarter in range(4):
        home_poss = quarter_poss[:, quarter]
        if quarter == 3:
            home_poss = home_poss + home_extra
        home_pts[:, quarter] = _dispersed_points(rng, home_poss * ppp_home)
        away_pts[:, quarter] = _dispersed_points(rng, quarter_poss[:, quarter] * ppp_away)
    return home_pts, away_pts


def _dispersed_points(rng: np.random.Generator, mean: np.ndarray) -> np.ndarray:
    """Negative binomial draw, pulled toward ``mean`` by ``SCORE_RESIDUAL_SCALE``."""
    draw = overdispersed_points(rng, mean).astype(np.float64)
    center = np.asarray(mean, dtype=np.float64)
    if SCORE_RESIDUAL_SCALE == 1.0:
        return np.maximum(np.rint(draw), 0).astype(np.int64)
    shrunk = center + (draw - center) * SCORE_RESIDUAL_SCALE
    return np.maximum(np.rint(shrunk), 0).astype(np.int64)
