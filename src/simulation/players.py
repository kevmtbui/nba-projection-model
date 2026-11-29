"""Gaussian-copula minutes and box-score allocation.

Latents are minutes, points, rebounds, assists, and 3PM. A league correlation
plus one within-team factor sets the joint draw. Minutes are lognormal, then
cut for blowouts and fouls. Points follow minutes times a superlinear
points-per-minute rate, with a true-shooting factor, a primary share cap, and
a minute floor for ranks 5–9. Threes follow minutes times made-threes per
minute, so a scorer who does not shoot threes records none. Rebounds and
assists follow minutes times each player's per-minute rate. Counts are
rounded so each draw sums to that team pool.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import multivariate_normal

from src.features.config import OLIVER_FTA_WEIGHT, REGULATION_SECONDS
from src.simulation.config import (
    ASSIST_PER_FGM,
    BLOWOUT_STARTER_FLOOR,
    FG_PCT_MAX,
    FG_PCT_MIN,
    LEAGUE_EFG,
    LEAGUE_FG3_PCT,
    LEAGUE_FOUL_RATE,
    OT_SECONDS,
    POINT_SHARE_CAP,
    POINT_SHARE_EXPONENT,
    Q3_BLOWOUT_BASE,
    Q3_BLOWOUT_MARGIN,
    Q3_BLOWOUT_TRIM_MAX,
    Q3_BLOWOUT_TRIM_MIN,
    ROTATION_FLOOR_RANK_END,
    ROTATION_FLOOR_RANK_START,
    ROTATION_MINUTE_FLOOR,
    SECONDARY_POINT_SHARE_CAP,
    TEAM_FACTOR_CORR,
    foul_minute_scale,
)
from src.simulation.parameters import GameParameters, SideParameters
from src.simulation.scoring import ScoringDraws

# Minutes, points, rebounds, assists, 3PM.
LEAGUE_STAT_CORR = np.array(
    [
        [1.00, 0.70, 0.55, 0.50, 0.45],
        [0.70, 1.00, 0.30, 0.45, 0.55],
        [0.55, 0.30, 1.00, 0.10, 0.05],
        [0.50, 0.45, 0.10, 1.00, 0.25],
        [0.45, 0.55, 0.05, 0.25, 1.00],
    ]
)
_MINUTES = 0
_POINTS = 1
_REBOUNDS = 2
_ASSISTS = 3
_FG3M = 4
_MINUTES_LOG_SIGMA = 0.15
_STAT_LOG_SIGMA = 0.25
_REGULATION_MINUTES = REGULATION_SECONDS / 60.0
_OT_MINUTES = OT_SECONDS / 60.0


@dataclass(frozen=True)
class PlayerDraws:
    """Player box scores aligned to ``GameParameters.players``."""

    player_id: np.ndarray
    team_id: np.ndarray
    minutes: np.ndarray
    points: np.ndarray
    rebounds: np.ndarray
    assists: np.ndarray
    fg3m: np.ndarray
    fouls: np.ndarray
    pra: np.ndarray


def simulate_players(
    params: GameParameters,
    scoring: ScoringDraws,
    rng: np.random.Generator,
    *,
    q3_margin: np.ndarray | None = None,
    final_margin: np.ndarray | None = None,
) -> PlayerDraws:
    """Allocate one scoring batch onto the roster.

    The generator draws the copula, the team factor, and the Poisson fouls,
    in that order. An empty roster returns ``(n_sims, 0)`` count arrays.
    ``q3_margin`` is the signed end-of-Q3 margin (home minus away). A path
    with ``|q3_margin| >= 18`` trims the leading starters and gives those
    minutes to the bench before points, rebounds, assists, threes, and PRA
    are weighted. ``final_margin`` is used only when Q3 is not yet a blowout.
    """
    n_sims = int(scoring.home_pts.shape[0])
    roster = params.players
    n_players = int(roster.shape[0])
    if scoring.home_quarter_pts.shape != (n_sims, 4):
        raise ValueError("quarter points must have shape (n_sims, 4)")
    if n_players == 0:
        return _empty_draws(n_sims)
    latents = _copula(rng, n_sims, n_players, roster["team_id"], params.home_team_id)
    if q3_margin is None or final_margin is None:
        derived_q3, derived_final = quarter_margins(scoring)
        if q3_margin is None:
            q3_margin = derived_q3
        if final_margin is None:
            final_margin = derived_final
    minutes = _minutes(roster, latents, params, q3_margin, final_margin)
    fouls = rng.poisson(_foul_rate(roster, minutes, params))
    minutes = minutes * foul_minute_scale(fouls)
    minutes = minutes + _OT_MINUTES * scoring.ot_periods[:, None] * (minutes / _REGULATION_MINUTES)
    points, rebounds, assists, fg3m = _allocate_box(params, scoring, roster, minutes, latents)
    return PlayerDraws(
        player_id=roster["player_id"].astype(np.int64, copy=True),
        team_id=roster["team_id"].astype(np.int64, copy=True),
        minutes=minutes,
        points=points,
        rebounds=rebounds,
        assists=assists,
        fg3m=fg3m,
        fouls=fouls.astype(np.int64, copy=False),
        pra=points + rebounds + assists,
    )


def largest_remainder(weights: np.ndarray, total: np.ndarray) -> np.ndarray:
    """Hamilton allocation. Each row sums to ``total`` and stays non-negative."""
    n_sims, n_players = weights.shape
    total = np.asarray(total, dtype=np.int64)
    counts = np.zeros((n_sims, n_players), dtype=np.int64)
    if n_players == 0 or n_sims == 0:
        return counts
    mass = weights.sum(axis=1)
    share = np.empty_like(weights, dtype=np.float64)
    positive = mass > 0.0
    share[positive] = weights[positive] / mass[positive, None]
    share[~positive] = 1.0 / n_players
    raw = share * np.maximum(total, 0)[:, None]
    base = np.floor(raw).astype(np.int64)
    frac = raw - base
    index = np.arange(n_players)
    order = np.argsort(-(frac - index * 1e-9), axis=1)
    rank = np.empty_like(order)
    rank[np.arange(n_sims)[:, None], order] = np.arange(n_players)
    left = np.maximum(total, 0) - base.sum(axis=1)
    extra = np.maximum(left, 0)
    counts = base + (extra // n_players)[:, None]
    counts += (rank < (extra % n_players)[:, None]).astype(np.int64)
    over = counts.sum(axis=1) - np.maximum(total, 0)
    key = frac - index * 1e-9
    for _step in range(n_players):
        if not np.any(over > 0):
            break
        masked = np.where(counts > 0, key, np.inf)
        victim = np.argmin(masked, axis=1)
        rows = np.flatnonzero(over > 0)
        counts[rows, victim[rows]] -= 1
        over[rows] -= 1
    return counts


def _copula(
    rng: np.random.Generator,
    n_sims: int,
    n_players: int,
    team_id: np.ndarray,
    home_team_id: int,
) -> np.ndarray:
    count = n_sims * n_players
    raw = multivariate_normal.rvs(
        mean=np.zeros(5),
        cov=LEAGUE_STAT_CORR,
        size=count,
        random_state=rng,
    )
    idio = np.asarray(raw, dtype=np.float64).reshape(count, 5).reshape(n_sims, n_players, 5)
    home_factor = rng.standard_normal(n_sims)
    away_factor = rng.standard_normal(n_sims)
    home = team_id == home_team_id
    factor = np.where(home[None, :], home_factor[:, None], away_factor[:, None])
    shared = np.sqrt(TEAM_FACTOR_CORR)
    residual = np.sqrt(1.0 - TEAM_FACTOR_CORR)
    return shared * factor[:, :, None] + residual * idio


def quarter_margins(scoring: ScoringDraws) -> tuple[np.ndarray, np.ndarray]:
    """Signed end-of-Q3 margin and final margin, home minus away."""
    q3_margin = (scoring.home_quarter_pts[:, :3] - scoring.away_quarter_pts[:, :3]).sum(axis=1)
    final_margin = scoring.home_pts - scoring.away_pts
    return q3_margin.astype(np.float64, copy=False), final_margin.astype(np.float64, copy=False)


def blowout_trim_minutes(abs_margin: np.ndarray | float) -> np.ndarray | float:
    """Minutes cut from a starter once ``|margin| >= 18``.

    The cut is ``clip(|margin| - 15, 6, 9)``. An 18-point lead trims 6
    minutes. A 24-point lead trims 9, and anything larger stays at 9.
    """
    excess = np.asarray(abs_margin, dtype=np.float64) - Q3_BLOWOUT_BASE
    trimmed = np.clip(excess, Q3_BLOWOUT_TRIM_MIN, Q3_BLOWOUT_TRIM_MAX)
    if np.isscalar(abs_margin):
        return float(trimmed)
    return trimmed


def _minutes(
    roster: np.ndarray,
    latents: np.ndarray,
    params: GameParameters,
    q3_margin: np.ndarray,
    final_margin: np.ndarray,
) -> np.ndarray:
    shock = latents[:, :, _MINUTES]
    multiplier = np.exp(_MINUTES_LOG_SIGMA * shock - 0.5 * _MINUTES_LOG_SIGMA**2)
    intended = np.clip(roster["mpg"] * multiplier, 0.0, _REGULATION_MINUTES)
    return _apply_blowout_minutes(intended, roster, params, q3_margin, final_margin)


def _apply_blowout_minutes(
    intended: np.ndarray,
    roster: np.ndarray,
    params: GameParameters,
    q3_margin: np.ndarray,
    final_margin: np.ndarray,
) -> np.ndarray:
    """Trim leading starters in a Q3 blowout and give those minutes to the bench.

    The end-of-Q3 margin is the cut that matters: a game that is already up
    20 entering the fourth has its starters sat even when garbage time pulls
    the final margin back. A game that is only a blowout at the horn uses
    the final margin the same way.
    """
    q3_margin = np.asarray(q3_margin, dtype=np.float64)
    final_margin = np.asarray(final_margin, dtype=np.float64)
    use_q3 = np.abs(q3_margin) >= Q3_BLOWOUT_MARGIN
    margin = np.where(use_q3, q3_margin, final_margin)
    abs_margin = np.abs(margin)
    active = abs_margin >= Q3_BLOWOUT_MARGIN
    trim = np.where(active, blowout_trim_minutes(abs_margin), 0.0)

    home = roster["team_id"] == params.home_team_id
    starter = np.asarray(roster["is_starter"], dtype=bool)
    leading = ((margin >= Q3_BLOWOUT_MARGIN)[:, None] & home) | (
        (margin <= -Q3_BLOWOUT_MARGIN)[:, None] & ~home
    )
    room = np.maximum(intended - BLOWOUT_STARTER_FLOOR, 0.0)
    cut = np.where(leading & starter, np.minimum(trim[:, None], room), 0.0)

    minutes = intended.copy()
    for on_side in (home, ~home):
        bench = on_side & ~starter
        if not np.any(bench):
            continue
        side_cut = np.where(on_side, cut, 0.0)
        freed = side_cut.sum(axis=1)
        minutes = minutes - side_cut
        weight = np.where(bench, np.maximum(intended, 0.0), 0.0)
        total = weight.sum(axis=1, keepdims=True)
        count = int(np.count_nonzero(bench))
        equal = np.where(bench, 1.0 / count, 0.0)
        share = np.divide(weight, np.maximum(total, 1e-12))
        share = np.where(total > 0.0, share, equal)
        minutes = minutes + share * freed[:, None]
    return np.maximum(minutes, 0.0)


def _foul_rate(roster: np.ndarray, minutes: np.ndarray, params: GameParameters) -> np.ndarray:
    crew = 1.0 if LEAGUE_FOUL_RATE <= 0.0 else params.crew_foul_rate / LEAGUE_FOUL_RATE
    rate = roster["fouls_per_min"] * minutes * crew * params.crew_ftr_multiplier
    return np.maximum(rate, 0.0)


def _allocate_box(
    params: GameParameters,
    scoring: ScoringDraws,
    roster: np.ndarray,
    minutes: np.ndarray,
    latents: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_sims, n_players = minutes.shape
    points = np.zeros((n_sims, n_players), dtype=np.int64)
    rebounds = np.zeros((n_sims, n_players), dtype=np.int64)
    assists = np.zeros((n_sims, n_players), dtype=np.int64)
    fg3m = np.zeros((n_sims, n_players), dtype=np.int64)
    home = roster["team_id"] == params.home_team_id
    away = roster["team_id"] == params.away_team_id
    _assign_side(
        points, rebounds, assists, fg3m,
        home, minutes, roster, latents,
        *_pools(params.home, params.away, scoring.home_poss, scoring.away_poss, scoring.home_pts),
    )
    _assign_side(
        points, rebounds, assists, fg3m,
        away, minutes, roster, latents,
        *_pools(params.away, params.home, scoring.away_poss, scoring.home_poss, scoring.away_pts),
    )
    return points, rebounds, assists, fg3m


def _assign_side(
    points: np.ndarray,
    rebounds: np.ndarray,
    assists: np.ndarray,
    fg3m: np.ndarray,
    mask: np.ndarray,
    minutes: np.ndarray,
    roster: np.ndarray,
    latents: np.ndarray,
    point_pool: np.ndarray,
    rebound_pool: np.ndarray,
    assist_pool: np.ndarray,
    fg3_pool: np.ndarray,
) -> None:
    if not np.any(mask):
        return
    side_minutes = minutes[:, mask]
    side_roster = roster[mask]
    side_latents = latents[:, mask, :]
    points[:, mask] = largest_remainder(
        _scoring_weights(side_minutes, side_roster, side_latents),
        point_pool,
    )
    rebounds[:, mask] = largest_remainder(
        _share_weight(side_minutes, side_roster["reb_per_min"], side_latents, _REBOUNDS),
        rebound_pool,
    )
    assists[:, mask] = largest_remainder(
        _share_weight(side_minutes, side_roster["ast_per_min"], side_latents, _ASSISTS),
        assist_pool,
    )
    fg3m[:, mask] = largest_remainder(
        _share_weight(side_minutes, side_roster["fg3m_per_min"], side_latents, _FG3M),
        fg3_pool,
    )


def three_make_weight(minutes: np.ndarray | float, fg3m_per_min: np.ndarray | float) -> np.ndarray | float:
    """Threes track minutes times the make rate. A zero rate stays at zero."""
    return np.maximum(minutes, 0.0) * np.maximum(fg3m_per_min, 0.0)


def _scoring_weights(
    minutes: np.ndarray,
    roster: np.ndarray,
    latents: np.ndarray,
) -> np.ndarray:
    """Weight points by minutes times a superlinear scoring rate.

    The exponent applies to points per minute only, so minutes stay linear.
    True-shooting decay (``ts_factor``) scales the weight after that map.
    Ranks 5 through 9 keep a floor proportional to minutes. The lead option
    cannot clear 33% of the team total, and every other option is held
    near 26%.
    """
    ppm = np.maximum(roster["pts_per_min"], 0.0)
    ts_factor = np.maximum(roster["ts_factor"], 0.0)
    rate = np.power(ppm, POINT_SHARE_EXPONENT) * ts_factor
    base = np.maximum(minutes, 0.0) * rate
    shock = latents[:, :, _POINTS]
    multiplier = np.exp(_STAT_LOG_SIGMA * shock - 0.5 * _STAT_LOG_SIGMA**2)
    return _shape_scoring_weights(base * multiplier, minutes)


def _shape_scoring_weights(weights: np.ndarray, minutes: np.ndarray) -> np.ndarray:
    n_sims, n_players = weights.shape
    if n_players == 0 or n_sims == 0:
        return weights
    total = np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
    shares = np.clip(weights, 0.0, None) / total
    shares = _raise_rotation_floors(shares, minutes)
    shares = _cap_point_shares(shares)
    return shares * total


def _raise_rotation_floors(shares: np.ndarray, minutes: np.ndarray) -> np.ndarray:
    """Give rotation ranks 5–9 a point share tied to their minute share."""
    n_sims, n_players = shares.shape
    if n_players < ROTATION_FLOOR_RANK_START:
        return shares
    order = np.argsort(-np.maximum(minutes, 0.0), axis=1)
    rank = np.empty_like(order)
    rank[np.arange(n_sims)[:, None], order] = np.arange(n_players)
    minute_total = np.maximum(minutes.sum(axis=1, keepdims=True), 1e-12)
    minute_share = np.clip(minutes, 0.0, None) / minute_total
    kept = (rank >= ROTATION_FLOOR_RANK_START - 1) & (rank <= ROTATION_FLOOR_RANK_END - 1)
    floors = np.where(kept, ROTATION_MINUTE_FLOOR * minute_share, 0.0)
    floor_sum = floors.sum(axis=1, keepdims=True)
    over = floor_sum.ravel() > 0.45
    floors[over] *= 0.45 / floor_sum[over]
    short = np.clip(floors - shares, 0.0, None)
    need = short.sum(axis=1, keepdims=True)
    if not np.any(need > 1e-8):
        return shares
    shares = shares + short
    surplus = np.clip(shares - floors, 0.0, None)
    surplus_sum = surplus.sum(axis=1, keepdims=True)
    take = np.zeros_like(shares)
    funded = surplus_sum.ravel() > 1e-12
    take[funded] = surplus[funded] / surplus_sum[funded] * need[funded]
    shares = np.clip(shares - take, 0.0, None)
    return shares / np.maximum(shares.sum(axis=1, keepdims=True), 1e-12)


def _cap_point_shares(shares: np.ndarray) -> np.ndarray:
    """Hard ceiling on the lead scorer and a lower ceiling on everyone else."""
    n_sims, n_players = shares.shape
    if n_players == 0:
        return shares
    primary = np.argmax(shares, axis=1)
    caps = np.full_like(shares, SECONDARY_POINT_SHARE_CAP)
    caps[np.arange(n_sims), primary] = POINT_SHARE_CAP
    cap_sum = caps.sum(axis=1, keepdims=True)
    short_roster = cap_sum.ravel() < 1.0 - 1e-9
    caps[short_roster] = caps[short_roster] / cap_sum[short_roster]
    for _step in range(n_players + 1):
        excess = np.clip(shares - caps, 0.0, None)
        extra = excess.sum(axis=1, keepdims=True)
        if float(np.max(extra)) <= 1e-10:
            break
        shares = np.minimum(shares, caps)
        room = np.clip(caps - shares, 0.0, None)
        room_sum = room.sum(axis=1, keepdims=True)
        add = np.zeros_like(shares)
        open_room = room_sum.ravel() > 1e-12
        add[open_room] = room[open_room] / room_sum[open_room] * extra[open_room]
        shares = shares + np.minimum(add, room)
    shares = np.clip(shares, 0.0, caps)
    return shares / np.maximum(shares.sum(axis=1, keepdims=True), 1e-12)


def _share_weight(
    minutes: np.ndarray,
    rate: np.ndarray,
    latents: np.ndarray,
    stat: int,
) -> np.ndarray:
    shock = latents[:, :, stat]
    multiplier = np.exp(_STAT_LOG_SIGMA * shock - 0.5 * _STAT_LOG_SIGMA**2)
    return three_make_weight(minutes, rate) * multiplier


def _pools(
    side: SideParameters,
    opponent: SideParameters,
    poss: np.ndarray,
    opp_poss: np.ndarray,
    points: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    fg3_pct = _fg3_pct(side.efg)
    fg_pct = _fg_pct(side.efg, side.three_par, fg3_pct)
    opp_fg_pct = _fg_pct(opponent.efg, opponent.three_par, _fg3_pct(opponent.efg))
    fga = _fga(poss, side.tov_pct, side.ftr)
    opp_fga = _fga(opp_poss, opponent.tov_pct, opponent.ftr)
    made = np.rint(np.maximum(fga, 0.0) * fg_pct).astype(np.int64)
    threes = np.rint(np.maximum(fga, 0.0) * np.clip(side.three_par, 0.0, 1.0) * fg3_pct).astype(np.int64)
    threes = np.minimum(np.maximum(threes, 0), np.maximum(points, 0) // 3)
    misses = np.maximum(fga, 0.0) * (1.0 - fg_pct)
    opp_misses = np.maximum(opp_fga, 0.0) * (1.0 - opp_fg_pct)
    boards = misses * np.clip(side.oreb_pct, 0.0, 1.0) + opp_misses * np.clip(1.0 - opponent.oreb_pct, 0.0, 1.0)
    rebounds = np.maximum(np.rint(boards).astype(np.int64), 0)
    assists = np.maximum(np.rint(ASSIST_PER_FGM * np.maximum(made, 0)).astype(np.int64), 0)
    return np.maximum(points, 0).astype(np.int64, copy=False), rebounds, assists, threes


def _fga(poss: np.ndarray, tov_pct: float, ftr: float) -> np.ndarray:
    tov = min(max(float(tov_pct), 0.0), 0.95)
    free = max(float(ftr), 0.0)
    return np.asarray(poss, dtype=np.float64) * (1.0 - tov) / (1.0 + OLIVER_FTA_WEIGHT * free)


def _fg_pct(efg: float, three_par: float, fg3_pct: float) -> float:
    raw = float(efg) - 0.5 * max(float(three_par), 0.0) * fg3_pct
    return float(min(max(raw, FG_PCT_MIN), FG_PCT_MAX))


def _fg3_pct(efg: float) -> float:
    if LEAGUE_EFG <= 0.0:
        return LEAGUE_FG3_PCT
    scaled = LEAGUE_FG3_PCT * max(float(efg), 0.0) / LEAGUE_EFG
    return float(min(max(scaled, 0.0), 0.60))


def _empty_draws(n_sims: int) -> PlayerDraws:
    empty_f = np.zeros((n_sims, 0), dtype=np.float64)
    empty_i = np.zeros((n_sims, 0), dtype=np.int64)
    ids = np.zeros(0, dtype=np.int64)
    return PlayerDraws(
        player_id=ids,
        team_id=ids.copy(),
        minutes=empty_f,
        points=empty_i,
        rebounds=empty_i.copy(),
        assists=empty_i.copy(),
        fg3m=empty_i.copy(),
        fouls=empty_i.copy(),
        pra=empty_i.copy(),
    )
