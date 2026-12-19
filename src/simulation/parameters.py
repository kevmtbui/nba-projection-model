"""Finite game parameters from a matchup vector and a rotation table.

Null rates shrink to the league baseline. ``n = 0`` returns the prior even
when a raw rate is filled. Crew nulls are a zero additive and a foul
multiplier of 1.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import polars as pl

from src.features.config import OLIVER_FTA_WEIGHT
from src.features.schema import ContextBlock, MatchupVector, TeamSide
from src.simulation.config import (
    ALTITUDE_PER_1000,
    B2B_EDGE,
    FG_PCT_MAX,
    FG_PCT_MIN,
    FTR_MULTIPLIER_MAX,
    FTR_MULTIPLIER_MIN,
    LEAGUE_FT_PCT,
    LEAGUE_OREB,
    LEAGUE_PACE,
    LEAGUE_THREE_PAR,
    MILES_PER_1000,
    PACE_MAX,
    PACE_MIN,
    PACE_SIGMA_MIN,
    PACE_SIGMA_PRIOR,
    PM_SPLIT,
    PPP_MAX,
    PPP_MIN,
    RATING_PRIOR_GAMES,
    CREATOR_SCRATCH_ORTG_MAX,
    CUP_ORTG_DROP,
    CUP_PACE_DROP,
    HCA_MAX_PER_100,
    HCA_MIN_PER_100,
    HCA_PRIOR_PER_100,
    REST_PER_DAY,
    SHRINKAGE_STRENGTH,
    THREE_IN_FOUR_EDGE,
    TRANSITION_MAX,
    TRANSITION_MIN,
    TRANSITION_WEIGHT,
    TS_TO_ORTG,
    TZ_EDGE,
)
from src.simulation.priors import LeagueBaseline, cap_rotation, empty_players, fallback_baseline

# A real NBA game pace sits near 98–100. Estimates outside this band are a
# broken clock (zero-duration possessions), not a fast or slow team.
_PACE_TRUST_LO = 70.0
_PACE_TRUST_HI = 130.0
# Shrunk paces under 99 are halfway back to the league 100. A 94-possession
# estimate becomes 97, and 97 * 1.175 PPP is about 114 points per team.
_SLOW_PACE = 99.0
# Modern team floors. A sample below these is missing makes, threes, or boards.
_FT_PCT_FLOOR = 0.65
_OREB_FLOOR = 0.15
_THREE_PAR_FLOOR = 0.25

PLAYER_DTYPE = np.dtype(
    [
        ("player_id", np.int64),
        ("team_id", np.int64),
        ("mpg", np.float64),
        ("usage", np.float64),
        ("pts_per_min", np.float64),
        ("reb_per_min", np.float64),
        ("ast_per_min", np.float64),
        ("fg3m_per_min", np.float64),
        ("fouls_per_min", np.float64),
        ("is_starter", np.bool_),
        ("ts_factor", np.float64),
    ]
)


@dataclass(frozen=True)
class SideParameters:
    """One side's shrunk efficiency and points per 100 after context and injuries."""

    efg: float
    tov_pct: float
    oreb_pct: float
    ftr: float
    ft_pct: float
    three_par: float
    ppp: float
    ortg: float
    season_games: int


@dataclass(frozen=True)
class GameParameters:
    """Arrays the scoring kernel can draw without touching the lake."""

    game_id: str
    season: str
    home_team_id: int
    away_team_id: int
    pace_mu: float
    pace_sigma: float
    edge_per_100: float
    crew_foul_rate: float
    crew_ftr_multiplier: float
    home: SideParameters
    away: SideParameters
    players: np.ndarray
    player_names: tuple[str, ...]


def prepare_game(
    matchup: MatchupVector,
    players: pl.DataFrame | None = None,
    baseline: LeagueBaseline | None = None,
) -> GameParameters:
    """Named matchup fields in, finite pace and offensive ratings out."""
    prior = baseline if baseline is not None else fallback_baseline()
    rotation = cap_rotation(players) if players is not None else empty_players()
    edge = context_edge_per_100(matchup.context)
    home_own, home_conceded = injury_ortg_split(matchup.home)
    away_own, away_conceded = injury_ortg_split(matchup.away)
    home = _side_rates(matchup.home, matchup.away, prior)
    away = _side_rates(matchup.away, matchup.home, prior)
    home_ortg = 100.0 * home.ppp + 0.5 * edge + home_own + away_conceded
    away_ortg = 100.0 * away.ppp - 0.5 * edge + away_own + home_conceded
    pace_mu = _pace_mu(matchup, prior)
    if matchup.context.is_cup_game:
        # Tournament intensity: both offenses drop 3.8 points per 100 and the
        # game loses 1.2 possessions. At a 100-possession pace the efficiency
        # piece is about 7.6 total points; the pace piece adds the rest.
        home_ortg -= CUP_ORTG_DROP
        away_ortg -= CUP_ORTG_DROP
        pace_mu = float(min(max(pace_mu - CUP_PACE_DROP, PACE_MIN), PACE_MAX))
    # A scratched primary creator is already off the rotation. Softmax usage
    # does not move team points, so take the bounded penalty off this ORtg.
    home_ortg -= _scratch_ortg(rotation, matchup.home_team_id)
    away_ortg -= _scratch_ortg(rotation, matchup.away_team_id)
    names, array = _player_array(rotation, matchup.home_team_id, matchup.away_team_id)
    prepared = GameParameters(
        game_id=matchup.game_id,
        season=matchup.season,
        home_team_id=matchup.home_team_id,
        away_team_id=matchup.away_team_id,
        pace_mu=pace_mu,
        pace_sigma=_pace_sigma(matchup, prior),
        edge_per_100=edge,
        crew_foul_rate=_crew_foul_rate(matchup.context, prior),
        crew_ftr_multiplier=_crew_ftr_multiplier(matchup.context, prior),
        home=_replace_ortg(home, home_ortg),
        away=_replace_ortg(away, away_ortg),
        players=array,
        player_names=names,
    )
    _require_finite(prepared)
    return prepared


def shrink(
    observed: float | None,
    prior: float,
    n: int,
    k: int = SHRINKAGE_STRENGTH,
) -> float:
    """``(n * observed + k * prior) / (n + k)``. ``n = 0`` returns the prior."""
    if n < 0:
        raise ValueError("n must be non-negative")
    if k <= 0:
        raise ValueError("k must be positive")
    number = _finite(observed)
    if n == 0 or number is None:
        return prior
    return (n * number + k * prior) / (n + k)


def structural_ppp(
    efg: float,
    tov_pct: float,
    oreb_pct: float,
    ftr: float,
    ft_pct: float,
    three_par: float,
    fg3_pct: float,
) -> float:
    """Oliver PPP. Points per shot-denominator, divided by possessions per that denominator.

    ``FG% = eFG - 0.5 * 3PAr * 3P%``. Empty-denominator inputs are clipped, and
    the result stays inside ``[PPP_MIN, PPP_MAX]``.
    """
    efg = min(max(efg, 0.0), 1.0)
    tov_pct = min(max(tov_pct, 0.0), 0.95)
    oreb_pct = min(max(oreb_pct, 0.0), 0.95)
    ftr = max(ftr, 0.0)
    ft_pct = min(max(ft_pct, 0.0), 1.0)
    three_par = min(max(three_par, 0.0), 1.0)
    fg3_pct = min(max(fg3_pct, 0.0), 1.0)
    shot_denom = 1.0 + OLIVER_FTA_WEIGHT * ftr
    fga_per_s = (1.0 - tov_pct) / shot_denom
    pts_per_s = fga_per_s * (2.0 * efg + ft_pct * ftr)
    fg_pct = min(max(efg - 0.5 * three_par * fg3_pct, FG_PCT_MIN), FG_PCT_MAX)
    poss_per_s = 1.0 - oreb_pct * (1.0 - fg_pct) * fga_per_s
    if poss_per_s <= 1e-6:
        return PPP_MAX
    return float(min(max(pts_per_s / poss_per_s, PPP_MIN), PPP_MAX))


def ensure_home_court(matchup: MatchupVector) -> MatchupVector:
    """Keep home court on a ``+3.0`` baseline, inside ``[+2.5, +3.5]``.

    A missing sample becomes ``+3.0`` points per 100. A computed edge outside
    ``[+2.5, +3.5]`` is pulled onto that band so a thin possession history
    cannot print a 4–6 point home edge. Rest, travel, and crew adjustments
    are applied later and are not part of this clamp. ``prepare_game`` splits
    the edge evenly across home and away ORtg, so the extra home point does
    not move the projected total.
    """
    raw = _finite(matchup.context.hca_pts_per_100)
    if raw is None:
        hca = HCA_PRIOR_PER_100
    else:
        hca = min(max(raw, HCA_MIN_PER_100), HCA_MAX_PER_100)
    if raw is not None and abs(raw - hca) <= 1e-12:
        return matchup
    context = matchup.context.model_copy(update={"hca_pts_per_100": hca})
    return matchup.model_copy(update={"context": context})


def context_edge_per_100(context: ContextBlock) -> float:
    """Home minus away, points per 100. A null flag or rate contributes 0."""
    edge = _zero(context.hca_pts_per_100) + _zero(context.crew_home_bias)
    edge += REST_PER_DAY * _zero(context.rest_diff)
    edge += B2B_EDGE * (_flag(context.away_b2b) - _flag(context.home_b2b))
    edge += THREE_IN_FOUR_EDGE * (_flag(context.away_3in4) - _flag(context.home_3in4))
    edge -= MILES_PER_1000 * (_zero(context.home_miles) - _zero(context.away_miles)) / 1000.0
    edge -= TZ_EDGE * (_zero(context.home_tz_crossed) - _zero(context.away_tz_crossed))
    if context.is_altitude:
        edge += (
            ALTITUDE_PER_1000
            * (_zero(context.elevation_delta_away) - _zero(context.elevation_delta_home))
            / 1000.0
        )
    return edge


def injury_ortg_split(side: TeamSide) -> tuple[float, float]:
    """Own offensive-rating delta and the delta conceded to the opponent.

    The TS shift maps at 1.9 points per possession. Removed plus-minus is
    damped by ``usage_lost`` and split evenly across the two ratings.
    """
    removed = PM_SPLIT * float(side.usage_lost) * float(side.pm100_removed)
    return TS_TO_ORTG * float(side.ts_delta) - removed, removed


def _side_rates(offense: TeamSide, defense: TeamSide, baseline: LeagueBaseline) -> SideParameters:
    efg = _projected_efg(offense, defense, baseline)
    tov_pct = _blended(
        offense.tov_pct,
        defense.tov_forced,
        baseline.tov_pct,
        offense.season_games,
        defense.season_games,
    )
    oreb_pct = _blended(
        offense.oreb_pct,
        _complement(defense.dreb_pct),
        baseline.oreb_pct,
        offense.season_games,
        defense.season_games,
    )
    ftr = _blended(
        offense.ftr,
        defense.ftr_allowed,
        baseline.ftr,
        offense.season_games,
        defense.season_games,
    )
    ft_pct = shrink(offense.ft_pct, baseline.ft_pct, offense.season_games)
    three_par = _blended(
        offense.three_par,
        defense.three_par_allowed,
        baseline.three_par,
        offense.season_games,
        defense.season_games,
    )
    # A feed that drops made free throws, threes, or offensive rebounds
    # reports rates no NBA team posts. Put the league identity back before PPP.
    if ft_pct < _FT_PCT_FLOOR:
        ft_pct = LEAGUE_FT_PCT
    if oreb_pct < _OREB_FLOOR:
        oreb_pct = LEAGUE_OREB
    if three_par < _THREE_PAR_FLOOR:
        three_par = LEAGUE_THREE_PAR
    if _has_factor_sample(offense, defense):
        ppp = structural_ppp(efg, tov_pct, oreb_pct, ftr, ft_pct, three_par, baseline.fg3_pct)
    else:
        ppp = baseline.ppp
    ppp = _blend_buckets(ppp, offense, baseline)
    ppp = _anchor_ppp(ppp, offense.season_games, baseline.ppp)
    return SideParameters(
        efg=efg,
        tov_pct=tov_pct,
        oreb_pct=oreb_pct,
        ftr=ftr,
        ft_pct=ft_pct,
        three_par=three_par,
        ppp=ppp,
        ortg=100.0 * ppp,
        season_games=offense.season_games,
    )


def _projected_efg(offense: TeamSide, defense: TeamSide, baseline: LeagueBaseline) -> float:
    shrunk = _blended(
        offense.efg,
        defense.efg_allowed,
        baseline.efg,
        offense.season_games,
        defense.season_games,
    )
    hats = [offense.efg_hat_pg, offense.efg_hat_sg, offense.efg_hat_wing, offense.efg_hat_big]
    finite = [hat for hat in hats if _finite(hat) is not None]
    if not finite:
        return shrunk
    hat = sum(finite) / len(finite)
    games = max(int(offense.season_games), 0)
    if games <= 0:
        return hat
    # The box rate is already shrunk once. Blend the positional hat with that
    # rate on the same 8-game prior as PPP, so a hot or cold offense is not
    # flattened back to the league mean a second time.
    return _blended_efg(hat, shrunk, games)


def _blended_efg(hat: float, shrunk: float, season_games: int) -> float:
    """Pull a positional eFG hat toward the shrunk box rate.

    ``RATING_PRIOR_GAMES`` is the weight on the box rate. A shorter prior
    leaves more of the hat, which is what separates a high-scoring offense
    from a rebuilding one.
    """
    games = max(int(season_games), 0)
    weight = float(RATING_PRIOR_GAMES)
    return (games * float(hat) + weight * float(shrunk)) / (games + weight)


def _anchor_ppp(ppp: float, season_games: int, prior: float) -> float:
    """Pull a sampled offensive rating toward the league points-per-possession prior."""
    games = max(int(season_games), 0)
    if games <= 0:
        return float(min(max(ppp, PPP_MIN), PPP_MAX))
    weight = float(RATING_PRIOR_GAMES)
    anchored = (games * float(ppp) + weight * float(prior)) / (games + weight)
    return float(min(max(anchored, PPP_MIN), PPP_MAX))


def _blended(
    offense: float | None,
    defense: float | None,
    prior: float,
    n_offense: int,
    n_defense: int,
) -> float:
    if _finite(offense) is None and _finite(defense) is None:
        return prior
    return 0.5 * (shrink(offense, prior, n_offense) + shrink(defense, prior, n_defense))


def _has_factor_sample(offense: TeamSide, defense: TeamSide) -> bool:
    """Hats count at n = 0. A raw rate counts only after a season game."""
    if any(
        _finite(value) is not None
        for value in (
            offense.efg_hat_pg,
            offense.efg_hat_sg,
            offense.efg_hat_wing,
            offense.efg_hat_big,
        )
    ):
        return True
    return _side_has_sample(offense) or _side_has_sample(defense, defensive=True)


def _side_has_sample(side: TeamSide, *, defensive: bool = False) -> bool:
    if side.season_games <= 0:
        return False
    if defensive:
        values = (
            side.efg_allowed,
            side.tov_forced,
            side.dreb_pct,
            side.ftr_allowed,
            side.three_par_allowed,
        )
    else:
        values = (side.efg, side.tov_pct, side.oreb_pct, side.ftr, side.ft_pct, side.three_par)
    return any(_finite(value) is not None for value in values)


def _blend_buckets(ppp: float, offense: TeamSide, baseline: LeagueBaseline) -> float:
    transition = _finite(offense.transition_ppp)
    halfcourt = _finite(offense.halfcourt_ppp)
    if transition is None or halfcourt is None:
        return float(min(max(ppp, PPP_MIN), PPP_MAX))
    ratio = _finite(offense.live_dead_tov_ratio)
    if ratio is not None and ratio > 0.0 and baseline.live_dead_ratio > 0.0:
        weight = TRANSITION_WEIGHT * math.sqrt(ratio / baseline.live_dead_ratio)
    else:
        weight = TRANSITION_WEIGHT
    weight = min(max(weight, TRANSITION_MIN), TRANSITION_MAX)
    mixed = weight * transition + (1.0 - weight) * halfcourt
    blended = 0.5 * ppp + 0.5 * mixed
    return float(min(max(blended, PPP_MIN), PPP_MAX))


def _pace_mu(matchup: MatchupVector, baseline: LeagueBaseline) -> float:
    raw = _raw_pace(matchup, baseline)
    if _pace_broken(raw):
        return LEAGUE_PACE
    if _underlying_pace(matchup, baseline) < _SLOW_PACE:
        raw = 0.5 * raw + 0.5 * LEAGUE_PACE
    return float(min(max(raw, PACE_MIN), PACE_MAX))


def _pace_sigma(matchup: MatchupVector, baseline: LeagueBaseline) -> float:
    if _pace_broken(_raw_pace(matchup, baseline)):
        return PACE_SIGMA_PRIOR
    variances = [
        value
        for value in (_finite(matchup.home.pace_var_15), _finite(matchup.away.pace_var_15))
        if value is not None and value > 0.0
    ]
    variance = baseline.pace_var if not variances else sum(variances) / len(variances)
    sigma = math.sqrt(variance) if variance > 0.0 else math.sqrt(baseline.pace_var)
    return max(sigma, PACE_SIGMA_MIN)


def _raw_pace(matchup: MatchupVector, baseline: LeagueBaseline) -> float:
    return _underlying_pace(matchup, baseline) + _zero(matchup.context.crew_pace_delta)


def _underlying_pace(matchup: MatchupVector, baseline: LeagueBaseline) -> float:
    """Possession estimate before the crew nudge.

    ``expected_pace`` is the mean of the two shrunk team paces. When that
    field is empty, use the same mean, and the league pace if either side
    is missing.
    """
    expected = _finite(matchup.pace.expected_pace)
    if expected is not None:
        return expected
    home = _finite(matchup.home.pace_shrunk)
    away = _finite(matchup.away.pace_shrunk)
    if home is None or away is None:
        return baseline.pace
    return 0.5 * (home + away)


def _pace_broken(raw: float) -> bool:
    """True when the possession clock cannot be an NBA pace."""
    return raw < _PACE_TRUST_LO or raw > _PACE_TRUST_HI


def _crew_foul_rate(context: ContextBlock, baseline: LeagueBaseline) -> float:
    rate = _finite(context.crew_foul_rate)
    if rate is None:
        return baseline.foul_rate
    return rate


def _crew_ftr_multiplier(context: ContextBlock, baseline: LeagueBaseline) -> float:
    delta = _finite(context.crew_ftr_delta)
    if delta is None or baseline.ftr <= 0.0:
        return 1.0
    return float(min(max(1.0 + delta / baseline.ftr, FTR_MULTIPLIER_MIN), FTR_MULTIPLIER_MAX))


def _player_array(
    players: pl.DataFrame,
    home_team_id: int,
    away_team_id: int,
) -> tuple[tuple[str, ...], np.ndarray]:
    roster = players.filter(pl.col("team_id").is_in([home_team_id, away_team_id]))
    if roster.is_empty():
        return (), np.empty(0, dtype=PLAYER_DTYPE)
    ordered = roster.with_columns(
        pl.when(pl.col("team_id") == home_team_id).then(0).otherwise(1).alias("side")
    ).sort(["side", "minutes", "player_id"], descending=[False, True, False])
    records = [
        (
            int(row["player_id"]),
            int(row["team_id"]),
            float(row["mpg"]),
            float(row["usage"]),
            float(row["pts_per_min"]),
            float(row["reb_per_min"]),
            float(row["ast_per_min"]),
            float(row["fg3m_per_min"]),
            float(row["fouls_per_min"]),
            bool(row["is_starter"]),
            _ts_factor(row),
        )
        for row in ordered.iter_rows(named=True)
    ]
    names = tuple(str(row["player_name"]) for row in ordered.iter_rows(named=True))
    return names, np.array(records, dtype=PLAYER_DTYPE)


def _ts_factor(row: dict[str, object]) -> float:
    value = row.get("ts_factor")
    if value is None:
        return 1.0
    try:
        factor = float(value)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(factor) or factor <= 0.0:
        return 1.0
    return factor


def _scratch_ortg(rotation: pl.DataFrame, team_id: int) -> float:
    """ORtg points already computed for a scratched creator on ``team_id``."""
    if rotation.is_empty() or "scratch_ortg" not in rotation.columns:
        return 0.0
    side = rotation.filter(pl.col("team_id") == team_id)
    if side.is_empty():
        return 0.0
    value = side.get_column("scratch_ortg").max()
    number = _finite(value)
    if number is None or number <= 0.0:
        return 0.0
    return min(number, CREATOR_SCRATCH_ORTG_MAX)


def _replace_ortg(side: SideParameters, ortg: float) -> SideParameters:
    return SideParameters(
        efg=side.efg,
        tov_pct=side.tov_pct,
        oreb_pct=side.oreb_pct,
        ftr=side.ftr,
        ft_pct=side.ft_pct,
        three_par=side.three_par,
        ppp=side.ppp,
        ortg=ortg,
        season_games=side.season_games,
    )


def _complement(value: object) -> float | None:
    number = _finite(value)
    if number is None:
        return None
    return min(max(1.0 - number, 0.0), 1.0)


def _flag(value: bool | None) -> float:
    if value:
        return 1.0
    return 0.0


def _zero(value: object) -> float:
    number = _finite(value)
    return 0.0 if number is None else number


def _finite(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _require_finite(prepared: GameParameters) -> None:
    values = (
        prepared.pace_mu,
        prepared.pace_sigma,
        prepared.edge_per_100,
        prepared.crew_foul_rate,
        prepared.crew_ftr_multiplier,
        prepared.home.efg,
        prepared.home.ppp,
        prepared.home.ortg,
        prepared.away.efg,
        prepared.away.ppp,
        prepared.away.ortg,
    )
    if any(not math.isfinite(value) for value in values):
        raise ValueError("game parameters must be finite")
    if prepared.players.size and not np.isfinite(prepared.players["usage"]).all():
        raise ValueError("player usage must be finite")

