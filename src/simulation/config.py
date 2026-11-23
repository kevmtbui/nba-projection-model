"""League priors, shrinkage, and the regulation-game calibration surface."""

from __future__ import annotations

import numpy as np

# (n * observed + k * prior) / (n + k). n = 0 returns the prior.
SHRINKAGE_STRENGTH = 15

N_SIMS = 10_000
QUANTILE_GRID = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)

# Possessions per 48 minutes. pace_var_15 is a game-level variance, so the
# prior sigma is the scale of one game, floored so a two-game sample cannot
# collapse the possession draw.
LEAGUE_PACE = 100.0
PACE_SIGMA_PRIOR = 4.5
PACE_SIGMA_MIN = 2.5
PACE_MIN = 88.0
PACE_MAX = 112.0

# Opening-night scoring mean when no factor, hat, or bucket PPP is finite.
LEAGUE_ORTG = 110.0
LEAGUE_PPP = LEAGUE_ORTG / 100.0
PPP_MIN = 0.70
PPP_MAX = 1.55

LEAGUE_EFG = 0.545
LEAGUE_TOV = 0.128
LEAGUE_OREB = 0.25
LEAGUE_FTR = 0.25
LEAGUE_FT_PCT = 0.780
LEAGUE_THREE_PAR = 0.39
LEAGUE_FG3_PCT = 0.365
LEAGUE_LIVE_DEAD = 1.0
LEAGUE_PTS_PER_OREB = 1.1
# Box fouls / competitive possessions, both teams. About 40 fouls / 200 trips.
LEAGUE_FOUL_RATE = 0.20

# FG% = eFG - 0.5 * 3PAr * 3P%, then clipped. The clip stops a hat eFG from
# implying a make rate outside a shot-mix identity.
FG_PCT_MIN = 0.35
FG_PCT_MAX = 0.65

# Context edge is points per 100, home minus away.
REST_PER_DAY = 0.40
B2B_EDGE = 2.0
THREE_IN_FOUR_EDGE = 1.0
MILES_PER_1000 = 0.15
TZ_EDGE = 0.40
ALTITUDE_PER_1000 = 0.30

# 100 * 1.9: a true-shooting point is about 1.9 points per possession.
TS_TO_ORTG = 190.0
# Removed on-court plus-minus, damped by usage_lost, split offense/defense.
PM_SPLIT = 0.5

TRANSITION_WEIGHT = 0.15
TRANSITION_MIN = 0.08
TRANSITION_MAX = 0.28

# Shared environment shock on top of the shared pace draw.
# Corr(z_home, z_away) = ENV_CORR. The log multiplier is mean-unbiased.
ENV_CORR = 0.25
LOG_EFFICIENCY_SIGMA = 0.03
# Negative-binomial variance / mean for a quarter point total.
SCORE_OVERDISPERSION = 1.15

MAX_OT = 4
OT_SECONDS = 300.0

BLOWOUT_MARGIN = 18.0
BLOWOUT_STARTER_MINUTES_LOST = 8.0
BLOWOUT_STARTER_FLOOR = 12.0
# Teammate correlation induced by one shared normal factor.
TEAM_FACTOR_CORR = 0.15

ROTATION_LIMIT = 10
STARTER_SHARE = 0.5

FTR_MULTIPLIER_MIN = 0.75
FTR_MULTIPLIER_MAX = 1.35
FOUL_SCALE_4 = 0.90
FOUL_SCALE_5 = 0.78
FOUL_OUT = 6

ASSIST_PER_FGM = 0.60


def foul_minute_scale(fouls: np.ndarray) -> np.ndarray:
    """Fraction of planned minutes remaining after a foul count.

    4 fouls keep 0.90, 5 keep 0.78, and 6 or more keep ``6 / (fouls + 1)``,
    the conditional time of the sixth foul in a Poisson process.
    """
    count = np.asarray(fouls, dtype=np.float64)
    scale = np.ones(count.shape, dtype=np.float64)
    scale = np.where(count >= 4, FOUL_SCALE_4, scale)
    scale = np.where(count >= 5, FOUL_SCALE_5, scale)
    return np.where(count >= FOUL_OUT, FOUL_OUT / (count + 1.0), scale)
