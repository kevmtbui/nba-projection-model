"""League priors, shrinkage, and the regulation-game calibration surface."""

from __future__ import annotations

import numpy as np

from src.features.config import (
    HCA_BASELINE_PER_100 as HCA_PRIOR_PER_100,
    HCA_MAX_PER_100,
    HCA_MIN_PER_100,
)

# (n * observed + k * prior) / (n + k). n = 0 returns the prior.
SHRINKAGE_STRENGTH = 15

N_SIMS = 10_000
QUANTILE_GRID = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)

# Possessions per 48 minutes. pace_var_15 is a game-level variance, so the
# prior sigma is the scale of one game, floored so a two-game sample cannot
# collapse the possession draw.
LEAGUE_PACE = 100.0
PACE_SIGMA_PRIOR = 4.5
# A short sample cannot pull game-to-game possession noise below this.
# With the scoring residual scale, a 4-possession floor keeps game totals
# near a 17–19 point standard deviation.
PACE_SIGMA_MIN = 4.0
PACE_MIN = 88.0
PACE_MAX = 112.0

# Opening-night scoring mean when no factor, hat, or bucket PPP is finite.
# 117.5 points per 100 possessions. A ~97-pace matchup is about 114 points
# per team and a 228 total. Raw play-by-play rows are not allowed to
# replace it with a ~105 offensive rating.
LEAGUE_ORTG = 117.5
LEAGUE_PPP = LEAGUE_ORTG / 100.0
PPP_MIN = 0.70
PPP_MAX = 1.55
# League baseline PPP stays inside [1.165, 1.185]. A possession dump that
# still contains uncleaned play-by-play rows reports ~1.05 and is lifted
# to the floor.
PPP_BASELINE_MIN = 1.165
PPP_BASELINE_MAX = 1.185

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
# Quarter draws are nearly independent, so the raw margin standard deviation
# sits near 16. Scaling each quarter's residual toward its mean leaves the
# shared pace shock in the total and puts spreads near 12–13.5 points.
SCORE_RESIDUAL_SCALE = 0.78

MAX_OT = 4
OT_SECONDS = 300.0

BLOWOUT_MARGIN = 18.0
BLOWOUT_STARTER_MINUTES_LOST = 8.0
BLOWOUT_STARTER_FLOOR = 12.0
# Teammate correlation induced by one shared normal factor.
TEAM_FACTOR_CORR = 0.15

ROTATION_LIMIT = 10
STARTER_SHARE = 0.5

# Vacated usage is softmax-spread across the active rotation, then clipped.
# A 36% share is the top of a realistic injury game; the rest stays with
# secondary and bench creators. Temperature is on the usage scale: higher
# values flatten the split so one star does not absorb the whole vacancy.
USAGE_CAP = 0.36
USAGE_REDIST_TEMPERATURE = 0.45
# Softmax redistribution gives a scratched creator's possessions to the rest
# of the rotation at nearly the same efficiency, so team ORtg barely moves.
# The penalty below is subtracted from that side's offensive rating. It rises
# smoothly from 0 at the usage and assist floors to CREATOR_SCRATCH_ORTG_MAX
# for a top-usage or high-assist creator who has actually been in the team
# sample. A player who appeared in only a small share of that sample is
# damped, because the season rating already excludes a long-term absence.
# CREATOR_SCRATCH_ORTG_MAX is the calibration knob for settled late scratches.
CREATOR_SCRATCH_ORTG_MAX = 2.5
CREATOR_USAGE_LO = 0.16
CREATOR_USAGE_HI = 0.24
CREATOR_AST_PER_MIN_LO = 0.12
CREATOR_AST_PER_MIN_HI = 0.20
# League true shooting. Usage above a player's baseline decays TS% with the
# roster slope, and that decay scales only the point weight.
LEAGUE_TS = 0.575
TS_FACTOR_FLOOR = 0.85
# Current-season games at which current form and multi-season history tie.
# A partial season stays mostly on the prior two seasons.
FORM_PRIOR_GAMES = 40.0
# Games of league-mean PPP and eFG mixed into a team that already has a sample.
# 8 lets a fast offense reach a 230–238 total and a slow one stay near 216–222
# while the anchor stays near 1.175 PPP. Opening night (zero games) keeps the
# structural or hat rating.
RATING_PRIOR_GAMES = 8.0
# Rotation scoring rate. 0.45 points per minute is about 16 points in 35 minutes.
PTS_PER_MIN_PRIOR = 0.45
# A 60-minute rookie is still two-thirds of the way back to 0.45. A multi-season
# star, with thousands of minutes, is no longer flattened toward that rate.
PTS_PER_MIN_PRIOR_MINUTES = 120.0
# Superlinear in points per minute and linear in minutes, then share caps.
# 1.25 puts a 0.85–0.95 ppm star near 27–32 points on a 114-point team,
# a 0.65–0.75 ppm second option near 20–24, and a 0.35–0.45 ppm starter
# in the 4–5 slots near 9–13.
POINT_SHARE_EXPONENT = 1.25
POINT_SHARE_CAP = 0.33
SECONDARY_POINT_SHARE_CAP = 0.26
# Ranks are 1-based by minutes. These players keep a minute-proportional floor.
ROTATION_FLOOR_RANK_START = 5
ROTATION_FLOOR_RANK_END = 9
ROTATION_MINUTE_FLOOR = 0.20
# Home court is +2.0 points per 100, clamped to [1.5, 2.5]. The names are
# imported above so existing callers can keep reading them from this module.
assert HCA_MIN_PER_100 <= HCA_PRIOR_PER_100 <= HCA_MAX_PER_100
# NBA Cup / knockout games play like a half-court series: each offense loses
# 3.8 points per 100 (~7.6 total points at a 100-possession pace) and the
# possession mean tightens by 1.2.
CUP_ORTG_DROP = 3.8
CUP_PACE_DROP = 1.2
# End-of-Q3 blowout. |margin| >= 18 trims starter minutes by
# clip(|margin| - 15, 6, 9) and hands those minutes to the bench.
Q3_BLOWOUT_MARGIN = 18.0
Q3_BLOWOUT_BASE = 15.0
Q3_BLOWOUT_TRIM_MIN = 6.0
Q3_BLOWOUT_TRIM_MAX = 9.0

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
