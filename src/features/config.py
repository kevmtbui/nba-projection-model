"""Phase 2 windows, shrinkage strengths, and positional bucket rules."""

from __future__ import annotations

from collections.abc import Sequence

# k in (n * pace_ewma + k * prior) / (n + k); equal blend at 15 season games.
PACE_PRIOR_STRENGTH = 15
PACE_WINDOW_SHORT = 10
PACE_WINDOW_LONG = 15
PACE_EWMA_HALF_LIFE = 10.0
# 48 minutes. pace = 2880 * (poss + opp_poss) / (2 * competitive_seconds).
REGULATION_SECONDS = 2880.0
# Oliver TOV% denominator: FGA + 0.44*FTA + TOV.
OLIVER_FTA_WEIGHT = 0.44

# Most recent seasons that contain a game_date strictly before tip.
RIDGE_SEASONS = 2
RIDGE_ALPHA = 10.0
RIDGE_MIN_BUCKET_FGA = 10

RIM_DISTANCE_FT = 4.0
# Equal-weight mean of per-game rim frequency. Same length as the long pace window.
RIM_WINDOW = PACE_WINDOW_LONG
RIM_SHOT_TYPES = ("dunk", "layup")
ALTITUDE_FT = 4000.0
HCA_PRIOR_STRENGTH = 20
# Baseline home court, points per 100. A thin or broken possession sample is
# pulled toward this number and then clamped, so rest and travel can still
# move the margin without a 4–6 point home floor. Raised from 2.0 to 3.0
# after settled h2h tickets showed away dogs over-projected; the extra
# point is split across home and away ORtg so the game total stays put.
HCA_BASELINE_PER_100 = 3.0
HCA_MIN_PER_100 = 2.5
HCA_MAX_PER_100 = 3.5
REST_DAYS_CAP = 7

USAGE_REDIST_GAMMA = 1.3
TS_SLOPE = -0.15
TS_QUAD = -0.50
ROTATION_MINUTES = 15.0

POSITION_BUCKETS = ("PG", "SG", "Wing", "Big")
FEATURE_SEASON_TYPES = ("Regular Season", "Playoffs")

# Outcomes are known only after tip; history scans drop them.
HISTORY_DROP_COLUMNS = ("home_score", "away_score", "ingested_at")

SLATE_IDENTITY_COLUMNS = (
    "game_id",
    "season",
    "season_type",
    "home_team_id",
    "away_team_id",
    "home_team_tricode",
    "away_team_tricode",
    "arena",
    "is_cup_game",
)

LAKE_ENTITIES = ("games", "possessions", "boxscores", "tracking")


def assign_generic_guards(
    guards: Sequence[tuple[int, float | None]],
) -> dict[int, str]:
    """Map generic G player ids to PG/SG.

    The single highest assist-rate guard is PG. Every remaining generic G,
    including a third guard, is SG.
    """
    if not guards:
        return {}
    # Missing assist rate ranks last. Equal rates: lower player_id is PG.
    ordered = sorted(
        guards,
        key=lambda item: (
            -(item[1] if item[1] is not None else float("-inf")),
            item[0],
        ),
    )
    point_guard_id = ordered[0][0]
    return {
        player_id: "PG" if player_id == point_guard_id else "SG"
        for player_id, _rate in guards
    }
