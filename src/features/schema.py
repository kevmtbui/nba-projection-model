"""Pre-tip matchup vector contract.

Missing rates stay None on the nested object and NaN in ``vector``.
Injury redistribution defaults to 0 when no absence is reported.
"""

from __future__ import annotations

import math
from datetime import date

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


SIDE_FEATURE_COLUMNS = (
    "pace_10",
    "pace_15",
    "pace_ewma",
    "pace_shrunk",
    "pace_var_15",
    "season_games",
    "efg",
    "tov_pct",
    "oreb_pct",
    "ftr",
    "ft_pct",
    "pts_per_oreb",
    "efg_allowed",
    "tov_forced",
    "dreb_pct",
    "ftr_allowed",
    "three_par",
    "rim_freq",
    "rim_freq_allowed",
    "three_par_allowed",
    "ppp_live_tov",
    "ppp_missed_fg",
    "ppp_made_fg",
    "ppp_deadball",
    "transition_ppp",
    "halfcourt_ppp",
    "live_dead_tov_ratio",
    "trans_pts_conceded",
    "efg_hat_pg",
    "efg_hat_sg",
    "efg_hat_wing",
    "efg_hat_big",
    "usage_lost",
    "ts_delta",
    "pm100_removed",
)

GAME_FEATURE_COLUMNS = (
    "expected_pace",
    "pace_delta",
    "hca_pts_per_100",
    "rest_diff",
    "home_b2b",
    "away_b2b",
    "home_3in4",
    "away_3in4",
    "home_miles",
    "away_miles",
    "home_tz_crossed",
    "away_tz_crossed",
    "elevation_ft",
    "elevation_delta_home",
    "elevation_delta_away",
    "is_altitude",
    "crew_foul_rate",
    "crew_ftr_delta",
    "crew_pace_delta",
    "crew_home_bias",
)

FEATURE_COLUMNS = (
    *GAME_FEATURE_COLUMNS,
    *(f"home_{name}" for name in SIDE_FEATURE_COLUMNS),
    *(f"away_{name}" for name in SIDE_FEATURE_COLUMNS),
)


class PaceBlock(BaseModel):
    """Game tempo known before tip. Null when neither side has prior games."""

    model_config = ConfigDict(str_strip_whitespace=True)

    expected_pace: float | None = None
    pace_delta: float | None = None


class TeamSide(BaseModel):
    """One team's pre-tip rates. Usage deltas are 0 with no reported absence."""

    model_config = ConfigDict(str_strip_whitespace=True)

    pace_10: float | None = None
    pace_15: float | None = None
    pace_ewma: float | None = None
    pace_shrunk: float | None = None
    pace_var_15: float | None = None
    season_games: int = 0
    efg: float | None = None
    tov_pct: float | None = None
    oreb_pct: float | None = None
    ftr: float | None = None
    ft_pct: float | None = None
    pts_per_oreb: float | None = None
    efg_allowed: float | None = None
    tov_forced: float | None = None
    dreb_pct: float | None = None
    ftr_allowed: float | None = None
    three_par: float | None = None
    rim_freq: float | None = None
    rim_freq_allowed: float | None = None
    three_par_allowed: float | None = None
    ppp_live_tov: float | None = None
    ppp_missed_fg: float | None = None
    ppp_made_fg: float | None = None
    ppp_deadball: float | None = None
    transition_ppp: float | None = None
    halfcourt_ppp: float | None = None
    live_dead_tov_ratio: float | None = None
    trans_pts_conceded: float | None = None
    efg_hat_pg: float | None = None
    efg_hat_sg: float | None = None
    efg_hat_wing: float | None = None
    efg_hat_big: float | None = None
    usage_lost: float = 0.0
    ts_delta: float = 0.0
    pm100_removed: float = 0.0


class ContextBlock(BaseModel):
    """Rest, travel, altitude, and optional crew residuals."""

    model_config = ConfigDict(str_strip_whitespace=True)

    hca_pts_per_100: float | None = None
    rest_diff: float | None = None
    home_b2b: bool | None = None
    away_b2b: bool | None = None
    home_3in4: bool | None = None
    away_3in4: bool | None = None
    home_miles: float | None = None
    away_miles: float | None = None
    home_tz_crossed: float | None = None
    away_tz_crossed: float | None = None
    elevation_ft: float | None = None
    elevation_delta_home: float | None = None
    elevation_delta_away: float | None = None
    is_altitude: bool | None = None
    crew_foul_rate: float | None = None
    crew_ftr_delta: float | None = None
    crew_pace_delta: float | None = None
    crew_home_bias: float | None = None


class MatchupVector(BaseModel):
    """One slate game. ``vector`` is aligned to FEATURE_COLUMNS."""

    model_config = ConfigDict(str_strip_whitespace=True)

    game_id: str
    season: str
    home_team_id: int
    away_team_id: int
    pace: PaceBlock = Field(default_factory=PaceBlock)
    home: TeamSide = Field(default_factory=TeamSide)
    away: TeamSide = Field(default_factory=TeamSide)
    context: ContextBlock = Field(default_factory=ContextBlock)
    vector: list[float] = Field(default_factory=list)

    @field_validator("game_id")
    @classmethod
    def normalize_game_id(cls, value: str) -> str:
        return value.strip().zfill(10)

    @field_validator("home_team_id", "away_team_id")
    @classmethod
    def validate_team_id(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("team_id must be positive")
        return value

    @model_validator(mode="after")
    def align_vector(self) -> MatchupVector:
        self.vector = feature_vector(self)
        return self


class MatchupSlate(BaseModel):
    """Validated pre-tip dictionary for one slate date."""

    model_config = ConfigDict(str_strip_whitespace=True)

    target_date: date
    feature_cutoff: date
    games: dict[str, MatchupVector] = Field(default_factory=dict)

    @model_validator(mode="after")
    def cutoff_is_target_date(self) -> MatchupSlate:
        if self.feature_cutoff != self.target_date:
            raise ValueError("feature_cutoff must equal target_date")
        return self


def feature_vector(matchup: MatchupVector) -> list[float]:
    """Flatten a matchup into FEATURE_COLUMNS. None becomes NaN."""
    values: dict[str, object] = {
        "expected_pace": matchup.pace.expected_pace,
        "pace_delta": matchup.pace.pace_delta,
    }
    values.update(matchup.context.model_dump())
    for prefix, side in (("home", matchup.home), ("away", matchup.away)):
        for name, value in side.model_dump().items():
            values[f"{prefix}_{name}"] = value
    return [_as_feature_float(values[column]) for column in FEATURE_COLUMNS]


def _as_feature_float(value: object) -> float:
    if value is None:
        return math.nan
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    return float(value)
