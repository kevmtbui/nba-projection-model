"""Possession-level play contracts with leverage tags."""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class PossessionEvent(BaseModel):
    """One offensive possession extracted from enhanced PBP."""

    model_config = ConfigDict(str_strip_whitespace=True)

    game_id: str
    season: str = Field(..., pattern=r"^\d{4}-\d{2}$")
    game_date: date
    possession_number: int = Field(..., ge=1)
    period: int = Field(..., ge=1, le=10)
    offense_team_id: int
    defense_team_id: int
    start_clock: str
    end_clock: str
    start_score_margin: int
    points_scored: int = Field(0, ge=0)
    field_goal_attempts: int = Field(0, ge=0)
    field_goals_made: int = Field(0, ge=0)
    three_point_attempts: int = Field(0, ge=0)
    three_points_made: int = Field(0, ge=0)
    free_throw_attempts: int = Field(0, ge=0)
    free_throws_made: int = Field(0, ge=0)
    offensive_rebounds: int = Field(0, ge=0)
    turnovers: int = Field(0, ge=0)
    possession_start_type: str | None = None
    is_garbage_time: bool = False
    is_low_leverage: bool = False
    win_prob_offense: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("game_id")
    @classmethod
    def normalize_game_id(cls, value: str) -> str:
        return value.strip().zfill(10)

    @model_validator(mode="after")
    def validate_made_vs_attempts(self) -> PossessionEvent:
        if self.field_goals_made > self.field_goal_attempts:
            raise ValueError("field_goals_made cannot exceed attempts")
        if self.three_points_made > self.three_point_attempts:
            raise ValueError("three_points_made cannot exceed attempts")
        if self.free_throws_made > self.free_throw_attempts:
            raise ValueError("free_throws_made cannot exceed attempts")
        return self