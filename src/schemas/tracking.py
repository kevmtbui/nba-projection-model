"""Spatial tracking-point contracts for shot charts / player tracking feeds."""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, ConfigDict, Field, field_validator


class TrackingPoint(BaseModel):
    """Single spatial observation tied to a game event."""

    model_config = ConfigDict(str_strip_whitespace=True)

    game_id: str
    season: str = Field(..., pattern=r"^\d{4}-\d{2}$")
    game_date: date
    event_id: int = Field(..., ge=0)
    period: int = Field(..., ge=1, le=10)
    clock: str
    team_id: int | None = None
    player_id: int | None = None
    x_loc: float | None = None
    y_loc: float | None = None
    shot_distance: float | None = Field(default=None, ge=0.0)
    action_type: str | None = None
    shot_type: str | None = None
    is_make: bool | None = None

    @field_validator("game_id")
    @classmethod
    def normalize_game_id(cls, value: str) -> str:
        return value.strip().zfill(10)