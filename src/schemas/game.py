"""Game-level metadata contracts."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


SeasonType = Literal["Regular Season", "Playoffs", "Play In", "Pre Season"]


class GameMeta(BaseModel):
    """Normalized game identity used across the lakehouse."""

    model_config = ConfigDict(str_strip_whitespace=True)

    game_id: str = Field(..., min_length=8, max_length=12)
    season: str = Field(..., pattern=r"^\d{4}-\d{2}$")
    season_type: SeasonType = "Regular Season"
    game_date: date
    home_team_id: int
    away_team_id: int
    home_team_tricode: str | None = None
    away_team_tricode: str | None = None
    home_score: int | None = None
    away_score: int | None = None
    status: str | None = None
    arena: str | None = None
    is_cup_game: bool | None = None
    ingested_at: datetime | None = None

    @field_validator("game_id")
    @classmethod
    def normalize_game_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned.isdigit():
            raise ValueError("game_id must be numeric")
        return cleaned.zfill(10)

    @field_validator("home_team_id", "away_team_id")
    @classmethod
    def validate_team_id(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("team_id must be positive")
        return value