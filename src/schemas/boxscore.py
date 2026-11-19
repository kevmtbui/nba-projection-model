"""Player and team box-score contracts."""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PlayerBoxScore(BaseModel):
    """Player-game counting stats used for lakehouse joins."""

    model_config = ConfigDict(str_strip_whitespace=True)

    game_id: str
    season: str = Field(..., pattern=r"^\d{4}-\d{2}$")
    game_date: date
    team_id: int
    player_id: int
    player_name: str
    start_position: str | None = None
    minutes: float | None = Field(default=None, ge=0.0)
    points: int = Field(0, ge=0)
    rebounds: int = Field(0, ge=0)
    offensive_rebounds: int = Field(0, ge=0)
    defensive_rebounds: int = Field(0, ge=0)
    assists: int = Field(0, ge=0)
    steals: int = Field(0, ge=0)
    blocks: int = Field(0, ge=0)
    turnovers: int = Field(0, ge=0)
    fouls: int = Field(0, ge=0)
    fga: int = Field(0, ge=0)
    fgm: int = Field(0, ge=0)
    fg3a: int = Field(0, ge=0)
    fg3m: int = Field(0, ge=0)
    fta: int = Field(0, ge=0)
    ftm: int = Field(0, ge=0)
    plus_minus: int | None = None

    @field_validator("game_id")
    @classmethod
    def normalize_game_id(cls, value: str) -> str:
        return value.strip().zfill(10)


class TeamBoxScore(BaseModel):
    """Team-game aggregate box score."""

    model_config = ConfigDict(str_strip_whitespace=True)

    game_id: str
    season: str = Field(..., pattern=r"^\d{4}-\d{2}$")
    game_date: date
    team_id: int
    team_tricode: str | None = None
    is_home: bool
    points: int = Field(0, ge=0)
    possessions_est: float | None = Field(default=None, ge=0.0)
    fga: int = Field(0, ge=0)
    fgm: int = Field(0, ge=0)
    fg3a: int = Field(0, ge=0)
    fg3m: int = Field(0, ge=0)
    fta: int = Field(0, ge=0)
    ftm: int = Field(0, ge=0)
    offensive_rebounds: int = Field(0, ge=0)
    defensive_rebounds: int = Field(0, ge=0)
    turnovers: int = Field(0, ge=0)

    @field_validator("game_id")
    @classmethod
    def normalize_game_id(cls, value: str) -> str:
        return value.strip().zfill(10)