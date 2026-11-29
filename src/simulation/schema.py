"""Empirical distributions returned by one seeded simulation."""

from __future__ import annotations

import math
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class QuantileSet(BaseModel):
    """Paired probabilities and sample quantiles. Grid is nondecreasing."""

    model_config = ConfigDict(str_strip_whitespace=True)

    q: list[float]
    value: list[float]

    @model_validator(mode="after")
    def grid_matches_values(self) -> QuantileSet:
        if len(self.q) != len(self.value):
            raise ValueError("quantile grid and values differ in length")
        if any(not 0.0 <= probability <= 1.0 for probability in self.q):
            raise ValueError("quantile probability outside [0, 1]")
        if any(self.q[index] > self.q[index + 1] for index in range(len(self.q) - 1)):
            raise ValueError("quantile grid must be nondecreasing")
        if any(not math.isfinite(point) for point in self.value):
            raise ValueError("quantile value must be finite")
        return self


class StatSummary(BaseModel):
    """Non-negative counting-stat or minutes summary."""

    model_config = ConfigDict(str_strip_whitespace=True)

    mean: float = Field(ge=0.0)
    quantiles: QuantileSet


class MarginDistribution(BaseModel):
    """Home margin. Fair spread is the negation of the median home margin."""

    model_config = ConfigDict(str_strip_whitespace=True)

    mean: float
    quantiles: QuantileSet
    median_home_margin: float
    fair_home_spread: float
    home_win_prob: float = Field(ge=0.0, le=1.0)
    away_win_prob: float = Field(ge=0.0, le=1.0)
    tie_prob: float = Field(ge=0.0, le=1.0)
    margin_points: list[int]
    margin_pmf: list[float]

    @model_validator(mode="after")
    def probabilities_match_the_sample(self) -> MarginDistribution:
        if abs(self.fair_home_spread + self.median_home_margin) > 1e-9:
            raise ValueError("fair_home_spread must negate median_home_margin")
        total = self.home_win_prob + self.away_win_prob + self.tie_prob
        if abs(total - 1.0) > 1e-6:
            raise ValueError("win probabilities must sum to 1")
        _pmf(self.margin_points, self.margin_pmf, "margin")
        return self


class TotalDistribution(BaseModel):
    """Game total. ``over_prob[i]`` is P(total >= total_points[i])."""

    model_config = ConfigDict(str_strip_whitespace=True)

    mean: float = Field(ge=0.0)
    quantiles: QuantileSet
    total_points: list[int]
    over_prob: list[float]

    @model_validator(mode="after")
    def over_curve_is_nonincreasing(self) -> TotalDistribution:
        if len(self.total_points) != len(self.over_prob):
            raise ValueError("total support and over curve differ in length")
        if any(
            self.total_points[index] > self.total_points[index + 1]
            for index in range(len(self.total_points) - 1)
        ):
            raise ValueError("total support must be nondecreasing")
        if any(not 0.0 <= probability <= 1.0 for probability in self.over_prob):
            raise ValueError("over probability outside [0, 1]")
        if any(
            self.over_prob[index] + 1e-12 < self.over_prob[index + 1]
            for index in range(len(self.over_prob) - 1)
        ):
            raise ValueError("over probabilities must be non-increasing")
        return self


class TeamTotalDistribution(BaseModel):
    """One side's points."""

    model_config = ConfigDict(str_strip_whitespace=True)

    side: Literal["home", "away"]
    mean: float = Field(ge=0.0)
    quantiles: QuantileSet
    points: list[int]
    pmf: list[float]

    @model_validator(mode="after")
    def pmf_matches_support(self) -> TeamTotalDistribution:
        _pmf(self.points, self.pmf, "team total")
        return self


class PlayerStatDistribution(BaseModel):
    """Box-score marginals. PRA quantiles are taken on the per-draw sum.

    ``pts_p25`` through ``threes_p75`` are the Monte Carlo 25th and 75th
    percentiles. They stay unset when a caller only supplied the quantile grid.
    """

    model_config = ConfigDict(str_strip_whitespace=True)

    player_id: int
    team_id: int = Field(gt=0)
    player_name: str
    points: StatSummary
    rebounds: StatSummary
    assists: StatSummary
    fg3m: StatSummary
    pra: StatSummary
    minutes: StatSummary
    pts_p25: float | None = Field(default=None, ge=0.0)
    pts_p75: float | None = Field(default=None, ge=0.0)
    reb_p25: float | None = Field(default=None, ge=0.0)
    reb_p75: float | None = Field(default=None, ge=0.0)
    ast_p25: float | None = Field(default=None, ge=0.0)
    ast_p75: float | None = Field(default=None, ge=0.0)
    pra_p25: float | None = Field(default=None, ge=0.0)
    pra_p75: float | None = Field(default=None, ge=0.0)
    threes_p25: float | None = Field(default=None, ge=0.0)
    threes_p75: float | None = Field(default=None, ge=0.0)


class GameSimulation(BaseModel):
    """One matchup's empirical distributions."""

    model_config = ConfigDict(str_strip_whitespace=True)

    game_id: str
    n_sims: int = Field(gt=0)
    seed: int
    margin: MarginDistribution
    total: TotalDistribution
    home_total: TeamTotalDistribution
    away_total: TeamTotalDistribution
    players: list[PlayerStatDistribution]

    @field_validator("game_id")
    @classmethod
    def normalize_game_id(cls, value: str) -> str:
        return value.strip().zfill(10)

    @model_validator(mode="after")
    def sides_are_labeled(self) -> GameSimulation:
        if self.home_total.side != "home" or self.away_total.side != "away":
            raise ValueError("team totals must be labeled home and away")
        return self


class SlateSimulation(BaseModel):
    """Simulations keyed by 10-digit game id."""

    model_config = ConfigDict(str_strip_whitespace=True)

    target_date: date
    games: dict[str, GameSimulation] = Field(default_factory=dict)


def _pmf(support: list[int], mass: list[float], label: str) -> None:
    if len(support) != len(mass):
        raise ValueError(f"{label} support and pmf differ in length")
    if any(point < 0.0 for point in mass):
        raise ValueError(f"{label} pmf has a negative mass")
    if mass and abs(sum(mass) - 1.0) > 1e-6:
        raise ValueError(f"{label} pmf must sum to 1")
