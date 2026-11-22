"""Shot profile: possession 3PAr and tracking rim frequency."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import polars as pl

from src.features.config import RIM_DISTANCE_FT, RIM_SHOT_TYPES, RIM_WINDOW
from src.features.io import competitive_mask

_COLUMNS = (
    "team_id",
    "three_par",
    "three_par_allowed",
    "rim_freq",
    "rim_freq_allowed",
)

_SCHEMA: dict[str, pl.DataType] = {
    "team_id": pl.Int64,
    "three_par": pl.Float64,
    "three_par_allowed": pl.Float64,
    "rim_freq": pl.Float64,
    "rim_freq_allowed": pl.Float64,
}


def team_spatial_features(
    possessions: pl.DataFrame | pl.LazyFrame,
    tracking: pl.DataFrame | pl.LazyFrame,
    games: pl.DataFrame | pl.LazyFrame,
    *,
    season: str,
    target_date: date,
    team_ids: Sequence[int] | None = None,
) -> pl.DataFrame:
    """3PAr from competitive possessions. Rim rate from tracked games only.

    Rim frequency is the equal-weight mean of per-game rim rates over the last
    ``RIM_WINDOW`` tracked games. A side with no shot rows stays null, not 0.
    """
    three = _three_par(possessions, season=season, target_date=target_date)
    rim = _rim_rates(tracking, games, season=season, target_date=target_date)
    base = _team_index(three, rim, team_ids)
    if base.is_empty():
        return pl.DataFrame(schema=_SCHEMA)
    return (
        base.join(three, on="team_id", how="left")
        .join(rim, on="team_id", how="left")
        .select(list(_COLUMNS))
        .sort("team_id")
    )


def _three_par(
    possessions: pl.DataFrame | pl.LazyFrame,
    *,
    season: str,
    target_date: date,
) -> pl.DataFrame:
    frame = possessions.lazy() if isinstance(possessions, pl.DataFrame) else possessions
    names = frame.collect_schema().names()
    required = (
        "season",
        "game_date",
        "offense_team_id",
        "defense_team_id",
        "field_goal_attempts",
        "three_point_attempts",
        "is_garbage_time",
        "is_low_leverage",
    )
    missing = [column for column in required if column not in names]
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")
    competitive = frame.with_columns(
        pl.col("game_date").cast(pl.Date),
        pl.col("season").cast(pl.String),
        pl.col("offense_team_id").cast(pl.Int64),
        pl.col("defense_team_id").cast(pl.Int64),
    ).filter(
        (pl.col("season") == season)
        & pl.col("game_date").is_not_null()
        & (pl.col("game_date") < target_date)
        & competitive_mask()
    )
    offense = _attempt_rates(competitive, "offense_team_id").rename({"three_par": "three_par"})
    defense = _attempt_rates(competitive, "defense_team_id").rename(
        {"three_par": "three_par_allowed"}
    )
    if offense.is_empty() and defense.is_empty():
        return pl.DataFrame(
            schema={"team_id": pl.Int64, "three_par": pl.Float64, "three_par_allowed": pl.Float64}
        )
    return offense.join(defense, on="team_id", how="full", coalesce=True)


def _attempt_rates(competitive: pl.LazyFrame, team_column: str) -> pl.DataFrame:
    totals = competitive.group_by(pl.col(team_column).alias("team_id")).agg(
        pl.col("three_point_attempts").sum().cast(pl.Float64).alias("fg3a"),
        pl.col("field_goal_attempts").sum().cast(pl.Float64).alias("fga"),
    )
    return totals.with_columns(
        pl.when(pl.col("fga") > 0)
        .then(pl.col("fg3a") / pl.col("fga"))
        .otherwise(None)
        .alias("three_par")
    ).select("team_id", "three_par").collect()


def _rim_rates(
    tracking: pl.DataFrame | pl.LazyFrame,
    games: pl.DataFrame | pl.LazyFrame,
    *,
    season: str,
    target_date: date,
) -> pl.DataFrame:
    schema = {"team_id": pl.Int64, "rim_freq": pl.Float64, "rim_freq_allowed": pl.Float64}
    shots = _shot_rows(tracking, games, season=season, target_date=target_date)
    if shots.is_empty():
        return pl.DataFrame(schema=schema)
    offense = _rolling_rim(shots, "team_id").rename({"rim_freq": "rim_freq"})
    defense = _rolling_rim(shots, "defense_team_id").rename({"rim_freq": "rim_freq_allowed"})
    return offense.join(defense, on="team_id", how="full", coalesce=True)


def _shot_rows(
    tracking: pl.DataFrame | pl.LazyFrame,
    games: pl.DataFrame | pl.LazyFrame,
    *,
    season: str,
    target_date: date,
) -> pl.DataFrame:
    frame = tracking.lazy() if isinstance(tracking, pl.DataFrame) else tracking
    schedule = games.lazy() if isinstance(games, pl.DataFrame) else games
    if frame.limit(1).collect().is_empty() or schedule.limit(1).collect().is_empty():
        return pl.DataFrame(
            schema={
                "game_id": pl.String,
                "game_date": pl.Date,
                "team_id": pl.Int64,
                "defense_team_id": pl.Int64,
                "is_rim": pl.Boolean,
            }
        )
    track_names = frame.collect_schema().names()
    game_names = schedule.collect_schema().names()
    for column in ("game_id", "game_date", "season", "team_id", "shot_distance", "shot_type"):
        if column not in track_names:
            raise ValueError(f"missing columns: {column}")
    for column in ("game_id", "season", "game_date", "home_team_id", "away_team_id"):
        if column not in game_names:
            raise ValueError(f"missing columns: {column}")

    shots = frame.with_columns(
        pl.col("game_date").cast(pl.Date),
        pl.col("season").cast(pl.String),
        pl.col("team_id").cast(pl.Int64),
        pl.col("shot_distance").cast(pl.Float64, strict=False),
        _shot_type_expr().alias("shot_label"),
    ).with_columns(
        _is_shot_expr().alias("is_shot"),
        _is_rim_expr().alias("is_rim"),
    ).filter(
        (pl.col("season") == season)
        & pl.col("game_date").is_not_null()
        & (pl.col("game_date") < target_date)
        & pl.col("is_shot")
        & pl.col("team_id").is_not_null()
    )
    schedule = schedule.with_columns(
        pl.col("game_date").cast(pl.Date),
        pl.col("season").cast(pl.String),
        pl.col("home_team_id").cast(pl.Int64),
        pl.col("away_team_id").cast(pl.Int64),
    ).filter(
        (pl.col("season") == season)
        & pl.col("game_date").is_not_null()
        & (pl.col("game_date") < target_date)
    )
    labeled = shots.join(
        schedule.select("game_id", "home_team_id", "away_team_id"),
        on="game_id",
        how="inner",
    ).with_columns(
        pl.when(pl.col("team_id") == pl.col("home_team_id"))
        .then(pl.col("away_team_id"))
        .when(pl.col("team_id") == pl.col("away_team_id"))
        .then(pl.col("home_team_id"))
        .otherwise(None)
        .alias("defense_team_id")
    )
    return labeled.filter(pl.col("defense_team_id").is_not_null()).select(
        "game_id", "game_date", "team_id", "defense_team_id", "is_rim"
    ).collect()


def _rolling_rim(shots: pl.DataFrame, team_column: str) -> pl.DataFrame:
    """Mean of the last ``RIM_WINDOW`` per-game rim frequencies for one side."""
    if shots.is_empty():
        return pl.DataFrame(schema={"team_id": pl.Int64, "rim_freq": pl.Float64})
    per_game = (
        shots.group_by(
            pl.col(team_column).alias("team_id"),
            "game_id",
            "game_date",
        )
        .agg(pl.col("is_rim").mean().alias("rim_freq"))
        .sort(["team_id", "game_date", "game_id"])
    )
    rolled = per_game.with_columns(
        pl.col("rim_freq")
        .rolling_mean(window_size=RIM_WINDOW, min_samples=1)
        .over("team_id")
        .alias("rim_freq_rolled")
    )
    return (
        rolled.group_by("team_id", maintain_order=True)
        .tail(1)
        .select("team_id", pl.col("rim_freq_rolled").alias("rim_freq"))
    )


def _shot_type_expr() -> pl.Expr:
    return pl.col("shot_type").cast(pl.Utf8).str.to_lowercase().str.strip_chars()


def _is_shot_expr() -> pl.Expr:
    label = pl.col("shot_label")
    return pl.col("shot_distance").is_not_null() | (label.is_not_null() & (label != ""))


def _is_rim_expr() -> pl.Expr:
    # Distance wins. A null distance is a rim only for dunk/layup labels.
    label = pl.col("shot_label")
    rim_label = pl.lit(False)
    for shot_type in RIM_SHOT_TYPES:
        rim_label = rim_label | label.str.contains(rf"^{shot_type}\b")
    # Null distance comparisons stay null; a non-rim label must still be False.
    return (
        (pl.col("shot_distance") <= RIM_DISTANCE_FT)
        | (pl.col("shot_distance").is_null() & rim_label.fill_null(False))
    ).fill_null(False)


def _team_index(
    three: pl.DataFrame,
    rim: pl.DataFrame,
    team_ids: Sequence[int] | None,
) -> pl.DataFrame:
    if team_ids is not None:
        return (
            pl.DataFrame({"team_id": list(team_ids)})
            .with_columns(pl.col("team_id").cast(pl.Int64))
            .unique(maintain_order=True)
        )
    ids = pl.concat(
        [three.select("team_id"), rim.select("team_id")],
        how="vertical",
    )
    if ids.is_empty():
        return pl.DataFrame(schema={"team_id": pl.Int64})
    return ids.unique().sort("team_id")
