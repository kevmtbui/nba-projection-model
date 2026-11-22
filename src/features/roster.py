"""Season-to-date usage priors and absence redistribution."""

from __future__ import annotations

from datetime import date

import polars as pl

from src.features.config import (
    FEATURE_SEASON_TYPES,
    OLIVER_FTA_WEIGHT,
    ROTATION_MINUTES,
    TS_QUAD,
    TS_SLOPE,
    USAGE_REDIST_GAMMA,
)

# plus_minus * 48 * 100 / (minutes * team_pace) → points per 100 possessions.
_PM100_SCALE = 4800.0

_SCHEMA: dict[str, pl.DataType] = {
    "game_id": pl.String,
    "team_id": pl.Int64,
    "usage_lost": pl.Float64,
    "ts_delta": pl.Float64,
    "pm100_removed": pl.Float64,
}


def roster_features(
    boxscores: pl.DataFrame | pl.LazyFrame,
    team_games: pl.DataFrame | pl.LazyFrame,
    matchups: pl.DataFrame | pl.LazyFrame,
    availability: pl.DataFrame | pl.LazyFrame | None,
    *,
    season: str,
    target_date: date,
) -> pl.DataFrame:
    """Usage lost, minutes-weighted TS shift, usage-weighted PM removed.

    Priors use ``game_date < target_date`` inside ``season``. Usage share is
    ``fga + 0.44 * fta + tov`` over the team total. An Out player's share is
    spread to teammates at or above 15 MPG with weights ``usage ** 1.3``.
    Each absorber's TS moves by ``-0.15 * Δu - 0.50 * Δu²``. Missing
    availability, or a side with nobody out, is exactly 0.
    """
    sides = _sides(matchups)
    if sides.is_empty():
        return pl.DataFrame(schema=_SCHEMA)
    if availability is None:
        return _zeros(sides)
    priors = _player_priors(boxscores, team_games, season=season, target_date=target_date)
    outs = _out_players(availability, target_date)
    rows = [
        _side_adjustment(side, priors=priors, outs=outs)
        for side in sides.iter_rows(named=True)
    ]
    return pl.DataFrame(rows, schema=_SCHEMA).sort(["game_id", "team_id"])


def _side_adjustment(
    side: dict[str, object],
    *,
    priors: pl.DataFrame,
    outs: set[tuple[int, int]],
) -> dict[str, object]:
    team_id = int(side["team_id"])
    base = {
        "game_id": side["game_id"],
        "team_id": team_id,
        "usage_lost": 0.0,
        "ts_delta": 0.0,
        "pm100_removed": 0.0,
    }
    players = [
        row
        for row in priors.iter_rows(named=True)
        if int(row["team_id"]) == team_id
    ]
    if not players:
        return base
    missing = [row for row in players if (team_id, int(row["player_id"])) in outs]
    if not missing:
        return base
    usage_lost = sum(_num(row["usage_share"]) for row in missing)
    base["usage_lost"] = usage_lost
    base["pm100_removed"] = _pm100_removed(missing)
    base["ts_delta"] = _ts_delta(players, outs, team_id, usage_lost)
    return base


def _pm100_removed(missing: list[dict[str, object]]) -> float:
    weighted = 0.0
    weight = 0.0
    for row in missing:
        share = _num(row["usage_share"])
        pm100 = row["pm100"]
        if share <= 0.0 or pm100 is None:
            continue
        weighted += share * float(pm100)
        weight += share
    if weight <= 0.0:
        return 0.0
    return weighted / weight


def _ts_delta(
    players: list[dict[str, object]],
    outs: set[tuple[int, int]],
    team_id: int,
    usage_lost: float,
) -> float:
    if usage_lost <= 0.0:
        return 0.0
    absorbers = []
    for row in players:
        if (team_id, int(row["player_id"])) in outs:
            continue
        minutes = _num(row["minutes"])
        share = _num(row["usage_share"])
        if _num(row["mpg"]) < ROTATION_MINUTES or share <= 0.0 or minutes <= 0.0:
            continue
        absorbers.append((share, minutes))
    if not absorbers:
        return 0.0
    weight = sum(share**USAGE_REDIST_GAMMA for share, _minutes in absorbers)
    if weight <= 0.0:
        return 0.0
    weighted = 0.0
    minutes_total = 0.0
    for share, minutes in absorbers:
        delta_u = usage_lost * (share**USAGE_REDIST_GAMMA) / weight
        delta_ts = TS_SLOPE * delta_u + TS_QUAD * delta_u * delta_u
        weighted += minutes * delta_ts
        minutes_total += minutes
    return weighted / minutes_total


def _player_priors(
    boxscores: pl.DataFrame | pl.LazyFrame,
    team_games: pl.DataFrame | pl.LazyFrame,
    *,
    season: str,
    target_date: date,
) -> pl.DataFrame:
    boxes = _history_boxscores(boxscores, season=season, target_date=target_date)
    schema = {
        "team_id": pl.Int64,
        "player_id": pl.Int64,
        "minutes": pl.Float64,
        "mpg": pl.Float64,
        "usage_share": pl.Float64,
        "pm100": pl.Float64,
    }
    if boxes.is_empty():
        return pl.DataFrame(schema=schema)
    pace = _team_pace(team_games, season=season, target_date=target_date)
    played = boxes.filter(pl.col("minutes") > 0).join(pace, on=["game_id", "team_id"], how="left")
    if played.is_empty():
        return pl.DataFrame(schema=schema)
    totals = played.group_by("team_id", "player_id").agg(
        pl.col("minutes").sum().alias("minutes"),
        pl.len().alias("games"),
        pl.col("volume").sum().alias("volume"),
        pl.col("plus_minus").filter(pl.col("pace").is_not_null()).sum().alias("plus_minus"),
        (pl.col("pace") * pl.col("minutes")).sum().alias("pace_minutes"),
        pl.col("minutes").filter(pl.col("pace").is_not_null()).sum().alias("paced_minutes"),
    )
    team_volume = totals.group_by("team_id").agg(pl.col("volume").sum().alias("team_volume"))
    return (
        totals.join(team_volume, on="team_id", how="left")
        .with_columns(
            _div(pl.col("minutes"), pl.col("games")).alias("mpg"),
            _div(pl.col("volume"), pl.col("team_volume")).alias("usage_share"),
            pl.when((pl.col("paced_minutes") > 0) & (pl.col("pace_minutes") > 0))
            .then(
                pl.col("plus_minus")
                * _PM100_SCALE
                / (pl.col("paced_minutes") * (pl.col("pace_minutes") / pl.col("paced_minutes")))
            )
            .otherwise(None)
            .alias("pm100"),
        )
        .select("team_id", "player_id", "minutes", "mpg", "usage_share", "pm100")
    )


def _history_boxscores(
    boxscores: pl.DataFrame | pl.LazyFrame,
    *,
    season: str,
    target_date: date,
) -> pl.DataFrame:
    frame = _as_lazy(boxscores)
    names = frame.collect_schema().names()
    _require(
        names,
        (
            "game_id",
            "season",
            "game_date",
            "team_id",
            "player_id",
            "minutes",
            "fga",
            "fta",
            "turnovers",
            "plus_minus",
        ),
    )
    history = frame.with_columns(
        pl.col("game_id").cast(pl.String),
        pl.col("season").cast(pl.String),
        pl.col("game_date").cast(pl.Date),
        pl.col("team_id").cast(pl.Int64),
        pl.col("player_id").cast(pl.Int64),
        pl.col("minutes").cast(pl.Float64, strict=False).fill_null(0.0),
        pl.col("fga").cast(pl.Float64, strict=False).fill_null(0.0),
        pl.col("fta").cast(pl.Float64, strict=False).fill_null(0.0),
        pl.col("turnovers").cast(pl.Float64, strict=False).fill_null(0.0),
        pl.col("plus_minus").cast(pl.Float64, strict=False).fill_null(0.0),
    ).filter(
        (pl.col("season") == season)
        & pl.col("game_date").is_not_null()
        & (pl.col("game_date") < target_date)
    )
    history = _drop_ineligible(history).with_columns(
        (pl.col("fga") + OLIVER_FTA_WEIGHT * pl.col("fta") + pl.col("turnovers")).alias("volume")
    )
    return history.collect()


def _team_pace(
    team_games: pl.DataFrame | pl.LazyFrame,
    *,
    season: str,
    target_date: date,
) -> pl.DataFrame:
    frame = _as_lazy(team_games)
    names = frame.collect_schema().names()
    _require(names, ("game_id", "team_id", "season", "game_date", "pace"))
    pace = frame.with_columns(
        pl.col("game_id").cast(pl.String),
        pl.col("team_id").cast(pl.Int64),
        pl.col("season").cast(pl.String),
        pl.col("game_date").cast(pl.Date),
        pl.col("pace").cast(pl.Float64, strict=False),
    ).filter(
        (pl.col("season") == season)
        & pl.col("game_date").is_not_null()
        & (pl.col("game_date") < target_date)
    )
    return _drop_ineligible(pace).select("game_id", "team_id", "pace").collect()


def _out_players(
    availability: pl.DataFrame | pl.LazyFrame,
    target_date: date,
) -> set[tuple[int, int]]:
    frame = _as_lazy(availability)
    _require(frame.collect_schema().names(), ("team_id", "player_id", "game_date", "status"))
    outs = (
        frame.with_columns(
            pl.col("team_id").cast(pl.Int64),
            pl.col("player_id").cast(pl.Int64),
            pl.col("game_date").cast(pl.Date),
            pl.col("status").cast(pl.String).str.strip_chars().str.to_lowercase(),
        )
        .filter(
            (pl.col("game_date") == target_date)
            & (pl.col("status") == "out")
            & pl.col("team_id").is_not_null()
            & pl.col("player_id").is_not_null()
        )
        .select("team_id", "player_id")
        .unique()
        .collect()
    )
    return {(int(team), int(player)) for team, player in outs.iter_rows()}


def _sides(matchups: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame:
    frame = _as_lazy(matchups)
    _require(frame.collect_schema().names(), ("game_id", "home_team_id", "away_team_id"))
    slate = frame.with_columns(
        pl.col("game_id").cast(pl.String),
        pl.col("home_team_id").cast(pl.Int64),
        pl.col("away_team_id").cast(pl.Int64),
    ).collect()
    if slate.is_empty():
        return pl.DataFrame(schema={"game_id": pl.String, "team_id": pl.Int64})
    home = slate.select("game_id", pl.col("home_team_id").alias("team_id"))
    away = slate.select("game_id", pl.col("away_team_id").alias("team_id"))
    return pl.concat([home, away], how="vertical").unique(subset=["game_id", "team_id"])


def _zeros(sides: pl.DataFrame) -> pl.DataFrame:
    return sides.select(
        "game_id",
        "team_id",
        pl.lit(0.0).alias("usage_lost"),
        pl.lit(0.0).alias("ts_delta"),
        pl.lit(0.0).alias("pm100_removed"),
    ).sort(["game_id", "team_id"])


def _drop_ineligible(frame: pl.LazyFrame) -> pl.LazyFrame:
    if "season_type" not in frame.collect_schema().names():
        return frame
    return frame.filter(
        pl.col("season_type").is_in(list(FEATURE_SEASON_TYPES)) | pl.col("season_type").is_null()
    )


def _num(value: object) -> float:
    if value is None:
        return 0.0
    return float(value)


def _div(numerator: pl.Expr, denominator: pl.Expr) -> pl.Expr:
    return pl.when(denominator > 0).then(numerator / denominator).otherwise(None)


def _as_lazy(frame: pl.DataFrame | pl.LazyFrame) -> pl.LazyFrame:
    return frame.lazy() if isinstance(frame, pl.DataFrame) else frame


def _require(names: list[str], columns: tuple[str, ...]) -> None:
    missing = [column for column in columns if column not in names]
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")
