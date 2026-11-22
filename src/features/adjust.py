"""Positional ridge offense and defense eFG, then matchup projections."""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl

from src.features.config import (
    FEATURE_SEASON_TYPES,
    POSITION_BUCKETS,
    RIDGE_ALPHA,
    RIDGE_MIN_BUCKET_FGA,
    RIDGE_SEASONS,
    assign_generic_guards,
)

# Exact starter labels. Generic G is split later by assist rate.
_BUCKET_BY_LABEL = {
    "PG": "PG",
    "SG": "SG",
    "SF": "Wing",
    "F": "Wing",
    "PF": "Big",
    "C": "Big",
}
_HAT_COLUMN = {
    "PG": "efg_hat_pg",
    "SG": "efg_hat_sg",
    "Wing": "efg_hat_wing",
    "Big": "efg_hat_big",
}

_BUCKET_SCHEMA: dict[str, pl.DataType] = {
    "player_id": pl.Int64,
    "bucket": pl.String,
}
_HAT_SCHEMA: dict[str, pl.DataType] = {
    "game_id": pl.String,
    "team_id": pl.Int64,
    "opponent_id": pl.Int64,
    "efg_hat_pg": pl.Float64,
    "efg_hat_sg": pl.Float64,
    "efg_hat_wing": pl.Float64,
    "efg_hat_big": pl.Float64,
}


def player_position_buckets(
    boxscores: pl.DataFrame | pl.LazyFrame,
    *,
    target_date: date,
) -> pl.DataFrame:
    """Modal starter label before tip, one bucket per player.

    Generic G is split within the team: the highest assist rate is PG.
    """
    history = _history_boxscores(boxscores, target_date)
    if history.is_empty():
        return pl.DataFrame(schema=_BUCKET_SCHEMA)
    labeled = history.with_columns(_position_expr().alias("pos")).filter(
        pl.col("pos").is_not_null() & (pl.col("pos") != "")
    )
    if labeled.is_empty():
        return pl.DataFrame(schema=_BUCKET_SCHEMA)
    modal = (
        labeled.group_by("player_id", "pos")
        .agg(pl.len().alias("n"))
        .sort(["player_id", "n", "pos"], descending=[False, True, False])
        .group_by("player_id", maintain_order=True)
        .head(1)
    )
    direct = modal.filter(pl.col("pos") != "G").with_columns(
        pl.col("pos").replace_strict(_BUCKET_BY_LABEL, default=None).alias("bucket")
    )
    direct = direct.filter(pl.col("bucket").is_not_null()).select("player_id", "bucket")
    guards = _split_generic_guards(labeled, modal.filter(pl.col("pos") == "G"))
    buckets = pl.concat([direct, guards], how="vertical_relaxed")
    if buckets.is_empty():
        return pl.DataFrame(schema=_BUCKET_SCHEMA)
    return buckets.unique(subset=["player_id"], keep="first").sort("player_id")


def team_adjusted_efg(
    boxscores: pl.DataFrame | pl.LazyFrame,
    games: pl.DataFrame | pl.LazyFrame,
    matchups: pl.DataFrame | pl.LazyFrame,
    *,
    target_date: date,
) -> pl.DataFrame:
    """Matchup eFG by bucket for games on the slate.

    efg_hat_b = league_efg_b + beta_off_b[offense] + beta_def_b[defense].
    An unseen team has beta 0. A bucket with no qualifying team-game is null.
    """
    slate = _matchup_sides(matchups)
    if slate.is_empty():
        return pl.DataFrame(schema=_HAT_SCHEMA)
    fits = _fit_buckets(boxscores, games, target_date)
    rows: list[dict[str, object]] = []
    for side in slate.iter_rows(named=True):
        row: dict[str, object] = {
            "game_id": side["game_id"],
            "team_id": side["team_id"],
            "opponent_id": side["opponent_id"],
        }
        for bucket, column in _HAT_COLUMN.items():
            row[column] = _project(fits[bucket], side["team_id"], side["opponent_id"])
        rows.append(row)
    return pl.DataFrame(rows, schema=_HAT_SCHEMA).sort(["game_id", "team_id"])


def _fit_buckets(
    boxscores: pl.DataFrame | pl.LazyFrame,
    games: pl.DataFrame | pl.LazyFrame,
    target_date: date,
) -> dict[str, tuple[float | None, dict[int, float], dict[int, float]]]:
    observations = _bucket_game_efg(boxscores, games, target_date)
    fits: dict[str, tuple[float | None, dict[int, float], dict[int, float]]] = {}
    for bucket in POSITION_BUCKETS:
        sample = observations.filter(pl.col("bucket") == bucket)
        fits[bucket] = _ridge_bucket(sample)
    return fits


def _bucket_game_efg(
    boxscores: pl.DataFrame | pl.LazyFrame,
    games: pl.DataFrame | pl.LazyFrame,
    target_date: date,
) -> pl.DataFrame:
    """Team-game bucket eFG inside the two-season window, FGA at least 10."""
    empty = pl.DataFrame(
        schema={
            "team_id": pl.Int64,
            "opponent_id": pl.Int64,
            "game_id": pl.String,
            "bucket": pl.String,
            "efg": pl.Float64,
        }
    )
    history_games = _history_games(games, target_date)
    seasons = _season_window(history_games)
    buckets = player_position_buckets(boxscores, target_date=target_date)
    box = _history_boxscores(boxscores, target_date)
    if not seasons or box.is_empty() or buckets.is_empty() or history_games.is_empty():
        return empty
    sides = _game_sides(history_games)
    sample = (
        box.filter(pl.col("season").is_in(seasons))
        .join(buckets, on="player_id", how="inner")
        .join(sides, on=["game_id", "team_id"], how="inner")
        .group_by("team_id", "opponent_id", "game_id", "bucket")
        .agg(
            pl.col("fga").sum().cast(pl.Float64).alias("fga"),
            pl.col("fgm").sum().cast(pl.Float64).alias("fgm"),
            pl.col("fg3m").sum().cast(pl.Float64).alias("fg3m"),
        )
        .filter(pl.col("fga") >= RIDGE_MIN_BUCKET_FGA)
        .with_columns(((pl.col("fgm") + 0.5 * pl.col("fg3m")) / pl.col("fga")).alias("efg"))
    )
    if sample.is_empty():
        return empty
    return sample.select("team_id", "opponent_id", "game_id", "bucket", "efg")


def _ridge_bucket(
    observations: pl.DataFrame,
) -> tuple[float | None, dict[int, float], dict[int, float]]:
    """Centered eFG. beta = (X'X + αI)^{-1} X'y. Missing teams stay at 0."""
    if observations.is_empty():
        return None, {}, {}
    league = float(observations.select(pl.col("efg").mean()).item())
    teams = sorted(
        {
            int(team)
            for team in observations["team_id"].to_list() + observations["opponent_id"].to_list()
        }
    )
    index = {team: position for position, team in enumerate(teams)}
    width = len(teams)
    design = np.zeros((observations.height, width * 2), dtype=np.float64)
    target = observations["efg"].to_numpy().astype(np.float64) - league
    for row, (offense, defense) in enumerate(
        zip(observations["team_id"].to_list(), observations["opponent_id"].to_list(), strict=True)
    ):
        design[row, index[int(offense)]] = 1.0
        design[row, width + index[int(defense)]] = 1.0
    gram = design.T @ design
    gram.flat[:: design.shape[1] + 1] += RIDGE_ALPHA
    beta = np.linalg.solve(gram, design.T @ target)
    offense_beta = {team: float(beta[index[team]]) for team in teams}
    defense_beta = {team: float(beta[width + index[team]]) for team in teams}
    return league, offense_beta, defense_beta


def _project(
    fit: tuple[float | None, dict[int, float], dict[int, float]],
    offense: int,
    defense: int,
) -> float | None:
    league, offense_beta, defense_beta = fit
    if league is None:
        return None
    return league + offense_beta.get(int(offense), 0.0) + defense_beta.get(int(defense), 0.0)


def _split_generic_guards(labeled: pl.DataFrame, generic: pl.DataFrame) -> pl.DataFrame:
    schema = {"player_id": pl.Int64, "bucket": pl.String}
    if generic.is_empty():
        return pl.DataFrame(schema=schema)
    rates = labeled.group_by("player_id", "team_id").agg(
        pl.col("assists").sum().cast(pl.Float64).alias("assists"),
        pl.col("minutes").sum().cast(pl.Float64).alias("minutes"),
    )
    # Team with the most minutes. Tie: lower team_id.
    primary = (
        rates.sort(["player_id", "minutes", "team_id"], descending=[False, True, False])
        .group_by("player_id", maintain_order=True)
        .head(1)
        .with_columns(
            pl.when(pl.col("minutes") > 0)
            .then(pl.col("assists") / pl.col("minutes"))
            .otherwise(None)
            .alias("assist_rate")
        )
    )
    guards = generic.select("player_id").join(primary, on="player_id", how="left")
    assigned: list[dict[str, object]] = []
    for team_id, group in guards.group_by("team_id"):
        team = team_id[0] if isinstance(team_id, tuple) else team_id
        if team is None:
            continue
        pairs = [
            (int(player_id), None if rate is None else float(rate))
            for player_id, rate in zip(
                group["player_id"].to_list(), group["assist_rate"].to_list(), strict=True
            )
        ]
        for player_id, bucket in assign_generic_guards(pairs).items():
            assigned.append({"player_id": player_id, "bucket": bucket})
    if not assigned:
        return pl.DataFrame(schema=schema)
    return pl.DataFrame(assigned, schema=schema)


def _history_boxscores(boxscores: pl.DataFrame | pl.LazyFrame, target_date: date) -> pl.DataFrame:
    frame = boxscores.lazy() if isinstance(boxscores, pl.DataFrame) else boxscores
    names = frame.collect_schema().names()
    required = (
        "game_id",
        "season",
        "game_date",
        "team_id",
        "player_id",
        "start_position",
        "minutes",
        "assists",
        "fga",
        "fgm",
        "fg3m",
    )
    _require(names, required)
    history = frame.with_columns(
        pl.col("game_id").cast(pl.String),
        pl.col("season").cast(pl.String),
        pl.col("game_date").cast(pl.Date),
        pl.col("team_id").cast(pl.Int64),
        pl.col("player_id").cast(pl.Int64),
        pl.col("minutes").cast(pl.Float64, strict=False).fill_null(0.0),
        pl.col("assists").cast(pl.Float64, strict=False).fill_null(0.0),
        pl.col("fga").cast(pl.Float64, strict=False).fill_null(0.0),
        pl.col("fgm").cast(pl.Float64, strict=False).fill_null(0.0),
        pl.col("fg3m").cast(pl.Float64, strict=False).fill_null(0.0),
    ).filter(pl.col("game_date").is_not_null() & (pl.col("game_date") < target_date))
    return _drop_ineligible(history).collect()


def _history_games(games: pl.DataFrame | pl.LazyFrame, target_date: date) -> pl.DataFrame:
    frame = games.lazy() if isinstance(games, pl.DataFrame) else games
    names = frame.collect_schema().names()
    _require(names, ("game_id", "season", "game_date", "home_team_id", "away_team_id"))
    history = frame.with_columns(
        pl.col("game_id").cast(pl.String),
        pl.col("season").cast(pl.String),
        pl.col("game_date").cast(pl.Date),
        pl.col("home_team_id").cast(pl.Int64),
        pl.col("away_team_id").cast(pl.Int64),
    ).filter(pl.col("game_date").is_not_null() & (pl.col("game_date") < target_date))
    return _drop_ineligible(history).collect()


def _drop_ineligible(frame: pl.LazyFrame) -> pl.LazyFrame:
    if "season_type" not in frame.collect_schema().names():
        return frame
    return frame.filter(
        pl.col("season_type").is_in(list(FEATURE_SEASON_TYPES)) | pl.col("season_type").is_null()
    )


def _season_window(games: pl.DataFrame) -> list[str]:
    """Last two seasons before tip, same order as ridge_season_window."""
    if games.is_empty():
        return []
    seasons = games.select("season").drop_nulls().unique().get_column("season").to_list()
    ordered = sorted({str(season) for season in seasons}, key=_season_start_year)
    return ordered[-RIDGE_SEASONS:]


def _season_start_year(season: str) -> int:
    try:
        return int(season[:4])
    except ValueError:
        return -1


def _game_sides(games: pl.DataFrame) -> pl.DataFrame:
    home = games.select(
        "game_id",
        pl.col("home_team_id").alias("team_id"),
        pl.col("away_team_id").alias("opponent_id"),
    )
    away = games.select(
        "game_id",
        pl.col("away_team_id").alias("team_id"),
        pl.col("home_team_id").alias("opponent_id"),
    )
    return pl.concat([home, away], how="vertical")


def _matchup_sides(matchups: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame:
    frame = matchups.lazy() if isinstance(matchups, pl.DataFrame) else matchups
    _require(frame.collect_schema().names(), ("game_id", "home_team_id", "away_team_id"))
    slate = frame.with_columns(
        pl.col("game_id").cast(pl.String),
        pl.col("home_team_id").cast(pl.Int64),
        pl.col("away_team_id").cast(pl.Int64),
    ).collect()
    if slate.is_empty():
        return pl.DataFrame(schema={"game_id": pl.String, "team_id": pl.Int64, "opponent_id": pl.Int64})
    home = slate.select(
        "game_id",
        pl.col("home_team_id").alias("team_id"),
        pl.col("away_team_id").alias("opponent_id"),
    )
    away = slate.select(
        "game_id",
        pl.col("away_team_id").alias("team_id"),
        pl.col("home_team_id").alias("opponent_id"),
    )
    return pl.concat([home, away], how="vertical")


def _position_expr() -> pl.Expr:
    return pl.col("start_position").cast(pl.Utf8).str.strip_chars().str.to_uppercase()


def _require(names: list[str], columns: tuple[str, ...]) -> None:
    missing = [column for column in columns if column not in names]
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")
