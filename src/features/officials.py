"""Pre-tip crew foul rate, FTr, pace, and home-edge residual."""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl

from src.features.config import (
    FEATURE_SEASON_TYPES,
    RIDGE_ALPHA,
    RIDGE_SEASONS,
)
from src.features.io import competitive_mask
from src.features.prep import team_game_spine

_SCHEMA: dict[str, pl.DataType] = {
    "game_id": pl.String,
    "crew_foul_rate": pl.Float64,
    "crew_ftr_delta": pl.Float64,
    "crew_pace_delta": pl.Float64,
    "crew_home_bias": pl.Float64,
}
_METRICS = ("crew_foul_rate", "crew_ftr_delta", "crew_pace_delta", "crew_home_bias")


def crew_features(
    games: pl.DataFrame | pl.LazyFrame,
    possessions: pl.DataFrame | pl.LazyFrame,
    boxscores: pl.DataFrame | pl.LazyFrame,
    matchups: pl.DataFrame | pl.LazyFrame,
    officials: pl.DataFrame | pl.LazyFrame | None,
    *,
    target_date: date,
) -> pl.DataFrame:
    """Crew means of games worked before tip.

    Foul rate is box fouls over competitive possessions. FTr delta is the game
    free-throw rate minus that season's mean. Pace delta is game pace minus
    the league mean. Home bias is home minus away points per 100, minus the
    ridge edge ``β_off[home] - β_off[away] + β_def[away] - β_def[home]``.
    A missing file or an unassigned game leaves all four fields null.
    """
    slate = _slate(matchups)
    if slate.is_empty():
        return pl.DataFrame(schema=_SCHEMA)
    if officials is None:
        return _null_crew(slate)
    assigned = _officials(officials)
    if assigned.is_empty():
        return _null_crew(slate)
    history = _history_games(games, target_date)
    metrics = _game_metrics(history, possessions, boxscores, target_date)
    per_official = _official_means(assigned, metrics)
    return _attach_crew(slate, assigned, per_official)


def _game_metrics(
    history: pl.DataFrame,
    possessions: pl.DataFrame | pl.LazyFrame,
    boxscores: pl.DataFrame | pl.LazyFrame,
    target_date: date,
) -> pl.DataFrame:
    schema = {
        "game_id": pl.String,
        "season": pl.String,
        "foul_rate": pl.Float64,
        "ftr_delta": pl.Float64,
        "pace_delta": pl.Float64,
        "home_bias": pl.Float64,
    }
    if history.is_empty():
        return pl.DataFrame(schema=schema)
    scoring = _competitive_scoring(history, possessions, target_date)
    pace = _game_pace(history, possessions, target_date)
    fouls = _game_fouls(history, boxscores, target_date)
    base = history.select("game_id", "season", "home_team_id", "away_team_id").join(
        scoring, on="game_id", how="left"
    )
    base = base.join(pace, on="game_id", how="left").join(fouls, on="game_id", how="left")
    league_pace = base.select(pl.col("pace").mean()).item()
    season_ftr = base.group_by("season").agg(pl.col("ftr").mean().alias("season_ftr"))
    edges = _ridge_edges(base)
    return (
        base.join(season_ftr, on="season", how="left")
        .join(edges, on="game_id", how="left")
        .with_columns(
            _div(pl.col("fouls"), pl.col("possessions")).alias("foul_rate"),
            (pl.col("ftr") - pl.col("season_ftr")).alias("ftr_delta"),
            (pl.col("pace") - pl.lit(league_pace, dtype=pl.Float64)).alias("pace_delta"),
            (pl.col("home_edge") - pl.col("ridge_edge")).alias("home_bias"),
        )
        .select("game_id", "season", "foul_rate", "ftr_delta", "pace_delta", "home_bias")
    )


def _ridge_edges(games: pl.DataFrame) -> pl.DataFrame:
    """Predicted home edge from a points-per-100 ridge. League terms cancel."""
    empty = pl.DataFrame(schema={"game_id": pl.String, "ridge_edge": pl.Float64})
    sample = games.filter(
        pl.col("home_pts_per_100").is_not_null() & pl.col("away_pts_per_100").is_not_null()
    )
    if sample.is_empty():
        return empty
    window = set(_season_window(sample))
    fit_rows = sample.filter(pl.col("season").is_in(list(window)))
    if fit_rows.is_empty():
        return empty
    offense_beta, defense_beta = _fit_points_ridge(fit_rows)
    edges = []
    for row in sample.iter_rows(named=True):
        home = int(row["home_team_id"])
        away = int(row["away_team_id"])
        predicted = (
            offense_beta.get(home, 0.0)
            - offense_beta.get(away, 0.0)
            + defense_beta.get(away, 0.0)
            - defense_beta.get(home, 0.0)
        )
        edges.append({"game_id": row["game_id"], "ridge_edge": predicted})
    return pl.DataFrame(edges, schema={"game_id": pl.String, "ridge_edge": pl.Float64})


def _fit_points_ridge(games: pl.DataFrame) -> tuple[dict[int, float], dict[int, float]]:
    home = games.select(
        pl.col("home_team_id").alias("offense"),
        pl.col("away_team_id").alias("defense"),
        pl.col("home_pts_per_100").alias("pts"),
    )
    away = games.select(
        pl.col("away_team_id").alias("offense"),
        pl.col("home_team_id").alias("defense"),
        pl.col("away_pts_per_100").alias("pts"),
    )
    observations = pl.concat([home, away], how="vertical")
    teams = sorted(
        {
            int(team)
            for team in observations["offense"].to_list() + observations["defense"].to_list()
        }
    )
    index = {team: position for position, team in enumerate(teams)}
    width = len(teams)
    design = np.zeros((observations.height, width * 2), dtype=np.float64)
    target = observations["pts"].to_numpy().astype(np.float64)
    target = target - float(target.mean())
    for row, (offense, defense) in enumerate(
        zip(observations["offense"].to_list(), observations["defense"].to_list(), strict=True)
    ):
        design[row, index[int(offense)]] = 1.0
        design[row, width + index[int(defense)]] = 1.0
    gram = design.T @ design
    gram.flat[:: design.shape[1] + 1] += RIDGE_ALPHA
    beta = np.linalg.solve(gram, design.T @ target)
    offense_beta = {team: float(beta[index[team]]) for team in teams}
    defense_beta = {team: float(beta[width + index[team]]) for team in teams}
    return offense_beta, defense_beta


def _competitive_scoring(
    history: pl.DataFrame,
    possessions: pl.DataFrame | pl.LazyFrame,
    target_date: date,
) -> pl.DataFrame:
    frame = _as_lazy(possessions)
    names = frame.collect_schema().names()
    _require(
        names,
        (
            "game_id",
            "offense_team_id",
            "points_scored",
            "field_goal_attempts",
            "free_throw_attempts",
            "is_garbage_time",
            "is_low_leverage",
        ),
    )
    poss = frame.with_columns(
        pl.col("game_id").cast(pl.String),
        pl.col("offense_team_id").cast(pl.Int64),
        pl.col("points_scored").cast(pl.Float64, strict=False).fill_null(0.0),
        pl.col("field_goal_attempts").cast(pl.Float64, strict=False).fill_null(0.0),
        pl.col("free_throw_attempts").cast(pl.Float64, strict=False).fill_null(0.0),
    )
    if "game_date" in names:
        poss = poss.with_columns(pl.col("game_date").cast(pl.Date)).filter(
            pl.col("game_date").is_not_null() & (pl.col("game_date") < target_date)
        )
    joined = (
        poss.filter(competitive_mask())
        .join(
            history.lazy().select("game_id", "home_team_id", "away_team_id"),
            on="game_id",
            how="inner",
        )
        .with_columns((pl.col("offense_team_id") == pl.col("home_team_id")).alias("home_off"))
        .group_by("game_id")
        .agg(
            pl.col("points_scored").filter(pl.col("home_off")).sum().fill_null(0.0).alias("home_pts"),
            pl.col("points_scored").filter(~pl.col("home_off")).sum().fill_null(0.0).alias("away_pts"),
            pl.col("home_off").sum().alias("home_poss"),
            (~pl.col("home_off")).sum().alias("away_poss"),
            pl.col("field_goal_attempts").sum().alias("fga"),
            pl.col("free_throw_attempts").sum().alias("fta"),
            pl.len().alias("possessions"),
        )
        .with_columns(
            pl.when(pl.col("home_poss") > 0)
            .then(100.0 * pl.col("home_pts") / pl.col("home_poss"))
            .otherwise(None)
            .alias("home_pts_per_100"),
            pl.when(pl.col("away_poss") > 0)
            .then(100.0 * pl.col("away_pts") / pl.col("away_poss"))
            .otherwise(None)
            .alias("away_pts_per_100"),
            _div(pl.col("fta"), pl.col("fga")).alias("ftr"),
        )
        .with_columns(
            (pl.col("home_pts_per_100") - pl.col("away_pts_per_100")).alias("home_edge")
        )
        .collect()
    )
    return joined


def _game_pace(
    history: pl.DataFrame,
    possessions: pl.DataFrame | pl.LazyFrame,
    target_date: date,
) -> pl.DataFrame:
    spine = team_game_spine(history, possessions, target_date=target_date)
    if spine.is_empty():
        return pl.DataFrame(schema={"game_id": pl.String, "pace": pl.Float64})
    return (
        spine.group_by("game_id")
        .agg(pl.col("pace").drop_nulls().first().alias("pace"))
        .select("game_id", "pace")
    )


def _game_fouls(
    history: pl.DataFrame,
    boxscores: pl.DataFrame | pl.LazyFrame,
    target_date: date,
) -> pl.DataFrame:
    frame = _as_lazy(boxscores)
    names = frame.collect_schema().names()
    _require(names, ("game_id", "fouls"))
    boxes = frame.with_columns(
        pl.col("game_id").cast(pl.String),
        pl.col("fouls").cast(pl.Float64, strict=False).fill_null(0.0),
    )
    if "game_date" in names:
        boxes = boxes.with_columns(pl.col("game_date").cast(pl.Date)).filter(
            pl.col("game_date").is_null() | (pl.col("game_date") < target_date)
        )
    return (
        boxes.join(history.lazy().select("game_id"), on="game_id", how="inner")
        .group_by("game_id")
        .agg(pl.col("fouls").sum().alias("fouls"))
        .collect()
    )


def _official_means(assigned: pl.DataFrame, metrics: pl.DataFrame) -> pl.DataFrame:
    worked = assigned.join(metrics, on="game_id", how="inner")
    if worked.is_empty():
        return pl.DataFrame(
            schema={
                "official_id": pl.String,
                "foul_rate": pl.Float64,
                "ftr_delta": pl.Float64,
                "pace_delta": pl.Float64,
                "home_bias": pl.Float64,
            }
        )
    return worked.group_by("official_id").agg(
        pl.col("foul_rate").mean().alias("foul_rate"),
        pl.col("ftr_delta").mean().alias("ftr_delta"),
        pl.col("pace_delta").mean().alias("pace_delta"),
        pl.col("home_bias").mean().alias("home_bias"),
    )


def _attach_crew(
    slate: pl.DataFrame,
    assigned: pl.DataFrame,
    per_official: pl.DataFrame,
) -> pl.DataFrame:
    crew = (
        slate.select("game_id")
        .join(assigned, on="game_id", how="inner")
        .join(per_official, on="official_id", how="inner")
        .group_by("game_id")
        .agg(
            pl.col("foul_rate").mean().alias("crew_foul_rate"),
            pl.col("ftr_delta").mean().alias("crew_ftr_delta"),
            pl.col("pace_delta").mean().alias("crew_pace_delta"),
            pl.col("home_bias").mean().alias("crew_home_bias"),
        )
    )
    return (
        slate.select("game_id")
        .join(crew, on="game_id", how="left")
        .select("game_id", *_METRICS)
        .sort("game_id")
    )


def _null_crew(slate: pl.DataFrame) -> pl.DataFrame:
    return slate.select(
        "game_id",
        *[pl.lit(None, dtype=pl.Float64).alias(name) for name in _METRICS],
    ).sort("game_id")


def _history_games(games: pl.DataFrame | pl.LazyFrame, target_date: date) -> pl.DataFrame:
    frame = _as_lazy(games)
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


def _officials(officials: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame:
    frame = _as_lazy(officials)
    _require(frame.collect_schema().names(), ("game_id", "official_id"))
    return (
        frame.with_columns(
            pl.col("game_id").cast(pl.String),
            pl.col("official_id").cast(pl.String),
        )
        .filter(pl.col("game_id").is_not_null() & pl.col("official_id").is_not_null())
        .unique(subset=["game_id", "official_id"])
        .collect()
    )


def _slate(matchups: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame:
    frame = _as_lazy(matchups)
    _require(frame.collect_schema().names(), ("game_id", "home_team_id", "away_team_id"))
    return (
        frame.with_columns(pl.col("game_id").cast(pl.String))
        .select("game_id")
        .unique(subset=["game_id"])
        .collect()
    )


def _season_window(games: pl.DataFrame) -> list[str]:
    seasons = games.select("season").drop_nulls().unique().get_column("season").to_list()
    ordered = sorted({str(season) for season in seasons}, key=_season_start_year)
    return ordered[-RIDGE_SEASONS:]


def _season_start_year(season: str) -> int:
    try:
        return int(season[:4])
    except ValueError:
        return -1


def _drop_ineligible(frame: pl.LazyFrame) -> pl.LazyFrame:
    if "season_type" not in frame.collect_schema().names():
        return frame
    return frame.filter(
        pl.col("season_type").is_in(list(FEATURE_SEASON_TYPES)) | pl.col("season_type").is_null()
    )


def _div(numerator: pl.Expr, denominator: pl.Expr) -> pl.Expr:
    return pl.when(denominator > 0).then(numerator / denominator).otherwise(None)


def _as_lazy(frame: pl.DataFrame | pl.LazyFrame) -> pl.LazyFrame:
    return frame.lazy() if isinstance(frame, pl.DataFrame) else frame


def _require(names: list[str], columns: tuple[str, ...]) -> None:
    missing = [column for column in columns if column not in names]
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")
