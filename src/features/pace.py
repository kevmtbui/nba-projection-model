"""Rolling, EWMA, and Bayesian team pace from the team-game spine."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import polars as pl

from src.features.config import (
    PACE_EWMA_HALF_LIFE,
    PACE_PRIOR_STRENGTH,
    PACE_WINDOW_LONG,
    PACE_WINDOW_SHORT,
)

_FEATURE_SCHEMA: dict[str, pl.DataType] = {
    "team_id": pl.Int64,
    "season_games": pl.Int64,
    "pace_10": pl.Float64,
    "pace_15": pl.Float64,
    "pace_ewma": pl.Float64,
    "pace_var_15": pl.Float64,
    "prior_pace": pl.Float64,
    "pace_shrunk": pl.Float64,
}


def ewma_pace(
    paces: Sequence[float],
    *,
    half_life: float = PACE_EWMA_HALF_LIFE,
) -> float | None:
    """EWMA with adjust=True. Oldest game is index 0.

    w_i = (1/2) ^ ((n - 1 - i) / half_life).
    """
    values = [float(pace) for pace in paces]
    if not values:
        return None
    decay = 0.5 ** (1.0 / half_life)
    newest = len(values) - 1
    weighted = 0.0
    weight_sum = 0.0
    for index, value in enumerate(values):
        weight = decay ** (newest - index)
        weighted += weight * value
        weight_sum += weight
    return weighted / weight_sum


def shrink_pace(
    observed: float | None,
    prior: float | None,
    n: int,
    k: int = PACE_PRIOR_STRENGTH,
) -> float | None:
    """(n * pace_ewma + k * prior) / (n + k). n = 0 returns the prior."""
    if n < 0:
        raise ValueError("n must be non-negative")
    if n == 0 or observed is None:
        return prior
    if prior is None:
        return observed
    return (n * observed + k * prior) / (n + k)


def expected_game_pace(
    home_shrunk: float | None,
    away_shrunk: float | None,
) -> tuple[float | None, float | None]:
    """Mean of the two shrunk paces, and home minus away."""
    if home_shrunk is None or away_shrunk is None:
        return None, None
    return (home_shrunk + away_shrunk) / 2.0, home_shrunk - away_shrunk


def previous_season(season: str) -> str | None:
    """Season label one year earlier. ``2024-25`` -> ``2023-24``."""
    try:
        start = int(season[:4])
    except ValueError:
        return None
    if start < 1:
        return None
    return f"{start - 1}-{start % 100:02d}"


def team_pace_features(
    team_games: pl.DataFrame | pl.LazyFrame,
    *,
    season: str,
    target_date: date,
    team_ids: Sequence[int] | None = None,
) -> pl.DataFrame:
    """Pre-tip pace features. Rolling stats use the slate season only.

    Prior is that team's final EWMA from the previous season. A missing
    previous season falls back to the league mean of every pace before tip.
    Opening night (n = 0) therefore equals the prior.
    """
    history = _history(team_games, target_date)
    base = _team_index(history, team_ids)
    if base.is_empty():
        return pl.DataFrame(schema=_FEATURE_SCHEMA)

    league_mean = _league_mean(history)
    current = _current_snapshot(history.filter(pl.col("season") == season))
    priors = _priors(history, base, previous_season(season), league_mean)
    features = (
        base.join(current, on="team_id", how="left")
        .join(priors, on="team_id", how="left")
        .with_columns(pl.col("season_games").fill_null(0).cast(pl.Int64))
        .with_columns(_shrink_expr().alias("pace_shrunk"))
        .select(list(_FEATURE_SCHEMA))
        .sort("team_id")
    )
    return features


def _history(team_games: pl.DataFrame | pl.LazyFrame, target_date: date) -> pl.DataFrame:
    frame = team_games.lazy() if isinstance(team_games, pl.DataFrame) else team_games
    names = frame.collect_schema().names()
    _require(names, ("team_id", "season", "game_date", "game_id", "pace"))
    history = frame.with_columns(
        pl.col("team_id").cast(pl.Int64),
        pl.col("season").cast(pl.String),
        pl.col("game_date").cast(pl.Date),
        pl.col("game_id").cast(pl.String),
        pl.col("pace").cast(pl.Float64, strict=False),
    ).filter(
        pl.col("game_date").is_not_null()
        & (pl.col("game_date") < target_date)
        & pl.col("pace").is_not_null()
    )
    return history.collect()


def _team_index(history: pl.DataFrame, team_ids: Sequence[int] | None) -> pl.DataFrame:
    if team_ids is None:
        if history.is_empty():
            return pl.DataFrame(schema={"team_id": pl.Int64})
        return history.select("team_id").unique().sort("team_id")
    return pl.DataFrame({"team_id": list(team_ids)}).with_columns(
        pl.col("team_id").cast(pl.Int64)
    ).unique(maintain_order=True)


def _league_mean(history: pl.DataFrame) -> float | None:
    if history.is_empty():
        return None
    value = history.select(pl.col("pace").mean()).item()
    if value is None:
        return None
    return float(value)


def _current_snapshot(games: pl.DataFrame) -> pl.DataFrame:
    if games.is_empty():
        return pl.DataFrame(
            schema={
                "team_id": pl.Int64,
                "season_games": pl.Int64,
                "pace_10": pl.Float64,
                "pace_15": pl.Float64,
                "pace_ewma": pl.Float64,
                "pace_var_15": pl.Float64,
            }
        )
    ordered = games.sort(["team_id", "game_date", "game_id"])
    trailed = ordered.with_columns(
        pl.col("pace")
        .rolling_mean(window_size=PACE_WINDOW_SHORT, min_samples=1)
        .over("team_id")
        .alias("pace_10"),
        pl.col("pace")
        .rolling_mean(window_size=PACE_WINDOW_LONG, min_samples=1)
        .over("team_id")
        .alias("pace_15"),
        pl.col("pace")
        .rolling_var(window_size=PACE_WINDOW_LONG, min_samples=2, ddof=1)
        .over("team_id")
        .alias("pace_var_15"),
        pl.col("pace")
        .ewm_mean(half_life=PACE_EWMA_HALF_LIFE, adjust=True)
        .over("team_id")
        .alias("pace_ewma"),
    )
    latest = trailed.group_by("team_id", maintain_order=True).tail(1).select(
        "team_id", "pace_10", "pace_15", "pace_var_15", "pace_ewma"
    )
    counts = ordered.group_by("team_id").agg(pl.len().cast(pl.Int64).alias("season_games"))
    return latest.join(counts, on="team_id", how="left")


def _priors(
    history: pl.DataFrame,
    base: pl.DataFrame,
    previous: str | None,
    league_mean: float | None,
) -> pl.DataFrame:
    """Team EWMA from the previous season, else the league mean."""
    if previous is None:
        previous_games = history.clear()
    else:
        previous_games = history.filter(pl.col("season") == previous)
    if previous_games.is_empty():
        return base.with_columns(pl.lit(league_mean, dtype=pl.Float64).alias("prior_pace"))

    ordered = previous_games.sort(["team_id", "game_date", "game_id"])
    trailed = ordered.with_columns(
        pl.col("pace")
        .ewm_mean(half_life=PACE_EWMA_HALF_LIFE, adjust=True)
        .over("team_id")
        .alias("prior_pace")
    )
    finals = trailed.group_by("team_id", maintain_order=True).tail(1).select(
        "team_id", "prior_pace"
    )
    priors = base.join(finals, on="team_id", how="left")
    if league_mean is None:
        return priors
    return priors.with_columns(pl.col("prior_pace").fill_null(league_mean))


def _shrink_expr() -> pl.Expr:
    n = pl.col("season_games").cast(pl.Float64)
    observed = pl.col("pace_ewma")
    prior = pl.col("prior_pace")
    strength = float(PACE_PRIOR_STRENGTH)
    blended = (n * observed + strength * prior) / (n + strength)
    return (
        pl.when((pl.col("season_games") == 0) | observed.is_null())
        .then(prior)
        .when(prior.is_null())
        .then(observed)
        .otherwise(blended)
    )


def _require(names: list[str], columns: tuple[str, ...]) -> None:
    missing = [column for column in columns if column not in names]
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")
