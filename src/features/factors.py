"""Oliver four factors and start-type PPP on the competitive possession pool."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import polars as pl

from src.features.config import OLIVER_FTA_WEIGHT
from src.features.io import competitive_mask
from src.features.prep import START_BUCKETS, with_possession_facts

_COLUMNS = (
    "team_id",
    "efg",
    "tov_pct",
    "oreb_pct",
    "ftr",
    "ft_pct",
    "pts_per_oreb",
    "efg_allowed",
    "tov_forced",
    "dreb_pct",
    "ftr_allowed",
    "ppp_live_tov",
    "ppp_missed_fg",
    "ppp_made_fg",
    "ppp_deadball",
    "transition_ppp",
    "halfcourt_ppp",
    "live_dead_tov_ratio",
    "trans_pts_conceded",
)

_SCHEMA: dict[str, pl.DataType] = {"team_id": pl.Int64}
_SCHEMA.update({name: pl.Float64 for name in _COLUMNS if name != "team_id"})

_COUNT_COLUMNS = (
    "fga",
    "fgm",
    "fg3m",
    "fta",
    "ftm",
    "tov",
    "oreb",
    "oreb_points",
    *(f"pts_{bucket}" for bucket in START_BUCKETS),
    *(f"n_{bucket}" for bucket in START_BUCKETS),
)


def team_factor_features(
    possessions: pl.DataFrame | pl.LazyFrame,
    *,
    season: str,
    target_date: date,
    team_ids: Sequence[int] | None = None,
) -> pl.DataFrame:
    """Season-to-date factors for games strictly before tip.

    An empty bucket or a zero denominator stays null. ``n = 0`` is not a rate of 0.
    """
    competitive, facts = _competitive_history(possessions, season=season, target_date=target_date)
    offense = _side_totals(competitive, "offense_team_id")
    defense = _side_totals(competitive, "defense_team_id")
    base = _team_index(offense, defense, team_ids)
    if base.is_empty():
        return pl.DataFrame(schema=_SCHEMA)

    ratios = _live_dead_ratios(competitive, facts)
    joined = (
        base.join(_offense_rates(offense), on="team_id", how="left")
        .join(_defense_rates(defense), on="team_id", how="left")
        .join(ratios, on="team_id", how="left")
    )
    return joined.select(list(_SCHEMA)).sort("team_id")


def _competitive_history(
    possessions: pl.DataFrame | pl.LazyFrame,
    *,
    season: str,
    target_date: date,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    frame = possessions.lazy() if isinstance(possessions, pl.DataFrame) else possessions
    names = frame.collect_schema().names()
    required = (
        "game_id",
        "season",
        "game_date",
        "possession_number",
        "offense_team_id",
        "defense_team_id",
        "points_scored",
        "field_goal_attempts",
        "field_goals_made",
        "three_point_attempts",
        "three_points_made",
        "free_throw_attempts",
        "free_throws_made",
        "offensive_rebounds",
        "turnovers",
        "is_garbage_time",
        "is_low_leverage",
    )
    missing = [column for column in required if column not in names]
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")
    frame = frame.with_columns(
        pl.col("game_date").cast(pl.Date),
        pl.col("season").cast(pl.String),
        pl.col("offense_team_id").cast(pl.Int64),
        pl.col("defense_team_id").cast(pl.Int64),
        pl.col("possession_number").cast(pl.Int64),
    ).filter(
        (pl.col("season") == season)
        & pl.col("game_date").is_not_null()
        & (pl.col("game_date") < target_date)
    )
    if "start_bucket" not in frame.collect_schema().names():
        enriched = with_possession_facts(frame)
        frame = enriched if isinstance(enriched, pl.LazyFrame) else enriched.lazy()
    facts = frame.collect()
    competitive = facts.filter(pl.col("is_competitive"))
    return competitive, facts


def _side_totals(competitive: pl.DataFrame, team_column: str) -> pl.DataFrame:
    if competitive.is_empty():
        schema: dict[str, pl.DataType] = {"team_id": pl.Int64}
        schema.update({name: pl.Float64 for name in _COUNT_COLUMNS})
        return pl.DataFrame(schema=schema)
    bucket_aggs: list[pl.Expr] = []
    for bucket in START_BUCKETS:
        bucket_aggs.append(
            pl.col("points_scored")
            .filter(pl.col("start_bucket") == bucket)
            .sum()
            .cast(pl.Float64)
            .alias(f"pts_{bucket}")
        )
        bucket_aggs.append(
            (pl.col("start_bucket") == bucket).sum().cast(pl.Float64).alias(f"n_{bucket}")
        )
    return competitive.group_by(pl.col(team_column).alias("team_id")).agg(
        pl.col("field_goal_attempts").sum().cast(pl.Float64).alias("fga"),
        pl.col("field_goals_made").sum().cast(pl.Float64).alias("fgm"),
        pl.col("three_points_made").sum().cast(pl.Float64).alias("fg3m"),
        pl.col("free_throw_attempts").sum().cast(pl.Float64).alias("fta"),
        pl.col("free_throws_made").sum().cast(pl.Float64).alias("ftm"),
        pl.col("turnovers").sum().cast(pl.Float64).alias("tov"),
        pl.col("offensive_rebounds").sum().cast(pl.Float64).alias("oreb"),
        pl.col("points_scored")
        .filter(pl.col("offensive_rebounds") > 0)
        .sum()
        .cast(pl.Float64)
        .alias("oreb_points"),
        *bucket_aggs,
    )


def _offense_rates(totals: pl.DataFrame) -> pl.DataFrame:
    empty = pl.DataFrame(
        schema={
            "team_id": pl.Int64,
            "efg": pl.Float64,
            "tov_pct": pl.Float64,
            "oreb_pct": pl.Float64,
            "ftr": pl.Float64,
            "ft_pct": pl.Float64,
            "pts_per_oreb": pl.Float64,
            **{f"ppp_{bucket}": pl.Float64 for bucket in START_BUCKETS},
            "transition_ppp": pl.Float64,
            "halfcourt_ppp": pl.Float64,
        }
    )
    if totals.is_empty():
        return empty
    misses = pl.col("fga") - pl.col("fgm")
    # FG misses only. Extra OREB (missed free throws) clamps to 1, not above.
    return totals.with_columns(
        _div(pl.col("fgm") + 0.5 * pl.col("fg3m"), pl.col("fga")).alias("efg"),
        _div(
            pl.col("tov"),
            pl.col("fga") + OLIVER_FTA_WEIGHT * pl.col("fta") + pl.col("tov"),
        ).alias("tov_pct"),
        _unit_interval(pl.col("oreb"), misses).alias("oreb_pct"),
        _div(pl.col("fta"), pl.col("fga")).alias("ftr"),
        _div(pl.col("ftm"), pl.col("fta")).alias("ft_pct"),
        _div(pl.col("oreb_points"), pl.col("oreb")).alias("pts_per_oreb"),
        *[_ppp(bucket) for bucket in START_BUCKETS],
        _div(
            pl.col("pts_live_tov") + pl.col("pts_missed_fg"),
            pl.col("n_live_tov") + pl.col("n_missed_fg"),
        ).alias("transition_ppp"),
        _div(
            pl.col("pts_made_fg") + pl.col("pts_deadball"),
            pl.col("n_made_fg") + pl.col("n_deadball"),
        ).alias("halfcourt_ppp"),
    )


def _defense_rates(totals: pl.DataFrame) -> pl.DataFrame:
    if totals.is_empty():
        return pl.DataFrame(
            schema={
                "team_id": pl.Int64,
                "efg_allowed": pl.Float64,
                "tov_forced": pl.Float64,
                "dreb_pct": pl.Float64,
                "ftr_allowed": pl.Float64,
                "trans_pts_conceded": pl.Float64,
            }
        )
    misses = pl.col("fga") - pl.col("fgm")
    # DREB% = 1 − opponent OREB% after that rate is clamped to [0, 1].
    return totals.select(
        "team_id",
        _div(pl.col("fgm") + 0.5 * pl.col("fg3m"), pl.col("fga")).alias("efg_allowed"),
        _div(
            pl.col("tov"),
            pl.col("fga") + OLIVER_FTA_WEIGHT * pl.col("fta") + pl.col("tov"),
        ).alias("tov_forced"),
        _unit_interval(misses - pl.col("oreb"), misses).alias("dreb_pct"),
        _div(pl.col("fta"), pl.col("fga")).alias("ftr_allowed"),
        _div(pl.col("pts_live_tov"), pl.col("n_live_tov")).alias("trans_pts_conceded"),
    )


def _live_dead_ratios(competitive: pl.DataFrame, facts: pl.DataFrame) -> pl.DataFrame:
    """Live-ball starts after this team's TOV, divided by dead-ball starts after it."""
    schema = {"team_id": pl.Int64, "live_dead_tov_ratio": pl.Float64}
    if competitive.is_empty():
        return pl.DataFrame(schema=schema)
    previous = facts.select(
        "game_id",
        (pl.col("possession_number") + 1).alias("possession_number"),
        pl.col("offense_team_id").alias("team_id"),
        pl.col("turnovers").alias("prev_turnovers"),
    )
    linked = competitive.join(previous, on=["game_id", "possession_number"], how="left")
    after_tov = linked.filter(pl.col("prev_turnovers").fill_null(0) > 0)
    if after_tov.is_empty():
        return pl.DataFrame(schema=schema)
    counts = after_tov.group_by("team_id").agg(
        (pl.col("start_bucket") == "live_tov").sum().cast(pl.Float64).alias("live_n"),
        (pl.col("start_bucket") == "deadball").sum().cast(pl.Float64).alias("dead_n"),
    )
    return counts.with_columns(
        _div(pl.col("live_n"), pl.col("dead_n")).alias("live_dead_tov_ratio")
    ).select("team_id", "live_dead_tov_ratio")


def _team_index(
    offense: pl.DataFrame,
    defense: pl.DataFrame,
    team_ids: Sequence[int] | None,
) -> pl.DataFrame:
    if team_ids is not None:
        return (
            pl.DataFrame({"team_id": list(team_ids)})
            .with_columns(pl.col("team_id").cast(pl.Int64))
            .unique(maintain_order=True)
        )
    ids = pl.concat(
        [offense.select("team_id"), defense.select("team_id")],
        how="vertical",
    )
    if ids.is_empty():
        return pl.DataFrame(schema={"team_id": pl.Int64})
    return ids.unique().sort("team_id")


def _div(numerator: pl.Expr, denominator: pl.Expr) -> pl.Expr:
    return pl.when(denominator > 0).then(numerator / denominator).otherwise(None)


def _unit_interval(numerator: pl.Expr, denominator: pl.Expr) -> pl.Expr:
    """Share of FG-miss chances. Null stays null; values outside [0, 1] clip."""
    return _div(numerator, denominator).clip(0.0, 1.0)


def _ppp(bucket: str) -> pl.Expr:
    return _div(pl.col(f"pts_{bucket}"), pl.col(f"n_{bucket}")).alias(f"ppp_{bucket}")
