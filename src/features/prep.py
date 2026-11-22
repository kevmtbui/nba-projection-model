"""Team-game spine: clocks, start-type buckets, competitive pace."""

from __future__ import annotations

import re
from datetime import date

import polars as pl

from src.features.config import REGULATION_SECONDS
from src.features.io import competitive_mask

# Period clock. Fractional suffix is a fraction of one second ("0:07.4" = 7.4).
CLOCK_PATTERN = r"^\s*(\d+):([0-5]\d)(?:\.(\d+))?\s*$"
_CLOCK_RE = re.compile(CLOCK_PATTERN)

START_BUCKETS = ("live_tov", "missed_fg", "made_fg", "deadball")

_SPINE_SCHEMA: dict[str, pl.DataType] = {
    "game_id": pl.String,
    "season": pl.String,
    "game_date": pl.Date,
    "arena": pl.String,
    "team_id": pl.Int64,
    "opponent_id": pl.Int64,
    "is_home": pl.Boolean,
    "offensive_poss": pl.Int64,
    "opponent_poss": pl.Int64,
    "competitive_seconds": pl.Float64,
    "pace": pl.Float64,
}


def parse_clock_seconds(clock: str | None) -> float | None:
    """Seconds remaining on a period clock. Unparseable values are null."""
    if clock is None:
        return None
    match = _CLOCK_RE.fullmatch(str(clock))
    if match is None:
        return None
    minutes = int(match.group(1))
    seconds = int(match.group(2))
    fraction = match.group(3)
    fractional = 0.0 if fraction is None else int(fraction) / (10 ** len(fraction))
    return minutes * 60.0 + seconds + fractional


def possession_duration_seconds(start: str | None, end: str | None) -> float | None:
    """Elapsed seconds inside one period. A backward clock is null."""
    start_seconds = parse_clock_seconds(start)
    end_seconds = parse_clock_seconds(end)
    if start_seconds is None or end_seconds is None:
        return None
    duration = start_seconds - end_seconds
    if duration < 0:
        return None
    return duration


def start_type_bucket(start_type: str | None) -> str:
    """Map pbpstats start labels onto live-ball, miss, make, or dead ball."""
    if start_type is None:
        return "deadball"
    key = "".join(char for char in start_type.lower() if char not in " _")
    if "liveball" in key:
        return "live_tov"
    if "missed" in key:
        return "missed_fg"
    if "made" in key:
        return "made_fg"
    return "deadball"


def with_possession_facts(
    possessions: pl.DataFrame | pl.LazyFrame,
) -> pl.DataFrame | pl.LazyFrame:
    """Add duration, start bucket, and the Phase 1 competitive flag."""
    lazy = _as_lazy(possessions)
    names = lazy.collect_schema().names()
    required = (
        "start_clock",
        "end_clock",
        "is_garbage_time",
        "is_low_leverage",
    )
    _require(names, required)
    if "possession_start_type" not in names:
        lazy = lazy.with_columns(pl.lit(None, dtype=pl.String).alias("possession_start_type"))
    enriched = lazy.with_columns(
        _clock_seconds("start_clock").alias("start_seconds"),
        _clock_seconds("end_clock").alias("end_seconds"),
        _start_bucket_expr().alias("start_bucket"),
        competitive_mask().alias("is_competitive"),
    ).with_columns(
        pl.when(
            pl.col("start_seconds").is_not_null()
            & pl.col("end_seconds").is_not_null()
            & (pl.col("start_seconds") >= pl.col("end_seconds"))
        )
        .then(pl.col("start_seconds") - pl.col("end_seconds"))
        .otherwise(None)
        .alias("duration_seconds"),
        pl.col("start_bucket").is_in(["live_tov", "missed_fg"]).alias("is_transition"),
        pl.col("start_bucket").is_in(["made_fg", "deadball"]).alias("is_halfcourt"),
    )
    return _like(possessions, enriched)


def team_game_spine(
    games: pl.DataFrame | pl.LazyFrame,
    possessions: pl.DataFrame | pl.LazyFrame,
    *,
    target_date: date | None = None,
) -> pl.DataFrame:
    """One row per team-game. Pace uses competitive possessions only.

    A null duration is left out of competitive_seconds and still counts as a
    possession. Non-competitive rows stay off both the count and the seconds.
    """
    games_lf = _as_lazy(games)
    poss_lf = _as_lazy(possessions)
    _require(
        games_lf.collect_schema().names(),
        ("game_id", "season", "game_date", "home_team_id", "away_team_id"),
    )
    games_lf = games_lf.with_columns(pl.col("game_date").cast(pl.Date))
    if "game_date" in poss_lf.collect_schema().names():
        poss_lf = poss_lf.with_columns(pl.col("game_date").cast(pl.Date))
    if target_date is not None:
        games_lf = games_lf.filter(pl.col("game_date") < target_date)
        if "game_date" in poss_lf.collect_schema().names():
            poss_lf = poss_lf.filter(pl.col("game_date") < target_date)

    if games_lf.limit(1).collect().is_empty():
        return pl.DataFrame(schema=_SPINE_SCHEMA)

    roster = pl.concat(
        [
            games_lf.select(
                "game_id",
                pl.col("home_team_id").cast(pl.Int64).alias("offense_team_id"),
            ),
            games_lf.select(
                "game_id",
                pl.col("away_team_id").cast(pl.Int64).alias("offense_team_id"),
            ),
        ],
        how="vertical",
    )
    facts = with_possession_facts(poss_lf)
    assert isinstance(facts, pl.LazyFrame)
    competitive = facts.filter(pl.col("is_competitive")).join(
        roster, on=["game_id", "offense_team_id"], how="semi"
    )
    seconds = competitive.group_by("game_id").agg(
        pl.col("duration_seconds").sum().alias("competitive_seconds")
    )
    counts = competitive.group_by(["game_id", "offense_team_id"]).agg(
        pl.len().cast(pl.Int64).alias("offensive_poss")
    )

    spine = pl.concat(
        [
            _team_rows(games_lf, team="home_team_id", opponent="away_team_id", is_home=True),
            _team_rows(games_lf, team="away_team_id", opponent="home_team_id", is_home=False),
        ],
        how="vertical",
    )
    spine = (
        spine.join(seconds, on="game_id", how="left")
        .join(counts.rename({"offense_team_id": "team_id"}), on=["game_id", "team_id"], how="left")
        .join(
            counts.rename(
                {"offense_team_id": "opponent_id", "offensive_poss": "opponent_poss"}
            ),
            on=["game_id", "opponent_id"],
            how="left",
        )
        .with_columns(
            pl.col("offensive_poss").fill_null(0).cast(pl.Int64),
            pl.col("opponent_poss").fill_null(0).cast(pl.Int64),
            pl.col("competitive_seconds").fill_null(0.0),
        )
        .with_columns(
            pl.when(pl.col("competitive_seconds") > 0)
            .then(
                pl.lit(REGULATION_SECONDS)
                * (pl.col("offensive_poss") + pl.col("opponent_poss"))
                / (2.0 * pl.col("competitive_seconds"))
            )
            .otherwise(None)
            .alias("pace")
        )
        .select(list(_SPINE_SCHEMA))
    )
    return spine.collect()


def _clock_seconds(column: str) -> pl.Expr:
    groups = pl.col(column).cast(pl.Utf8).str.extract_groups(CLOCK_PATTERN)
    minutes = groups.struct.field("1").cast(pl.Float64, strict=False)
    seconds = groups.struct.field("2").cast(pl.Float64, strict=False)
    fraction = groups.struct.field("3")
    fractional = (
        pl.when(fraction.is_null())
        .then(pl.lit(0.0))
        .otherwise(fraction.cast(pl.Float64) / pl.lit(10.0).pow(fraction.str.len_chars()))
    )
    return pl.when(minutes.is_not_null() & seconds.is_not_null()).then(
        minutes * 60.0 + seconds + fractional
    )


def _start_bucket_expr() -> pl.Expr:
    key = (
        pl.col("possession_start_type")
        .cast(pl.Utf8)
        .str.to_lowercase()
        .str.replace_all(r"[ _]", "")
    )
    return (
        pl.when(key.is_null())
        .then(pl.lit("deadball"))
        .when(key.str.contains("liveball"))
        .then(pl.lit("live_tov"))
        .when(key.str.contains("missed"))
        .then(pl.lit("missed_fg"))
        .when(key.str.contains("made"))
        .then(pl.lit("made_fg"))
        .otherwise(pl.lit("deadball"))
    )


def _team_rows(
    games: pl.LazyFrame,
    *,
    team: str,
    opponent: str,
    is_home: bool,
) -> pl.LazyFrame:
    names = games.collect_schema().names()
    arena = pl.col("arena") if "arena" in names else pl.lit(None, dtype=pl.String)
    return games.select(
        pl.col("game_id").cast(pl.String),
        pl.col("season").cast(pl.String),
        pl.col("game_date").cast(pl.Date),
        arena.alias("arena"),
        pl.col(team).cast(pl.Int64).alias("team_id"),
        pl.col(opponent).cast(pl.Int64).alias("opponent_id"),
        pl.lit(is_home).alias("is_home"),
    )


def _require(names: list[str], columns: tuple[str, ...]) -> None:
    missing = [column for column in columns if column not in names]
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")


def _as_lazy(frame: pl.DataFrame | pl.LazyFrame) -> pl.LazyFrame:
    if isinstance(frame, pl.LazyFrame):
        return frame
    return frame.lazy()


def _like(
    source: pl.DataFrame | pl.LazyFrame,
    lazy: pl.LazyFrame,
) -> pl.DataFrame | pl.LazyFrame:
    if isinstance(source, pl.LazyFrame):
        return lazy
    return lazy.collect()
