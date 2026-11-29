"""Pre-tip HCA, rest, flight, timezone, and altitude."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import polars as pl

from src.features.config import (
    ALTITUDE_FT,
    HCA_BASELINE_PER_100,
    HCA_MAX_PER_100,
    HCA_MIN_PER_100,
    HCA_PRIOR_STRENGTH,
    REST_DAYS_CAP,
)
from src.features.io import competitive_mask
from src.features.reference import Arena, haversine_miles, home_arena, lookup_arena
from src.features.schedule import is_nba_cup_game

_SCHEMA: dict[str, pl.DataType] = {
    "game_id": pl.String,
    "hca_pts_per_100": pl.Float64,
    "rest_diff": pl.Float64,
    "home_b2b": pl.Boolean,
    "away_b2b": pl.Boolean,
    "home_3in4": pl.Boolean,
    "away_3in4": pl.Boolean,
    "home_miles": pl.Float64,
    "away_miles": pl.Float64,
    "home_tz_crossed": pl.Float64,
    "away_tz_crossed": pl.Float64,
    "elevation_ft": pl.Float64,
    "elevation_delta_home": pl.Float64,
    "elevation_delta_away": pl.Float64,
    "is_altitude": pl.Boolean,
    "is_cup_game": pl.Boolean,
}


def matchup_context(
    games: pl.DataFrame | pl.LazyFrame,
    possessions: pl.DataFrame | pl.LazyFrame,
    matchups: pl.DataFrame | pl.LazyFrame,
    *,
    target_date: date,
) -> pl.DataFrame:
    """One row per slate game. History is strictly before tip.

    Tonight's building is games.arena, else the home team's modal arena, else
    that team's static home. A null previous game leaves miles and deltas null.
    """
    slate = _slate(matchups)
    if slate.is_empty():
        return pl.DataFrame(schema=_SCHEMA)
    history = _history_games(games, target_date)
    modal = _modal_home_arenas(history)
    league_hca, team_hca = _shrunk_hca(history, possessions, target_date)
    log = _team_log(history)
    rows = [
        _context_row(
            side,
            target_date=target_date,
            modal=modal,
            league_hca=league_hca,
            team_hca=team_hca,
            log=log,
        )
        for side in slate.iter_rows(named=True)
    ]
    return pl.DataFrame(rows, schema=_SCHEMA).sort("game_id")


def utc_offset_hours(timezone: str, on: date) -> float:
    """Hours east of UTC at local noon, so a DST boundary at midnight is avoided."""
    moment = datetime.combine(on, time(12, 0), tzinfo=ZoneInfo(timezone))
    offset = moment.utcoffset()
    if offset is None:
        return 0.0
    return offset.total_seconds() / 3600.0


def resolve_venue(
    arena_name: str | None,
    home_team_id: int,
    modal: dict[int, Arena],
) -> Arena | None:
    """Named arena, else the home team's modal building, else the static home."""
    found = lookup_arena(arena_name)
    if found is not None:
        return found
    if home_team_id in modal:
        return modal[home_team_id]
    return home_arena(home_team_id)


def _context_row(
    side: dict[str, object],
    *,
    target_date: date,
    modal: dict[int, Arena],
    league_hca: float | None,
    team_hca: dict[int, float],
    log: pl.DataFrame,
) -> dict[str, object]:
    home_id = int(side["home_team_id"])
    away_id = int(side["away_team_id"])
    raw_arena = side.get("arena")
    tonight = resolve_venue(raw_arena if isinstance(raw_arena, str) else None, home_id, modal)
    home_rest, home_b2b, home_3in4, home_prev = _rest_and_previous(log, home_id, target_date)
    away_rest, away_b2b, away_3in4, away_prev = _rest_and_previous(log, away_id, target_date)
    home_from = _previous_venue(home_prev, modal)
    away_from = _previous_venue(away_prev, modal)
    return {
        "game_id": side["game_id"],
        "hca_pts_per_100": None if league_hca is None else team_hca.get(home_id, league_hca),
        "rest_diff": _rest_diff(home_rest, away_rest),
        "home_b2b": home_b2b,
        "away_b2b": away_b2b,
        "home_3in4": home_3in4,
        "away_3in4": away_3in4,
        "home_miles": _miles(home_from, tonight),
        "away_miles": _miles(away_from, tonight),
        "home_tz_crossed": _tz_cross(home_from, tonight, target_date),
        "away_tz_crossed": _tz_cross(away_from, tonight, target_date),
        "elevation_ft": None if tonight is None else tonight.elevation_ft,
        "elevation_delta_home": _elevation_delta(home_from, tonight),
        "elevation_delta_away": _elevation_delta(away_from, tonight),
        "is_altitude": None if tonight is None else tonight.elevation_ft >= ALTITUDE_FT,
        "is_cup_game": is_nba_cup_game(
            target_date,
            side.get("game_label"),
            side.get("game_sub_label"),
            side.get("series_text"),
            stored=side.get("is_cup_game"),
        ),
    }


def _rest_and_previous(
    log: pl.DataFrame,
    team_id: int,
    target_date: date,
) -> tuple[int | None, bool | None, bool, dict[str, object] | None]:
    """Capped rest, back-to-back, 3-in-4, and the last game row."""
    played = log.filter(pl.col("team_id") == team_id).sort(["game_date", "game_id"])
    window = {target_date - timedelta(days=offset) for offset in (1, 2, 3)}
    three_in_four = played.filter(pl.col("game_date").is_in(list(window))).height >= 2
    if played.is_empty():
        return None, None, three_in_four, None
    previous = played.tail(1).row(0, named=True)
    raw = (target_date - previous["game_date"]).days - 1
    capped = min(raw, REST_DAYS_CAP)
    return capped, raw == 0, three_in_four, previous


def _previous_venue(previous: dict[str, object] | None, modal: dict[int, Arena]) -> Arena | None:
    if previous is None:
        return None
    arena_name = previous["arena"] if isinstance(previous["arena"], str) else None
    return resolve_venue(arena_name, int(previous["home_team_id"]), modal)


def _rest_diff(home_rest: int | None, away_rest: int | None) -> float | None:
    if home_rest is None or away_rest is None:
        return None
    return float(home_rest - away_rest)


def _miles(origin: Arena | None, dest: Arena | None) -> float | None:
    if origin is None or dest is None:
        return None
    return haversine_miles(origin.latitude, origin.longitude, dest.latitude, dest.longitude)


def _tz_cross(origin: Arena | None, dest: Arena | None, on: date) -> float | None:
    # Positive means the slate site is east of the previous building.
    if origin is None or dest is None:
        return None
    return utc_offset_hours(dest.timezone, on) - utc_offset_hours(origin.timezone, on)


def _elevation_delta(origin: Arena | None, dest: Arena | None) -> float | None:
    if origin is None or dest is None:
        return None
    return dest.elevation_ft - origin.elevation_ft


def clamp_hca(value: float) -> float:
    """Hold a home-court edge on the ``[+1.5, +2.5]`` band."""
    return min(max(float(value), HCA_MIN_PER_100), HCA_MAX_PER_100)


def _shrunk_hca(
    history: pl.DataFrame,
    possessions: pl.DataFrame | pl.LazyFrame,
    target_date: date,
) -> tuple[float | None, dict[int, float]]:
    """Shrink each team's home edge toward ``+2.0``, then clamp to ``[+1.5, +2.5]``.

    ``(n * team edge + k * 2.0) / (n + k)``. A team with no home games gets the
    baseline. An empty possession history returns ``None`` so the simulation
    can fill the same baseline later.
    """
    edges = _game_edges(history, possessions, target_date)
    if edges.is_empty():
        return None, {}
    per_team = edges.group_by("home_team_id").agg(
        pl.col("edge").mean().alias("edge"),
        pl.len().alias("n"),
    )
    shrunk = {
        int(row["home_team_id"]): clamp_hca(
            (
                float(row["n"]) * float(row["edge"])
                + HCA_PRIOR_STRENGTH * HCA_BASELINE_PER_100
            )
            / (float(row["n"]) + HCA_PRIOR_STRENGTH)
        )
        for row in per_team.iter_rows(named=True)
    }
    return HCA_BASELINE_PER_100, shrunk


def _game_edges(
    history: pl.DataFrame,
    possessions: pl.DataFrame | pl.LazyFrame,
    target_date: date,
) -> pl.DataFrame:
    empty = pl.DataFrame(schema={"game_id": pl.String, "home_team_id": pl.Int64, "edge": pl.Float64})
    if history.is_empty():
        return empty
    frame = possessions.lazy() if isinstance(possessions, pl.DataFrame) else possessions
    names = frame.collect_schema().names()
    required = ("game_id", "offense_team_id", "points_scored", "is_garbage_time", "is_low_leverage")
    missing = [column for column in required if column not in names]
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")
    poss = frame.with_columns(
        pl.col("game_id").cast(pl.String),
        pl.col("offense_team_id").cast(pl.Int64),
        pl.col("points_scored").cast(pl.Float64, strict=False).fill_null(0.0),
    )
    if "game_date" in names:
        poss = poss.with_columns(pl.col("game_date").cast(pl.Date)).filter(
            pl.col("game_date").is_not_null() & (pl.col("game_date") < target_date)
        )
    joined = (
        poss.filter(competitive_mask())
        .join(history.lazy().select("game_id", "home_team_id"), on="game_id", how="inner")
        .with_columns((pl.col("offense_team_id") == pl.col("home_team_id")).alias("home_off"))
        .group_by("game_id", "home_team_id")
        .agg(
            pl.col("points_scored").filter(pl.col("home_off")).sum().fill_null(0.0).alias("home_pts"),
            pl.col("points_scored").filter(~pl.col("home_off")).sum().fill_null(0.0).alias("away_pts"),
            pl.col("home_off").sum().alias("home_poss"),
            (~pl.col("home_off")).sum().alias("away_poss"),
        )
        .filter((pl.col("home_poss") > 0) & (pl.col("away_poss") > 0))
        .with_columns(
            (
                100.0 * pl.col("home_pts") / pl.col("home_poss")
                - 100.0 * pl.col("away_pts") / pl.col("away_poss")
            ).alias("edge")
        )
        .select("game_id", "home_team_id", "edge")
        .collect()
    )
    return joined


def _modal_home_arenas(history: pl.DataFrame) -> dict[int, Arena]:
    """Most common resolved arena on each team's home games before tip."""
    counts: dict[int, dict[str, int]] = {}
    arenas: dict[str, Arena] = {}
    if history.is_empty() or "arena" not in history.columns:
        return {}
    for row in history.iter_rows(named=True):
        arena = lookup_arena(row["arena"] if isinstance(row["arena"], str) else None)
        if arena is None:
            continue
        team_id = int(row["home_team_id"])
        counts.setdefault(team_id, {})
        counts[team_id][arena.name] = counts[team_id].get(arena.name, 0) + 1
        arenas[arena.name] = arena
    modal: dict[int, Arena] = {}
    for team_id, names in counts.items():
        chosen = sorted(names.items(), key=lambda item: (-item[1], item[0]))[0][0]
        modal[team_id] = arenas[chosen]
    return modal


def _team_log(history: pl.DataFrame) -> pl.DataFrame:
    schema = {
        "game_id": pl.String,
        "game_date": pl.Date,
        "team_id": pl.Int64,
        "home_team_id": pl.Int64,
        "arena": pl.String,
    }
    if history.is_empty():
        return pl.DataFrame(schema=schema)
    arena = pl.col("arena") if "arena" in history.columns else pl.lit(None, dtype=pl.String)
    base = history.with_columns(arena.alias("arena"))
    home = base.select(
        "game_id",
        "game_date",
        pl.col("home_team_id").alias("team_id"),
        "home_team_id",
        "arena",
    )
    away = base.select(
        "game_id",
        "game_date",
        pl.col("away_team_id").alias("team_id"),
        "home_team_id",
        "arena",
    )
    return pl.concat([home, away], how="vertical")


def _history_games(games: pl.DataFrame | pl.LazyFrame, target_date: date) -> pl.DataFrame:
    frame = games.lazy() if isinstance(games, pl.DataFrame) else games
    names = frame.collect_schema().names()
    required = ("game_id", "game_date", "home_team_id", "away_team_id")
    missing = [column for column in required if column not in names]
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")
    history = frame.with_columns(
        pl.col("game_id").cast(pl.String),
        pl.col("game_date").cast(pl.Date),
        pl.col("home_team_id").cast(pl.Int64),
        pl.col("away_team_id").cast(pl.Int64),
    ).filter(pl.col("game_date").is_not_null() & (pl.col("game_date") < target_date))
    if "arena" in names:
        history = history.with_columns(pl.col("arena").cast(pl.String))
    return history.collect()


def _slate(matchups: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame:
    frame = matchups.lazy() if isinstance(matchups, pl.DataFrame) else matchups
    names = frame.collect_schema().names()
    required = ("game_id", "home_team_id", "away_team_id")
    missing = [column for column in required if column not in names]
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")
    slate = frame.with_columns(
        pl.col("game_id").cast(pl.String),
        pl.col("home_team_id").cast(pl.Int64),
        pl.col("away_team_id").cast(pl.Int64),
    )
    if "arena" in names:
        slate = slate.with_columns(pl.col("arena").cast(pl.String))
    else:
        slate = slate.with_columns(pl.lit(None, dtype=pl.String).alias("arena"))
    aliases = {
        "gameLabel": "game_label",
        "GAME_LABEL": "game_label",
        "gameSubLabel": "game_sub_label",
        "GAME_SUB_LABEL": "game_sub_label",
        "seriesText": "series_text",
        "SERIES_TEXT": "series_text",
    }
    for source, target in aliases.items():
        if source in slate.collect_schema().names() and target not in slate.collect_schema().names():
            slate = slate.rename({source: target})
    names = slate.collect_schema().names()
    keep = ["game_id", "home_team_id", "away_team_id", "arena"]
    for column in ("is_cup_game", "game_label", "game_sub_label", "series_text"):
        if column in names:
            keep.append(column)
    return slate.select(keep).collect()
