"""Pre-tip player rates and league shrinkage targets.

History is ``game_date < target_date`` inside the matchup season. A missing
injury path leaves every prior player active.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

import polars as pl

from src.features.config import (
    FEATURE_SEASON_TYPES,
    OLIVER_FTA_WEIGHT,
    ROTATION_MINUTES,
    USAGE_REDIST_GAMMA,
)
from src.features.io import competitive_mask, latest_available_season, scan_history
from src.features.prep import team_game_spine
from src.features.schema import MatchupVector
from src.simulation.config import (
    LEAGUE_EFG,
    LEAGUE_FG3_PCT,
    LEAGUE_FOUL_RATE,
    LEAGUE_FTR,
    LEAGUE_FT_PCT,
    LEAGUE_LIVE_DEAD,
    LEAGUE_OREB,
    LEAGUE_PACE,
    LEAGUE_PPP,
    LEAGUE_PTS_PER_OREB,
    LEAGUE_THREE_PAR,
    LEAGUE_TOV,
    PACE_SIGMA_PRIOR,
    ROTATION_LIMIT,
    STARTER_SHARE,
)
from src.storage import ParquetLake

_Reference = pl.DataFrame | pl.LazyFrame | str | Path | None

PLAYER_COLUMNS = (
    "team_id",
    "player_id",
    "player_name",
    "games",
    "minutes",
    "mpg",
    "usage",
    "pts_per_min",
    "reb_per_min",
    "ast_per_min",
    "fg3m_per_min",
    "fouls_per_min",
    "starter_share",
    "is_starter",
)

_PLAYER_SCHEMA: dict[str, pl.DataType] = {
    "team_id": pl.Int64,
    "player_id": pl.Int64,
    "player_name": pl.String,
    "games": pl.Int64,
    "minutes": pl.Float64,
    "mpg": pl.Float64,
    "usage": pl.Float64,
    "pts_per_min": pl.Float64,
    "reb_per_min": pl.Float64,
    "ast_per_min": pl.Float64,
    "fg3m_per_min": pl.Float64,
    "fouls_per_min": pl.Float64,
    "starter_share": pl.Float64,
    "is_starter": pl.Boolean,
}

_POSSESSION_SUMS = (
    "points_scored",
    "field_goal_attempts",
    "field_goals_made",
    "three_point_attempts",
    "three_points_made",
    "free_throw_attempts",
    "free_throws_made",
    "offensive_rebounds",
    "turnovers",
)


@dataclass(frozen=True)
class LeagueBaseline:
    """Shrinkage targets. An empty lake keeps the config constants."""

    pace: float
    pace_var: float
    efg: float
    tov_pct: float
    oreb_pct: float
    ftr: float
    ft_pct: float
    three_par: float
    fg3_pct: float
    foul_rate: float
    live_dead_ratio: float
    pts_per_oreb: float
    ppp: float


def fallback_baseline() -> LeagueBaseline:
    """Constants used when the pre-tip lake has no usable denominator."""
    return LeagueBaseline(
        pace=LEAGUE_PACE,
        pace_var=PACE_SIGMA_PRIOR**2,
        efg=LEAGUE_EFG,
        tov_pct=LEAGUE_TOV,
        oreb_pct=LEAGUE_OREB,
        ftr=LEAGUE_FTR,
        ft_pct=LEAGUE_FT_PCT,
        three_par=LEAGUE_THREE_PAR,
        fg3_pct=LEAGUE_FG3_PCT,
        foul_rate=LEAGUE_FOUL_RATE,
        live_dead_ratio=LEAGUE_LIVE_DEAD,
        pts_per_oreb=LEAGUE_PTS_PER_OREB,
        ppp=LEAGUE_PPP,
    )


def league_baseline(lake: ParquetLake, target_date: date) -> LeagueBaseline:
    """Factor, foul, and pace means from games strictly before tip."""
    return baseline_from_frames(
        scan_history(lake, "games", target_date).collect(),
        scan_history(lake, "possessions", target_date).collect(),
        scan_history(lake, "boxscores", target_date).collect(),
        target_date,
    )


def baseline_from_frames(
    games: pl.DataFrame,
    possessions: pl.DataFrame,
    boxscores: pl.DataFrame,
    target_date: date,
) -> LeagueBaseline:
    """Replace a constant only when its denominator is positive."""
    baseline = fallback_baseline()
    updates = _possession_baseline(possessions)
    fouls = _foul_rate(boxscores, updates.get("possessions"))
    if fouls is not None:
        updates["foul_rate"] = fouls
    pace, pace_var = _pace_baseline(games, possessions, target_date)
    if pace is not None:
        updates["pace"] = pace
    if pace_var is not None:
        updates["pace_var"] = pace_var
    updates.pop("possessions", None)
    if not updates:
        return baseline
    return replace(baseline, **updates)


def load_player_table(
    lake: ParquetLake,
    matchup: MatchupVector,
    target_date: date,
    injuries: _Reference = None,
    roster: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Season-to-date rotation for the two teams on ``matchup``.

    When ``matchup.season`` has no pre-tip box scores, rates come from the
    latest season in the lake. ``roster`` restricts that rotation to the
    active list and fills rookies with league-average per-minute rates.
    """
    boxscores = scan_history(lake, "boxscores", target_date).collect()
    return build_player_priors(
        boxscores,
        season=matchup.season,
        target_date=target_date,
        team_ids=(matchup.home_team_id, matchup.away_team_id),
        injuries=injuries,
        roster=roster,
    )


def build_player_priors(
    boxscores: pl.DataFrame | pl.LazyFrame,
    *,
    season: str,
    target_date: date,
    team_ids: tuple[int, ...] | list[int],
    injuries: _Reference = None,
    roster: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Top 10 by minutes per team, after dropping players listed Out.

    Usage is Oliver volume over the team total, then renormalized onto the
    kept rotation. Omitted shares move to teammates at or above 15 MPG with
    weights ``usage ** 1.3``.

    A season with no pre-tip rows uses the latest season those teams do have.
    ``roster`` keeps only active players, reattaches a traded player's most
    recent rates under the new team, and gives a player with no rows the
    league-average bench line.
    """
    teams = tuple(int(team_id) for team_id in team_ids)
    source = _resolve_team_season(boxscores, season, target_date, teams)
    totals = _player_totals(
        boxscores,
        season=source,
        target_date=target_date,
        team_ids=teams,
    )
    totals = _fill_missing_teams(
        boxscores,
        totals,
        requested=season,
        target_date=target_date,
        team_ids=teams,
    )
    if roster is not None:
        totals = _apply_roster(
            boxscores,
            totals,
            roster,
            target_date=target_date,
            team_ids=teams,
            preferred_season=source,
        )
    if totals.is_empty():
        return empty_players()
    return cap_rotation(_mark_outs(totals, _out_players(_read_reference(injuries), target_date)))


def cap_rotation(players: pl.DataFrame, *, limit: int = ROTATION_LIMIT) -> pl.DataFrame:
    """Highest-minute ``limit`` per team. Kept usage shares sum to 1."""
    if limit < 1:
        raise ValueError("limit must be positive")
    if players.is_empty():
        return empty_players()
    frame = _with_out_flag(players)
    kept: list[dict[str, object]] = []
    team_ids = frame.get_column("team_id").unique().sort().to_list()
    for team_id in team_ids:
        team = frame.filter(pl.col("team_id") == team_id)
        kept.extend(_allocate_team(list(team.iter_rows(named=True)), limit))
    if not kept:
        return empty_players()
    return pl.DataFrame(kept, schema=_PLAYER_SCHEMA).sort(
        ["team_id", "minutes", "player_id"],
        descending=[False, True, False],
    )


def _player_totals(
    boxscores: pl.DataFrame | pl.LazyFrame,
    *,
    season: str,
    target_date: date,
    team_ids: tuple[int, ...] | list[int],
) -> pl.DataFrame:
    frame = _as_lazy(boxscores)
    names = frame.collect_schema().names()
    _require(
        names,
        (
            "season",
            "game_date",
            "team_id",
            "player_id",
            "minutes",
            "points",
            "rebounds",
            "assists",
            "fg3m",
            "fouls",
            "fga",
            "fta",
            "turnovers",
        ),
    )
    if "player_name" not in names:
        frame = frame.with_columns(pl.lit("").alias("player_name"))
    if "start_position" not in names:
        frame = frame.with_columns(pl.lit(None, dtype=pl.String).alias("start_position"))
    history = frame.with_columns(
        pl.col("season").cast(pl.String),
        pl.col("game_date").cast(pl.Date),
        pl.col("team_id").cast(pl.Int64),
        pl.col("player_id").cast(pl.Int64),
        pl.col("player_name").cast(pl.String),
        pl.col("minutes").cast(pl.Float64, strict=False).fill_null(0.0),
        pl.col("points").cast(pl.Float64, strict=False).fill_null(0.0),
        pl.col("rebounds").cast(pl.Float64, strict=False).fill_null(0.0),
        pl.col("assists").cast(pl.Float64, strict=False).fill_null(0.0),
        pl.col("fg3m").cast(pl.Float64, strict=False).fill_null(0.0),
        pl.col("fouls").cast(pl.Float64, strict=False).fill_null(0.0),
        pl.col("fga").cast(pl.Float64, strict=False).fill_null(0.0),
        pl.col("fta").cast(pl.Float64, strict=False).fill_null(0.0),
        pl.col("turnovers").cast(pl.Float64, strict=False).fill_null(0.0),
        pl.col("start_position").cast(pl.String),
    ).filter(
        (pl.col("season") == season)
        & pl.col("game_date").is_not_null()
        & (pl.col("game_date") < target_date)
        & pl.col("team_id").is_in(list(team_ids))
        & (pl.col("minutes") > 0)
    )
    history = _drop_ineligible(history)
    if history.limit(1).collect().is_empty():
        return empty_players()
    started = (
        pl.col("start_position").is_not_null()
        & (pl.col("start_position").str.strip_chars() != "")
    )
    totals = history.group_by("team_id", "player_id").agg(
        pl.col("player_name").sort_by("game_date").last(),
        pl.len().alias("games"),
        pl.col("minutes").sum(),
        pl.col("points").sum().alias("points"),
        pl.col("rebounds").sum().alias("rebounds"),
        pl.col("assists").sum().alias("assists"),
        pl.col("fg3m").sum().alias("fg3m"),
        pl.col("fouls").sum().alias("fouls"),
        (pl.col("fga") + OLIVER_FTA_WEIGHT * pl.col("fta") + pl.col("turnovers"))
        .sum()
        .alias("volume"),
        started.sum().alias("starts"),
    )
    team_volume = totals.group_by("team_id").agg(pl.col("volume").sum().alias("team_volume"))
    return (
        totals.join(team_volume, on="team_id", how="left")
        .with_columns(
            _div(pl.col("minutes"), pl.col("games")).alias("mpg"),
            _div(pl.col("volume"), pl.col("team_volume")).fill_null(0.0).alias("usage"),
            _div(pl.col("points"), pl.col("minutes")).alias("pts_per_min"),
            _div(pl.col("rebounds"), pl.col("minutes")).alias("reb_per_min"),
            _div(pl.col("assists"), pl.col("minutes")).alias("ast_per_min"),
            _div(pl.col("fg3m"), pl.col("minutes")).alias("fg3m_per_min"),
            _div(pl.col("fouls"), pl.col("minutes")).alias("fouls_per_min"),
            _div(pl.col("starts"), pl.col("games")).fill_null(0.0).alias("starter_share"),
        )
        .with_columns((pl.col("starter_share") >= STARTER_SHARE).alias("is_starter"))
        .select(*PLAYER_COLUMNS)
        .collect()
    )


def _resolve_team_season(
    boxscores: pl.DataFrame | pl.LazyFrame,
    season: str,
    target_date: date,
    team_ids: tuple[int, ...],
) -> str:
    """Requested season when any slate team has rows; otherwise the latest one."""
    return latest_available_season(
        _seasons_present(boxscores, target_date, team_ids),
        season,
    )


def _fill_missing_teams(
    boxscores: pl.DataFrame | pl.LazyFrame,
    totals: pl.DataFrame,
    *,
    requested: str,
    target_date: date,
    team_ids: tuple[int, ...],
) -> pl.DataFrame:
    """Teams with no rows in ``totals`` take their own latest season."""
    present = set() if totals.is_empty() else set(totals.get_column("team_id").to_list())
    missing = [team_id for team_id in team_ids if team_id not in present]
    if not missing:
        return totals
    source = _resolve_team_season(boxscores, requested, target_date, tuple(missing))
    if source == requested and totals.is_empty():
        return totals
    extra = _player_totals(
        boxscores,
        season=source,
        target_date=target_date,
        team_ids=missing,
    )
    return _concat_players(totals, extra)


def _apply_roster(
    boxscores: pl.DataFrame | pl.LazyFrame,
    totals: pl.DataFrame,
    roster: pl.DataFrame,
    *,
    target_date: date,
    team_ids: tuple[int, ...],
    preferred_season: str,
) -> pl.DataFrame:
    """Keep the active list. Trades keep their last rates; rookies get the mean."""
    active = _roster_frame(roster, team_ids)
    if active.is_empty():
        return totals
    allowed = active.select("team_id", "player_id")
    kept = (
        empty_players()
        if totals.is_empty()
        else totals.join(allowed, on=["team_id", "player_id"], how="semi")
    )
    have = set()
    if not kept.is_empty():
        have = {
            (int(team), int(player))
            for team, player in kept.select("team_id", "player_id").iter_rows()
        }
    extras: list[dict[str, object]] = []
    for row in active.iter_rows(named=True):
        key = (int(row["team_id"]), int(row["player_id"]))
        if key in have:
            continue
        prior = _player_on_new_team(
            boxscores,
            team_id=key[0],
            player_id=key[1],
            player_name=str(row.get("player_name") or key[1]),
            target_date=target_date,
            preferred_season=preferred_season,
        )
        extras.append(prior or _league_average_row(key[0], key[1], str(row.get("player_name") or key[1])))
    return _concat_players(kept, pl.DataFrame(extras, schema=_PLAYER_SCHEMA) if extras else empty_players())


def _player_on_new_team(
    boxscores: pl.DataFrame | pl.LazyFrame,
    *,
    team_id: int,
    player_id: int,
    player_name: str,
    target_date: date,
    preferred_season: str,
) -> dict[str, object] | None:
    """Most recent rates for ``player_id``, stamped with the current team."""
    seasons = _seasons_present(boxscores, target_date, None, player_id=player_id)
    if not seasons:
        return None
    source = preferred_season if preferred_season in seasons else latest_available_season(seasons, preferred_season)
    if source not in seasons:
        source = sorted(seasons)[-1]
    old_teams = _teams_for_player(boxscores, target_date, player_id, source)
    if not old_teams:
        return None
    totals = _player_totals(
        boxscores,
        season=source,
        target_date=target_date,
        team_ids=old_teams,
    )
    matched = totals.filter(pl.col("player_id") == player_id)
    if matched.is_empty():
        return None
    # The team with more minutes wins when a player was dealt mid-season.
    best = matched.sort("minutes", descending=True).row(0, named=True)
    best["team_id"] = team_id
    best["player_name"] = player_name or best["player_name"]
    return best


def _league_average_row(team_id: int, player_id: int, player_name: str) -> dict[str, object]:
    """Bench line used when a roster player has no pre-tip box score."""
    return {
        "team_id": team_id,
        "player_id": player_id,
        "player_name": player_name or str(player_id),
        "games": 1,
        "minutes": 12.0,
        "mpg": 12.0,
        "usage": 0.08,
        "pts_per_min": round(LEAGUE_PPP * LEAGUE_PACE / 48.0 / 5.0, 4),
        "reb_per_min": 0.15,
        "ast_per_min": 0.08,
        "fg3m_per_min": 0.04,
        "fouls_per_min": round(LEAGUE_FOUL_RATE * (LEAGUE_PACE / 48.0) / 5.0, 4),
        "starter_share": 0.0,
        "is_starter": False,
    }


def _seasons_present(
    boxscores: pl.DataFrame | pl.LazyFrame,
    target_date: date,
    team_ids: tuple[int, ...] | list[int] | None,
    *,
    player_id: int | None = None,
) -> list[str]:
    frame = _as_lazy(boxscores)
    names = frame.collect_schema().names()
    if "season" not in names or "game_date" not in names:
        return []
    history = frame.with_columns(
        pl.col("season").cast(pl.String),
        pl.col("game_date").cast(pl.Date),
    ).filter(pl.col("game_date").is_not_null() & (pl.col("game_date") < target_date))
    if team_ids is not None and "team_id" in names:
        history = history.with_columns(pl.col("team_id").cast(pl.Int64)).filter(
            pl.col("team_id").is_in(list(team_ids))
        )
    if player_id is not None and "player_id" in names:
        history = history.with_columns(pl.col("player_id").cast(pl.Int64)).filter(
            pl.col("player_id") == player_id
        )
    if "minutes" in names:
        history = history.filter(
            pl.col("minutes").cast(pl.Float64, strict=False).fill_null(0.0) > 0
        )
    if "season_type" in names:
        history = history.filter(
            pl.col("season_type").is_in(list(FEATURE_SEASON_TYPES))
            | pl.col("season_type").is_null()
        )
    if history.limit(1).collect().is_empty():
        return []
    return [str(season) for season in history.select("season").unique().collect().get_column("season").to_list()]


def _teams_for_player(
    boxscores: pl.DataFrame | pl.LazyFrame,
    target_date: date,
    player_id: int,
    season: str,
) -> list[int]:
    frame = _as_lazy(boxscores)
    names = frame.collect_schema().names()
    if "team_id" not in names:
        return []
    teams = (
        frame.with_columns(
            pl.col("season").cast(pl.String),
            pl.col("game_date").cast(pl.Date),
            pl.col("team_id").cast(pl.Int64),
            pl.col("player_id").cast(pl.Int64),
        )
        .filter(
            (pl.col("player_id") == player_id)
            & (pl.col("season") == season)
            & pl.col("game_date").is_not_null()
            & (pl.col("game_date") < target_date)
        )
        .select("team_id")
        .unique()
        .collect()
    )
    return [int(team) for team in teams.get_column("team_id").to_list()]


def _roster_frame(roster: pl.DataFrame, team_ids: tuple[int, ...]) -> pl.DataFrame:
    frame = roster.lazy() if isinstance(roster, pl.DataFrame) else roster
    names = frame.collect_schema().names()
    _require(names, ("team_id", "player_id"))
    if "player_name" not in names:
        frame = frame.with_columns(pl.col("player_id").cast(pl.String).alias("player_name"))
    active = (
        frame.with_columns(
            pl.col("team_id").cast(pl.Int64),
            pl.col("player_id").cast(pl.Int64),
            pl.col("player_name").cast(pl.String),
        )
        .filter(pl.col("team_id").is_in(list(team_ids)) & (pl.col("player_id") > 0))
        .select("team_id", "player_id", "player_name")
        .unique(subset=["team_id", "player_id"], maintain_order=True)
        .collect()
    )
    return active


def _concat_players(left: pl.DataFrame, right: pl.DataFrame) -> pl.DataFrame:
    frames = [frame for frame in (left, right) if not frame.is_empty()]
    if not frames:
        return empty_players()
    aligned = [frame.select(list(PLAYER_COLUMNS)).cast(_PLAYER_SCHEMA, strict=False) for frame in frames]
    if len(aligned) == 1:
        return aligned[0]
    return pl.concat(aligned, how="vertical")


def _allocate_team(rows: list[dict[str, object]], limit: int) -> list[dict[str, object]]:
    active = [dict(row) for row in rows if not row.get("is_out")]
    active.sort(key=lambda row: (-float(row["minutes"]), int(row["player_id"])))
    kept = active[:limit]
    if not kept:
        return []
    kept_ids = {int(row["player_id"]) for row in kept}
    lost = sum(float(row["usage"]) for row in rows if int(row["player_id"]) not in kept_ids)
    absorbers = [
        row
        for row in kept
        if float(row["mpg"]) >= ROTATION_MINUTES and float(row["usage"]) > 0.0
    ]
    if lost > 0.0 and absorbers:
        weight = sum(float(row["usage"]) ** USAGE_REDIST_GAMMA for row in absorbers)
        for row in absorbers:
            share = float(row["usage"])
            row["usage"] = share + lost * (share**USAGE_REDIST_GAMMA) / weight
    elif lost > 0.0:
        _renorm_without_absorbers(kept, lost)
    total = sum(float(row["usage"]) for row in kept)
    if total <= 0.0:
        share = 1.0 / len(kept)
        for row in kept:
            row["usage"] = share
    elif abs(total - 1.0) > 1e-12:
        for row in kept:
            row["usage"] = float(row["usage"]) / total
    for row in kept:
        row.pop("is_out", None)
    return kept


def _renorm_without_absorbers(kept: list[dict[str, object]], lost: float) -> None:
    base = sum(float(row["usage"]) for row in kept)
    if base > 0.0:
        scale = (base + lost) / base
        for row in kept:
            row["usage"] = float(row["usage"]) * scale
        return
    share = lost / len(kept)
    for row in kept:
        row["usage"] = share


def _possession_baseline(possessions: pl.DataFrame) -> dict[str, float]:
    if possessions.is_empty():
        return {}
    frame = possessions
    names = frame.columns
    if {"is_garbage_time", "is_low_leverage"} <= set(names):
        frame = frame.filter(competitive_mask())
    if frame.is_empty() or not set(_POSSESSION_SUMS) <= set(frame.columns):
        return {}
    totals = frame.select(
        pl.len().alias("n"),
        *[pl.col(name).cast(pl.Float64, strict=False).fill_null(0.0).sum() for name in _POSSESSION_SUMS],
    ).row(0, named=True)
    n = float(totals["n"])
    if n <= 0.0:
        return {}
    fga = float(totals["field_goal_attempts"])
    fta = float(totals["free_throw_attempts"])
    tov = float(totals["turnovers"])
    misses = fga - float(totals["field_goals_made"])
    updates: dict[str, float] = {"possessions": n, "ppp": float(totals["points_scored"]) / n}
    _put(updates, "efg", float(totals["field_goals_made"]) + 0.5 * float(totals["three_points_made"]), fga)
    _put(updates, "tov_pct", tov, fga + OLIVER_FTA_WEIGHT * fta + tov)
    if misses > 0.0:
        updates["oreb_pct"] = min(max(float(totals["offensive_rebounds"]) / misses, 0.0), 1.0)
    _put(updates, "ftr", fta, fga)
    _put(updates, "ft_pct", float(totals["free_throws_made"]), fta)
    _put(updates, "three_par", float(totals["three_point_attempts"]), fga)
    _put(updates, "fg3_pct", float(totals["three_points_made"]), float(totals["three_point_attempts"]))
    return updates


def _foul_rate(boxscores: pl.DataFrame, possessions: float | None) -> float | None:
    if possessions is None or possessions <= 0.0 or boxscores.is_empty():
        return None
    if "fouls" not in boxscores.columns:
        return None
    fouls = boxscores.select(pl.col("fouls").cast(pl.Float64, strict=False).fill_null(0.0).sum()).item()
    if fouls is None:
        return None
    return float(fouls) / possessions


def _pace_baseline(
    games: pl.DataFrame,
    possessions: pl.DataFrame,
    target_date: date,
) -> tuple[float | None, float | None]:
    needed = {"start_clock", "end_clock", "is_garbage_time", "is_low_leverage"}
    if games.is_empty() or possessions.is_empty() or not needed <= set(possessions.columns):
        return None, None
    spine = team_game_spine(games, possessions, target_date=target_date)
    paces = (
        spine.select("game_id", "pace")
        .drop_nulls()
        .unique(subset=["game_id"], keep="first")
    )
    if paces.is_empty():
        return None, None
    pace = paces.select(pl.col("pace").mean()).item()
    if paces.height < 2:
        return (None if pace is None else float(pace)), None
    variance = paces.select(pl.col("pace").var(ddof=1)).item()
    return (
        None if pace is None else float(pace),
        None if variance is None else float(variance),
    )


def _out_players(availability: pl.DataFrame | pl.LazyFrame | None, target_date: date) -> set[tuple[int, int]]:
    if availability is None:
        return set()
    frame = _as_lazy(availability)
    names = frame.collect_schema().names()
    _require(names, ("team_id", "player_id", "game_date", "status"))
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


def _mark_outs(players: pl.DataFrame, outs: set[tuple[int, int]]) -> pl.DataFrame:
    if not outs:
        return players.with_columns(pl.lit(False).alias("is_out"))
    flags = pl.DataFrame(
        {
            "team_id": [team for team, _player in outs],
            "player_id": [player for _team, player in outs],
            "is_out": [True] * len(outs),
        },
        schema={"team_id": pl.Int64, "player_id": pl.Int64, "is_out": pl.Boolean},
    )
    return players.join(flags, on=["team_id", "player_id"], how="left").with_columns(
        pl.col("is_out").fill_null(False)
    )


def _with_out_flag(players: pl.DataFrame) -> pl.DataFrame:
    if "is_out" not in players.columns:
        return players.with_columns(pl.lit(False).alias("is_out"))
    return players.with_columns(pl.col("is_out").fill_null(False))


def _read_reference(source: _Reference) -> pl.DataFrame | pl.LazyFrame | None:
    """Missing path and ``None`` both mean no absence list."""
    if source is None or isinstance(source, (pl.DataFrame, pl.LazyFrame)):
        return source
    path = Path(source)
    if not path.exists():
        return None
    return pl.read_parquet(path)


def _drop_ineligible(frame: pl.LazyFrame) -> pl.LazyFrame:
    if "season_type" not in frame.collect_schema().names():
        return frame
    return frame.filter(
        pl.col("season_type").is_in(list(FEATURE_SEASON_TYPES)) | pl.col("season_type").is_null()
    )


def _put(updates: dict[str, float], name: str, numerator: float, denominator: float) -> None:
    if denominator > 0.0:
        updates[name] = numerator / denominator


def _div(numerator: pl.Expr, denominator: pl.Expr) -> pl.Expr:
    return pl.when(denominator > 0).then(numerator / denominator).otherwise(None)


def empty_players() -> pl.DataFrame:
    """Rotation table with the prior schema and no rows."""
    return pl.DataFrame(schema=_PLAYER_SCHEMA)


def _as_lazy(frame: pl.DataFrame | pl.LazyFrame) -> pl.LazyFrame:
    return frame.lazy() if isinstance(frame, pl.DataFrame) else frame


def _require(names: list[str], columns: tuple[str, ...]) -> None:
    missing = [column for column in columns if column not in names]
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")
