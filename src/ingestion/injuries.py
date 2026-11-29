"""Official NBA injury report, mapped onto lake team and player ids.

``roster_features`` and ``build_player_priors`` read a parquet with
``team_id``, ``player_id``, ``game_date``, and ``status``. Only
``status == "out"`` drops a player and redistributes his usage. Status values
are stored lowercase: ``out``, ``doubtful``, ``questionable``, ``probable``.

The live fetch calls ``sportsdataverse.nba.nba_official_injury.nba_injury_report``
when that module is installed. The release on PyPI does not ship it and pins
Polars below 2, so the default path downloads the league PDF from
``ak-static.cms.nba.com`` and parses it with pdfplumber.
"""

from __future__ import annotations

import io
import re
import sys
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import polars as pl

from src.config import INJURIES_DIR
from src.features.io import scan_entity, scan_slate
from src.storage import ParquetLake

INJURY_COLUMNS = ("team_id", "player_id", "game_date", "status")
INJURY_STATUSES = ("out", "doubtful", "questionable", "probable")
INJURY_SCHEMA: dict[str, pl.DataType] = {
    "team_id": pl.Int64,
    "player_id": pl.Int64,
    "game_date": pl.Date,
    "status": pl.String,
}

_STATUS_RANK = {status: index for index, status in enumerate(INJURY_STATUSES)}
_SUFFIXES = frozenset({"jr", "sr", "ii", "iii", "iv", "v"})
_EASTERN = ZoneInfo("America/New_York")
_PDF_BASE = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_{day}_{slot}.pdf"
_FIRST_REPORT = date(2018, 12, 17)
_HOURLY_FROM = date(2021, 10, 15)
_QUARTER_HOURLY_FROM = datetime(2025, 12, 22, 9, 0)
_S3_MISSING = b"<Code>AccessDenied</Code>"
_NOT_SUBMITTED = "NOT YET SUBMITTED"
_PDF_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "application/pdf,*/*",
}
_PDF_COLUMNS = {
    "Game Date": "game_date",
    "Game Time": "game_time",
    "Matchup": "matchup",
    "Team": "team",
    "Player Name": "player_name",
    "Category": "category",
    "Current Status": "current_status",
    "Previous Status": "previous_status",
    "Reason": "reason",
}
_PDF_LABEL_STARTS = {label.split()[0] for label in _PDF_COLUMNS}
_PDF_CARRY = ("game_date", "game_time", "matchup", "team")
_PDF_SCHEMA: dict[str, pl.DataType] = {
    "report_datetime": pl.Datetime("us"),
    "game_date": pl.Date,
    "game_time": pl.String,
    "matchup": pl.String,
    "away_team_abbr": pl.String,
    "home_team_abbr": pl.String,
    "team": pl.String,
    "player_name": pl.String,
    "current_status": pl.String,
    "reason": pl.String,
    "category": pl.String,
    "previous_status": pl.String,
}
_REPORT_TIME = re.compile(
    r"Injury Report:\s*(\d{2})/(\d{2})/(\d{2})\s+(\d{1,2}):(\d{2})\s*([AP])M"
)
_PAGE_LINE = re.compile(r"Page \d+ of \d+")
_COLUMN_ALIASES = {
    "player_name": ("player_name", "player", "name"),
    "status": ("current_status", "status"),
    "team": ("team", "team_name"),
    "game_date": ("game_date", "date"),
    "team_abbr": ("team_abbr", "team_abbreviation"),
}


class InjuryReportError(RuntimeError):
    """The official report for a date could not be downloaded or parsed."""


@dataclass(frozen=True)
class InjuryMatch:
    """One mapped report row, including the name used in the slate summary."""

    team_id: int
    player_id: int
    game_date: date
    status: str
    player_name: str
    team_label: str


@dataclass(frozen=True)
class _ListedPlayer:
    player_id: int
    full_name: str
    is_active: bool


@dataclass
class _LakeNames:
    latest_team: dict[int, int]
    by_exact: dict[tuple[int, str], dict[int, _ListedPlayer]]
    by_stripped: dict[tuple[int, str], dict[int, _ListedPlayer]]


def injury_path(target_date: date, root: Path | None = None) -> Path:
    """Partition path ``data/injuries/date=YYYY-MM-DD/injuries.parquet``."""
    base = INJURIES_DIR if root is None else root
    return base / f"date={target_date.isoformat()}" / "injuries.parquet"


def afternoon_snapshot_path(target_date: date, root: Path | None = None) -> Path:
    """Injury parquet frozen by the afternoon run. Pre-tip checks diff against it."""
    return injury_path(target_date, root).with_name("afternoon.parquet")


def pretip_handled_path(target_date: date, root: Path | None = None) -> Path:
    """Player ids already rerun today, so a later check does not post them again."""
    return injury_path(target_date, root).with_name("pretip_handled.parquet")


def out_player_ids(frame: pl.DataFrame | None) -> set[int]:
    """Player ids whose status is ``out``. Any other status, including a missing file, is empty."""
    if frame is None or frame.is_empty() or "player_id" not in frame.columns:
        return set()
    status = "status" if "status" in frame.columns else None
    if status is None:
        return set()
    outs = frame.filter(
        pl.col("status").cast(pl.String).str.strip_chars().str.to_lowercase() == "out"
    )
    return {int(player_id) for player_id in outs.get_column("player_id").to_list() if player_id is not None}


def new_out_player_ids(baseline: pl.DataFrame | None, current: pl.DataFrame | None) -> list[int]:
    """Outs in ``current`` that were not Out on the afternoon snapshot.

    The list is sorted so a rerun log is stable. A player who was already Out
    stays off the list.
    """
    fresh = out_player_ids(current) - out_player_ids(baseline)
    return sorted(fresh)


def parse_report_name(raw: str) -> str | None:
    """``'Last, First'`` and ``'Last Suffix, First'`` become ``'First Last Suffix'``."""
    text = " ".join(str(raw).split())
    if not text:
        return None
    if "," in text:
        last, first = text.split(",", 1)
        first = " ".join(first.split())
        last = " ".join(last.split())
        if not first or not last:
            return None
        return f"{first} {last}"
    if len(text.split()) < 2:
        return None
    return text


def normalize_status(value: object) -> str | None:
    """Lowercase a league status. Anything else, including Available, is dropped."""
    if value is None:
        return None
    text = str(value).strip().casefold()
    if text in _STATUS_RANK:
        return text
    return None


def validate_injuries(frame: pl.DataFrame) -> pl.DataFrame:
    """Require the four consumer columns and a known lowercase status.

    Two rows for the same player and date keep the more restrictive status.
    ``out`` wins over ``doubtful``, then ``questionable``, then ``probable``.
    """
    missing = [column for column in INJURY_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")
    typed = frame.select(list(INJURY_COLUMNS)).with_columns(
        pl.col("team_id").cast(pl.Int64, strict=False),
        pl.col("player_id").cast(pl.Int64, strict=False),
        _as_date(frame.schema["game_date"]).alias("game_date"),
        pl.col("status").cast(pl.String).str.strip_chars().str.to_lowercase(),
    )
    incomplete = typed.filter(
        pl.col("team_id").is_null()
        | pl.col("player_id").is_null()
        | pl.col("game_date").is_null()
        | pl.col("status").is_null()
    )
    if incomplete.height:
        raise ValueError("injury rows need team_id, player_id, game_date, and status")
    unknown = typed.filter(~pl.col("status").is_in(list(INJURY_STATUSES)))
    if unknown.height:
        found = ", ".join(sorted({str(value) for value in unknown["status"].to_list()}))
        raise ValueError(f"status must be out, doubtful, questionable, or probable (found {found})")
    rank = (
        pl.when(pl.col("status") == "out")
        .then(0)
        .when(pl.col("status") == "doubtful")
        .then(1)
        .when(pl.col("status") == "questionable")
        .then(2)
        .otherwise(3)
    )
    return (
        typed.with_columns(rank.alias("_rank"))
        .sort(["game_date", "team_id", "player_id", "_rank"])
        .unique(subset=["team_id", "player_id", "game_date"], keep="first")
        .drop("_rank")
        .select(list(INJURY_COLUMNS))
        .sort(["game_date", "team_id", "player_id"])
    )


def fetch_official_report(target_date: date) -> pl.DataFrame:
    """Latest official report for ``target_date`` (US Eastern).

    Prefers ``nba_injury_report`` from sportsdataverse. Without that module,
    probes the league PDF archive from the latest slot backward.
    """
    try:
        from sportsdataverse.nba.nba_official_injury import nba_injury_report
    except (ImportError, AttributeError):
        return _fetch_pdf_report(target_date)
    report = nba_injury_report(date=target_date)
    return _as_polars(report)


def map_injuries(
    report: pl.DataFrame,
    *,
    target_date: date,
    lake: ParquetLake | None = None,
) -> tuple[list[InjuryMatch], list[str]]:
    """Map ``Last, First`` rows onto ``team_id`` and ``player_id``.

    Static ``nba_api`` names are the first match. A suffix such as Jr. or III
    still matches when the report omits it and the lake box score has the full
    name on that team. Unmatched ``out`` names are returned for the warning;
    they are not written, because the parquet cannot store a null id.
    """
    prepared = _prepare_report(report)
    exact, stripped, teams = _static_indexes()
    _add_lake_teams(teams, lake)
    lake_names = _lake_names(lake)
    matches: list[InjuryMatch] = []
    unmatched: list[str] = []
    for row in prepared.iter_rows(named=True):
        status = normalize_status(row["status"])
        if status is None:
            continue
        game_day = _row_date(row["game_date"], target_date)
        raw_name = "" if row["player_name"] is None else str(row["player_name"]).strip()
        team_label = "" if row["team"] is None else str(row["team"]).strip()
        if game_day is None:
            continue
        full_name = parse_report_name(raw_name) if raw_name else None
        team_id = _resolve_team(team_label, row["team_abbr"], teams)
        player = None if full_name is None or team_id is None else _resolve_player(
            full_name, team_id, exact, stripped, lake_names
        )
        if player is None or team_id is None:
            if status == "out":
                label = team_label or "unknown team"
                unmatched.append(f"{raw_name or 'unknown player'} ({label})")
            continue
        matches.append(
            InjuryMatch(
                team_id=team_id,
                player_id=player.player_id,
                game_date=game_day,
                status=status,
                player_name=player.full_name,
                team_label=team_label,
            )
        )
    return _dedupe_matches(matches), list(dict.fromkeys(unmatched))


def write_injuries(frame: pl.DataFrame, target_date: date, root: Path | None = None) -> Path:
    """Validate and write one date partition. Returns the parquet path."""
    path = injury_path(target_date, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    validate_injuries(frame).write_parquet(path)
    return path


def ingest_injuries(
    target_date: date,
    *,
    lake: ParquetLake | None = None,
    root: Path | None = None,
    report: pl.DataFrame | None = None,
) -> Path:
    """Fetch or accept a report, write the parquet, and print the out summary."""
    raw = report if report is not None else fetch_official_report(target_date)
    matches, unmatched = map_injuries(raw, target_date=target_date, lake=lake)
    path = write_injuries(_match_frame(matches), target_date, root)
    _print_summary(target_date, matches, unmatched, _slate_games(lake, target_date))
    return path


def _as_date(dtype: pl.DataType) -> pl.Expr:
    if dtype == pl.Date:
        return pl.col("game_date")
    if dtype == pl.String:
        text = pl.col("game_date").cast(pl.String).str.strip_chars()
        return pl.coalesce(
            text.str.to_date("%Y-%m-%d", strict=False),
            text.str.to_date("%m/%d/%Y", strict=False),
            text.str.to_date("%m/%d/%y", strict=False),
        )
    return pl.col("game_date").cast(pl.Date, strict=False)


def _match_frame(matches: list[InjuryMatch]) -> pl.DataFrame:
    if not matches:
        return pl.DataFrame(schema=INJURY_SCHEMA)
    return pl.DataFrame(
        {
            "team_id": [match.team_id for match in matches],
            "player_id": [match.player_id for match in matches],
            "game_date": [match.game_date for match in matches],
            "status": [match.status for match in matches],
        },
        schema=INJURY_SCHEMA,
    )


def _dedupe_matches(matches: list[InjuryMatch]) -> list[InjuryMatch]:
    best: dict[tuple[int, int, date], InjuryMatch] = {}
    for match in matches:
        key = (match.team_id, match.player_id, match.game_date)
        current = best.get(key)
        if current is None or _STATUS_RANK[match.status] < _STATUS_RANK[current.status]:
            best[key] = match
    return list(best.values())


def _print_summary(
    target_date: date,
    matches: list[InjuryMatch],
    unmatched: list[str],
    slate: pl.DataFrame,
) -> None:
    outs = [match for match in matches if match.status == "out"]
    lines = [f"injuries date={target_date.isoformat()} out={len(outs)}"]
    if slate.is_empty():
        grouped: dict[int, list[str]] = {}
        for match in outs:
            grouped.setdefault(match.team_id, []).append(match.player_name)
        for team_id in sorted(grouped):
            names = ", ".join(sorted(grouped[team_id]))
            lines.append(f"team {team_id} out={len(grouped[team_id])} {names}")
    else:
        ordered = slate.sort("game_id")
        for game in ordered.iter_rows(named=True):
            game_id = str(game["game_id"]).zfill(10)
            sides = {int(game["home_team_id"]), int(game["away_team_id"])}
            labels = sorted(
                _game_label(match, game)
                for match in outs
                if match.team_id in sides
            )
            shown = ", ".join(labels) if labels else "none"
            lines.append(f"{game_id} out={len(labels)} {shown}")
    print("\n".join(lines))
    for label in sorted(unmatched):
        print(f"warning: unmatched out player: {label}", file=sys.stderr)


def _game_label(match: InjuryMatch, game: dict[str, object]) -> str:
    tricode = ""
    if int(game["home_team_id"]) == match.team_id:
        tricode = "" if game.get("home_team_tricode") is None else str(game["home_team_tricode"])
    elif int(game["away_team_id"]) == match.team_id:
        tricode = "" if game.get("away_team_tricode") is None else str(game["away_team_tricode"])
    if not tricode:
        return match.player_name
    return f"{match.player_name} ({tricode})"


def _slate_games(lake: ParquetLake | None, target_date: date) -> pl.DataFrame:
    empty = pl.DataFrame(
        schema={
            "game_id": pl.String,
            "home_team_id": pl.Int64,
            "away_team_id": pl.Int64,
            "home_team_tricode": pl.String,
            "away_team_tricode": pl.String,
        }
    )
    if lake is None:
        return empty
    slate = scan_slate(lake, target_date).collect()
    if slate.is_empty():
        return empty
    columns = [
        pl.col("game_id").cast(pl.String).str.strip_chars().str.zfill(10),
        pl.col("home_team_id").cast(pl.Int64),
        pl.col("away_team_id").cast(pl.Int64),
    ]
    names = slate.columns
    if "home_team_tricode" in names:
        columns.append(pl.col("home_team_tricode").cast(pl.String))
    else:
        columns.append(pl.lit(None, dtype=pl.String).alias("home_team_tricode"))
    if "away_team_tricode" in names:
        columns.append(pl.col("away_team_tricode").cast(pl.String))
    else:
        columns.append(pl.lit(None, dtype=pl.String).alias("away_team_tricode"))
    return slate.select(columns)


def _prepare_report(frame: pl.DataFrame) -> pl.DataFrame:
    renamed = _rename_report(frame)
    missing = [column for column in ("player_name", "status", "team") if column not in renamed.columns]
    if missing:
        raise ValueError(f"injury report missing column: {', '.join(missing)}")
    if "game_date" not in renamed.columns:
        renamed = renamed.with_columns(pl.lit(None).alias("game_date"))
    if "team_abbr" not in renamed.columns:
        renamed = renamed.with_columns(pl.lit(None, dtype=pl.String).alias("team_abbr"))
    return renamed.select("player_name", "status", "team", "game_date", "team_abbr")


def _rename_report(frame: pl.DataFrame) -> pl.DataFrame:
    lookup = {_column_key(column): column for column in frame.columns}
    rename: dict[str, str] = {}
    for canonical, options in _COLUMN_ALIASES.items():
        if canonical in frame.columns or canonical in rename.values():
            continue
        for option in options:
            source = lookup.get(_column_key(option))
            if source is None or source == canonical:
                if source == canonical:
                    break
                continue
            rename[source] = canonical
            break
    return frame.rename(rename) if rename else frame


def _column_key(name: str) -> str:
    return " ".join(name.split()).casefold().replace(" ", "_")


def _row_date(value: object, target_date: date) -> date | None:
    if value is None:
        return target_date
    if isinstance(value, str) and not value.strip():
        return target_date
    parsed = _coerce_date(value)
    if parsed is None or parsed != target_date:
        return None
    return parsed


def _coerce_date(value: object) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    head = text[:10]
    for candidate, fmt in ((head, "%Y-%m-%d"), (text, "%m/%d/%Y"), (text, "%m/%d/%y")):
        try:
            return datetime.strptime(candidate, fmt).date()
        except ValueError:
            continue
    return None


def _resolve_team(label: str, abbr: object, teams: dict[str, int]) -> int | None:
    for candidate in (label, None if abbr is None else str(abbr)):
        if candidate is None:
            continue
        key = _fold(candidate)
        if key in teams:
            return teams[key]
    return None


def _resolve_player(
    full_name: str,
    team_id: int,
    exact: dict[str, list[_ListedPlayer]],
    stripped: dict[str, list[_ListedPlayer]],
    lake: _LakeNames,
) -> _ListedPlayer | None:
    exact_key = _fold(full_name)
    loose_key = _strip_suffix(full_name)
    exact_hits = exact.get(exact_key, [])
    loose_hits = stripped.get(loose_key, [])
    on_team = [
        player
        for player in _dedupe_players(exact_hits + loose_hits)
        if lake.latest_team.get(player.player_id) == team_id
    ]
    chosen = _disambiguate(on_team, exact_key)
    if chosen is not None:
        return chosen
    chosen = _lake_name(lake, team_id, exact_key, loose_key)
    if chosen is not None:
        return chosen
    chosen = _disambiguate(exact_hits, exact_key)
    if chosen is not None:
        return chosen
    return _disambiguate(loose_hits, exact_key)


def _disambiguate(candidates: list[_ListedPlayer], exact_key: str) -> _ListedPlayer | None:
    if not candidates:
        return None
    exact = [player for player in candidates if _fold(player.full_name) == exact_key]
    pool = exact or list(candidates)
    if len(pool) == 1:
        return pool[0]
    active = [player for player in pool if player.is_active]
    if len(active) == 1:
        return active[0]
    return None


def _lake_name(
    lake: _LakeNames,
    team_id: int,
    exact_key: str,
    loose_key: str,
) -> _ListedPlayer | None:
    exact = list(lake.by_exact.get((team_id, exact_key), {}).values())
    if len(exact) == 1:
        return exact[0]
    loose = list(lake.by_stripped.get((team_id, loose_key), {}).values())
    if len(exact) == 0 and len(loose) == 1:
        return loose[0]
    return None


def _dedupe_players(players: list[_ListedPlayer]) -> list[_ListedPlayer]:
    found: dict[int, _ListedPlayer] = {}
    for player in players:
        found.setdefault(player.player_id, player)
    return list(found.values())


def _static_indexes() -> tuple[
    dict[str, list[_ListedPlayer]],
    dict[str, list[_ListedPlayer]],
    dict[str, int],
]:
    from nba_api.stats.static import players as player_static
    from nba_api.stats.static import teams as team_static

    exact: dict[str, dict[int, _ListedPlayer]] = {}
    stripped: dict[str, dict[int, _ListedPlayer]] = {}
    for row in player_static.get_players():
        player = _ListedPlayer(int(row["id"]), str(row["full_name"]), bool(row["is_active"]))
        _put_player(exact, _fold(player.full_name), player)
        _put_player(stripped, _strip_suffix(player.full_name), player)
    teams: dict[str, int] = {}
    ambiguous: set[str] = set()
    for row in team_static.get_teams():
        team_id = int(row["id"])
        labels = (
            row.get("full_name"),
            row.get("abbreviation"),
            row.get("nickname"),
            f"{row.get('city', '')} {row.get('nickname', '')}",
        )
        for label in labels:
            if label is None:
                continue
            key = _fold(str(label))
            if not key or key in ambiguous:
                continue
            current = teams.get(key)
            if current is None:
                teams[key] = team_id
            elif current != team_id:
                teams.pop(key, None)
                ambiguous.add(key)
    return (
        {key: list(value.values()) for key, value in exact.items()},
        {key: list(value.values()) for key, value in stripped.items()},
        teams,
    )


def _put_player(bucket: dict[str, dict[int, _ListedPlayer]], key: str, player: _ListedPlayer) -> None:
    if not key:
        return
    bucket.setdefault(key, {})[player.player_id] = player


def _add_lake_teams(teams: dict[str, int], lake: ParquetLake | None) -> None:
    if lake is None:
        return
    frame = scan_entity(lake, "games")
    names = set(frame.collect_schema().names())
    needed = {"home_team_id", "away_team_id", "home_team_tricode", "away_team_tricode", "game_date"}
    if not needed <= names:
        return
    rows = (
        frame.select(
            pl.col("game_date").cast(pl.Date, strict=False),
            pl.col("home_team_id").cast(pl.Int64, strict=False),
            pl.col("away_team_id").cast(pl.Int64, strict=False),
            pl.col("home_team_tricode").cast(pl.String),
            pl.col("away_team_tricode").cast(pl.String),
        )
        .drop_nulls(["game_date"])
        .sort("game_date")
        .collect()
    )
    for row in rows.iter_rows(named=True):
        for tricode, team_id in (
            (row["home_team_tricode"], row["home_team_id"]),
            (row["away_team_tricode"], row["away_team_id"]),
        ):
            if tricode is None or team_id is None:
                continue
            key = _fold(str(tricode))
            if key and key not in teams:
                teams[key] = int(team_id)


def _lake_names(lake: ParquetLake | None) -> _LakeNames:
    empty = _LakeNames(latest_team={}, by_exact={}, by_stripped={})
    if lake is None:
        return empty
    frame = scan_entity(lake, "boxscores")
    names = set(frame.collect_schema().names())
    needed = {"team_id", "player_id", "player_name", "game_date", "game_id"}
    if not needed <= names:
        return empty
    rows = (
        frame.select(
            pl.col("team_id").cast(pl.Int64, strict=False),
            pl.col("player_id").cast(pl.Int64, strict=False),
            pl.col("player_name").cast(pl.String),
            pl.col("game_date").cast(pl.Date, strict=False),
            pl.col("game_id").cast(pl.String),
        )
        .filter(
            pl.col("team_id").is_not_null()
            & pl.col("player_id").is_not_null()
            & pl.col("player_name").is_not_null()
            & pl.col("game_date").is_not_null()
        )
        .sort(["game_date", "game_id"])
        .collect()
    )
    index = _LakeNames(latest_team={}, by_exact={}, by_stripped={})
    for row in rows.iter_rows(named=True):
        player = _ListedPlayer(int(row["player_id"]), str(row["player_name"]), True)
        team_id = int(row["team_id"])
        index.latest_team[player.player_id] = team_id
        _put_player(index.by_exact, f"{team_id}\0{_fold(player.full_name)}", player)
        _put_player(index.by_stripped, f"{team_id}\0{_strip_suffix(player.full_name)}", player)
    index.by_exact = _split_team_keys(index.by_exact)
    index.by_stripped = _split_team_keys(index.by_stripped)
    return index


def _split_team_keys(
    bucket: dict[str, dict[int, _ListedPlayer]],
) -> dict[tuple[int, str], dict[int, _ListedPlayer]]:
    split: dict[tuple[int, str], dict[int, _ListedPlayer]] = {}
    for key, players in bucket.items():
        team_text, name = key.split("\0", 1)
        split[(int(team_text), name)] = players
    return split


def _fold(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value)
    ascii_text = "".join(char for char in decomposed if not unicodedata.combining(char))
    cleaned = "".join(char if char.isalnum() or char.isspace() else " " for char in ascii_text.casefold())
    return " ".join(cleaned.split())


def _strip_suffix(value: str) -> str:
    parts = _fold(value).split()
    while parts and parts[-1] in _SUFFIXES:
        parts.pop()
    return " ".join(parts)


def _as_polars(report: object) -> pl.DataFrame:
    if isinstance(report, pl.DataFrame):
        return report
    module = type(report).__module__
    if module.startswith("pandas"):
        return pl.from_pandas(report)
    raise TypeError("nba_injury_report must return a polars or pandas frame")


def _fetch_pdf_report(target_date: date) -> pl.DataFrame:
    now = _now_eastern()
    slots = [slot for slot in reversed(_report_slots(target_date)) if slot <= now]
    if not slots:
        raise InjuryReportError(f"no NBA injury report slot is available for {target_date.isoformat()}")
    with httpx.Client(timeout=30.0, follow_redirects=True, headers=_PDF_HEADERS) as client:
        for slot in slots:
            url = _report_url(slot)
            try:
                response = client.get(url)
            except httpx.HTTPError as exc:
                raise InjuryReportError(f"failed to download {url}") from exc
            if response.status_code == 200:
                if not response.content.startswith(b"%PDF"):
                    raise InjuryReportError(f"{url} answered HTTP 200 without a PDF body")
                return _parse_pdf(response.content)
            missing = response.status_code == 403 and _S3_MISSING in response.content
            if not missing:
                raise InjuryReportError(f"{url} answered HTTP {response.status_code}")
    raise InjuryReportError(f"no NBA injury report published for {target_date.isoformat()}")


def _now_eastern() -> datetime:
    return datetime.now(_EASTERN).replace(tzinfo=None)


def _report_slots(day: date) -> list[datetime]:
    if day < _FIRST_REPORT:
        return []
    midnight = datetime.combine(day, time())
    if day < _HOURLY_FROM:
        return [midnight.replace(hour=hour) for hour in (13, 17, 20)]
    hourly = [midnight.replace(hour=hour) for hour in range(24)]
    quarters = [midnight + timedelta(minutes=15 * step) for step in range(96)]
    return [slot for slot in hourly if slot < _QUARTER_HOURLY_FROM] + [
        slot for slot in quarters if slot >= _QUARTER_HOURLY_FROM
    ]


def _report_url(moment: datetime) -> str:
    hour = f"{moment.hour % 12 or 12:02d}"
    minute = f"_{moment.minute:02d}" if moment >= _QUARTER_HOURLY_FROM else ""
    meridiem = "AM" if moment.hour < 12 else "PM"
    return _PDF_BASE.format(day=moment.date().isoformat(), slot=f"{hour}{minute}{meridiem}")


def _parse_pdf(payload: bytes) -> pl.DataFrame:
    """Word-position parse. 2025-26 reports have no vertical rules, so tables fail.

    A line with a player, a status, or ``NOT YET SUBMITTED`` is a row. Reason
    text is often centered on the row above and below it. Game, matchup, and
    team carry forward.
    """
    try:
        import pdfplumber
    except ImportError as exc:
        raise ImportError("parsing the NBA injury report PDF requires pdfplumber") from exc
    with pdfplumber.open(io.BytesIO(payload)) as document:
        rows, report_time = _pdf_rows(document)
    return _pdf_frame(rows, report_time)


def _pdf_rows(document: object) -> tuple[list[dict[str, object]], datetime | None]:
    rows: list[dict[str, object]] = []
    columns: list[tuple[str, float]] = []
    report_time: datetime | None = None
    for page in document.pages:  # type: ignore[attr-defined]
        anchors: list[dict[str, object]] = []
        fragments: list[tuple[float, dict[str, str]]] = []
        for words in _pdf_lines(page.extract_words(x_tolerance=1.5)):
            text = " ".join(word["text"] for word in words)
            if text.startswith("Injury Report:"):
                report_time = report_time or _pdf_timestamp(text)
            elif "Matchup" in text and "Reason" in text:
                columns = _pdf_header(words)
            elif columns and _PAGE_LINE.fullmatch(text) is None:
                is_row, cells = _pdf_classify(_pdf_cells(words, columns), text)
                top = float(words[0]["top"])
                if is_row:
                    anchors.append({"top": top, "cells": cells, "frags": []})
                else:
                    fragments.append((top, cells))
        _attach_labels(anchors, fragments)
        _attach_reasons(anchors, fragments, rows)
        rows.extend(anchors)
    return rows, report_time


def _pdf_lines(words: list[dict[str, object]], tolerance: float = 2.0) -> list[list[dict[str, object]]]:
    lines: list[list[dict[str, object]]] = []
    tops: list[float] = []
    for word in sorted(words, key=lambda item: (float(item["top"]), float(item["x0"]))):
        top = float(word["top"])
        if lines and abs(tops[-1] - top) <= tolerance:
            lines[-1].append(word)
        else:
            lines.append([word])
            tops.append(top)
    return lines


def _pdf_header(words: list[dict[str, object]]) -> list[tuple[str, float]]:
    grouped: list[list[object]] = []
    for word in sorted(words, key=lambda item: float(item["x0"])):
        token = str(word["text"])
        if token in _PDF_LABEL_STARTS or not grouped:
            grouped.append([token, float(word["x0"])])
        else:
            grouped[-1][0] = f"{grouped[-1][0]} {token}"
    columns: list[tuple[str, float]] = []
    for name, origin in grouped:
        label = str(name)
        if label in _PDF_COLUMNS:
            columns.append((_PDF_COLUMNS[label], float(origin) - 3.0))
    return columns


def _pdf_cells(words: list[dict[str, object]], columns: list[tuple[str, float]]) -> dict[str, str]:
    cells: dict[str, list[str]] = {}
    for word in sorted(words, key=lambda item: float(item["x0"])):
        owners = [name for name, origin in columns if float(word["x0"]) >= origin]
        column = owners[-1] if owners else columns[0][0]
        cells.setdefault(column, []).append(str(word["text"]))
    return {name: " ".join(tokens) for name, tokens in cells.items()}


def _pdf_timestamp(text: str) -> datetime | None:
    match = _REPORT_TIME.search(text)
    if match is None:
        return None
    month, day, year, hour, minute = (int(group) for group in match.groups()[:5])
    hour = hour % 12 + (12 if match.group(6) == "P" else 0)
    return datetime(2000 + year, month, day, hour, minute)


def _pdf_classify(cells: dict[str, str], text: str) -> tuple[bool, dict[str, str]]:
    if _NOT_SUBMITTED in text:
        cleaned = {key: value.replace(_NOT_SUBMITTED, "").strip() for key, value in cells.items()}
        cells = {key: value for key, value in cleaned.items() if value}
        cells["reason"] = _NOT_SUBMITTED
    is_row = cells.get("reason") == _NOT_SUBMITTED or "player_name" in cells or "current_status" in cells
    return is_row, cells


def _attach_labels(anchors: list[dict[str, object]], fragments: list[tuple[float, dict[str, str]]]) -> None:
    for top, cells in fragments:
        for column in _PDF_CARRY:
            if column not in cells or not anchors:
                continue
            owner = min(anchors, key=lambda anchor: abs(float(anchor["top"]) - top))
            text = cells.pop(column)
            owner_cells = owner["cells"]
            assert isinstance(owner_cells, dict)
            current = owner_cells.get(column)
            if not current:
                owner_cells[column] = text
            elif top > float(owner["top"]):
                owner_cells[column] = f"{current} {text}"
            else:
                owner_cells[column] = f"{text} {current}"


def _attach_reasons(
    anchors: list[dict[str, object]],
    fragments: list[tuple[float, dict[str, str]]],
    rows: list[dict[str, object]],
) -> None:
    sequence: list[tuple[float, int, dict[str, object]]] = [(float(anchor["top"]), 0, anchor) for anchor in anchors]
    for top, cells in fragments:
        if "reason" in cells:
            sequence.append((top, 1, {"top": top, "text": cells["reason"], "owner": None}))
    sequence.sort(key=lambda item: (item[0], item[1]))
    for index, (_top, kind, payload) in enumerate(sequence):
        if kind != 0:
            continue
        cells = payload["cells"]
        assert isinstance(cells, dict)
        if cells.get("reason"):
            continue
        for neighbor in (index - 1, index + 1):
            if neighbor < 0 or neighbor >= len(sequence):
                continue
            _neighbor_top, neighbor_kind, fragment = sequence[neighbor]
            if neighbor_kind == 1 and fragment["owner"] is None:
                fragment["owner"] = payload
    for index, (top, kind, payload) in enumerate(sequence):
        if kind != 1 or payload["owner"] is not None:
            continue
        earlier_row = any(item_kind == 0 for _item_top, item_kind, _item in sequence[:index])
        if not earlier_row and rows:
            payload["owner"] = rows[-1]
            payload["top"] = float("inf")
        elif anchors:
            payload["owner"] = min(anchors, key=lambda anchor: abs(float(anchor["top"]) - top))
    for _top, kind, payload in sequence:
        if kind != 1 or payload["owner"] is None:
            continue
        owner = payload["owner"]
        assert isinstance(owner, dict)
        frags = owner["frags"]
        assert isinstance(frags, list)
        frags.append((float(payload["top"]), str(payload["text"])))


def _pdf_frame(rows: list[dict[str, object]], report_time: datetime | None) -> pl.DataFrame:
    records: list[dict[str, object]] = []
    carried: dict[str, str] = {}
    for row in rows:
        cells = row["cells"]
        frags = row["frags"]
        assert isinstance(cells, dict)
        assert isinstance(frags, list)
        if "matchup" in cells and "team" not in cells:
            carried.pop("team", None)
        for column in _PDF_CARRY:
            if column in cells:
                carried[column] = str(cells[column])
            else:
                cells[column] = carried.get(column)
        parts = list(frags)
        if cells.get("reason"):
            parts.append((float(row["top"]), str(cells["reason"])))
        parts.sort(key=lambda item: float(item[0]))
        reason = " ".join(str(text) for _top, text in parts) or None
        records.append(
            {
                "game_date": cells.get("game_date"),
                "game_time": cells.get("game_time"),
                "matchup": cells.get("matchup"),
                "team": cells.get("team"),
                "player_name": cells.get("player_name"),
                "current_status": cells.get("current_status"),
                "reason": reason,
                "category": cells.get("category"),
                "previous_status": cells.get("previous_status"),
            }
        )
    if not records:
        return pl.DataFrame(schema=_PDF_SCHEMA)
    frame = pl.DataFrame(
        records,
        schema={column: pl.String for column in _PDF_SCHEMA if column != "report_datetime"},
    )
    return frame.with_columns(
        pl.lit(report_time, dtype=pl.Datetime("us")).alias("report_datetime"),
        pl.col("game_date").str.strip_chars().str.to_date("%m/%d/%Y", strict=False),
        pl.col("matchup").str.extract(r"^(\w+)@", 1).alias("away_team_abbr"),
        pl.col("matchup").str.extract(r"@(\w+)$", 1).alias("home_team_abbr"),
    ).select(list(_PDF_SCHEMA))
