"""Live NBA schedule for dates the lake has not backfilled yet.

ScoreboardV2 is tried first, then the season schedule, then today's Odds API
events. A timeout or a dead endpoint moves to the next source instead of
failing the slate.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

from src.schemas import GameMeta

logger = logging.getLogger(__name__)

_EASTERN = ZoneInfo("America/New_York")

# id, tricode, full name, extra names the Odds API has used.
_TEAMS: tuple[tuple[int, str, str, tuple[str, ...]], ...] = (
    (1610612737, "ATL", "Atlanta Hawks", ()),
    (1610612738, "BOS", "Boston Celtics", ()),
    (1610612751, "BKN", "Brooklyn Nets", ()),
    (1610612766, "CHA", "Charlotte Hornets", ()),
    (1610612741, "CHI", "Chicago Bulls", ()),
    (1610612739, "CLE", "Cleveland Cavaliers", ()),
    (1610612742, "DAL", "Dallas Mavericks", ()),
    (1610612743, "DEN", "Denver Nuggets", ()),
    (1610612765, "DET", "Detroit Pistons", ()),
    (1610612744, "GSW", "Golden State Warriors", ()),
    (1610612745, "HOU", "Houston Rockets", ()),
    (1610612754, "IND", "Indiana Pacers", ()),
    (1610612746, "LAC", "Los Angeles Clippers", ("LA Clippers",)),
    (1610612747, "LAL", "Los Angeles Lakers", ("LA Lakers",)),
    (1610612763, "MEM", "Memphis Grizzlies", ()),
    (1610612748, "MIA", "Miami Heat", ()),
    (1610612749, "MIL", "Milwaukee Bucks", ()),
    (1610612750, "MIN", "Minnesota Timberwolves", ()),
    (1610612740, "NOP", "New Orleans Pelicans", ()),
    (1610612752, "NYK", "New York Knicks", ()),
    (1610612760, "OKC", "Oklahoma City Thunder", ()),
    (1610612753, "ORL", "Orlando Magic", ()),
    (1610612755, "PHI", "Philadelphia 76ers", ()),
    (1610612756, "PHX", "Phoenix Suns", ()),
    (1610612757, "POR", "Portland Trail Blazers", ()),
    (1610612758, "SAC", "Sacramento Kings", ()),
    (1610612759, "SAS", "San Antonio Spurs", ()),
    (1610612761, "TOR", "Toronto Raptors", ()),
    (1610612762, "UTA", "Utah Jazz", ()),
    (1610612764, "WAS", "Washington Wizards", ()),
)

_BY_NAME: dict[str, tuple[int, str]] = {}
_BY_ID: dict[int, str] = {}
for _team_id, _tricode, _name, _aliases in _TEAMS:
    _BY_ID[_team_id] = _tricode
    for _label in (_name, _tricode, *_aliases):
        _BY_NAME[_label.casefold()] = (_team_id, _tricode)

_SEASON_PREFIX = {
    "Pre Season": "001",
    "Regular Season": "002",
    "Playoffs": "004",
    "Play In": "005",
}

ScheduleLoader = Callable[[date], list[GameMeta]]

# Group-play nights: every game on the slate is an Emirates NBA Cup game.
# Knockout dates are left out. Those slates mix Cup games with the rest of
# the league, and those games are marked from gameLabel / gameSubLabel /
# seriesText instead of the calendar.
NBA_CUP_GROUP_DATES = frozenset(
    {
        # 2024-25 group play.
        date(2024, 11, 12),
        date(2024, 11, 15),
        date(2024, 11, 22),
        date(2024, 11, 29),
        date(2024, 12, 3),
        # 2026-27 group play (NBA.com schedule release, August 2026).
        date(2026, 10, 30),
        date(2026, 11, 6),
        date(2026, 11, 13),
        date(2026, 11, 20),
        date(2026, 11, 24),
        date(2026, 11, 25),
        date(2026, 11, 27),
    }
)


def label_is_cup(*labels: object) -> bool:
    """True when schedule text names the Cup (``Cup`` or ``Emirates NBA Cup``)."""
    for label in labels:
        if label is None:
            continue
        text = str(label).casefold()
        if "cup" in text:
            return True
    return False


def is_nba_cup_game(
    game_date: date | None,
    *labels: object,
    stored: object = None,
) -> bool:
    """Cup group play, a Cup label, or an explicit stored flag.

    A stored bool wins. ``None`` falls through to the label and then to the
    group-play calendar. Knockout games need a label or a CLI override
    because those dates also carry regular-season games.
    """
    flag = _stored_bool(stored)
    if flag is not None:
        return flag
    if label_is_cup(*labels):
        return True
    return game_date in NBA_CUP_GROUP_DATES


def _stored_bool(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    if isinstance(value, (int, float)):
        if isinstance(value, float) and math.isnan(value):
            return None
        return bool(value)
    text = str(value).strip().casefold()
    if text in {"", "none", "nan", "null"}:
        return None
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    return None


def season_for_date(day: date) -> str:
    """NBA season label. October through June shares the October start year."""
    start = day.year if day.month >= 10 else day.year - 1
    return f"{start}-{(start + 1) % 100:02d}"


def team_id_for_name(name: str | None) -> tuple[int, str] | None:
    """Resolve a full team name or tricode. Unknown names are None."""
    if name is None:
        return None
    return _BY_NAME.get(str(name).strip().casefold())


def tricode_for(team_id: int) -> str | None:
    """Current tricode for an NBA team id."""
    return _BY_ID.get(int(team_id))


def fetch_live_games(
    target_date: date,
    *,
    loaders: Sequence[ScheduleLoader] | None = None,
) -> list[GameMeta]:
    """Games on ``target_date`` from the first source that returns any.

    The default chain is ScoreboardV2, ScheduleLeagueV2, then the Odds API.
    Timeouts and transport errors try the next source. An empty source does too.
    """
    chain = loaders if loaders is not None else (
        _load_scoreboard,
        _load_league_schedule,
        _load_odds_events,
    )
    for loader in chain:
        try:
            games = loader(target_date)
        except Exception as exc:
            if not _should_fallback(exc):
                raise
            logger.warning(
                "Schedule source %s failed for %s: %s",
                getattr(loader, "__name__", loader),
                target_date,
                exc,
            )
            continue
        if games:
            return games
    return []


def games_from_scoreboard(
    headers: Sequence[Mapping[str, Any]],
    lines: Sequence[Mapping[str, Any]] | None = None,
    *,
    target_date: date,
) -> list[GameMeta]:
    """GameHeader plus optional LineScore rows for one date."""
    by_team = _line_index(lines or ())
    games: list[GameMeta] = []
    for row in headers:
        game_id = _text(_first(row, "GAME_ID", "gameId"))
        if not game_id or not game_id.isdigit():
            continue
        home_id = _clean_int(_first(row, "HOME_TEAM_ID", "homeTeamId"))
        away_id = _clean_int(_first(row, "VISITOR_TEAM_ID", "awayTeamId", "AWAY_TEAM_ID"))
        if home_id is None or away_id is None:
            continue
        played = _is_final(
            _first(row, "GAME_STATUS_TEXT", "gameStatusText"),
            _first(row, "GAME_STATUS_ID", "gameStatus"),
        )
        home_line = by_team.get((game_id.zfill(10), home_id), {})
        away_line = by_team.get((game_id.zfill(10), away_id), {})
        games.append(
            GameMeta(
                game_id=game_id,
                season=season_for_date(target_date),
                season_type=_season_type_for(game_id),
                game_date=target_date,
                home_team_id=home_id,
                away_team_id=away_id,
                home_team_tricode=_text(_first(home_line, "TEAM_ABBREVIATION", "teamTricode"))
                or tricode_for(home_id),
                away_team_tricode=_text(_first(away_line, "TEAM_ABBREVIATION", "teamTricode"))
                or tricode_for(away_id),
                home_score=_clean_int(_first(home_line, "PTS", "score")) if played else None,
                away_score=_clean_int(_first(away_line, "PTS", "score")) if played else None,
                status=_text(_first(row, "GAME_STATUS_TEXT", "gameStatusText"))
                or ("Final" if played else "Scheduled"),
                arena=_text(_first(row, "ARENA_NAME", "arenaName")),
                is_cup_game=is_nba_cup_game(target_date, *_cup_labels(row)),
                ingested_at=datetime.now(),
            )
        )
    games.sort(key=lambda game: game.game_id)
    return games


def games_from_schedule_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    season: str,
    season_type: str = "Regular Season",
    on_date: date | None = None,
) -> list[GameMeta]:
    """ScheduleLeagueV2 ``SeasonGames`` rows, including unplayed games."""
    prefix = _SEASON_PREFIX.get(season_type)
    games: list[GameMeta] = []
    for row in rows:
        game_id = _text(_first(row, "gameId", "GAME_ID"))
        if not game_id or not game_id.isdigit():
            continue
        if prefix is not None and not game_id.zfill(10).startswith(prefix):
            continue
        game_day = _parse_day(
            _first(row, "gameDateEst", "gameDate", "gameDateTimeEst", "GAME_DATE")
        )
        if game_day is None:
            continue
        if on_date is not None and game_day != on_date:
            continue
        home_id = _clean_int(_first(row, "homeTeam_teamId", "HOME_TEAM_ID"))
        away_id = _clean_int(_first(row, "awayTeam_teamId", "VISITOR_TEAM_ID"))
        # NBA Cup knockout slots are published with team id 0 until the teams are set.
        if home_id is None or away_id is None or home_id <= 0 or away_id <= 0:
            continue
        status = _text(_first(row, "gameStatusText", "GAME_STATUS_TEXT"))
        played = _is_final(status, _first(row, "gameStatus", "GAME_STATUS_ID"))
        games.append(
            GameMeta(
                game_id=game_id,
                season=season,
                season_type=season_type,  # type: ignore[arg-type]
                game_date=game_day,
                home_team_id=home_id,
                away_team_id=away_id,
                home_team_tricode=_text(_first(row, "homeTeam_teamTricode"))
                or tricode_for(home_id),
                away_team_tricode=_text(_first(row, "awayTeam_teamTricode"))
                or tricode_for(away_id),
                home_score=_clean_int(_first(row, "homeTeam_score")) if played else None,
                away_score=_clean_int(_first(row, "awayTeam_score")) if played else None,
                status=status or ("Final" if played else "Scheduled"),
                arena=_text(_first(row, "arenaName", "ARENA_NAME")),
                is_cup_game=is_nba_cup_game(game_day, *_cup_labels(row)),
                ingested_at=datetime.now(),
            )
        )
    games.sort(key=lambda game: (game.game_date, game.game_id))
    return games


def games_from_odds_events(events: Sequence[Any], target_date: date) -> list[GameMeta]:
    """Odds API events whose Eastern tip date is ``target_date``.

    The API does not carry an NBA game id, so the id is a stable 12-digit
    placeholder. Team names that are not in the NBA table are skipped.
    """
    games: list[GameMeta] = []
    index = 0
    for event in events:
        home_name, away_name, commence = _event_fields(event)
        if _eastern_date(commence) != target_date:
            continue
        home = team_id_for_name(home_name)
        away = team_id_for_name(away_name)
        if home is None or away is None:
            continue
        index += 1
        games.append(
            GameMeta(
                game_id=_odds_game_id(target_date, index),
                season=season_for_date(target_date),
                season_type="Regular Season",
                game_date=target_date,
                home_team_id=home[0],
                away_team_id=away[0],
                home_team_tricode=home[1],
                away_team_tricode=away[1],
                status="Scheduled",
                is_cup_game=is_nba_cup_game(target_date),
                ingested_at=datetime.now(),
            )
        )
    return games


def merge_games(played: Sequence[GameMeta], scheduled: Sequence[GameMeta]) -> list[GameMeta]:
    """Played rows win on game id. Scheduled-only games are appended."""
    merged: dict[str, GameMeta] = {}
    for game in played:
        merged[game.game_id] = game
    for game in scheduled:
        merged.setdefault(game.game_id, game)
    return sorted(merged.values(), key=lambda game: (game.game_date, game.game_id))


def _load_scoreboard(target_date: date) -> list[GameMeta]:
    from nba_api.stats.endpoints import scoreboardv2

    board = _quiet(lambda: scoreboardv2.ScoreboardV2(
        game_date=target_date.isoformat(),
        league_id="00",
        timeout=30,
    ))
    headers = board.game_header.get_data_frame().to_dict(orient="records")
    lines = board.line_score.get_data_frame().to_dict(orient="records")
    return games_from_scoreboard(headers, lines, target_date=target_date)


def _load_league_schedule(target_date: date) -> list[GameMeta]:
    from nba_api.stats.endpoints import scheduleleaguev2

    season = season_for_date(target_date)
    schedule = _quiet(lambda: scheduleleaguev2.ScheduleLeagueV2(
        league_id="00",
        season=season,
        timeout=30,
    ))
    rows = schedule.season_games.get_data_frame().to_dict(orient="records")
    return games_from_schedule_rows(
        rows,
        season=season,
        season_type="Regular Season",
        on_date=target_date,
    )


def _load_odds_events(target_date: date) -> list[GameMeta]:
    from src.markets.odds import OddsClient

    with OddsClient() as client:
        snapshot = client.fetch_snapshot()
    return games_from_odds_events(snapshot.events, target_date)


def _quiet(factory: Callable[[], Any]) -> Any:
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return factory()


def _should_fallback(exc: BaseException) -> bool:
    """Timeouts, transport errors, and a missing payload move to the next source."""
    if isinstance(exc, (KeyError, ValueError, TimeoutError, ConnectionError, OSError)):
        return True
    try:
        import requests

        if isinstance(exc, requests.RequestException):
            return True
    except ImportError:
        pass
    try:
        import httpx

        if isinstance(exc, httpx.HTTPError):
            return True
    except ImportError:
        pass
    return "timeout" in type(exc).__name__.lower()


def _event_fields(event: Any) -> tuple[str, str, datetime | None]:
    if isinstance(event, Mapping):
        commence = event.get("commence_time")
        if isinstance(commence, str):
            commence = _parse_datetime(commence)
        return (
            str(event.get("home_team") or ""),
            str(event.get("away_team") or ""),
            commence if isinstance(commence, datetime) else None,
        )
    commence = getattr(event, "commence_time", None)
    return (
        str(getattr(event, "home_team", "") or ""),
        str(getattr(event, "away_team", "") or ""),
        commence if isinstance(commence, datetime) else None,
    )


def _eastern_date(moment: datetime | None) -> date | None:
    if moment is None:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(_EASTERN).date()


def _odds_game_id(day: date, index: int) -> str:
    return f"009{day:%y%m%d}{index:03d}"


def _line_index(
    lines: Sequence[Mapping[str, Any]],
) -> dict[tuple[str, int], Mapping[str, Any]]:
    indexed: dict[tuple[str, int], Mapping[str, Any]] = {}
    for row in lines:
        game_id = _text(_first(row, "GAME_ID", "gameId"))
        team_id = _clean_int(_first(row, "TEAM_ID", "teamId"))
        if game_id and team_id is not None:
            indexed[(game_id.zfill(10), team_id)] = row
    return indexed


def _season_type_for(game_id: str) -> str:
    prefix = game_id.zfill(10)[:3]
    for label, code in _SEASON_PREFIX.items():
        if prefix == code:
            return label
    return "Regular Season"


def _is_final(status: Any, code: Any) -> bool:
    text = str(status or "").strip().lower()
    if "final" in text:
        return True
    number = _clean_int(code)
    return number == 3


def _cup_labels(row: Mapping[str, Any]) -> tuple[str | None, ...]:
    return (
        _text(_first(row, "GAME_LABEL", "gameLabel")),
        _text(_first(row, "GAME_SUB_LABEL", "gameSubLabel", "game_sub_label")),
        _text(_first(row, "SERIES_TEXT", "seriesText", "series_text")),
    )


def _first(row: Mapping[str, Any], *names: str) -> Any:
    for name in names:
        if name in row and row[name] is not None:
            return row[name]
    return None


def _text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    text = str(value).strip()
    if not text or text.lower() in {"none", "nan"}:
        return None
    return text


def _clean_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    text = str(value).strip()
    if not text or text.lower() in {"none", "nan"}:
        return None
    try:
        return int(float(text))
    except (TypeError, ValueError):
        return None


def _parse_day(value: Any) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = _text(value)
    if text is None:
        return None
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(text[:19] if "T" in fmt else text[:10], fmt).date()
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).date()
    except ValueError:
        return None


def _parse_datetime(value: str) -> datetime | None:
    text = value.strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
