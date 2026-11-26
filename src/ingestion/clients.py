"""Async wrappers around nba_api / pbpstats with rate limiting and retries."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import re
from datetime import date, datetime
from typing import Any, Iterator

import requests
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.config import (
    DEFAULT_BACKOFF_SECONDS,
    DEFAULT_MAX_RETRIES,
    DEFAULT_REQUESTS_PER_SECOND,
    RAW_CACHE_DIR,
)
from src.ingestion.garbage_time import tag_possession_leverage
from src.ingestion.rate_limit import AsyncTokenBucket
from src.features.schedule import games_from_schedule_rows, merge_games
from src.schemas import GameMeta, PlayerBoxScore, PossessionEvent

logger = logging.getLogger(__name__)

_ISO_CLOCK = re.compile(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?", re.IGNORECASE)

NBA_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Referer": "https://www.nba.com/",
    "Origin": "https://www.nba.com/",
    "Accept": "application/json, text/plain, */*",
}


# pbpstats v2 (data_nba / stats_nba) has no resultSets for these seasons and
# the stats.nba.com v2 calls sit in ReadTimeout for 30s. V3 is the source.
_V3_SEASON_START = 2025
_MODERN_GAME_PREFIXES = ("00225", "00226")
_TIMEOUTS = (requests.exceptions.ReadTimeout, TimeoutError)


@contextlib.contextmanager
def _nba_request_headers() -> Iterator[None]:
    """Force browser-like headers so data.nba.com does not 403 pbpstats.

    The patch is installed once. A retry or a second client must not wrap
    ``Session.request`` again, or the call stack grows a layer per attempt.
    """
    current = requests.Session.request
    if getattr(current, "_nba_patched", False):
        yield
        return

    def patched(self, method, url, **kwargs):  # type: ignore[no-untyped-def]
        headers = dict(kwargs.get("headers") or {})
        for key, value in NBA_BROWSER_HEADERS.items():
            headers.setdefault(key, value)
        kwargs["headers"] = headers
        # data.nba boxscore loader still uses http://; prefer https.
        if isinstance(url, str) and url.startswith("http://data.nba.com"):
            url = "https://" + url[len("http://") :]
        return current(self, method, url, **kwargs)

    patched._nba_patched = True  # type: ignore[attr-defined]
    requests.Session.request = patched  # type: ignore[method-assign]
    try:
        yield
    finally:
        if requests.Session.request is patched:
            requests.Session.request = current  # type: ignore[method-assign]


class NbaDataClient:
    """Fetch schedule, possessions, and box scores for lakehouse ingestion."""

    def __init__(
        self,
        *,
        requests_per_second: float = DEFAULT_REQUESTS_PER_SECOND,
        max_retries: int = DEFAULT_MAX_RETRIES,
        cache_dir: Any = RAW_CACHE_DIR,
    ) -> None:
        self.limiter = AsyncTokenBucket(rate=requests_per_second)
        self.max_retries = max_retries
        self.cache_dir = cache_dir
        self._pbp_clients: dict[tuple[tuple[str, str], ...], Any] = {}

    def _pbp_client(self, resources: dict[str, str]):
        """One pbpstats client per resource/provider pair.

        Box scores and possessions are loaded separately. A ``data_nba``
        box score that lacks ``pstsg`` must not take the possession load
        down with it.
        """
        key = tuple(sorted(resources.items()))
        client = self._pbp_clients.get(key)
        if client is None:
            from pbpstats.client import Client

            settings: dict[str, Any] = {"dir": str(self.cache_dir)}
            for name, provider in resources.items():
                settings[name] = {"source": "web", "data_provider": provider}
            client = Client(settings)
            self._pbp_clients[key] = client
        return client

    def _pbp_game(self, game_id: str, resources: dict[str, str]):
        return self._pbp_client(resources).Game(game_id)

    async def _run_sync(self, func, *args, **kwargs):
        await self.limiter.acquire()

        @retry(
            reraise=True,
            stop=stop_after_attempt(self.max_retries),
            wait=wait_exponential(multiplier=DEFAULT_BACKOFF_SECONDS, min=1, max=30),
            retry=retry_if_exception_type(Exception),
        )
        def _call():
            with _nba_request_headers():
                return func(*args, **kwargs)

        return await asyncio.to_thread(_call)

    async def list_season_games(
        self,
        season: str,
        season_type: str = "Regular Season",
    ) -> list[GameMeta]:
        """Return normalized game metadata via nba_api LeagueGameFinder."""

        def _fetch() -> list[GameMeta]:
            from nba_api.stats.endpoints import leaguegamefinder

            response = leaguegamefinder.LeagueGameFinder(
                season_nullable=season,
                season_type_nullable=season_type,
                league_id_nullable="00",
            )
            frame = response.get_data_frames()[0]
            games_by_id: dict[str, dict[str, Any]] = {}
            for row in frame.to_dict(orient="records"):
                game_id = str(row["GAME_ID"]).zfill(10)
                bucket = games_by_id.setdefault(
                    game_id,
                    {
                        "game_id": game_id,
                        "game_date": row["GAME_DATE"],
                        "teams": [],
                    },
                )
                is_home = " vs. " in str(row["MATCHUP"])
                bucket["teams"].append(
                    {
                        "team_id": int(row["TEAM_ID"]),
                        "tricode": row["TEAM_ABBREVIATION"],
                        "pts": int(row["PTS"]),
                        "is_home": is_home,
                    }
                )

            games: list[GameMeta] = []
            for payload in games_by_id.values():
                teams = payload["teams"]
                if len(teams) < 2:
                    continue
                home = next((t for t in teams if t["is_home"]), teams[0])
                away = next((t for t in teams if not t["is_home"]), teams[1])
                games.append(
                    GameMeta(
                        game_id=payload["game_id"],
                        season=season,
                        season_type=season_type,  # type: ignore[arg-type]
                        game_date=_parse_game_date(payload["game_date"]),
                        home_team_id=home["team_id"],
                        away_team_id=away["team_id"],
                        home_team_tricode=home["tricode"],
                        away_team_tricode=away["tricode"],
                        home_score=home["pts"],
                        away_score=away["pts"],
                        status="Final",
                        ingested_at=datetime.now(),
                    )
                )
            games.sort(key=lambda g: (g.game_date, g.game_id))
            scheduled = _safe_schedule(
                season,
                season_type,
                known={game.game_id for game in games},
            )
            return merge_games(games, scheduled)

        return await self._run_sync(_fetch)

    async def fetch_possessions(self, game: GameMeta) -> list[PossessionEvent]:
        """Load possession rows for a game and apply leverage tags."""

        def _fetch() -> list[PossessionEvent]:
            from pbpstats.resources.enhanced_pbp import FieldGoal, FreeThrow, Turnover
            from pbpstats.resources.enhanced_pbp.rebound import Rebound

            if _prefers_v3(game):
                return possessions_from_actions(game, _playbyplay_v3_actions(game.game_id))

            possessions = None
            for provider in ("data_nba", "stats_nba"):
                try:
                    game_obj = self._pbp_game(game.game_id, {"Possessions": provider})
                except KeyError as exc:
                    logger.warning(
                        "%s possessions missing %s for %s",
                        provider,
                        exc,
                        game.game_id,
                    )
                    continue
                except _TIMEOUTS as exc:
                    logger.warning(
                        "%s possessions timed out for %s: %s",
                        provider,
                        game.game_id,
                        exc,
                    )
                    return possessions_from_actions(game, _playbyplay_v3_actions(game.game_id))
                possessions = getattr(game_obj, "possessions", None)
                break
            else:
                return possessions_from_actions(game, _playbyplay_v3_actions(game.game_id))
            if possessions is None:
                return []

            rows: list[PossessionEvent] = []
            team_ids = {game.home_team_id, game.away_team_id}
            for idx, possession in enumerate(possessions.items, start=1):
                offense_id = int(possession.offense_team_id)
                defense_candidates = [tid for tid in team_ids if tid != offense_id]
                defense_id = defense_candidates[0] if defense_candidates else 0
                if defense_id <= 0:
                    continue

                points = 0
                fga = fgm = fg3a = fg3m = fta = ftm = oreb = tov = 0
                for event in possession.events:
                    if isinstance(event, FieldGoal):
                        fga += 1
                        if getattr(event, "shot_value", 2) == 3:
                            fg3a += 1
                        if event.is_made:
                            fgm += 1
                            points += int(event.shot_value)
                            if event.shot_value == 3:
                                fg3m += 1
                    elif isinstance(event, FreeThrow):
                        fta += 1
                        if event.is_made:
                            ftm += 1
                            points += 1
                    elif isinstance(event, Turnover) and not getattr(
                        event, "is_no_turnover", False
                    ):
                        tov += 1
                    elif isinstance(event, Rebound) and getattr(event, "oreb", False):
                        oreb += 1

                row = PossessionEvent(
                    game_id=game.game_id,
                    season=game.season,
                    game_date=game.game_date,
                    possession_number=idx,
                    period=int(possession.period),
                    offense_team_id=offense_id,
                    defense_team_id=defense_id,
                    start_clock=str(possession.start_time),
                    end_clock=str(possession.end_time),
                    start_score_margin=int(possession.start_score_margin),
                    points_scored=points,
                    field_goal_attempts=fga,
                    field_goals_made=fgm,
                    three_point_attempts=fg3a,
                    three_points_made=fg3m,
                    free_throw_attempts=fta,
                    free_throws_made=ftm,
                    offensive_rebounds=oreb,
                    turnovers=tov,
                    possession_start_type=getattr(
                        possession, "possession_start_type", None
                    ),
                )
                rows.append(tag_possession_leverage(row))
            return rows

        return await self._run_sync(_fetch)

    async def fetch_player_boxscores(self, game: GameMeta) -> list[PlayerBoxScore]:
        """Load player box-score rows for a game."""

        def _fetch() -> list[PlayerBoxScore]:
            if _prefers_v3(game):
                return boxscores_from_traditional_v3(game)
            try:
                game_obj = self._pbp_game(game.game_id, {"Boxscore": "data_nba"})
            except KeyError as exc:
                logger.warning(
                    "data_nba boxscore missing %s for %s; switching source",
                    exc,
                    game.game_id,
                )
                return self._boxscore_fallback(game)
            except _TIMEOUTS as exc:
                logger.warning("data_nba boxscore timed out for %s: %s", game.game_id, exc)
                return boxscores_from_traditional_v3(game)
            return _rows_from_box(game, getattr(game_obj, "boxscore", None))

        return await self._run_sync(_fetch)

    def _boxscore_fallback(self, game: GameMeta) -> list[PlayerBoxScore]:
        """``stats_nba`` first, then ``BoxScoreTraditionalV3`` when ``pstsg`` is gone."""
        try:
            game_obj = self._pbp_game(game.game_id, {"Boxscore": "stats_nba"})
            rows = _rows_from_box(game, getattr(game_obj, "boxscore", None))
            if rows:
                return rows
        except Exception as exc:  # noqa: BLE001 - the v3 feed is the last box-score source
            logger.warning("stats_nba boxscore failed for %s: %s", game.game_id, exc)
        return boxscores_from_traditional_v3(game)


def _prefers_v3(game: GameMeta) -> bool:
    """True when pbpstats v2 should be skipped for this game.

    2025-26 and 2026-27 regular-season ids start with ``00225`` and ``00226``.
    Later seasons (and playoff ids from the same years) are selected from the
    season label so a ``00426`` game does not fall back onto the dead v2 feed.
    """
    game_id = str(game.game_id).zfill(10)
    if game_id.startswith(_MODERN_GAME_PREFIXES):
        return True
    try:
        start = int(str(game.season)[:4])
    except (TypeError, ValueError):
        return False
    return start >= _V3_SEASON_START


def _rows_from_box(game: GameMeta, box: Any) -> list[PlayerBoxScore]:
    if box is None:
        return []
    rows: list[PlayerBoxScore] = []
    for item in box.player_items:
        data = _as_mapping(item)
        player_id = int(data.get("player_id") or data.get("personId") or 0)
        team_id = int(data.get("team_id") or data.get("teamId") or 0)
        if player_id <= 0 or team_id <= 0:
            continue
        first = data.get("fn", data.get("first_name", data.get("firstName", ""))) or ""
        last = data.get("ln", data.get("last_name", data.get("familyName", ""))) or ""
        name = (
            data.get("name")
            or data.get("player_name")
            or f"{first} {last}".strip()
            or str(player_id)
        )
        minutes = data.get("minutes")
        if minutes is None and data.get("totsec") is not None:
            minutes = float(data["totsec"]) / 60.0
        elif minutes is None:
            minutes = _parse_minutes(data.get("min"))
        rows.append(
            PlayerBoxScore(
                game_id=game.game_id,
                season=game.season,
                game_date=game.game_date,
                team_id=team_id,
                player_id=player_id,
                player_name=str(name),
                start_position=_text(
                    data.get("start_position") or data.get("position") or data.get("pos")
                ),
                minutes=float(minutes) if minutes is not None else None,
                points=int(data.get("points") or data.get("pts") or 0),
                rebounds=int(data.get("totReb") or data.get("reb") or 0),
                offensive_rebounds=int(data.get("offReb") or data.get("oreb") or 0),
                defensive_rebounds=int(data.get("defReb") or data.get("dreb") or 0),
                assists=int(data.get("assists") or data.get("ast") or 0),
                steals=int(data.get("steals") or data.get("stl") or 0),
                blocks=int(data.get("blocks") or data.get("blk") or 0),
                turnovers=int(
                    data.get("turnovers") or data.get("tov") or data.get("to") or 0
                ),
                fouls=int(data.get("pFouls") or data.get("pf") or 0),
                fga=int(data.get("fga") or 0),
                fgm=int(data.get("fgm") or 0),
                fg3a=int(data.get("tpa") or data.get("fg3a") or 0),
                fg3m=int(data.get("tpm") or data.get("fg3m") or 0),
                fta=int(data.get("fta") or 0),
                ftm=int(data.get("ftm") or 0),
                plus_minus=_optional_int(
                    data.get("plusMinus") or data.get("plus_minus") or data.get("pm")
                ),
            )
        )
    return rows


def _as_mapping(item: Any) -> dict[str, Any]:
    if isinstance(item, dict):
        return item
    if hasattr(item, "data") and isinstance(item.data, dict):
        return item.data
    if hasattr(item, "__dict__"):
        return dict(item.__dict__)
    raise TypeError(f"Unsupported boxscore item type: {type(item)!r}")


def _parse_game_date(raw: Any) -> date:
    if isinstance(raw, date) and not isinstance(raw, datetime):
        return raw
    if isinstance(raw, datetime):
        return raw.date()
    text = str(raw or "").strip()
    if not text:
        raise ValueError("missing game date")
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%Y%m%d"):
        try:
            return datetime.strptime(text[:10] if fmt == "%Y-%m-%d" else text, fmt).date()
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).date()
    except ValueError as exc:
        raise ValueError(f"unrecognized game date: {raw!r}") from exc


def _optional_int(value: Any) -> int | None:
    if value is None or value == "" or isinstance(value, bool):
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _parse_minutes(value: Any) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        if isinstance(value, float) and math.isnan(value):
            return None
        return float(value)
    text = str(value).strip()
    if text.upper().startswith("PT"):
        match = _ISO_CLOCK.fullmatch(text)
        if match is None:
            return None
        hours = float(match.group(1) or 0)
        minutes = float(match.group(2) or 0)
        seconds = float(match.group(3) or 0)
        return hours * 60.0 + minutes + seconds / 60.0
    if ":" in text:
        minutes, seconds = text.split(":", 1)
        return float(minutes) + float(seconds) / 60.0
    try:
        return float(text)
    except ValueError:
        return None


def _safe_schedule(
    season: str,
    season_type: str,
    *,
    known: set[str],
) -> list[GameMeta]:
    """Unplayed games from ScheduleLeagueV2. A failed fetch leaves the played list."""
    try:
        from nba_api.stats.endpoints import scheduleleaguev2

        schedule = scheduleleaguev2.ScheduleLeagueV2(
            league_id="00",
            season=season,
            timeout=30,
        )
        rows = schedule.season_games.get_data_frame().to_dict(orient="records")
    except Exception as exc:  # noqa: BLE001 - played games still ingest if the schedule is down
        logger.warning("Schedule fetch failed for %s: %s", season, exc)
        return []
    upcoming = [
        game
        for game in games_from_schedule_rows(rows, season=season, season_type=season_type)
        if game.game_id not in known
    ]
    return upcoming


def boxscores_from_traditional_v3(game: GameMeta) -> list[PlayerBoxScore]:
    """nba_api traditional box score used when both pbpstats feeds lack ``pstsg``."""
    from nba_api.stats.endpoints import boxscoretraditionalv3

    response = boxscoretraditionalv3.BoxScoreTraditionalV3(game.game_id, timeout=30)
    frame = response.player_stats.get_data_frame()
    rows = frame.to_dict(orient="records") if hasattr(frame, "to_dict") else list(frame)
    return boxscores_from_traditional_rows(game, rows)


def boxscores_from_traditional_rows(
    game: GameMeta,
    rows: list[dict[str, Any]],
) -> list[PlayerBoxScore]:
    """Map BoxScoreTraditionalV3 player rows onto the lake contract."""
    parsed: list[PlayerBoxScore] = []
    for row in rows:
        player_id = _optional_int(row.get("personId") or row.get("PLAYER_ID")) or 0
        team_id = _optional_int(row.get("teamId") or row.get("TEAM_ID")) or 0
        if player_id <= 0 or team_id <= 0:
            continue
        first = row.get("firstName") or ""
        last = row.get("familyName") or ""
        name = str(row.get("playerName") or f"{first} {last}".strip() or player_id)
        parsed.append(
            PlayerBoxScore(
                game_id=game.game_id,
                season=game.season,
                game_date=game.game_date,
                team_id=team_id,
                player_id=player_id,
                player_name=name,
                start_position=_text(row.get("position")),
                minutes=_parse_minutes(row.get("minutes")),
                points=_optional_int(row.get("points")) or 0,
                rebounds=_optional_int(row.get("reboundsTotal")) or 0,
                offensive_rebounds=_optional_int(row.get("reboundsOffensive")) or 0,
                defensive_rebounds=_optional_int(row.get("reboundsDefensive")) or 0,
                assists=_optional_int(row.get("assists")) or 0,
                steals=_optional_int(row.get("steals")) or 0,
                blocks=_optional_int(row.get("blocks")) or 0,
                turnovers=_optional_int(row.get("turnovers")) or 0,
                fouls=_optional_int(row.get("foulsPersonal")) or 0,
                fga=_optional_int(row.get("fieldGoalsAttempted")) or 0,
                fgm=_optional_int(row.get("fieldGoalsMade")) or 0,
                fg3a=_optional_int(row.get("threePointersAttempted")) or 0,
                fg3m=_optional_int(row.get("threePointersMade")) or 0,
                fta=_optional_int(row.get("freeThrowsAttempted")) or 0,
                ftm=_optional_int(row.get("freeThrowsMade")) or 0,
                plus_minus=_optional_int(row.get("plusMinusPoints")),
            )
        )
    return parsed


def _playbyplay_v3_actions(game_id: str) -> list[dict[str, Any]]:
    from nba_api.stats.endpoints import playbyplayv3

    response = playbyplayv3.PlayByPlayV3(game_id, timeout=30)
    frame = response.play_by_play.get_data_frame()
    if hasattr(frame, "to_dict"):
        return frame.to_dict(orient="records")
    return list(frame)


def possessions_from_actions(
    game: GameMeta,
    actions: list[dict[str, Any]],
) -> list[PossessionEvent]:
    """Group PlayByPlayV3 actions into possessions when ``data_nba`` has no ``pstsg``.

    A possession ends on a made field goal, a defensive rebound, a turnover, or
    the last free throw of a trip. The next offensive team starts the next one.
    """
    ordered = sorted(
        actions,
        key=lambda row: (
            _optional_int(row.get("period")) or 0,
            _optional_int(row.get("actionNumber") or row.get("actionId")) or 0,
        ),
    )
    rows: list[PossessionEvent] = []
    offense: int | None = None
    bucket: dict[str, Any] | None = None
    # The next possession starts when this one ends. A v3 row often contains
    # only the terminal shot, so the previous clock is the real start.
    gained_at: str | None = None
    home_score = 0
    away_score = 0

    def margin(team_id: int) -> int:
        if team_id == game.home_team_id:
            return home_score - away_score
        return away_score - home_score

    def close(end_clock: str) -> None:
        nonlocal bucket, gained_at
        if bucket is None:
            return
        recorded = bucket["fga"] + bucket["fta"] + bucket["tov"] + bucket["oreb"] + bucket["points"]
        offense_id = int(bucket["offense"])
        defense = game.away_team_id if offense_id == game.home_team_id else game.home_team_id
        if recorded and defense > 0 and offense_id > 0:
            rows.append(
                tag_possession_leverage(
                    PossessionEvent(
                        game_id=game.game_id,
                        season=game.season,
                        game_date=game.game_date,
                        possession_number=len(rows) + 1,
                        period=int(bucket["period"]),
                        offense_team_id=offense_id,
                        defense_team_id=defense,
                        start_clock=str(bucket["start_clock"]),
                        end_clock=end_clock or str(bucket["start_clock"]),
                        start_score_margin=int(bucket["margin"]),
                        points_scored=int(bucket["points"]),
                        field_goal_attempts=int(bucket["fga"]),
                        field_goals_made=int(bucket["fgm"]),
                        three_point_attempts=int(bucket["fg3a"]),
                        three_points_made=int(bucket["fg3m"]),
                        free_throw_attempts=int(bucket["fta"]),
                        free_throws_made=int(bucket["ftm"]),
                        offensive_rebounds=int(bucket["oreb"]),
                        turnovers=int(bucket["tov"]),
                    )
                )
            )
        bucket = None
        gained_at = end_clock

    def begin(team_id: int, clock: str, period: int) -> None:
        nonlocal offense, bucket
        offense = team_id
        bucket = {
            "offense": team_id,
            "period": period,
            "start_clock": gained_at or clock,
            "margin": margin(team_id),
            "points": 0,
            "fga": 0,
            "fgm": 0,
            "fg3a": 0,
            "fg3m": 0,
            "fta": 0,
            "ftm": 0,
            "oreb": 0,
            "tov": 0,
        }

    current_period = 0
    for action in ordered:
        period = _optional_int(action.get("period")) or current_period or 1
        clock = _clock_label(action.get("clock"))
        if current_period and period != current_period:
            close(clock)
            offense = None
            gained_at = None
        current_period = period
        scored = _score_pair(action)
        kind = _action_kind(action)
        team_id = _optional_int(action.get("teamId")) or 0
        if kind == "ignore" or team_id <= 0:
            if scored is not None:
                home_score, away_score = scored
            continue
        if kind == "def_reb":
            close(clock)
            offense = team_id
            if scored is not None:
                home_score, away_score = scored
            continue
        if kind not in {"made_fg", "missed_fg", "ft", "last_ft", "turnover", "oreb"}:
            if scored is not None:
                home_score, away_score = scored
            continue
        if bucket is None or team_id != offense:
            if bucket is not None:
                close(clock)
            begin(team_id, clock, period)
        if bucket is None:
            continue
        points_added = 0
        if scored is not None:
            points_added = (scored[0] + scored[1]) - (home_score + away_score)
        _apply_action(bucket, kind, action, points_added=max(points_added, 0))
        if scored is not None:
            home_score, away_score = scored
        if kind in {"made_fg", "turnover", "last_ft"}:
            close(clock)
            offense = game.away_team_id if team_id == game.home_team_id else game.home_team_id
    if bucket is not None:
        close(_clock_label(ordered[-1].get("clock")) if ordered else "0:00")
    return rows


def _apply_action(
    bucket: dict[str, Any],
    kind: str,
    action: dict[str, Any],
    *,
    points_added: int = 0,
) -> None:
    if kind in {"made_fg", "missed_fg"}:
        bucket["fga"] += 1
        three = _is_three(action) or points_added == 3
        if three:
            bucket["fg3a"] += 1
        if kind == "made_fg":
            bucket["fgm"] += 1
            points = 3 if three else 2
            bucket["points"] += points
            if three:
                bucket["fg3m"] += 1
    elif kind in {"ft", "last_ft"}:
        bucket["fta"] += 1
        if _is_make(action) or points_added >= 1:
            bucket["ftm"] += 1
            bucket["points"] += 1
    elif kind == "turnover":
        bucket["tov"] += 1
    elif kind == "oreb":
        bucket["oreb"] += 1


def _action_kind(action: dict[str, Any]) -> str:
    label = str(action.get("actionType") or "").strip().lower()
    sub = str(action.get("subType") or "").strip().lower()
    if label in {"2pt", "3pt"} or "shot" in label:
        return "made_fg" if _is_make(action) else "missed_fg"
    if "free" in label:
        return "last_ft" if _is_last_free_throw(sub, action) else "ft"
    if label == "rebound":
        text = f"{sub} {action.get('description') or ''}".lower()
        if "offens" in text:
            return "oreb"
        return "def_reb"
    if label == "turnover":
        return "turnover"
    return "ignore"


def _is_three(action: dict[str, Any]) -> bool:
    label = (
        f"{action.get('actionType') or ''} {action.get('subType') or ''} "
        f"{action.get('description') or ''}"
    ).lower()
    if "3pt" in label or "3-pt" in label or "three" in label:
        return True
    return _optional_int(action.get("shotValue")) == 3


def _is_make(action: dict[str, Any]) -> bool:
    shot = str(action.get("shotResult") or "").lower()
    if shot:
        return "made" in shot or shot in {"1", "true"}
    label = f"{action.get('actionType') or ''} {action.get('description') or ''}".lower()
    if "miss" in label:
        return False
    return "made" in label or "makes " in label


def _is_last_free_throw(sub: str, action: dict[str, Any]) -> bool:
    text = f"{sub} {action.get('description') or ''}".lower()
    match = re.search(r"(\d+)\s+of\s+(\d+)", text)
    if match is None:
        return "last" in text
    return match.group(1) == match.group(2)


def _score_pair(action: dict[str, Any]) -> tuple[int, int] | None:
    home = _optional_int(action.get("scoreHome"))
    away = _optional_int(action.get("scoreAway"))
    if home is None or away is None:
        return None
    return home, away


def _clock_label(value: Any) -> str:
    if value is None:
        return "12:00"
    text = str(value).strip()
    if not text:
        return "12:00"
    if text.upper().startswith("PT"):
        match = _ISO_CLOCK.fullmatch(text)
        if match is None:
            return "12:00"
        minutes = int(match.group(2) or 0)
        seconds = int(float(match.group(3) or 0))
        return f"{minutes}:{seconds:02d}"
    if ":" in text:
        return text
    return "12:00"
