"""Async wrappers around nba_api / pbpstats with rate limiting and retries."""

from __future__ import annotations

import asyncio
import contextlib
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
from src.schemas import GameMeta, PlayerBoxScore, PossessionEvent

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


@contextlib.contextmanager
def _nba_request_headers() -> Iterator[None]:
    """Force browser-like headers so data.nba.com does not 403 pbpstats."""
    original = requests.sessions.Session.request

    def patched(self, method, url, **kwargs):  # type: ignore[no-untyped-def]
        headers = dict(kwargs.get("headers") or {})
        for key, value in NBA_BROWSER_HEADERS.items():
            headers.setdefault(key, value)
        kwargs["headers"] = headers
        # data.nba boxscore loader still uses http://; prefer https.
        if isinstance(url, str) and url.startswith("http://data.nba.com"):
            url = "https://" + url[len("http://") :]
        return original(self, method, url, **kwargs)

    requests.sessions.Session.request = patched  # type: ignore[method-assign]
    try:
        yield
    finally:
        requests.sessions.Session.request = original  # type: ignore[method-assign]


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
        self._pbp_client = None

    def _get_pbp_client(self):
        if self._pbp_client is None:
            from pbpstats.client import Client

            settings = {
                "dir": str(self.cache_dir),
                "Boxscore": {"source": "web", "data_provider": "data_nba"},
                "Possessions": {"source": "web", "data_provider": "data_nba"},
            }
            self._pbp_client = Client(settings)
        return self._pbp_client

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
            return games

        return await self._run_sync(_fetch)

    async def fetch_possessions(self, game: GameMeta) -> list[PossessionEvent]:
        """Load possession rows for a game and apply leverage tags."""

        def _fetch() -> list[PossessionEvent]:
            from pbpstats.resources.enhanced_pbp import FieldGoal, FreeThrow, Turnover
            from pbpstats.resources.enhanced_pbp.rebound import Rebound

            client = self._get_pbp_client()
            game_obj = client.Game(game.game_id)
            possessions = getattr(game_obj, "possessions", None)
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
            client = self._get_pbp_client()
            game_obj = client.Game(game.game_id)
            box = getattr(game_obj, "boxscore", None)
            if box is None:
                return []

            rows: list[PlayerBoxScore] = []
            for item in box.player_items:
                data = _as_mapping(item)
                player_id = int(data.get("player_id") or data.get("personId") or 0)
                team_id = int(data.get("team_id") or data.get("teamId") or 0)
                if player_id <= 0 or team_id <= 0:
                    continue
                first = data.get("fn", data.get("first_name", "")) or ""
                last = data.get("ln", data.get("last_name", "")) or ""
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
                        start_position=data.get("start_position")
                        or data.get("position")
                        or data.get("pos"),
                        minutes=float(minutes) if minutes is not None else None,
                        points=int(data.get("points") or data.get("pts") or 0),
                        rebounds=int(data.get("totReb") or data.get("reb") or 0),
                        offensive_rebounds=int(
                            data.get("offReb") or data.get("oreb") or 0
                        ),
                        defensive_rebounds=int(
                            data.get("defReb") or data.get("dreb") or 0
                        ),
                        assists=int(data.get("assists") or data.get("ast") or 0),
                        steals=int(data.get("steals") or data.get("stl") or 0),
                        blocks=int(data.get("blocks") or data.get("blk") or 0),
                        turnovers=int(data.get("turnovers") or data.get("tov") or 0),
                        fouls=int(data.get("pFouls") or data.get("pf") or 0),
                        fga=int(data.get("fga") or 0),
                        fgm=int(data.get("fgm") or 0),
                        fg3a=int(data.get("tpa") or data.get("fg3a") or 0),
                        fg3m=int(data.get("tpm") or data.get("fg3m") or 0),
                        fta=int(data.get("fta") or 0),
                        ftm=int(data.get("ftm") or 0),
                        plus_minus=_optional_int(
                            data.get("plusMinus")
                            or data.get("plus_minus")
                            or data.get("pm")
                        ),
                    )
                )
            return rows

        return await self._run_sync(_fetch)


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
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _parse_minutes(value: Any) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value)
    if ":" in text:
        minutes, seconds = text.split(":", 1)
        return float(minutes) + float(seconds) / 60.0
    try:
        return float(text)
    except ValueError:
        return None
