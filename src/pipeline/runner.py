"""Slate chain from the matchup vector through the sized slip.

``offline`` reads a local odds snapshot and does not construct an API client.
A live run refreshes that date's official injury report before the matchup
vector and the simulation. Offline runs leave injuries unset unless a parquet
path was passed in.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import polars as pl

from src.config import PROJECT_ROOT
from src.features import build_matchup_vectors
from src.features.io import scan_history, scan_slate
from src.features.rosters import load_rosters
from src.features.schedule import _eastern_date, fetch_live_games, team_id_for_name
from src.features.schema import MatchupSlate
from src.ingestion.injuries import ingest_injuries
from src.markets import ONTARIO_BOOKS, OddsClient, filter_edges, load_snapshot, normalize
from src.markets.schema import EdgeBook, MarketPair, OddsSnapshot
from src.simulation import simulate_slate
from src.simulation.config import N_SIMS
from src.simulation.schema import SlateSimulation
from src.sizing import size_book
from src.sizing.schema import BetSlip, SizingConfig
from src.storage import ParquetLake

_InjurySource = pl.DataFrame | pl.LazyFrame | str | Path | None

DEFAULT_SNAPSHOT = PROJECT_ROOT / "tests" / "fixtures" / "odds" / "slate.json"


@dataclass(frozen=True)
class SlateRun:
    """Sized slip and the edge book it was cut from. Stakes are not resized later.

    ``simulations``, ``slate``, and ``pairs`` are the same objects the slip was
    priced from. The CLI prints box scores from them and posts Discord from
    them: the private webhook gets one embed with the recommended bets and
    player projections, and a different picks webhook gets the member card.
    ``--charts`` only writes PNGs under the reports directory.
    """

    slip: BetSlip
    edge_book: EdgeBook
    simulations: SlateSimulation | None = None
    slate: MatchupSlate | None = None
    pairs: tuple[MarketPair, ...] = ()


def run_slate(
    target_date: date,
    bankroll: float,
    *,
    lake: ParquetLake | None = None,
    offline: bool = False,
    snapshot_path: Path | None = None,
    slate: MatchupSlate | None = None,
    n_sims: int = N_SIMS,
    seed: int = 0,
    config: SizingConfig | None = None,
    injuries: _InjurySource = None,
    no_injuries: bool = False,
) -> SlateRun:
    """Price one date and size the Ontario edges. Pass ``slate`` to skip the lake build.

    Live runs (``offline`` is false and ``no_injuries`` is false) refresh the
    injury parquet when ``injuries`` is omitted. Offline runs stay
    deterministic: injuries stay unset unless ``injuries`` is passed.
    """
    store = lake or ParquetLake()
    injury_source = _injury_source(
        target_date,
        lake=store,
        offline=offline,
        injuries=injuries,
        no_injuries=no_injuries,
    )
    matchup, roster = _matchup(
        target_date,
        store,
        slate,
        injuries=injury_source,
        offline=offline,
    )
    simulations = simulate_slate(
        matchup,
        lake=store,
        injuries=injury_source,
        roster=roster,
        n_sims=n_sims,
        seed=seed,
    )
    snapshot = _snapshot(offline=offline, snapshot_path=snapshot_path)
    pairs = normalize(snapshot, game_ids=_event_game_ids(snapshot, matchup))
    book = filter_edges(
        simulations,
        pairs,
        books=ONTARIO_BOOKS,
        target_date=target_date,
    )
    slip = size_book(book, bankroll=bankroll, config=config)
    return SlateRun(
        slip=slip,
        edge_book=book,
        simulations=simulations,
        slate=matchup,
        pairs=tuple(pairs),
    )


def _matchup(
    target_date: date,
    lake: ParquetLake,
    slate: MatchupSlate | None,
    injuries: _InjurySource,
    *,
    offline: bool = False,
) -> tuple[MatchupSlate, pl.DataFrame | None]:
    """Build the slate. A date missing from the lake is filled from the live schedule.

    Upcoming 2026-27 games are not in ``store.games`` until they are played.
    Those dates are loaded from ScoreboardV2, then the season schedule, then
    the Odds API, written onto the games partition, and paired with the latest
    season of team priors plus the active roster. An offline lake with no
    games at all stays empty: there is no history to blend, and a blank chart
    should not be written for a slate that was never stored.
    """
    if slate is not None:
        if slate.target_date != target_date:
            raise ValueError("slate date must equal target_date")
        return slate, None
    if _slate_is_empty(lake, target_date) and _should_fetch_schedule(lake, offline):
        games = fetch_live_games(target_date)
        if games:
            lake.write_games(games)
    built = build_matchup_vectors(target_date, lake=lake, injuries=injuries)
    return built, _roster_for(built, lake)


def _slate_is_empty(lake: ParquetLake, target_date: date) -> bool:
    return scan_slate(lake, target_date).select("game_id").limit(1).collect().is_empty()


def _should_fetch_schedule(lake: ParquetLake, offline: bool) -> bool:
    """Live runs always try the schedule. Offline runs do once the lake has games.

    A blank offline lake has zero games. Fetching the public scoreboard would
    invent a slate and a projection chart for a date the lake does not contain.
    """
    if not offline:
        return True
    return any(lake.glob("games"))


def _roster_for(slate: MatchupSlate, lake: ParquetLake) -> pl.DataFrame | None:
    """Active roster when the slate season has no pre-tip box scores."""
    if not slate.games:
        return None
    seasons = {matchup.season for matchup in slate.games.values()}
    present = {
        str(season)
        for season in scan_history(lake, "boxscores", slate.target_date)
        .select("season")
        .drop_nulls()
        .unique()
        .collect()
        .get_column("season")
        .to_list()
    }
    if seasons <= present:
        return None
    team_ids: list[int] = []
    for matchup in slate.games.values():
        team_ids.extend((matchup.home_team_id, matchup.away_team_id))
    season = max(seasons, key=lambda label: int(label[:4]))
    return load_rosters(team_ids, season)


def _injury_source(
    target_date: date,
    *,
    lake: ParquetLake,
    offline: bool,
    injuries: _InjurySource,
    no_injuries: bool,
) -> _InjurySource:
    if no_injuries and injuries is not None:
        raise ValueError("pass either injuries or no_injuries")
    if no_injuries or (offline and injuries is None):
        return None
    if injuries is not None:
        if isinstance(injuries, (pl.DataFrame, pl.LazyFrame)):
            return injuries
        path = Path(injuries)
        if not path.exists():
            raise FileNotFoundError(f"injury file not found: {path}")
        return path
    return ingest_injuries(target_date, lake=lake)


def _event_game_ids(snapshot: OddsSnapshot, slate: MatchupSlate) -> dict[str, str]:
    """Map each Odds API event id to the NBA ``game_id`` for that tip.

    Team names go through the schedule alias table, so ``LA Clippers`` and
    ``Los Angeles Clippers`` are the same club. The Eastern tip date has to
    be the slate date. An event that does not match is left out, and
    ``normalize`` keeps any game id already on the payload.
    """
    by_matchup: dict[tuple[int, int], str] = {}
    for game in slate.games.values():
        by_matchup.setdefault((game.away_team_id, game.home_team_id), game.game_id)
    mapped: dict[str, str] = {}
    for event in snapshot.events:
        if _eastern_date(event.commence_time) != slate.target_date:
            continue
        home = team_id_for_name(event.home_team)
        away = team_id_for_name(event.away_team)
        if home is None or away is None:
            continue
        game_id = by_matchup.get((away[0], home[0]))
        if game_id is not None:
            mapped[event.id] = game_id
    return mapped


def _snapshot(*, offline: bool, snapshot_path: Path | None):
    if offline or snapshot_path is not None:
        return load_snapshot(snapshot_path or DEFAULT_SNAPSHOT)
    with OddsClient() as client:
        return client.fetch_snapshot()
