"""Slate chain from the matchup vector through the sized slip.

``offline`` reads a local odds snapshot and does not construct an API client.
A live run refreshes that date's official injury report before the matchup
vector and the simulation. Offline runs leave injuries unset unless a parquet
path was passed in.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

import polars as pl

from src.config import PROJECT_ROOT
from src.features import build_matchup_vectors
from src.features.io import scan_history, scan_slate
from src.features.rosters import load_rosters
from src.features.schedule import _eastern_date, fetch_live_games, team_id_for_name
from src.features.schema import MatchupSlate, apply_cup_override
from src.ingestion.injuries import (
    afternoon_snapshot_path,
    ingest_injuries,
    injury_path,
    new_out_player_ids,
    out_player_ids,
    pretip_handled_path,
    write_injuries,
)
from src.pipeline.ledger import record_slip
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
    cup: bool | None = None,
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
    matchup = apply_cup_override(matchup, cup)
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
    written = ingest_injuries(target_date, lake=lake)
    _preserve_afternoon_snapshot(written)
    return written


@dataclass(frozen=True)
class PretipCheck:
    """Result of a late-scratch check against the afternoon injury snapshot.

    ``reran`` is true only when at least one player is newly ``Out``. The
    ledger write goes through ``record_slip``, which skips tickets already
    stored for the same slate. ``run`` is the priced slate when a rerun happened.
    """

    target_date: date
    new_outs: tuple[int, ...]
    reran: bool
    recorded: int
    run: SlateRun | None = None


def pretip_check(
    target_date: date,
    bankroll: float,
    *,
    lake: ParquetLake | None = None,
    offline: bool = False,
    snapshot_path: Path | None = None,
    n_sims: int = N_SIMS,
    seed: int = 0,
    injuries_root: Path | None = None,
    current: pl.DataFrame | None = None,
    record: bool = False,
    ledger: Path | None = None,
    cup: bool | None = None,
    slate: MatchupSlate | None = None,
    runner: Callable[..., SlateRun] = run_slate,
    persist: Callable[..., list] = record_slip,
) -> PretipCheck:
    """Re-fetch injuries and rerun only when a new player is ruled Out.

    The baseline is the afternoon snapshot written by the 3:30 PM run. A
    player who was already Out does not trigger a rerun, and a player id
    already handled by an earlier pre-tip check is skipped so the 6:35 PM
    pass does not post the same scratch twice. Any new Out, including a
    top-minute starter, refreshes the simulation, the prices, and the ledger.
    """
    store = lake or ParquetLake()
    baseline, have_baseline = _afternoon_baseline(target_date, injuries_root)
    if current is None:
        written = ingest_injuries(target_date, lake=store, root=injuries_root)
        current_frame = pl.read_parquet(written)
    else:
        written = write_injuries(current, target_date, injuries_root)
        current_frame = pl.read_parquet(written)
    fresh = new_out_player_ids(baseline, current_frame)
    already = _handled_outs(target_date, injuries_root)
    pending = tuple(player_id for player_id in fresh if player_id not in already)
    if not have_baseline or not pending:
        return PretipCheck(
            target_date=target_date,
            new_outs=pending,
            reran=False,
            recorded=0,
        )
    priced = runner(
        target_date,
        bankroll,
        lake=store,
        offline=offline,
        snapshot_path=snapshot_path,
        slate=slate,
        n_sims=n_sims,
        seed=seed,
        injuries=written,
        cup=cup,
    )
    inserted: list = []
    if record:
        inserted = persist(
            priced.slip,
            priced.edge_book,
            placed_at=datetime.now(timezone.utc),
            root=ledger,
        )
    _mark_handled(target_date, injuries_root, pending)
    return PretipCheck(
        target_date=target_date,
        new_outs=pending,
        reran=True,
        recorded=len(inserted),
        run=priced,
    )


def _afternoon_baseline(target_date: date, root: Path | None) -> tuple[pl.DataFrame | None, bool]:
    """Afternoon snapshot, else the injury file already on disk before this fetch."""
    afternoon = afternoon_snapshot_path(target_date, root)
    if afternoon.exists():
        return pl.read_parquet(afternoon), True
    latest = injury_path(target_date, root)
    if latest.exists():
        return pl.read_parquet(latest), True
    return None, False


def _handled_outs(target_date: date, root: Path | None) -> set[int]:
    path = pretip_handled_path(target_date, root)
    if not path.exists():
        return set()
    return out_player_ids(pl.read_parquet(path)) | _player_ids(pl.read_parquet(path))


def _player_ids(frame: pl.DataFrame) -> set[int]:
    if frame.is_empty() or "player_id" not in frame.columns:
        return set()
    return {int(player_id) for player_id in frame.get_column("player_id").to_list() if player_id is not None}


def _mark_handled(target_date: date, root: Path | None, player_ids: tuple[int, ...]) -> None:
    path = pretip_handled_path(target_date, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    known = _player_ids(pl.read_parquet(path)) if path.exists() else set()
    rows = [{"player_id": player_id, "status": "out"} for player_id in sorted(known | set(player_ids))]
    pl.DataFrame(rows, schema={"player_id": pl.Int64, "status": pl.String}).write_parquet(path)


def _preserve_afternoon_snapshot(path: Path) -> None:
    """Copy the first injury write of the day. Later pre-tip fetches do not replace it."""
    dest = path.with_name("afternoon.parquet")
    if dest.exists() or not path.exists():
        return
    dest.write_bytes(path.read_bytes())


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
