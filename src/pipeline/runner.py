"""Slate chain from the matchup vector through the sized slip.

``offline`` reads a local odds snapshot and does not construct an API client.
A live run refreshes that date's official injury report before the matchup
vector and the simulation. Offline runs leave injuries unset unless a parquet
path was passed in.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

import polars as pl

from src.config import POSTED_BOOK, POSTED_MARKET, PROJECT_ROOT
from src.features import build_matchup_vectors
from src.features.io import scan_history, scan_slate
from src.features.rosters import load_rosters
from src.features.schedule import _eastern_date, fetch_live_games, team_id_for_name
from src.features.schema import MatchupSlate, MatchupVector, apply_cup_override
from src.ingestion.injuries import (
    afternoon_snapshot_path,
    ingest_injuries,
    injury_path,
    new_out_player_ids,
    out_player_ids,
    pretip_handled_path,
    write_injuries,
)
from src.markets import ONTARIO_BOOKS, OddsClient, filter_edges, load_snapshot, normalize
from src.markets.config import LINE_ATOL
from src.markets.schema import EdgeBook, MarketPair, OddsSnapshot
from src.pipeline.exposure import apply_open_exposure
from src.pipeline.ledger import Ledger, record_slip
from src.pipeline.schema import BetRecord
from src.simulation import simulate_slate
from src.simulation.config import N_SIMS
from src.simulation.schema import SlateSimulation
from src.sizing import size_book
from src.sizing.schema import BetRecommendation, BetSlip, SizingConfig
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
    now: datetime | None = None,
    ledger: Path | None = None,
    allow_stale_clock: bool = False,
) -> SlateRun:
    """Price one date and size the Ontario edges. Pass ``slate`` to skip the lake build.

    Live runs (``offline`` is false and ``no_injuries`` is false) refresh the
    injury parquet when ``injuries`` is omitted. Offline runs stay
    deterministic: injuries stay unset unless ``injuries`` is passed.

    Every run drops markets whose tip is inside the two-minute pre-tip
    buffer, including offline fixture runs. Pass ``now`` to pin the clock, or
    ``allow_stale_clock=True`` to replay a historical board with no cutoff.
    ``ledger`` loads that date's open tickets so a later line tick cannot
    restack the same selection.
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
    clock = now
    if clock is None and not allow_stale_clock:
        clock = _utc_now()
    book = filter_edges(
        simulations,
        pairs,
        books=ONTARIO_BOOKS,
        target_date=target_date,
        now=clock,
    )
    slip = size_book(_prefer_posted_book(book), bankroll=bankroll, config=config)
    if ledger is not None:
        slip = apply_open_exposure(slip, ledger=ledger)
    return SlateRun(
        slip=slip,
        edge_book=book,
        simulations=simulations,
        slate=matchup,
        pairs=tuple(pairs),
    )


def _prefer_posted_book(book: EdgeBook) -> EdgeBook:
    """Where the posted book qualifies on a game total, size that offer only.

    This keeps the posted ticket and the recorded ticket the same, even when
    another book had a better price. Games it does not qualify on are unchanged.
    """
    preferred = {
        edge.game_id
        for edge in book.edges
        if edge.market.value == POSTED_MARKET and edge.book.casefold() == POSTED_BOOK
    }
    edges = [
        edge
        for edge in book.edges
        if edge.market.value != POSTED_MARKET
        or edge.game_id not in preferred
        or edge.book.casefold() == POSTED_BOOK
    ]
    return book.model_copy(update={"edges": edges})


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


# A late scratch reruns the slate only for a player the afternoon projection
# treated as part of the rotation. A 0-minute two-way does not.
ROTATION_MINUTES = 18.0
ROTATION_USAGE_DEPTH = 6
# Discord repeats a selection already on the ledger only when the scratch
# lifts its EV by at least three percentage points.
EV_JUMP = 0.03


@dataclass(frozen=True)
class PretipCheck:
    """Result of a late-scratch check against the afternoon injury snapshot.

    ``reran`` is true only when a rotation player is newly ``Out``. Rotation
    means at least ``ROTATION_MINUTES`` projected minutes, or a top-6 usage
    rank on that player's team in the afternoon run. ``notify`` is true only
    when that rerun has a +EV ticket to send. ``unlocked`` is that delta:
    a ``(game_id, market, selection)`` not already on the ledger, or the same
    selection whose EV rose by at least ``EV_JUMP``. Selection is the side,
    the line, and the subject. The book is not part of it. ``affected_games``
    is the matchup of each scratched player. ``notice`` names those players
    so Discord can title a late-scratch alert instead of reposting the slate.
    """

    target_date: date
    new_outs: tuple[int, ...]
    reran: bool
    recorded: int
    run: SlateRun | None = None
    notify: bool = False
    notice: str | None = None
    unlocked: tuple[BetRecommendation, ...] = ()
    affected_games: tuple[str, ...] = ()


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
    rotation: pl.DataFrame | None = None,
    now: datetime | None = None,
    allow_stale_clock: bool = False,
) -> PretipCheck:
    """Re-fetch injuries and rerun only when a rotation player is newly Out.

    The baseline is the afternoon snapshot written by the 3:30 PM run. A
    player who was already Out does not trigger a rerun, and a player id
    already handled by an earlier pre-tip check is skipped so the 6:35 PM
    pass does not post the same scratch twice. A new Out reruns only when the
    afternoon projection had that player at ``ROTATION_MINUTES`` or in the
    top ``ROTATION_USAGE_DEPTH`` of that player's team usage. Discord is told
    about a +EV ticket whose ``(game_id, market, selection)`` is not already
    stored for ``target_date``, or whose EV rose by at least ``EV_JUMP``.
    ``affected_games`` is only the matchup of each scratched player.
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
    rotation_frame = _rotation_table(store, target_date, baseline, rotation)
    names = _player_names(rotation_frame, current_frame)
    material = tuple(player_id for player_id in pending if player_id in _rotation_player_ids(rotation_frame))
    if not material:
        _mark_handled(target_date, injuries_root, pending)
        return PretipCheck(
            target_date=target_date,
            new_outs=(),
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
        now=now if now is not None else (None if allow_stale_clock else _utc_now()),
        ledger=ledger,
        allow_stale_clock=allow_stale_clock,
    )
    unlocked = _unlocked_bets(priced.slip, target_date, ledger)
    inserted: list = []
    if record:
        inserted = persist(
            priced.slip,
            priced.edge_book,
            placed_at=datetime.now(timezone.utc),
            root=ledger,
        )
    notify = bool(unlocked)
    _mark_handled(target_date, injuries_root, pending)
    return PretipCheck(
        target_date=target_date,
        new_outs=material,
        reran=True,
        recorded=len(inserted),
        run=priced,
        notify=notify,
        notice=_scratch_notice(material, names) if notify else None,
        unlocked=tuple(unlocked) if notify else (),
        affected_games=_affected_game_ids(priced, material, rotation_frame, current_frame) if notify else (),
    )


def _rotation_table(
    lake: ParquetLake,
    target_date: date,
    baseline: pl.DataFrame | None,
    override: pl.DataFrame | None,
) -> pl.DataFrame:
    """Afternoon minutes and usage. An explicit frame wins, then the lake priors.

    Priors are built from the afternoon injury list, so a player who is only
    Out on the later report is still in the rotation being judged. ``mpg`` is
    the projected minutes. ``usage`` is that player's share of the team.
    """
    if override is not None:
        return override
    return _rotation_from_priors(lake, target_date, baseline)


def _rotation_from_priors(
    lake: ParquetLake,
    target_date: date,
    baseline: pl.DataFrame | None,
) -> pl.DataFrame:
    games = scan_slate(lake, target_date).collect()
    if games.is_empty() or "home_team_id" not in games.columns or "away_team_id" not in games.columns:
        return pl.DataFrame()
    from src.simulation.priors import build_player_priors

    boxscores = scan_history(lake, "boxscores", target_date).collect()
    frames: list[pl.DataFrame] = []
    seen: set[tuple[int, int, str]] = set()
    for row in games.iter_rows(named=True):
        season = "" if row.get("season") is None else str(row["season"])
        teams = (int(row["home_team_id"]), int(row["away_team_id"]))
        key = (*teams, season)
        if key in seen:
            continue
        seen.add(key)
        built = build_player_priors(
            boxscores,
            season=season,
            target_date=target_date,
            team_ids=teams,
            injuries=baseline,
        )
        if not built.is_empty():
            frames.append(built)
    if not frames:
        return pl.DataFrame()
    return pl.concat(frames, how="vertical").unique(subset=["player_id"], keep="first")


def _rotation_player_ids(frame: pl.DataFrame) -> set[int]:
    """Players at the minute floor, or inside the top usage ranks on their team."""
    if frame.is_empty() or "player_id" not in frame.columns:
        return set()
    if "mpg" in frame.columns:
        minutes = pl.col("mpg").cast(pl.Float64, strict=False)
    elif "minutes" in frame.columns:
        minutes = pl.col("minutes").cast(pl.Float64, strict=False)
    else:
        minutes = pl.lit(None, dtype=pl.Float64)
    work = frame.with_columns(minutes.alias("_minutes"))
    ids: set[int] = set()
    for player_id, value in zip(
        work.get_column("player_id").to_list(),
        work.get_column("_minutes").to_list(),
        strict=True,
    ):
        if player_id is None or value is None:
            continue
        if float(value) + 1e-9 >= ROTATION_MINUTES:
            ids.add(int(player_id))
    if "usage" in work.columns and "team_id" in work.columns:
        ranked = work.with_columns(
            pl.col("usage")
            .cast(pl.Float64, strict=False)
            .rank(method="min", descending=True)
            .over("team_id")
            .alias("_rank")
        )
        for player_id, rank in zip(
            ranked.get_column("player_id").to_list(),
            ranked.get_column("_rank").to_list(),
            strict=True,
        ):
            if player_id is None or rank is None:
                continue
            if int(rank) <= ROTATION_USAGE_DEPTH:
                ids.add(int(player_id))
    return ids


def _player_names(*frames: pl.DataFrame | None) -> dict[int, str]:
    names: dict[int, str] = {}
    for frame in frames:
        if frame is None or frame.is_empty():
            continue
        if "player_id" not in frame.columns or "player_name" not in frame.columns:
            continue
        for player_id, name in zip(
            frame.get_column("player_id").to_list(),
            frame.get_column("player_name").to_list(),
            strict=True,
        ):
            if player_id is None or name is None:
                continue
            text = str(name).strip()
            if text and int(player_id) not in names:
                names[int(player_id)] = text
    return names


def _scratch_notice(player_ids: tuple[int, ...], names: dict[int, str]) -> str:
    labels = [names.get(player_id, f"Player {player_id}") for player_id in player_ids]
    if len(labels) == 1:
        return f"{labels[0]} OUT"
    return f"{', '.join(labels)} OUT"


def _unlocked_bets(slip: BetSlip, target_date: date, root: Path | None) -> list[BetRecommendation]:
    """+EV tickets that are a new selection, or the same selection up at least ``EV_JUMP``.

    Identity is ``(game_id, market, selection)``. Selection is the side, the
    line, and the subject. A second book on a selection the ledger already
    holds is not a new Discord bet unless its EV cleared the stored EV by
    ``EV_JUMP``.
    """
    existing = Ledger(root).records(target_date)
    unlocked: list[BetRecommendation] = []
    for bet in slip.bets:
        if bet.ev <= 0.0:
            continue
        stored = _stored_ev(bet, existing)
        if stored is None or bet.ev + 1e-9 >= stored + EV_JUMP:
            unlocked.append(bet)
    return unlocked


def _stored_ev(bet: BetRecommendation, rows: Sequence[BetRecord]) -> float | None:
    """Highest ledger EV for this selection, or None when the slate has not stored it."""
    matched = [row.ev for row in rows if _same_selection(bet, row)]
    if not matched:
        return None
    return max(matched)


def _same_selection(bet: BetRecommendation, row: BetRecord) -> bool:
    """Same game, market, and selection. The book is a price, not the selection."""
    if bet.game_id != row.game_id or bet.market != row.market or bet.side != row.side:
        return False
    if not _lines_match(bet.line, row.line):
        return False
    return _subject_key(bet.subject) == _subject_key(row.subject)


def _affected_game_ids(
    run: SlateRun,
    player_ids: tuple[int, ...],
    *frames: pl.DataFrame | None,
) -> tuple[str, ...]:
    """Matchups that include a scratched player's team or that player himself."""
    teams = _teams_for(player_ids, *frames)
    scratched = set(player_ids)
    found: set[str] = set()
    if run.slate is not None:
        for game_id, matchup in run.slate.games.items():
            if matchup.home_team_id in teams or matchup.away_team_id in teams:
                found.add(_normalize_game_id(matchup.game_id or game_id))
    if run.simulations is not None:
        for game_id, game in run.simulations.games.items():
            plays = any(
                player.player_id in scratched or player.team_id in teams for player in game.players
            )
            if plays:
                found.add(_normalize_game_id(game.game_id or game_id))
    return tuple(sorted(found))


def _teams_for(player_ids: tuple[int, ...], *frames: pl.DataFrame | None) -> set[int]:
    wanted = set(player_ids)
    teams: set[int] = set()
    for frame in frames:
        if frame is None or frame.is_empty():
            continue
        if "player_id" not in frame.columns or "team_id" not in frame.columns:
            continue
        for player_id, team_id in zip(
            frame.get_column("player_id").to_list(),
            frame.get_column("team_id").to_list(),
            strict=True,
        ):
            if player_id is None or team_id is None:
                continue
            if int(player_id) in wanted:
                teams.add(int(team_id))
    return teams


def _normalize_game_id(game_id: str) -> str:
    text = str(game_id).strip()
    if text.isdigit():
        return text.zfill(10)
    return text


def _lines_match(left: float | None, right: float | None) -> bool:
    if left is None or right is None:
        return left is None and right is None
    return abs(float(left) - float(right)) <= LINE_ATOL


def _subject_key(subject: str | None) -> str | None:
    if subject is None:
        return None
    cleaned = str(subject).strip().casefold()
    return cleaned or None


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


def close_slate(target_date: date, lake: ParquetLake) -> MatchupSlate:
    """Identity-only slate used to attach NBA game ids to a closing board.

    The close job does not need pace or injury features. It needs the teams
    on ``target_date`` so an Odds API event, which has no NBA ``game_id``,
    can be joined to the ticket that was recorded in the afternoon.
    """
    frame = scan_slate(lake, target_date).collect()
    games: dict[str, MatchupVector] = {}
    if not frame.is_empty():
        for row in frame.iter_rows(named=True):
            vector = MatchupVector(
                game_id=str(row["game_id"]),
                season=str(row["season"]),
                home_team_id=int(row["home_team_id"]),
                away_team_id=int(row["away_team_id"]),
            )
            games[vector.game_id] = vector
    return MatchupSlate(target_date=target_date, feature_cutoff=target_date, games=games)


def prepare_closing_pairs(snapshot: OddsSnapshot, slate: MatchupSlate) -> list[MarketPair]:
    """Normalize a closing board onto the slate's NBA game ids.

    A live Odds API payload has an event id and team names, not the
    10-digit ``game_id`` stored on the ledger. Without this map every open
    ticket is unmatched and the morning report prints Mean CLV as n/a.
    """
    return normalize(snapshot, game_ids=_event_game_ids(snapshot, slate))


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


def _utc_now() -> datetime:
    """Wall clock used by the pre-tip cutoff."""
    return datetime.now(timezone.utc)


def _snapshot(*, offline: bool, snapshot_path: Path | None):
    if offline or snapshot_path is not None:
        return load_snapshot(snapshot_path or DEFAULT_SNAPSHOT)
    with OddsClient() as client:
        return client.fetch_snapshot()
