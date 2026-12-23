"""Append-only date partitions for open, closed, and settled tickets.

A key is inserted once. Closing and grading only fill columns that are still
null, then rewrite that date's parquet file. The DuckDB ``ledger`` view reads
the hive partition ``date`` back as ``target_date``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timezone
from pathlib import Path

import duckdb
import polars as pl

from src.config import LEDGER_DIR
from src.markets.config import LINE_ATOL, SHARP_WEIGHTS
from src.markets.devig import DevigError, consensus, devig
from src.markets.schema import Aggregation, DevigMethod, Edge, EdgeBook, MarketKey, MarketPair, Side
from src.pipeline.grade import FinalScore, PlayerLine, closing_value, settle
from src.pipeline.schema import BetRecord, CloseReport, Grade, LedgerReport, TicketStatus
from src.sizing.schema import BetRecommendation, BetSlip
from src.storage import ParquetLake


class LedgerError(ValueError):
    """A slip cannot be recorded or a partition cannot be read."""


_FLOATS = (
    "line",
    "decimal_odds",
    "stake_amount",
    "stake_pct",
    "ev",
    "edge",
    "p_open_fair",
    "expected_profit",
    "bankroll",
    "p_win",
    "p_push",
    "p_loss",
    "p_close_fair",
    "clv_prob",
    "clv_ev",
    "sharp_move",
    "pnl",
    "actual",
)

_SCHEMA: dict[str, pl.DataType] = {
    "game_id": pl.String,
    "book": pl.String,
    "market": pl.String,
    "side": pl.String,
    "line": pl.Float64,
    "subject": pl.String,
    "decimal_odds": pl.Float64,
    "stake_amount": pl.Float64,
    "stake_pct": pl.Float64,
    "ev": pl.Float64,
    "edge": pl.Float64,
    "p_open_fair": pl.Float64,
    "expected_profit": pl.Float64,
    "bankroll": pl.Float64,
    "p_win": pl.Float64,
    "p_push": pl.Float64,
    "p_loss": pl.Float64,
    "placed_at": pl.Datetime(time_unit="us", time_zone="UTC"),
    "status": pl.String,
    "p_close_fair": pl.Float64,
    "clv_prob": pl.Float64,
    "clv_ev": pl.Float64,
    "sharp_move": pl.Float64,
    "close_method": pl.String,
    "close_aggregation": pl.String,
    "closed_at": pl.Datetime(time_unit="us", time_zone="UTC"),
    "result": pl.String,
    "pnl": pl.Float64,
    "actual": pl.Float64,
    "graded_at": pl.Datetime(time_unit="us", time_zone="UTC"),
    "is_delta": pl.Boolean,
}

_SQL_TYPES = {
    "game_id": "VARCHAR",
    "book": "VARCHAR",
    "market": "VARCHAR",
    "side": "VARCHAR",
    "line": "DOUBLE",
    "subject": "VARCHAR",
    "decimal_odds": "DOUBLE",
    "stake_amount": "DOUBLE",
    "stake_pct": "DOUBLE",
    "ev": "DOUBLE",
    "edge": "DOUBLE",
    "p_open_fair": "DOUBLE",
    "expected_profit": "DOUBLE",
    "bankroll": "DOUBLE",
    "p_win": "DOUBLE",
    "p_push": "DOUBLE",
    "p_loss": "DOUBLE",
    "placed_at": "TIMESTAMPTZ",
    "status": "VARCHAR",
    "p_close_fair": "DOUBLE",
    "clv_prob": "DOUBLE",
    "clv_ev": "DOUBLE",
    "sharp_move": "DOUBLE",
    "close_method": "VARCHAR",
    "close_aggregation": "VARCHAR",
    "closed_at": "TIMESTAMPTZ",
    "result": "VARCHAR",
    "pnl": "DOUBLE",
    "actual": "DOUBLE",
    "graded_at": "TIMESTAMPTZ",
    "is_delta": "BOOLEAN",
}


class Ledger:
    """One parquet file per slate date, plus an in-memory view over them."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = root or LEDGER_DIR

    def record_slip(
        self,
        slip: BetSlip,
        edge_book: EdgeBook,
        *,
        placed_at: datetime,
    ) -> list[BetRecord]:
        """Insert one open row per new ticket. An unmatched edge writes nothing.

        A later line tick on an already open ``(game_id, market, side, subject)``
        is stored as its own graded row and tagged ``is_delta``.
        """
        target = _require_date(slip, edge_book)
        _aware(placed_at)
        incoming = [_from_bet(slip, bet, _match_edge(bet, edge_book.edges), placed_at) for bet in slip.bets]
        existing = self.records(target)
        seen = list(existing)
        open_positions = {
            _position_key(prior)
            for prior in existing
            if prior.status in {TicketStatus.open, TicketStatus.closed} and prior.result is None
        }
        fresh: list[BetRecord] = []
        for row in incoming:
            if _already(row, seen):
                continue
            if _position_key(row) in open_positions:
                row = row.model_copy(update={"is_delta": True})
            fresh.append(row)
            seen.append(row)
            open_positions.add(_position_key(row))
        if fresh:
            self._write(target, seen)
        return fresh

    def stamp_closing(
        self,
        target_date: date,
        closing_pairs: Sequence[MarketPair],
        *,
        method: DevigMethod | str = "multiplicative",
        aggregation: Aggregation | str = "weighted",
        closed_at: datetime | None = None,
        as_of: datetime | None = None,
    ) -> CloseReport:
        """Stamp ``p_close_fair`` on rows that do not have one yet.

        ``as_of`` is the quote time. A pair whose ``commence_time`` is at or
        before that instant is in-game, not a close, and is left unmatched.
        A missing tip time stays eligible so a payload without one is not
        dropped. Omit ``as_of`` to keep every pair.
        """
        chosen = DevigMethod(method)
        combined = Aggregation(aggregation)
        stamped_at = closed_at or datetime.now(timezone.utc)
        _aware(stamped_at)
        if as_of is not None:
            _aware(as_of)
            closing_pairs = [pair for pair in closing_pairs if _quoted_before_tip(pair, as_of)]
        prices = _closing_prices(closing_pairs, chosen, combined)
        rows = self.records(target_date)
        stamped = 0
        already = 0
        unmatched = 0
        updated: list[BetRecord] = []
        changed = False
        for row in rows:
            if row.p_close_fair is not None:
                already += 1
                updated.append(row)
                continue
            fair = _fair_for(row, prices)
            if fair is None:
                unmatched += 1
                updated.append(row)
                continue
            updated.append(_with_close(row, fair, chosen, combined, stamped_at))
            stamped += 1
            changed = True
        if changed:
            self._write(target_date, updated)
        return CloseReport(
            target_date=target_date,
            stamped=stamped,
            already_stamped=already,
            unmatched=unmatched,
        )

    def grade_settled(
        self,
        target_date: date,
        lake: ParquetLake,
        *,
        teams: Mapping[str, tuple[str, str]] | None = None,
        graded_at: datetime | None = None,
    ) -> LedgerReport:
        """Fill ``pnl`` from the lake. A missing score stays unsettled."""
        graded_time = graded_at or datetime.now(timezone.utc)
        _aware(graded_time)
        scores = _final_scores(lake, target_date, teams)
        rows = self.records(target_date)
        updated: list[BetRecord] = []
        changed = False
        for row in rows:
            if row.result is not None:
                updated.append(row)
                continue
            score = scores.get(row.game_id)
            if score is None:
                updated.append(row)
                continue
            settlement = settle(
                market=row.market,
                side=row.side,
                line=row.line,
                subject=row.subject,
                score=score,
                stake_amount=row.stake_amount,
                decimal_odds=row.decimal_odds,
            )
            if settlement is None:
                updated.append(row)
                continue
            updated.append(
                row.model_copy(
                    update={
                        "status": TicketStatus.settled,
                        "result": settlement.result,
                        "pnl": settlement.pnl,
                        "actual": settlement.actual,
                        "graded_at": graded_time,
                    }
                )
            )
            changed = True
        if changed:
            self._write(target_date, updated)
        return summarize(updated, target_date)

    def records(self, target_date: date | None = None) -> list[BetRecord]:
        """Read one date, or every partition when ``target_date`` is omitted."""
        if target_date is not None:
            path = self._path(target_date)
            if not path.exists():
                return []
            return _read_partition(path, target_date)
        found: list[BetRecord] = []
        for path in sorted(self.root.glob("date=*/bets.parquet")):
            day = date.fromisoformat(path.parent.name.split("=", 1)[1])
            found.extend(_read_partition(path, day))
        return found

    def report(self, target_date: date | None = None) -> LedgerReport:
        """Summarize one date, or every stored ticket."""
        return summarize(self.records(target_date), target_date)

    def connect(self) -> duckdb.DuckDBPyConnection:
        """In-memory connection whose ``ledger`` view reads the parquet partitions."""
        connection = duckdb.connect()
        files = list(self.root.glob("date=*/bets.parquet"))
        if not files:
            columns = ", ".join(f"NULL::{sql_type} AS {name}" for name, sql_type in _SQL_TYPES.items())
            connection.execute(
                f"""
                CREATE VIEW ledger AS
                SELECT NULL::DATE AS target_date, {columns}
                WHERE FALSE
                """
            )
            return connection
        pattern = str(self.root / "**" / "*.parquet").replace("\\", "/")
        names = ", ".join(_ledger_columns(files))
        connection.execute(
            f"""
            CREATE VIEW ledger AS
            SELECT "date"::DATE AS target_date, {names}
            FROM read_parquet('{pattern}', hive_partitioning=true, union_by_name=true)
            """
        )
        return connection

    def _path(self, target_date: date) -> Path:
        return self.root / f"date={target_date.isoformat()}" / "bets.parquet"

    def _write(self, target_date: date, rows: Sequence[BetRecord]) -> None:
        path = self._path(target_date)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame = pl.DataFrame([_dump(row) for row in rows], schema=_SCHEMA)
        temporary = path.with_suffix(".parquet.tmp")
        frame.write_parquet(temporary)
        temporary.replace(path)


def record_slip(
    slip: BetSlip,
    edge_book: EdgeBook,
    *,
    placed_at: datetime,
    root: Path | None = None,
) -> list[BetRecord]:
    """Persist new tickets for ``slip``. See ``Ledger.record_slip``."""
    return Ledger(root).record_slip(slip, edge_book, placed_at=placed_at)


def stamp_closing(
    target_date: date,
    closing_pairs: Sequence[MarketPair],
    *,
    method: DevigMethod | str = "multiplicative",
    aggregation: Aggregation | str = "weighted",
    closed_at: datetime | None = None,
    as_of: datetime | None = None,
    root: Path | None = None,
) -> CloseReport:
    """Stamp closing sharp probabilities. See ``Ledger.stamp_closing``."""
    return Ledger(root).stamp_closing(
        target_date,
        closing_pairs,
        method=method,
        aggregation=aggregation,
        closed_at=closed_at,
        as_of=as_of,
    )


def grade_settled(
    target_date: date,
    lake: ParquetLake,
    *,
    teams: Mapping[str, tuple[str, str]] | None = None,
    graded_at: datetime | None = None,
    root: Path | None = None,
) -> LedgerReport:
    """Settle one date against the lake. See ``Ledger.grade_settled``."""
    return Ledger(root).grade_settled(target_date, lake, teams=teams, graded_at=graded_at)


def summarize(rows: Sequence[BetRecord], target_date: date | None) -> LedgerReport:
    """ROI on settled stake, and mean CLV on tickets that have a close.

    ``is_delta`` rows top up an earlier ticket. Their stake and pnl are summed,
    but they do not add to the ticket or W-L-P counts, and their CLV is folded
    into that ticket by stake.
    """
    graded = [row for row in rows if _graded(row)]
    staked = float(sum(row.stake_amount for row in graded))
    pnl = float(sum(row.pnl or 0.0 for row in graded))
    tickets = _tickets(rows)
    settled = [ticket[0] for ticket in tickets if _graded(ticket[0])]
    closed = [pair for ticket in tickets if (pair := _ticket_clv(ticket)) is not None]
    mean_clv = None if not closed else float(sum(pair[0] for pair in closed) / len(closed))
    mean_clv_ev = None if not closed else float(sum(pair[1] for pair in closed) / len(closed))
    wins = sum(row.result is Grade.win for row in settled)
    pushes = sum(row.result is Grade.push for row in settled)
    losses = sum(row.result is Grade.loss for row in settled)
    return LedgerReport(
        target_date=target_date,
        tickets=len(tickets),
        settled=len(settled),
        wins=wins,
        pushes=pushes,
        losses=losses,
        unsettled=len(tickets) - len(settled),
        staked=staked,
        pnl=pnl,
        roi=None if staked == 0.0 else pnl / staked,
        mean_clv=mean_clv,
        mean_clv_ev=mean_clv_ev,
    )


def _graded(row: BetRecord) -> bool:
    return row.result is not None and row.pnl is not None


def _tickets(rows: Sequence[BetRecord]) -> list[list[BetRecord]]:
    """Each original row, followed by the later ``is_delta`` rows that top it up."""
    tickets: list[list[BetRecord]] = []
    latest: dict[tuple[date, str, MarketKey, Side, str], list[BetRecord]] = {}
    for row in rows:
        key = (row.target_date, *_position_key(row))
        if row.is_delta and key in latest:
            latest[key].append(row)
            continue
        latest[key] = [row]
        tickets.append(latest[key])
    return tickets


def _ticket_clv(ticket: Sequence[BetRecord]) -> tuple[float, float] | None:
    """Stake-weighted ``(clv_prob, clv_ev)`` over the rows that have a close."""
    priced = [(row.stake_amount, pair) for row in ticket if (pair := _clv_pair(row)) is not None]
    if len(priced) < 2:
        return priced[0][1] if priced else None
    total = sum(stake for stake, _pair in priced)
    if total <= 0.0:
        return priced[0][1]
    return (
        sum(stake * pair[0] for stake, pair in priced) / total,
        sum(stake * pair[1] for stake, pair in priced) / total,
    )


def _require_date(slip: BetSlip, edge_book: EdgeBook) -> date:
    if slip.target_date is None or edge_book.target_date is None:
        raise LedgerError("target_date is required")
    if slip.target_date != edge_book.target_date:
        raise LedgerError("slip date must equal the edge book date")
    return slip.target_date


def _match_edge(bet: BetRecommendation, edges: Sequence[Edge]) -> Edge:
    found = [edge for edge in edges if _same_bet(bet, edge)]
    if not found:
        raise LedgerError(
            "no edge for "
            f"{bet.game_id} {bet.book} {bet.market.value} {bet.side.value} {bet.line} {bet.subject}"
        )
    return found[0]


def _from_bet(slip: BetSlip, bet: BetRecommendation, edge: Edge, placed_at: datetime) -> BetRecord:
    return BetRecord(
        target_date=slip.target_date,
        game_id=bet.game_id,
        book=bet.book,
        market=bet.market,
        side=bet.side,
        line=bet.line,
        subject=bet.subject,
        decimal_odds=bet.decimal_odds,
        stake_amount=bet.stake_amount,
        stake_pct=bet.stake_pct,
        ev=bet.ev,
        edge=bet.edge,
        p_open_fair=bet.p_fair,
        expected_profit=bet.expected_profit,
        bankroll=slip.bankroll,
        p_win=edge.p_win,
        p_push=edge.p_push,
        p_loss=edge.p_loss,
        placed_at=placed_at,
        status=TicketStatus.open,
        is_delta=False,
    )


def _position_key(row: BetRecord) -> tuple[str, MarketKey, Side, str]:
    return (row.game_id, row.market, row.side, _subject_key(row.subject) or "")


def _already(row: BetRecord, existing: Sequence[BetRecord]) -> bool:
    return any(_same_record(row, prior) for prior in existing)


def _same_bet(bet: BetRecommendation, edge: Edge) -> bool:
    return (
        bet.game_id == edge.game_id
        and bet.book.strip().casefold() == edge.book.strip().casefold()
        and bet.market is edge.market
        and bet.side is edge.side
        and _same_line(bet.line, edge.line)
        and _subject_key(bet.subject) == _subject_key(edge.subject)
    )


def _same_record(left: BetRecord, right: BetRecord) -> bool:
    return (
        left.target_date == right.target_date
        and left.game_id == right.game_id
        and left.book.strip().casefold() == right.book.strip().casefold()
        and left.market is right.market
        and left.side is right.side
        and _same_line(left.line, right.line)
        and _subject_key(left.subject) == _subject_key(right.subject)
    )


def _same_line(left: float | None, right: float | None) -> bool:
    if left is None or right is None:
        return left is None and right is None
    return abs(left - right) <= LINE_ATOL


def _subject_key(subject: str | None) -> str | None:
    if subject is None:
        return None
    cleaned = subject.strip().casefold()
    return cleaned or None


def _closing_prices(
    pairs: Sequence[MarketPair],
    method: DevigMethod,
    aggregation: Aggregation,
) -> list[tuple[tuple[str, MarketKey, float | None, str | None], list[float]]]:
    grouped: dict[tuple[str, MarketKey, float | None, str | None], list[MarketPair]] = {}
    for pair in pairs:
        if pair.game_id is None:
            continue
        grouped.setdefault(_pair_key(pair), []).append(pair)
    priced: list[tuple[tuple[str, MarketKey, float | None, str | None], list[float]]] = []
    for key, bucket in grouped.items():
        fair_books = []
        seen: set[str] = set()
        for pair in bucket:
            if pair.book in seen:
                continue
            seen.add(pair.book)
            try:
                fair_books.append(devig([outcome.p_raw for outcome in pair.outcomes], method, book=pair.book))
            except DevigError:
                continue
        if not fair_books:
            continue
        try:
            fair = consensus(fair_books, aggregation=aggregation, weights=SHARP_WEIGHTS)
        except DevigError:
            continue
        priced.append((key, list(fair.p_fair)))
    return priced


def _pair_key(pair: MarketPair) -> tuple[str, MarketKey, float | None, str | None]:
    return (pair.game_id or "", pair.market, pair.line, _subject_key(pair.subject))


def _quoted_before_tip(pair: MarketPair, as_of: datetime) -> bool:
    """True when the quote was taken strictly before tip.

    A pair with no ``commence_time`` stays eligible. Dropping it would turn a
    usable close into a null CLV.
    """
    commence = pair.commence_time
    if commence is None:
        return True
    if commence.tzinfo is None or commence.utcoffset() is None:
        commence = commence.replace(tzinfo=timezone.utc)
    return as_of < commence


def _clv_pair(row: BetRecord) -> tuple[float, float] | None:
    """Finite ``(clv_prob, clv_ev)``. A close with a null CLV column is recomputed."""
    if (
        row.clv_prob is not None
        and row.clv_ev is not None
        and math.isfinite(row.clv_prob)
        and math.isfinite(row.clv_ev)
    ):
        return float(row.clv_prob), float(row.clv_ev)
    if row.p_close_fair is None or not math.isfinite(row.p_close_fair):
        return None
    if not math.isfinite(row.decimal_odds) or row.decimal_odds <= 1.0:
        return None
    clv_prob, clv_ev, _sharp = closing_value(row.p_close_fair, row.p_open_fair, row.decimal_odds)
    if not math.isfinite(clv_prob) or not math.isfinite(clv_ev):
        return None
    return clv_prob, clv_ev


def _fair_for(
    row: BetRecord,
    prices: Sequence[tuple[tuple[str, MarketKey, float | None, str | None], list[float]]],
) -> float | None:
    home_line = row.line
    if row.market is MarketKey.spreads:
        if row.line is None:
            return None
        home_line = row.line if row.side is Side.home else -row.line
    subject = _subject_key(row.subject)
    index = 0 if row.side in {Side.home, Side.over} else 1
    for (game_id, market, line, pair_subject), fair in prices:
        if not _same_game(game_id, row.game_id) or market is not row.market or pair_subject != subject:
            continue
        if not _same_line(line, home_line):
            continue
        if index >= len(fair) or not math.isfinite(fair[index]):
            return None
        return float(fair[index])
    return None


def _same_game(left: str, right: str) -> bool:
    """Numeric game ids match after the 10-digit pad. Other ids match exactly."""
    a = left.strip()
    b = right.strip()
    if a.isdigit() and b.isdigit():
        return a.zfill(10) == b.zfill(10)
    return a == b


def _with_close(
    row: BetRecord,
    p_close_fair: float,
    method: DevigMethod,
    aggregation: Aggregation,
    closed_at: datetime,
) -> BetRecord:
    clv_prob, clv_ev, sharp_move = closing_value(p_close_fair, row.p_open_fair, row.decimal_odds)
    status = TicketStatus.settled if row.status is TicketStatus.settled else TicketStatus.closed
    return row.model_copy(
        update={
            "status": status,
            "p_close_fair": p_close_fair,
            "clv_prob": clv_prob,
            "clv_ev": clv_ev,
            "sharp_move": sharp_move,
            "close_method": method,
            "close_aggregation": aggregation,
            "closed_at": closed_at,
        }
    )


def _final_scores(
    lake: ParquetLake,
    target_date: date,
    teams: Mapping[str, tuple[str, str]] | None,
) -> dict[str, FinalScore]:
    games = _entity(lake, "games", target_date)
    boxes = _entity(lake, "boxscores", target_date)
    by_game: dict[str, list[dict[str, object]]] = {}
    if boxes is not None:
        for box in boxes.iter_rows(named=True):
            by_game.setdefault(_game_id(str(box["game_id"])), []).append(box)
    names = {_game_id(game_id): pair for game_id, pair in (teams or {}).items()}
    scores: dict[str, FinalScore] = {}
    if games is None:
        return scores
    for game in games.iter_rows(named=True):
        if game.get("home_score") is None or game.get("away_score") is None:
            continue
        game_id = _game_id(str(game["game_id"]))
        pair = names.get(game_id)
        players, ambiguous = _players(by_game.get(game_id, []))
        scores[game_id] = FinalScore(
            home_score=int(game["home_score"]),
            away_score=int(game["away_score"]),
            home_labels=_labels(game.get("home_team_tricode"), pair[0] if pair else None),
            away_labels=_labels(game.get("away_team_tricode"), pair[1] if pair else None),
            players=players,
            ambiguous_players=ambiguous,
        )
    return scores


def _players(boxes: Sequence[dict[str, object]]) -> tuple[dict[str, PlayerLine], frozenset[str]]:
    counted: dict[str, PlayerLine] = {}
    ambiguous: set[str] = set()
    for box in boxes:
        key = _subject_key(None if box.get("player_name") is None else str(box["player_name"]))
        if key is None:
            continue
        if key in counted or key in ambiguous:
            counted.pop(key, None)
            ambiguous.add(key)
            continue
        counted[key] = PlayerLine(
            points=float(box.get("points") or 0),
            rebounds=float(box.get("rebounds") or 0),
            assists=float(box.get("assists") or 0),
            fg3m=float(box.get("fg3m") or 0),
        )
    return counted, frozenset(ambiguous)


def _labels(tricode: object, full_name: str | None) -> frozenset[str]:
    labels: set[str] = set()
    for value in (tricode, full_name):
        key = _subject_key(None if value is None else str(value))
        if key is not None:
            labels.add(key)
    return frozenset(labels)


def _entity(lake: ParquetLake, entity: str, target_date: date) -> pl.DataFrame | None:
    """One date from a hive entity.

    Partitions written before ``is_cup_game`` existed omit that column. The
    canonical file schema inserts it as null, and any column that only a later
    partition carries is ignored, so the scan does not raise ``SchemaError``.
    """
    paths = [str(path) for path in lake.glob(entity)]
    if not paths:
        return None
    from src.features.io import _FILE_SCHEMA, _HIVE_SCHEMA

    schema = _FILE_SCHEMA.get(entity)
    frame = (
        pl.scan_parquet(
            paths,
            schema=schema,
            hive_partitioning=True,
            hive_schema=_HIVE_SCHEMA if schema is not None else None,
            missing_columns="insert",
            extra_columns="ignore",
            cache=False,
            glob=False,
        )
        .filter(pl.col("game_date") == target_date)
        .collect()
    )
    if frame.is_empty():
        return None
    return frame


def _dump(row: BetRecord) -> dict[str, object]:
    return {
        "game_id": row.game_id,
        "book": row.book,
        "market": row.market.value,
        "side": row.side.value,
        "line": row.line,
        "subject": row.subject,
        "decimal_odds": row.decimal_odds,
        "stake_amount": row.stake_amount,
        "stake_pct": row.stake_pct,
        "ev": row.ev,
        "edge": row.edge,
        "p_open_fair": row.p_open_fair,
        "expected_profit": row.expected_profit,
        "bankroll": row.bankroll,
        "p_win": row.p_win,
        "p_push": row.p_push,
        "p_loss": row.p_loss,
        "placed_at": row.placed_at,
        "status": row.status.value,
        "p_close_fair": row.p_close_fair,
        "clv_prob": row.clv_prob,
        "clv_ev": row.clv_ev,
        "sharp_move": row.sharp_move,
        "close_method": None if row.close_method is None else row.close_method.value,
        "close_aggregation": None if row.close_aggregation is None else row.close_aggregation.value,
        "closed_at": row.closed_at,
        "result": None if row.result is None else row.result.value,
        "pnl": row.pnl,
        "actual": row.actual,
        "graded_at": row.graded_at,
        "is_delta": row.is_delta,
    }


def _ledger_columns(files: Sequence[Path]) -> list[str]:
    """Select stored columns. ``is_delta`` is false on partitions written before it."""
    present: set[str] = set()
    for path in files:
        present.update(pl.read_parquet_schema(path))
    selected: list[str] = []
    for name, sql_type in _SQL_TYPES.items():
        if name == "is_delta":
            # union_by_name leaves older partitions NULL once any file has it.
            selected.append("COALESCE(is_delta, FALSE) AS is_delta" if name in present else "FALSE AS is_delta")
        elif name in present:
            selected.append(name)
        else:
            selected.append(f"NULL::{sql_type} AS {name}")
    return selected


def _read_partition(path: Path, target_date: date) -> list[BetRecord]:
    frame = pl.read_parquet(path)
    return [_record(row, target_date) for row in frame.iter_rows(named=True)]


def _record(row: dict[str, object], target_date: date) -> BetRecord:
    payload: dict[str, object] = {"target_date": target_date}
    for name in _SCHEMA:
        value = row.get(name)
        if name in _FLOATS:
            value = _float_or_none(value)
        elif name in {"placed_at", "closed_at", "graded_at"}:
            value = _timestamp(value)
        elif name == "is_delta":
            value = False if value is None else bool(value)
        elif value is not None and name in {"subject", "close_method", "close_aggregation", "result"}:
            value = str(value)
        payload[name] = value
    return BetRecord.model_validate(payload)


def _float_or_none(value: object) -> float | None:
    if value is None:
        return None
    number = float(value)  # type: ignore[arg-type]
    if not math.isfinite(number):
        return None
    return number


def _timestamp(value: object) -> datetime | None:
    if value is None:
        return None
    if not isinstance(value, datetime):
        raise LedgerError("ledger timestamp must be a datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=timezone.utc)
    return value


def _game_id(value: str) -> str:
    cleaned = value.strip()
    if not cleaned.isdigit():
        raise LedgerError("game_id must be numeric")
    return cleaned.zfill(10)


def _aware(value: datetime) -> None:
    if value.tzinfo is None or value.utcoffset() is None:
        raise LedgerError("timestamp must be timezone-aware")
