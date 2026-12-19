"""Offline slate, idempotent tickets, closing-line value, and settled pnl."""

from __future__ import annotations

import json
import socket
from datetime import date, datetime, timezone
from pathlib import Path

import httpx
import pytest

from src.features.schema import MatchupSlate, MatchupVector
from src.markets import (
    ONTARIO_BOOKS,
    DevigMethod,
    MarketKey,
    Side,
    american_to_decimal,
    consensus,
    devig,
    expected_value,
    load_snapshot,
    model_edge,
    normalize,
)
from src.markets.schema import Edge, EdgeBook, ProbabilitySource
from src.pipeline import (
    FinalScore,
    Grade,
    Ledger,
    TicketStatus,
    grade_settled,
    record_slip,
    run_slate,
    settle,
    stamp_closing,
)
from src.pipeline.cli import main
from src.pipeline.grade import PlayerLine
from src.pipeline.runner import DEFAULT_SNAPSHOT
from src.schemas.boxscore import PlayerBoxScore
from src.schemas.game import GameMeta
from src.sizing import Exposure, GameExposure, SizingConfig, size_book
from src.sizing.schema import BetRecommendation, BetSlip
from src.storage import ParquetLake

FIXTURE = DEFAULT_SNAPSHOT
GAME_ID = "0022400123"
TIP = date(2024, 11, 20)
PLACED = datetime(2024, 11, 20, 16, 0, tzinfo=timezone.utc)
BANKROLL = 10_000.0


def test_grade_identities_cover_win_push_and_loss() -> None:
    # Home 110, away 110. The integer total pushes. A half-point total does not.
    tied = _score(110, 110)
    decimal = american_to_decimal(-110)
    pushed = settle(
        market=MarketKey.totals,
        side=Side.over,
        line=220.0,
        subject=None,
        score=tied,
        stake_amount=100.0,
        decimal_odds=decimal,
    )
    assert pushed is not None
    assert pushed.result is Grade.push
    assert pushed.actual == 220.0
    assert pushed.pnl == 0.0

    covered = settle(
        market=MarketKey.totals,
        side=Side.over,
        line=219.5,
        subject=None,
        score=tied,
        stake_amount=100.0,
        decimal_odds=decimal,
    )
    assert covered is not None
    assert covered.result is Grade.win
    assert covered.pnl == pytest.approx(100.0 * (decimal - 1.0))

    lost = settle(
        market=MarketKey.h2h,
        side=Side.away,
        line=None,
        subject=None,
        score=_score(120, 110),
        stake_amount=50.0,
        decimal_odds=decimal,
    )
    assert lost is not None
    assert lost.result is Grade.loss
    assert lost.pnl == pytest.approx(-50.0)

    spread = settle(
        market=MarketKey.spreads,
        side=Side.home,
        line=-6.0,
        subject=None,
        score=_score(116, 110),
        stake_amount=25.0,
        decimal_odds=decimal,
    )
    assert spread is not None
    assert spread.result is Grade.push
    assert spread.actual == 6.0

    team = settle(
        market=MarketKey.team_totals,
        side=Side.over,
        line=119.5,
        subject="BOS",
        score=_score(120, 110),
        stake_amount=10.0,
        decimal_odds=decimal,
    )
    assert team is not None
    assert team.result is Grade.win
    assert team.actual == 120.0

    named = settle(
        market=MarketKey.team_totals,
        side=Side.under,
        line=119.5,
        subject="Boston Celtics",
        score=_score(120, 110, home_name="Boston Celtics", away_name="Philadelphia 76ers"),
        stake_amount=10.0,
        decimal_odds=decimal,
    )
    assert named is not None
    assert named.result is Grade.loss

    missing = settle(
        market=MarketKey.player_points,
        side=Side.over,
        line=27.5,
        subject="Jayson Tatum",
        score=_score(120, 110),
        stake_amount=10.0,
        decimal_odds=decimal,
    )
    assert missing is None


def test_offline_slate_records_clv_and_settles_without_a_socket(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    opened: list[object] = []

    def _refuse(*args: object, **kwargs: object) -> None:
        opened.append(args)
        raise AssertionError("slate acceptance must not open a socket")

    monkeypatch.setattr(httpx, "Client", _refuse)
    monkeypatch.setattr(httpx, "request", _refuse)
    monkeypatch.setattr(socket, "create_connection", _refuse)

    lake = ParquetLake(root=tmp_path / "parquet")
    ledger_root = tmp_path / "ledger"
    slate = MatchupSlate(
        target_date=TIP,
        feature_cutoff=TIP,
        games={
            GAME_ID: MatchupVector(
                game_id=GAME_ID,
                season="2024-25",
                home_team_id=1610612738,
                away_team_id=1610612755,
            )
        },
    )
    priced = run_slate(
        TIP,
        BANKROLL,
        lake=lake,
        offline=True,
        slate=slate,
        n_sims=2_000,
        seed=0,
        allow_stale_clock=True,
    )
    assert priced.slip.bets
    assert all(bet.ev < 0.15 for bet in priced.slip.bets)
    assert {bet.book for bet in priced.slip.bets} <= set(ONTARIO_BOOKS)
    assert priced.slip.model_dump() == size_book(priced.edge_book, bankroll=BANKROLL).model_dump()
    for bet in priced.slip.bets:
        assert bet.stake_amount == pytest.approx(bet.stake_pct * BANKROLL)
        assert bet.expected_profit == pytest.approx(bet.stake_amount * bet.ev)

    first = record_slip(priced.slip, priced.edge_book, placed_at=PLACED, root=ledger_root)
    second = record_slip(priced.slip, priced.edge_book, placed_at=PLACED, root=ledger_root)
    assert first
    assert second == []
    assert len(Ledger(ledger_root).records(TIP)) == len(first)

    closing = _shifted_snapshot(tmp_path / "close.json")
    stamped = stamp_closing(TIP, normalize(load_snapshot(closing)), closed_at=PLACED, root=ledger_root)
    assert stamped.stamped == len(first)
    assert stamped.unmatched == 0
    again = stamp_closing(TIP, normalize(load_snapshot(closing)), closed_at=PLACED, root=ledger_root)
    assert again.stamped == 0
    assert again.already_stamped == stamped.stamped

    closed_rows = Ledger(ledger_root).records(TIP)
    known = next(row for row in closed_rows if row.market is MarketKey.totals)
    fair = _closing_fair(normalize(load_snapshot(closing)), known)
    assert known.p_close_fair == pytest.approx(fair)
    assert known.clv_prob == pytest.approx(known.p_close_fair - 1.0 / known.decimal_odds)
    assert known.clv_ev == pytest.approx(known.p_close_fair * known.decimal_odds - 1.0)
    assert known.sharp_move == pytest.approx(known.p_close_fair - known.p_open_fair)
    assert known.status is TicketStatus.closed

    extra_slip, extra_book = _probe_slip()
    probe = record_slip(extra_slip, extra_book, placed_at=PLACED, root=ledger_root)
    assert len(probe) == 5

    lake.write_games(
        [
            GameMeta(
                game_id=GAME_ID,
                season="2024-25",
                game_date=TIP,
                home_team_id=1610612738,
                away_team_id=1610612755,
                home_team_tricode="BOS",
                away_team_tricode="PHI",
                home_score=120,
                away_score=110,
            )
        ]
    )
    lake.write_boxscores(
        [
            PlayerBoxScore(
                game_id=GAME_ID,
                season="2024-25",
                game_date=TIP,
                team_id=1610612755,
                player_id=203954,
                player_name="Joel Embiid",
                points=30,
                rebounds=11,
                assists=4,
                fg3m=1,
            )
        ]
    )
    report = grade_settled(TIP, lake, graded_at=PLACED, root=ledger_root)
    repeat = grade_settled(TIP, lake, graded_at=PLACED, root=ledger_root)
    assert repeat.model_dump() == report.model_dump()
    assert report.wins >= 1
    assert report.losses >= 1
    assert report.unsettled >= 1
    assert report.roi == pytest.approx(report.pnl / report.staked)
    assert report.mean_clv is not None

    rows = Ledger(ledger_root).records(TIP)
    home = next(row for row in rows if row.book == "betmgm" and row.market is MarketKey.h2h and row.side is Side.home)
    away = next(row for row in rows if row.book == "betmgm" and row.market is MarketKey.h2h and row.side is Side.away)
    player = next(row for row in rows if row.market is MarketKey.player_points)
    tricode = next(row for row in rows if row.subject == "BOS")
    full_name = next(row for row in rows if row.subject == "Boston Celtics")
    assert home.result is Grade.win
    assert home.actual == 10.0
    assert home.pnl == pytest.approx(home.stake_amount * (home.decimal_odds - 1.0))
    assert away.result is Grade.loss
    assert away.pnl == pytest.approx(-away.stake_amount)
    assert tricode.result is Grade.win
    assert tricode.actual == 120.0
    assert player.result is None
    assert player.status is TicketStatus.open
    assert full_name.result is None

    named = grade_settled(
        TIP,
        lake,
        teams={GAME_ID: ("Boston Celtics", "Philadelphia 76ers")},
        graded_at=PLACED,
        root=ledger_root,
    )
    full_name = next(row for row in Ledger(ledger_root).records(TIP) if row.subject == "Boston Celtics")
    assert full_name.result is Grade.loss
    assert full_name.pnl == pytest.approx(-full_name.stake_amount)
    assert named.roi == pytest.approx(named.pnl / named.staked)
    rows = Ledger(ledger_root).records(TIP)
    for row in rows:
        if row.result is Grade.win:
            assert row.pnl == pytest.approx(row.stake_amount * (row.decimal_odds - 1.0))
        elif row.result is Grade.loss:
            assert row.pnl == pytest.approx(-row.stake_amount)
        elif row.result is Grade.push:
            assert row.pnl == 0.0

    connection = Ledger(ledger_root).connect()
    try:
        count = connection.execute("SELECT COUNT(*) FROM ledger").fetchone()
        stored = connection.execute(
            "SELECT clv_prob, p_close_fair, decimal_odds FROM ledger WHERE game_id = ? AND market = 'totals'",
            [GAME_ID],
        ).fetchone()
    finally:
        connection.close()
    assert count is not None and count[0] == len(rows)
    assert stored is not None
    assert stored[0] == pytest.approx(stored[1] - 1.0 / stored[2])

    assert main(
        ["close", "--date", TIP.isoformat(), "--snapshot", str(closing), "--ledger", str(ledger_root)]
    ) == 0
    assert main(
        [
            "grade",
            "--date",
            TIP.isoformat(),
            "--lake",
            str(lake.root),
            "--ledger",
            str(ledger_root),
        ]
    ) == 0
    assert main(["report", "--date", TIP.isoformat(), "--ledger", str(ledger_root)]) == 0
    printed = capsys.readouterr().out
    assert "already_stamped" in printed
    assert "mean_clv" in printed

    empty = tmp_path / "empty-lake"
    code = main(
        [
            "run",
            "--date",
            TIP.isoformat(),
            "--bankroll",
            "10000",
            "--offline",
            "--allow-stale-clock",
            "--n-sims",
            "32",
            "--lake",
            str(empty),
            "--ledger",
            str(tmp_path / "empty-ledger"),
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert "bets=0" in captured.out
    assert opened == []


def _score(
    home: int,
    away: int,
    *,
    home_name: str | None = None,
    away_name: str | None = None,
) -> FinalScore:
    home_labels = {"bos"}
    away_labels = {"phi"}
    if home_name is not None:
        home_labels.add(home_name.casefold())
    if away_name is not None:
        away_labels.add(away_name.casefold())
    return FinalScore(
        home_score=home,
        away_score=away,
        home_labels=frozenset(home_labels),
        away_labels=frozenset(away_labels),
        players={"joel embiid": PlayerLine(points=30, rebounds=11, assists=4, fg3m=1)},
        ambiguous_players=frozenset(),
    )


def _shifted_snapshot(path: Path) -> Path:
    payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
    for event in payload:
        for book in event["bookmakers"]:
            if book["key"] != "pinnacle":
                continue
            for market in book["markets"]:
                for outcome in market["outcomes"]:
                    outcome["price"] = -150 if outcome["price"] < 0 else 130
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _closing_fair(pairs: list, row) -> float:
    home_line = row.line
    if row.market is MarketKey.spreads:
        home_line = row.line if row.side is Side.home else -row.line
    subject = None if row.subject is None else row.subject.casefold()
    books = []
    seen: set[str] = set()
    for pair in pairs:
        pair_subject = None if pair.subject is None else pair.subject.casefold()
        if pair.game_id != row.game_id or pair.market is not row.market or pair_subject != subject:
            continue
        if home_line is None:
            if pair.line is not None:
                continue
        elif pair.line is None or abs(pair.line - home_line) > 1e-6:
            continue
        if pair.book in seen:
            continue
        seen.add(pair.book)
        books.append(devig([outcome.p_raw for outcome in pair.outcomes], book=pair.book))
    fair = consensus(books)
    index = 0 if row.side in {Side.home, Side.over} else 1
    return fair.p_fair[index]


def _probe_slip() -> tuple[BetSlip, EdgeBook]:
    edges = [
        _edge(MarketKey.h2h, Side.home, None, None),
        _edge(MarketKey.h2h, Side.away, None, None),
        _edge(MarketKey.player_points, Side.over, 27.5, "Jayson Tatum"),
        _edge(MarketKey.team_totals, Side.over, 119.5, "BOS"),
        _edge(MarketKey.team_totals, Side.under, 119.5, "Boston Celtics"),
    ]
    bets = [_recommendation(edge) for edge in edges]
    config = SizingConfig(bankroll=BANKROLL)
    slip = BetSlip(
        target_date=TIP,
        bankroll=BANKROLL,
        config=config,
        bets=bets,
        slate_stake_pct=sum(bet.stake_pct for bet in bets),
        slate_stake_amount=sum(bet.stake_amount for bet in bets),
        expected_profit=sum(bet.expected_profit for bet in bets),
        games=[
            GameExposure(
                game_id=GAME_ID,
                stake_pct=sum(bet.stake_pct for bet in bets),
                n_bets=len(bets),
                exposure=Exposure.independent,
            )
        ],
    )
    book = EdgeBook(target_date=TIP, edges=edges, threshold=0.0, method=DevigMethod.multiplicative)
    return slip, book


def _edge(market: MarketKey, side: Side, line: float | None, subject: str | None) -> Edge:
    decimal = american_to_decimal(-110)
    p_win, p_push, p_loss = 0.55, 0.0, 0.45
    p_fair = 0.50
    ev = expected_value(p_win, p_loss, decimal)
    edge = model_edge(p_win, p_push, p_fair)
    assert edge is not None
    return Edge(
        game_id=GAME_ID,
        book="betmgm",
        market=market,
        side=side,
        line=line,
        subject=subject,
        decimal_odds=decimal,
        p_raw=1.0 / decimal,
        p_fair=p_fair,
        p_win=p_win,
        p_push=p_push,
        p_loss=p_loss,
        ev=ev,
        edge=edge,
        method=DevigMethod.multiplicative,
        source=ProbabilitySource.quantiles,
    )


def _recommendation(edge: Edge) -> BetRecommendation:
    stake_pct = 0.01
    amount = stake_pct * BANKROLL
    return BetRecommendation(
        game_id=edge.game_id,
        book=edge.book,
        market=edge.market,
        side=edge.side,
        line=edge.line,
        subject=edge.subject,
        decimal_odds=edge.decimal_odds,
        stake_pct=stake_pct,
        stake_amount=amount,
        kelly_full=0.055,
        kelly_fractional=0.01375,
        kelly_sharp=0.01,
        expected_profit=amount * edge.ev,
        ev=edge.ev,
        edge=edge.edge,
        p_fair=edge.p_fair,
        correlation_scale=1.0,
    )
