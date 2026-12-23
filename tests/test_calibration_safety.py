"""HCA calibration, away-dog filters, pre-tip cutoff, and open-exposure caps."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import httpx
import polars as pl
import pytest

from src.features.schema import ContextBlock, MatchupSlate, MatchupVector, PaceBlock
from src.markets.config import (
    AWAY_H2H_MAX_DECIMAL_ODDS,
    AWAY_H2H_MIN_EDGE,
    MIN_EDGE,
    MIN_EV,
    PRETIP_BUFFER_MINUTES,
)
from src.markets.ev import filter_edges
from src.markets.odds import american_to_decimal, implied_from_american
from src.markets.schema import BookOutcome, MarketKey, MarketPair, Side
from src.pipeline.discord import post_picks, post_slip
from src.pipeline.exposure import apply_open_exposure
from src.pipeline.ledger import Ledger, record_slip
from src.pipeline.ledger import summarize as summarize_ledger
from src.pipeline.runner import run_slate
from src.pipeline.schema import Grade, TicketStatus
from src.simulation.engine import run_game, summarize
from src.simulation.parameters import ensure_home_court, prepare_game
from src.simulation.priors import home_court_points
from src.simulation.schema import (
    GameSimulation,
    MarginDistribution,
    QuantileSet,
    TeamTotalDistribution,
    TotalDistribution,
)
from src.sizing import size_book
from src.sizing.config import MAX_SIDE_PCT
from src.sizing.schema import BetSlip, SizingConfig
from src.storage import ParquetLake
from tests.sizing_support import make_book, make_edge

HOME = 1610612738
AWAY = 1610612755
GAME_ID = "0022400123"
TIP = date(2024, 11, 20)
COMMENCE = datetime(2024, 11, 20, 0, 30, tzinfo=timezone.utc)
BANKROLL = 10_000.0
_GRID = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]


def test_hca_increase_preserves_totals_and_shifts_win_probability() -> None:
    assert home_court_points() == pytest.approx(3.0)
    filled = ensure_home_court(_matchup())
    assert filled.context.hca_pts_per_100 == pytest.approx(3.0)

    previous = prepare_game(
        _matchup(pace=PaceBlock(expected_pace=100.0), context=ContextBlock(hca_pts_per_100=2.0))
    )
    raised = prepare_game(
        _matchup(pace=PaceBlock(expected_pace=100.0), context=ContextBlock(hca_pts_per_100=3.0))
    )
    assert previous.home.ortg + previous.away.ortg == pytest.approx(raised.home.ortg + raised.away.ortg)
    assert raised.home.ortg - raised.away.ortg == pytest.approx(
        (previous.home.ortg - previous.away.ortg) + 1.0
    )

    before = summarize(run_game(previous, n_sims=4_000, seed=0))
    after = summarize(run_game(raised, n_sims=4_000, seed=0))
    assert after.total.mean == pytest.approx(before.total.mean, abs=0.75)
    assert after.margin.home_win_prob > before.margin.home_win_prob
    assert after.margin.mean > before.margin.mean


def test_away_underdog_filter_keeps_home_longshots_and_totals() -> None:
    away_dog = filter_edges(
        _priced_game(home_win=0.58, away_win=0.42, total_mean=221.0),
        [_h2h(-350, 290)],
        market_blend=0.0,
    )
    assert all(edge.side is not Side.away for edge in away_dog.edges)
    assert american_to_decimal(290) > AWAY_H2H_MAX_DECIMAL_ODDS

    home_dog = filter_edges(
        _priced_game(home_win=0.42, away_win=0.58, total_mean=221.0),
        [_h2h(290, -350)],
        market_blend=0.0,
    )
    home = next(edge for edge in home_dog.edges if edge.side is Side.home)
    assert home.decimal_odds == pytest.approx(american_to_decimal(290))
    assert home.decimal_odds > AWAY_H2H_MAX_DECIMAL_ODDS
    assert home.ev > 0.0

    totals = filter_edges(
        _priced_game(home_win=0.55, away_win=0.45, total_mean=224.0, over_prob=0.62),
        [_total_pair(220.5, over=290, under=-350)],
        market_blend=0.0,
    )
    over = next(edge for edge in totals.edges if edge.market is MarketKey.totals and edge.side is Side.over)
    assert over.decimal_odds == pytest.approx(american_to_decimal(290))
    assert over.ev > 0.0

    ungated_away = filter_edges(
        _priced_game(home_win=0.57, away_win=0.43, total_mean=220.0),
        [_h2h(-150, 140)],
        market_blend=0.0,
        threshold=0.0,
        min_edge=0.0,
        away_h2h_min_edge=0.0,
    )
    away = next(edge for edge in ungated_away.edges if edge.market is MarketKey.h2h and edge.side is Side.away)
    assert away.ev > 0.0
    assert away.edge < AWAY_H2H_MIN_EDGE
    assert away.decimal_odds <= AWAY_H2H_MAX_DECIMAL_ODDS

    low_edge_away = filter_edges(
        _priced_game(home_win=0.57, away_win=0.43, total_mean=220.0),
        [_h2h(-150, 140)],
        market_blend=0.0,
        threshold=0.0,
        min_edge=0.0,
    )
    assert all(not (edge.market is MarketKey.h2h and edge.side is Side.away) for edge in low_edge_away.edges)
    assert AWAY_H2H_MIN_EDGE == pytest.approx(0.045)


def test_pretip_cutoff_blocks_games_already_underway() -> None:
    simulation = _priced_game(home_win=0.62, away_win=0.38, total_mean=220.0)
    pair = _h2h(-110, -110).model_copy(update={"commence_time": COMMENCE})
    late = COMMENCE - timedelta(minutes=PRETIP_BUFFER_MINUTES) + timedelta(seconds=1)
    tipped = COMMENCE + timedelta(minutes=8)
    early = COMMENCE - timedelta(minutes=15)

    blocked_late = filter_edges(simulation, [pair], market_blend=0.0, now=late)
    blocked_live = filter_edges(simulation, [pair], market_blend=0.0, now=tipped)
    open_board = filter_edges(simulation, [pair], market_blend=0.0, now=early)
    missing_tip = filter_edges(
        simulation,
        [pair.model_copy(update={"commence_time": None})],
        market_blend=0.0,
        now=early,
    )
    naive_eastern = pair.model_copy(update={"commence_time": datetime(2024, 11, 19, 19, 30)})
    naive_open = filter_edges(
        simulation,
        [naive_eastern],
        market_blend=0.0,
        now=datetime(2024, 11, 19, 23, 0, tzinfo=timezone.utc),
    )
    naive_as_utc_would_block = filter_edges(
        simulation,
        [pair.model_copy(update={"commence_time": datetime(2024, 11, 19, 19, 30, tzinfo=timezone.utc)})],
        market_blend=0.0,
        now=datetime(2024, 11, 19, 23, 0, tzinfo=timezone.utc),
    )
    assert blocked_late.edges == []
    assert blocked_live.edges == []
    assert open_board.edges
    assert missing_tip.edges == []
    assert naive_open.edges
    assert naive_as_utc_would_block.edges == []


def test_late_scratch_rerun_does_not_price_in_play_odds(tmp_path: Path) -> None:
    slate_games = {
        GAME_ID: MatchupVector(
            game_id=GAME_ID,
            season="2024-25",
            home_team_id=HOME,
            away_team_id=AWAY,
        )
    }
    from src.features.schema import MatchupSlate

    slate = MatchupSlate(target_date=TIP, feature_cutoff=TIP, games=slate_games)
    snapshot = Path("tests/fixtures/odds/slate.json")
    live = run_slate(
        TIP,
        BANKROLL,
        lake=ParquetLake(root=tmp_path / "lake"),
        offline=True,
        snapshot_path=snapshot,
        slate=slate,
        n_sims=200,
        seed=0,
        now=COMMENCE + timedelta(minutes=12),
    )
    pretip = run_slate(
        TIP,
        BANKROLL,
        lake=ParquetLake(root=tmp_path / "lake-open"),
        offline=True,
        snapshot_path=snapshot,
        slate=slate,
        n_sims=200,
        seed=0,
        now=COMMENCE - timedelta(minutes=20),
    )
    assert live.edge_book.edges == []
    assert live.slip.bets == []
    assert pretip.pairs
    assert pretip.edge_book.edges
    assert any(edge.ev > 0.0 for edge in pretip.edge_book.edges)
    assert all(
        pair.commence_time is None or pair.commence_time > COMMENCE - timedelta(minutes=20)
        for pair in pretip.pairs
    )


def test_offline_run_uses_the_wall_clock_unless_replay_is_explicit(tmp_path: Path) -> None:
    from src.features.schema import MatchupSlate

    slate = MatchupSlate(
        target_date=TIP,
        feature_cutoff=TIP,
        games={
            GAME_ID: MatchupVector(
                game_id=GAME_ID,
                season="2024-25",
                home_team_id=HOME,
                away_team_id=AWAY,
            )
        },
    )
    snapshot = Path("tests/fixtures/odds/slate.json")
    blocked = run_slate(
        TIP,
        BANKROLL,
        lake=ParquetLake(root=tmp_path / "lake"),
        offline=True,
        snapshot_path=snapshot,
        slate=slate,
        n_sims=64,
        seed=0,
    )
    replay = run_slate(
        TIP,
        BANKROLL,
        lake=ParquetLake(root=tmp_path / "lake-replay"),
        offline=True,
        snapshot_path=snapshot,
        slate=slate,
        n_sims=64,
        seed=0,
        allow_stale_clock=True,
    )
    pinned = run_slate(
        TIP,
        BANKROLL,
        lake=ParquetLake(root=tmp_path / "lake-pinned"),
        offline=True,
        snapshot_path=snapshot,
        slate=slate,
        n_sims=64,
        seed=0,
        now=COMMENCE - timedelta(minutes=20),
    )
    assert blocked.edge_book.edges == []
    assert replay.edge_book.edges
    assert pinned.edge_book.edges


def test_line_tick_does_not_stack_a_second_total(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger"
    first_edge = make_edge(
        GAME_ID,
        market=MarketKey.totals,
        side=Side.over,
        line=210.5,
        decimal_odds=1.91,
        p_win=0.58,
        p_fair=0.50,
    )
    first_book = make_book([first_edge], target_date=TIP)
    first_slip = size_book(first_book, bankroll=BANKROLL)
    assert first_slip.bets
    recorded = record_slip(
        first_slip,
        first_book,
        placed_at=datetime(2024, 11, 20, 20, 30, tzinfo=timezone.utc),
        root=ledger,
    )
    assert recorded
    open_stake = recorded[0].stake_amount

    moved = make_edge(
        GAME_ID,
        market=MarketKey.totals,
        side=Side.over,
        line=211.5,
        decimal_odds=1.91,
        p_win=0.58,
        p_fair=0.50,
    )
    moved_book = make_book([moved], target_date=TIP)
    raw = size_book(moved_book, bankroll=BANKROLL)
    assert raw.bets
    resized = apply_open_exposure(raw, ledger=ledger)
    added = sum(bet.stake_amount for bet in resized.bets)
    assert added == pytest.approx(max(0.0, raw.bets[0].stake_amount - open_stake))
    assert open_stake + added == pytest.approx(max(open_stake, raw.bets[0].stake_amount))
    assert open_stake + added < open_stake + raw.bets[0].stake_amount - 1e-6

    if resized.bets:
        record_slip(
            resized,
            moved_book,
            placed_at=datetime(2024, 11, 20, 23, 49, tzinfo=timezone.utc),
            root=ledger,
        )
    rows = Ledger(ledger).records(TIP)
    totals = [row for row in rows if row.market is MarketKey.totals and row.side is Side.over]
    assert sum(row.stake_amount for row in totals) == pytest.approx(open_stake + added)
    assert sum(row.stake_amount for row in totals) < open_stake + raw.bets[0].stake_amount - 1e-6
    assert totals[0].is_delta is False
    if added > 0.0:
        assert any(row.is_delta for row in totals[1:])


def test_open_exposure_keeps_distinct_subjects_apart(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger"
    config = SizingConfig(bankroll=BANKROLL, max_game_pct=0.20, max_slate_pct=0.20)
    home = make_edge(
        GAME_ID,
        market=MarketKey.team_totals,
        side=Side.over,
        line=110.5,
        subject="Home",
        decimal_odds=1.91,
        p_win=0.58,
        p_fair=0.50,
    )
    away = make_edge(
        GAME_ID,
        market=MarketKey.team_totals,
        side=Side.over,
        line=108.5,
        subject="Away",
        decimal_odds=1.91,
        p_win=0.58,
        p_fair=0.50,
    )
    home_book = make_book([home], target_date=TIP)
    home_slip = size_book(home_book, bankroll=BANKROLL, config=config)
    assert home_slip.bets
    recorded = record_slip(
        home_slip,
        home_book,
        placed_at=datetime(2024, 11, 20, 20, 30, tzinfo=timezone.utc),
        root=ledger,
    )
    assert recorded

    both_book = make_book([home, away], target_date=TIP)
    raw = size_book(both_book, bankroll=BANKROLL, config=config)
    resized = apply_open_exposure(raw, ledger=ledger)
    kept = {(bet.subject, bet.side): bet.stake_amount for bet in resized.bets}
    assert ("Away", Side.over) in kept
    assert kept[("Away", Side.over)] == pytest.approx(
        next(bet.stake_amount for bet in raw.bets if bet.subject == "Away")
    )
    home_delta = kept.get(("Home", Side.over), 0.0)
    home_target = next(bet.stake_amount for bet in raw.bets if bet.subject == "Home")
    assert home_delta == pytest.approx(max(0.0, home_target - recorded[0].stake_amount))


def test_dust_delta_below_min_bet_is_skipped(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger"
    config = SizingConfig(bankroll=BANKROLL, min_bet_pct=0.01)
    edge = make_edge(
        GAME_ID,
        market=MarketKey.totals,
        side=Side.over,
        line=210.5,
        decimal_odds=1.91,
        p_win=0.58,
        p_fair=0.50,
    )
    book = make_book([edge], target_date=TIP)
    raw = size_book(book, bankroll=BANKROLL, config=config)
    assert raw.bets
    recorded = record_slip(
        raw,
        book,
        placed_at=datetime(2024, 11, 20, 20, 30, tzinfo=timezone.utc),
        root=ledger,
    )
    assert recorded
    bumped = make_edge(
        GAME_ID,
        market=MarketKey.totals,
        side=Side.over,
        line=211.5,
        decimal_odds=1.91,
        p_win=0.585,
        p_fair=0.50,
    )
    bumped_book = make_book([bumped], target_date=TIP)
    bumped_slip = size_book(bumped_book, bankroll=BANKROLL, config=config)
    assert bumped_slip.bets
    dust = 40.0
    assert dust < config.min_bet_pct * BANKROLL
    open_stake = bumped_slip.bets[0].stake_amount - dust
    assert open_stake > 0.0
    open_row = recorded[0].model_copy(
        update={
            "stake_amount": open_stake,
            "stake_pct": open_stake / BANKROLL,
            "expected_profit": open_stake * recorded[0].ev,
            "line": 211.5,
        }
    )
    resized = apply_open_exposure(bumped_slip, records=[open_row])
    assert resized.bets == []


def test_spread_and_moneyline_share_one_side_cap_across_runs(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger"
    cap = MAX_SIDE_PCT * BANKROLL
    spread_book = make_book(
        [make_edge(GAME_ID, market=MarketKey.spreads, line=-1.5, decimal_odds=1.952381, p_win=0.54, p_fair=0.50)],
        target_date=TIP,
    )
    spread = record_slip(
        size_book(spread_book, bankroll=BANKROLL), spread_book, placed_at=COMMENCE, root=ledger
    )[0]
    assert 0.0 < spread.stake_amount < cap

    later_book = make_book(
        [make_edge(GAME_ID, decimal_odds=1.909091, p_win=0.5537, p_fair=0.50)],
        target_date=TIP,
    )
    raw = size_book(later_book, bankroll=BANKROLL)
    assert spread.stake_amount + raw.bets[0].stake_amount > cap
    resized = apply_open_exposure(raw, ledger=ledger)
    assert resized.slate_stake_amount == pytest.approx(cap - spread.stake_amount)
    record_slip(resized, later_book, placed_at=COMMENCE, root=ledger)
    assert sum(row.stake_amount for row in Ledger(ledger).records(TIP)) == pytest.approx(cap)
    assert apply_open_exposure(raw, ledger=ledger).bets == []

    other_side = make_book(
        [make_edge(GAME_ID, side=Side.away, decimal_odds=1.909091, p_win=0.5537, p_fair=0.50)],
        target_date=TIP,
    )
    other = size_book(other_side, bankroll=BANKROLL)
    assert apply_open_exposure(other, ledger=ledger).slate_stake_amount == pytest.approx(other.slate_stake_amount)


@pytest.mark.parametrize("unit", [None, 30.0])
def test_a_single_side_ticket_is_clipped_to_the_side_cap(unit: float | None) -> None:
    config = SizingConfig(bankroll=BANKROLL, unit=unit)
    slip = size_book(make_book([make_edge(GAME_ID, p_win=0.70, p_fair=0.50)]), bankroll=BANKROLL, config=config)
    assert 0.0 < slip.slate_stake_amount <= MAX_SIDE_PCT * BANKROLL + 1e-6


def test_low_ev_and_low_edge_offers_never_reach_the_ledger_or_discord(tmp_path: Path) -> None:
    assert MIN_EV >= 0.025 and MIN_EDGE >= 0.025
    low_ev = filter_edges(
        _priced_game(home_win=0.53, away_win=0.47, total_mean=220.0),
        [_h2h(-110, -110)],
        market_blend=0.0,
    )
    low_edge = filter_edges(
        _priced_game(home_win=0.267, away_win=0.733, total_mean=220.0),
        [_h2h(290, -350)],
        market_blend=0.0,
    )
    cleared = filter_edges(
        _priced_game(home_win=0.56, away_win=0.44, total_mean=220.0),
        [_h2h(-110, -110)],
        market_blend=0.0,
        target_date=TIP,
    )
    assert low_ev.edges == []
    assert low_edge.edges == []
    assert [edge.side for edge in cleared.edges] == [Side.home]

    slip = size_book(low_ev.model_copy(update={"target_date": TIP}), bankroll=BANKROLL)
    assert record_slip(slip, low_ev.model_copy(update={"target_date": TIP}), placed_at=COMMENCE, root=tmp_path) == []
    _assert_nothing_posted(slip)


def test_game_totals_keep_any_positive_ev() -> None:
    board = filter_edges(
        _priced_game(home_win=0.55, away_win=0.45, total_mean=221.0, over_prob=0.61),
        [_total_pair(220.5, over=-110, under=-110)],
        market_blend=0.0,
    )

    assert [edge.side for edge in board.edges] == [Side.over]
    assert 0.0 < board.edges[0].ev < MIN_EV


def test_zero_dollar_post_exposure_ticket_is_not_recorded_or_posted(tmp_path: Path) -> None:
    book = make_book([make_edge(GAME_ID, p_win=0.55, p_fair=0.50)], target_date=TIP)
    raw = size_book(book, bankroll=BANKROLL)
    first = record_slip(raw, book, placed_at=COMMENCE, root=tmp_path)[0]
    open_stake = raw.bets[0].stake_amount - 0.40
    nearly_full = first.model_copy(
        update={"stake_amount": open_stake, "stake_pct": open_stake / BANKROLL}
    )

    resized = apply_open_exposure(raw, records=[nearly_full])

    assert resized.bets == []
    assert record_slip(resized, book, placed_at=COMMENCE, root=tmp_path / "second") == []
    _assert_nothing_posted(resized)


def test_delta_rows_add_stake_and_pnl_without_adding_a_bet(tmp_path: Path) -> None:
    book = make_book([make_edge(GAME_ID, p_win=0.55, p_fair=0.50)], target_date=TIP)
    base = record_slip(size_book(book, bankroll=BANKROLL), book, placed_at=COMMENCE, root=tmp_path)[0]
    won = base.model_copy(
        update={"status": TicketStatus.settled, "result": Grade.win, "pnl": 90.0, "stake_amount": 100.0}
    )
    top_up = won.model_copy(update={"is_delta": True, "stake_amount": 10.0, "pnl": 9.0})

    report = summarize_ledger([won, top_up], TIP)

    assert (report.tickets, report.settled, report.wins) == (1, 1, 1)
    assert report.staked == pytest.approx(110.0)
    assert report.pnl == pytest.approx(99.0)


def test_ledger_view_reads_is_delta_as_false_on_older_partitions(tmp_path: Path) -> None:
    book = make_book([make_edge(GAME_ID, p_win=0.55, p_fair=0.50)], target_date=TIP)
    record_slip(size_book(book, bankroll=BANKROLL), book, placed_at=COMMENCE, root=tmp_path)
    current = next(tmp_path.glob("date=*/bets.parquet"))
    older = tmp_path / "date=2024-11-19" / "bets.parquet"
    older.parent.mkdir()
    pl.read_parquet(current).drop("is_delta").write_parquet(older)

    rows = Ledger(tmp_path).connect().execute("SELECT is_delta FROM ledger").fetchall()

    assert rows == [(False,), (False,)]


def _assert_nothing_posted(slip: BetSlip) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(204)

    slate = MatchupSlate(
        target_date=TIP,
        feature_cutoff=TIP,
        games={GAME_ID: _matchup()},
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        post_slip(slip, url="https://discord.test/main", client=client, slate=slate)
        assert post_picks(slip, url="https://discord.test/picks", client=client) is None
    assert len(seen) == 1
    description = json.loads(seen[0].content)["embeds"][0]["description"]
    assert description == "No +EV bets found."


def _matchup(**overrides: object) -> MatchupVector:
    payload: dict[str, object] = {
        "game_id": GAME_ID,
        "season": "2024-25",
        "home_team_id": HOME,
        "away_team_id": AWAY,
    }
    payload.update(overrides)
    return MatchupVector(**payload)


def _quantiles(values: list[float]) -> QuantileSet:
    return QuantileSet(q=_GRID, value=values)


def _priced_game(
    *,
    home_win: float,
    away_win: float,
    total_mean: float,
    over_prob: float = 0.48,
) -> GameSimulation:
    margin = MarginDistribution(
        mean=4.0 if home_win >= away_win else -4.0,
        quantiles=_quantiles([-12, -8, -4, 0, 4, 8, 12]),
        median_home_margin=4.0 if home_win >= away_win else -4.0,
        fair_home_spread=-4.0 if home_win >= away_win else 4.0,
        home_win_prob=home_win,
        away_win_prob=away_win,
        tie_prob=max(0.0, 1.0 - home_win - away_win),
        margin_points=[-1, 1],
        margin_pmf=[away_win, home_win],
    )
    total = TotalDistribution(
        mean=total_mean,
        quantiles=_quantiles([200, 208, 214, total_mean, 228, 234, 242]),
        total_points=[219, 220, 221, 222],
        over_prob=[over_prob, over_prob - 0.04, over_prob - 0.08, over_prob - 0.12],
    )
    return GameSimulation(
        game_id="15",
        n_sims=100,
        seed=0,
        margin=margin,
        total=total,
        home_total=_team("home"),
        away_total=_team("away"),
        players=[],
    )


def _team(side: str) -> TeamTotalDistribution:
    return TeamTotalDistribution(
        side=side,
        mean=110.0,
        quantiles=_quantiles([96, 102, 106, 110, 114, 118, 124]),
        points=[109, 110, 111],
        pmf=[0.3, 0.4, 0.3],
    )


def _offer(
    market: MarketKey,
    side: Side,
    name: str,
    american: int,
    *,
    line: float | None = None,
) -> BookOutcome:
    return BookOutcome(
        book="fanduel",
        event_id="evt",
        market=market,
        side=side,
        name=name,
        line=line,
        american=american,
        decimal=american_to_decimal(american),
        p_raw=implied_from_american(american),
    )


def _pair(market: MarketKey, left: BookOutcome, right: BookOutcome) -> MarketPair:
    return MarketPair(
        book=left.book,
        event_id="evt",
        game_id="15",
        market=market,
        line=None if market is MarketKey.h2h else left.line,
        home_team="Home",
        away_team="Away",
        commence_time=COMMENCE,
        outcomes=[left, right],
        overround=left.p_raw + right.p_raw - 1.0,
    )


def _h2h(home_price: int, away_price: int) -> MarketPair:
    return _pair(
        MarketKey.h2h,
        _offer(MarketKey.h2h, Side.home, "Home", home_price),
        _offer(MarketKey.h2h, Side.away, "Away", away_price),
    )


def _total_pair(line: float, *, over: int, under: int) -> MarketPair:
    return _pair(
        MarketKey.totals,
        _offer(MarketKey.totals, Side.over, "Over", over, line=line),
        _offer(MarketKey.totals, Side.under, "Under", under, line=line),
    )
