"""Ledger reads of games partitions that disagree on is_cup_game."""

from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path

import polars as pl
import pytest

from src.markets import american_to_decimal, expected_value, model_edge
from src.markets.schema import DevigMethod, Edge, EdgeBook, MarketKey, ProbabilitySource, Side
from src.pipeline.ledger import Ledger, grade_settled, record_slip
from src.pipeline.schema import Grade
from src.sizing.schema import BetRecommendation, BetSlip, Exposure, GameExposure, SizingConfig
from src.storage import ParquetLake

TIP = date(2026, 11, 28)
OLD = date(2024, 11, 1)
GAME_ID = "0022600001"
PLACED = datetime(2026, 11, 28, 16, 0, tzinfo=timezone.utc)
BANKROLL = 10_000.0


def test_grade_settled_unions_games_with_and_without_is_cup_game(tmp_path: Path) -> None:
    root = tmp_path / "lake"
    _write_games(
        root,
        season="2024-25",
        game_date=OLD,
        game_id="0022400001",
        home_score=100,
        away_score=90,
        cup=None,
    )
    _write_games(
        root,
        season="2026-27",
        game_date=TIP,
        game_id=GAME_ID,
        home_score=120,
        away_score=110,
        cup=True,
    )
    lake = ParquetLake(root=root)
    scanned = lake.read("games").sort("game_date")
    assert scanned.get_column("is_cup_game").to_list() == [None, True]
    assert "cup_round" not in scanned.columns

    ledger = tmp_path / "ledger"
    slip, book = _home_moneyline()
    assert record_slip(slip, book, placed_at=PLACED, root=ledger)
    report = grade_settled(TIP, lake, graded_at=PLACED, root=ledger)
    assert report.settled == 1
    assert report.wins == 1
    assert report.roi == pytest.approx(report.pnl / report.staked)
    row = next(row for row in Ledger(ledger).records(TIP))
    assert row.result is Grade.win
    assert row.actual == 10.0


def _write_games(
    root: Path,
    *,
    season: str,
    game_date: date,
    game_id: str,
    home_score: int,
    away_score: int,
    cup: bool | None,
) -> None:
    path = root / "games" / f"season={season}" / f"game_date={game_date.isoformat()}"
    path.mkdir(parents=True, exist_ok=True)
    frame = pl.DataFrame(
        {
            "game_id": [game_id],
            "season_type": ["Regular Season"],
            "home_team_id": [1610612738],
            "away_team_id": [1610612755],
            "home_team_tricode": ["BOS"],
            "away_team_tricode": ["PHI"],
            "home_score": [home_score],
            "away_score": [away_score],
            "status": ["Final"],
            "arena": ["TD Garden"],
        }
    )
    if cup is None:
        frame.write_parquet(path / "games.parquet")
        return
    frame.with_columns(
        pl.lit(cup).alias("is_cup_game"),
        pl.lit("group").alias("cup_round"),
    ).write_parquet(path / "games.parquet")


def _home_moneyline() -> tuple[BetSlip, EdgeBook]:
    decimal = american_to_decimal(-110)
    p_win, p_push, p_loss = 0.55, 0.0, 0.45
    p_fair = 0.50
    ev = expected_value(p_win, p_loss, decimal)
    edge_value = model_edge(p_win, p_push, p_fair)
    assert edge_value is not None
    edge = Edge(
        game_id=GAME_ID,
        book="betmgm",
        market=MarketKey.h2h,
        side=Side.home,
        line=None,
        subject=None,
        decimal_odds=decimal,
        p_raw=1.0 / decimal,
        p_fair=p_fair,
        p_win=p_win,
        p_push=p_push,
        p_loss=p_loss,
        ev=ev,
        edge=edge_value,
        method=DevigMethod.multiplicative,
        source=ProbabilitySource.quantiles,
    )
    stake_pct = 0.01
    amount = stake_pct * BANKROLL
    bet = BetRecommendation(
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
    config = SizingConfig(bankroll=BANKROLL)
    slip = BetSlip(
        target_date=TIP,
        bankroll=BANKROLL,
        config=config,
        bets=[bet],
        slate_stake_pct=stake_pct,
        slate_stake_amount=amount,
        expected_profit=bet.expected_profit,
        games=[
            GameExposure(
                game_id=GAME_ID,
                stake_pct=stake_pct,
                n_bets=1,
                exposure=Exposure.independent,
            )
        ],
    )
    book = EdgeBook(
        target_date=TIP,
        edges=[edge],
        threshold=0.0,
        method=DevigMethod.multiplicative,
    )
    return slip, book
