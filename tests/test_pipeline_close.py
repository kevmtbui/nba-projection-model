"""Pre-tip close stamps a numeric Mean CLV onto an afternoon ticket.

A live Odds API board has team names and an event id, not the NBA game id
on the ledger. The close command has to join those names to the slate and
ignore a quote taken at or after tip.
"""

from __future__ import annotations

import json
import math
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from src.markets import american_to_decimal, expected_value, model_edge
from src.markets.schema import DevigMethod, Edge, EdgeBook, MarketKey, ProbabilitySource, Side
from src.pipeline.cli import main
from src.pipeline.discord import report_embeds
from src.pipeline.ledger import Ledger, grade_settled, record_slip
from src.pipeline.schema import Grade
from src.schemas.game import GameMeta
from src.sizing.schema import BetRecommendation, BetSlip, Exposure, GameExposure, SizingConfig
from src.storage import ParquetLake

TIP = date(2026, 12, 15)
GAME_ID = "0022600456"
HOME = 1610612738
AWAY = 1610612755
PLACED = datetime(2026, 12, 15, 20, 0, tzinfo=timezone.utc)
BANKROLL = 10_000.0
LINE = 220.5
# Pinnacle -120 / +100, multiplicative. Over is the first outcome.
OVER_RAW = 120.0 / 220.0
UNDER_RAW = 0.5
FAIR_OVER = OVER_RAW / (OVER_RAW + UNDER_RAW)


def test_pretip_close_stamps_mean_clv_for_the_morning_ledger(tmp_path: Path) -> None:
    lake = ParquetLake(root=tmp_path / "lake")
    ledger = tmp_path / "ledger"
    lake.write_games([_final()])
    slip, book = _total_over()
    assert record_slip(slip, book, placed_at=PLACED, root=ledger)

    snapshot = _snapshot(tmp_path / "close.json", fetched_at="2026-12-15T23:00:00Z")
    assert (
        main(
            [
                "close",
                "--date",
                TIP.isoformat(),
                "--snapshot",
                str(snapshot),
                "--ledger",
                str(ledger),
                "--lake",
                str(lake.root),
            ]
        )
        == 0
    )
    closed = Ledger(ledger).records(TIP)
    assert len(closed) == 1
    assert closed[0].p_close_fair == pytest.approx(FAIR_OVER)
    assert closed[0].p_close_fair != pytest.approx(1.0 - FAIR_OVER)
    assert closed[0].clv_prob == pytest.approx(FAIR_OVER - 1.0 / closed[0].decimal_odds)
    assert closed[0].clv_ev == pytest.approx(FAIR_OVER * closed[0].decimal_odds - 1.0)

    report = grade_settled(TIP, lake, graded_at=PLACED, root=ledger)
    assert report.settled == 1
    assert report.wins == 1
    assert report.mean_clv is not None
    assert math.isfinite(report.mean_clv)
    assert report.mean_clv == pytest.approx(closed[0].clv_prob)
    assert report.mean_clv_ev is not None and math.isfinite(report.mean_clv_ev)
    fields = {field["name"]: field["value"] for field in report_embeds(report)[0]["fields"]}
    assert fields["Mean CLV"] != "n/a"
    assert fields["Mean CLV"].endswith("%")
    graded = Ledger(ledger).records(TIP)[0]
    assert graded.result is Grade.win


def test_close_ignores_a_quote_taken_after_tip(tmp_path: Path) -> None:
    lake = ParquetLake(root=tmp_path / "lake")
    ledger = tmp_path / "ledger"
    lake.write_games([_final()])
    slip, book = _total_over()
    assert record_slip(slip, book, placed_at=PLACED, root=ledger)
    snapshot = _snapshot(tmp_path / "late.json", fetched_at="2026-12-16T01:00:00Z")
    assert (
        main(
            [
                "close",
                "--date",
                TIP.isoformat(),
                "--snapshot",
                str(snapshot),
                "--ledger",
                str(ledger),
                "--lake",
                str(lake.root),
            ]
        )
        == 0
    )
    row = Ledger(ledger).records(TIP)[0]
    assert row.p_close_fair is None
    assert row.clv_prob is None
    assert Ledger(ledger).report(TIP).mean_clv is None


def _final() -> GameMeta:
    return GameMeta(
        game_id=GAME_ID,
        season="2026-27",
        game_date=TIP,
        home_team_id=HOME,
        away_team_id=AWAY,
        home_team_tricode="BOS",
        away_team_tricode="PHI",
        home_score=120,
        away_score=110,
        status="Final",
    )


def _snapshot(path: Path, *, fetched_at: str) -> Path:
    """Odds API shape: no NBA game id, two totals, one of them the bet's line."""
    payload = {
        "odds_format": "american",
        "fetched_at": fetched_at,
        "events": [
            {
                "id": "evt-phi-bos",
                "commence_time": "2026-12-16T00:30:00Z",
                "home_team": "Boston Celtics",
                "away_team": "Philadelphia 76ers",
                "bookmakers": [
                    {
                        "key": "pinnacle",
                        "markets": [
                            {
                                "key": "totals",
                                "outcomes": [
                                    {"name": "Over", "price": -120, "point": LINE},
                                    {"name": "Under", "price": 100, "point": LINE},
                                    {"name": "Over", "price": -150, "point": 226.5},
                                    {"name": "Under", "price": 130, "point": 226.5},
                                ],
                            }
                        ],
                    }
                ],
            }
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _total_over() -> tuple[BetSlip, EdgeBook]:
    decimal = american_to_decimal(-110)
    p_win, p_push, p_loss = 0.55, 0.0, 0.45
    p_fair = 0.50
    ev = expected_value(p_win, p_loss, decimal)
    edge_value = model_edge(p_win, p_push, p_fair)
    assert edge_value is not None
    edge = Edge(
        game_id=GAME_ID,
        book="betmgm",
        market=MarketKey.totals,
        side=Side.over,
        line=LINE,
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
