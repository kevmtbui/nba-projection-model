"""Pre-tip injury delta: rerun only when a new player is ruled Out."""

from __future__ import annotations

from datetime import date

import polars as pl

from src.ingestion.injuries import afternoon_snapshot_path, write_injuries
from src.markets.schema import DevigMethod, EdgeBook
from src.pipeline.ledger import record_slip
from src.pipeline.runner import PretipCheck, SlateRun, pretip_check
from src.sizing.schema import BetSlip, SizingConfig
from src.storage import ParquetLake

TIP = date(2026, 11, 28)
HOME = 1610612747


def test_pretip_check_reruns_only_for_a_new_out(tmp_path) -> None:
    root = tmp_path / "injuries"
    lake = ParquetLake(root=tmp_path / "lake")
    _write_afternoon(root, (10,))
    calls: list[date] = []
    recorded: list[int] = []

    def runner(target_date, bankroll, **kwargs):
        calls.append(target_date)
        assert bankroll == 10_000.0
        assert kwargs["injuries"] is not None
        return _empty_run(target_date)

    def persist(slip, book, **kwargs):
        inserted = record_slip(slip, book, **kwargs)
        recorded.append(len(inserted))
        return inserted

    same = pretip_check(
        TIP,
        10_000.0,
        lake=lake,
        injuries_root=root,
        current=_report((10,)),
        record=True,
        ledger=tmp_path / "ledger",
        runner=runner,
        persist=persist,
    )
    assert same == PretipCheck(target_date=TIP, new_outs=(), reran=False, recorded=0, run=None)
    assert calls == []
    assert recorded == []

    changed = pretip_check(
        TIP,
        10_000.0,
        lake=lake,
        injuries_root=root,
        current=_report((10, 20)),
        record=True,
        ledger=tmp_path / "ledger",
        runner=runner,
        persist=persist,
    )
    assert changed.reran is True
    assert changed.new_outs == (20,)
    assert changed.recorded == 0
    assert changed.run is not None
    assert calls == [TIP]
    assert recorded == [0]

    again = pretip_check(
        TIP,
        10_000.0,
        lake=lake,
        injuries_root=root,
        current=_report((10, 20)),
        record=True,
        ledger=tmp_path / "ledger",
        runner=runner,
        persist=persist,
    )
    assert again.reran is False
    assert again.new_outs == ()
    assert calls == [TIP]
    assert recorded == [0]


def _write_afternoon(root, player_ids: tuple[int, ...]) -> None:
    path = write_injuries(_report(player_ids), TIP, root)
    afternoon_snapshot_path(TIP, root).write_bytes(path.read_bytes())


def _report(player_ids: tuple[int, ...]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "team_id": [HOME] * len(player_ids),
            "player_id": list(player_ids),
            "game_date": [TIP] * len(player_ids),
            "status": ["Out"] * len(player_ids),
        }
    )


def _empty_run(target: date) -> SlateRun:
    config = SizingConfig(bankroll=10_000.0)
    slip = BetSlip(
        target_date=target,
        bankroll=10_000.0,
        config=config,
        bets=[],
        slate_stake_pct=0.0,
        slate_stake_amount=0.0,
        expected_profit=0.0,
        games=[],
    )
    book = EdgeBook(
        target_date=target,
        edges=[],
        threshold=0.0,
        method=DevigMethod.multiplicative,
    )
    return SlateRun(slip=slip, edge_book=book)
