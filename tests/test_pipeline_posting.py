"""The public picks channel shows FanDuel game totals only."""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import pytest

from src.markets.schema import MarketKey
from src.pipeline import cli
from src.pipeline.cli import _posted
from src.pipeline.runner import _prefer_posted_book


def _row(game_id: str, market: MarketKey, book: str) -> SimpleNamespace:
    return SimpleNamespace(game_id=game_id, market=market, book=book)


class _Book(SimpleNamespace):
    def model_copy(self, *, update: dict) -> "_Book":
        return _Book(**{**vars(self), **update})


def test_only_fanduel_totals_are_posted() -> None:
    wanted = _row("1", MarketKey.totals, "FanDuel")
    rows = [
        wanted,
        _row("1", MarketKey.totals, "draftkings"),
        _row("1", MarketKey.spreads, "fanduel"),
        _row("1", MarketKey.h2h, "fanduel"),
    ]
    assert _posted(rows) == [wanted]


def test_fanduel_total_replaces_other_books_only_where_it_qualifies() -> None:
    fanduel = _row("1", MarketKey.totals, "fanduel")
    other_total = _row("1", MarketKey.totals, "draftkings")
    side = _row("1", MarketKey.spreads, "draftkings")
    no_fanduel = _row("2", MarketKey.totals, "betmgm")
    book = _Book(edges=[other_total, fanduel, side, no_fanduel])
    assert _prefer_posted_book(book).edges == [fanduel, side, no_fanduel]


def test_picks_balance_compounds_settled_fanduel_totals(monkeypatch) -> None:
    def row(day: int, pnl: float | None, book: str = "fanduel") -> SimpleNamespace:
        return SimpleNamespace(
            target_date=date(2027, 1, day), pnl=pnl, bankroll=10_000.0, book=book, market=MarketKey.totals
        )

    rows = [row(1, 100.0), row(1, 100.0, "betmgm"), row(2, -200.0), row(3, 500.0), row(2, None)]
    monkeypatch.setattr(cli, "Ledger", lambda _root: SimpleNamespace(records=lambda: rows))
    assert cli._picks_balance(None, date(2027, 1, 1)) == 100.0
    assert cli._picks_balance(None, date(2027, 1, 3)) == pytest.approx(100.0 * 1.01 * 0.98)
