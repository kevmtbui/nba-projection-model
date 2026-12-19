"""Odds events are joined to the slate before the edge book is cut."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from src.features.schema import MatchupSlate, MatchupVector
from src.markets import ONTARIO_BOOKS
from src.pipeline.runner import run_slate
from src.storage import ParquetLake

TIP = date(2026, 11, 25)
CELTICS = 1610612738
SIXERS = 1610612755
NUGGETS = 1610612743
CLIPPERS = 1610612746
CELTICS_GAME = "0022600055"
CLIPPERS_GAME = "0022600056"


def test_run_slate_maps_team_names_and_prices_a_us_eu_snapshot(tmp_path: Path) -> None:
    slate = MatchupSlate(
        target_date=TIP,
        feature_cutoff=TIP,
        games={
            CELTICS_GAME: MatchupVector(
                game_id=CELTICS_GAME,
                season="2026-27",
                home_team_id=CELTICS,
                away_team_id=SIXERS,
            ),
            CLIPPERS_GAME: MatchupVector(
                game_id=CLIPPERS_GAME,
                season="2026-27",
                home_team_id=CLIPPERS,
                away_team_id=NUGGETS,
            ),
        },
    )
    snapshot = tmp_path / "us_eu.json"
    snapshot.write_text(json.dumps(_snapshot()), encoding="utf-8")

    priced = run_slate(
        TIP,
        10_000.0,
        lake=ParquetLake(root=tmp_path / "lake"),
        offline=True,
        snapshot_path=snapshot,
        slate=slate,
        n_sims=200,
        seed=0,
        allow_stale_clock=True,
    )

    by_event = {pair.event_id: pair.game_id for pair in priced.pairs}
    assert by_event["evt-phi-bos"] == CELTICS_GAME
    assert by_event["evt-den-lac"] == CLIPPERS_GAME
    assert by_event["evt-wrong-day"] is None
    assert priced.edge_book.edges
    assert {edge.game_id for edge in priced.edge_book.edges} >= {CELTICS_GAME, CLIPPERS_GAME}
    assert {edge.book for edge in priced.edge_book.edges} <= set(ONTARIO_BOOKS)


def _snapshot() -> list[dict[str, object]]:
    return [
        _event(
            "evt-phi-bos",
            home="Boston Celtics",
            away="Philadelphia 76ers",
            commence="2026-11-26T00:30:00Z",
            books=("pinnacle", "lowvig", "betonlineag", "draftkings", "fanduel", "betrivers"),
        ),
        _event(
            "evt-den-lac",
            home="LA Clippers",
            away="Denver Nuggets",
            commence="2026-11-26T03:00:00Z",
            books=("pinnacle", "lowvig", "betonlineag", "draftkings", "fanduel", "betrivers"),
        ),
        _event(
            "evt-wrong-day",
            home="Boston Celtics",
            away="Philadelphia 76ers",
            commence="2026-11-28T02:00:00Z",
            books=("pinnacle", "draftkings"),
        ),
    ]


def _event(
    event_id: str,
    *,
    home: str,
    away: str,
    commence: str,
    books: tuple[str, ...],
) -> dict[str, object]:
    # Sharp books sit near even money. Ontario books are priced so a
    # coin-flip simulation still clears the EV threshold.
    return {
        "id": event_id,
        "commence_time": commence,
        "home_team": home,
        "away_team": away,
        "bookmakers": [
            {
                "key": book,
                "markets": [
                    {
                        "key": "h2h",
                        "outcomes": [
                            {"name": home, "price": -110 if book in {"pinnacle", "lowvig", "betonlineag"} else 300},
                            {"name": away, "price": -110 if book in {"pinnacle", "lowvig", "betonlineag"} else 300},
                        ],
                    }
                ],
            }
            for book in books
        ],
    }
