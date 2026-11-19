"""Tests for rate limiting and garbage-time tagging."""

import asyncio
from datetime import date

from src.ingestion.garbage_time import is_garbage_time, tag_possession_leverage
from src.ingestion.rate_limit import AsyncTokenBucket
from src.schemas import PossessionEvent


def test_token_bucket_paces_requests() -> None:
    bucket = AsyncTokenBucket(rate=100.0, capacity=1.0)

    async def _run() -> float:
        start = asyncio.get_running_loop().time()
        await bucket.acquire()
        await bucket.acquire()
        return asyncio.get_running_loop().time() - start

    elapsed = asyncio.run(_run())
    assert elapsed >= 0.005


def test_garbage_time_flag_on_blowout_fourth() -> None:
    assert is_garbage_time(period=4, score_margin=21) is True
    assert is_garbage_time(period=3, score_margin=21) is False
    assert is_garbage_time(period=4, score_margin=5) is False


def test_tag_possession_leverage_sets_flags() -> None:
    possession = PossessionEvent(
        game_id="0022200001",
        season="2022-23",
        game_date=date(2022, 10, 18),
        possession_number=200,
        period=4,
        offense_team_id=1,
        defense_team_id=2,
        start_clock="2:00",
        end_clock="1:40",
        start_score_margin=24,
        win_prob_offense=0.98,
    )
    tagged = tag_possession_leverage(possession)
    assert tagged.is_garbage_time is True
    assert tagged.is_low_leverage is True