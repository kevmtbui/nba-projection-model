"""Freeze the slate clock so historical fixtures stay pre-tip under the cutoff."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

# Before the 2024-11-20 fixture tip and every later 2026 snapshot used below.
FROZEN_NOW = datetime(2024, 11, 19, 18, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def _freeze_slate_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.pipeline.runner._utc_now", lambda: FROZEN_NOW)
