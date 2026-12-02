#!/bin/bash
# 4:50 PM America/New_York. Injury delta first, then the closing stamp.
# `close` maps Odds API events onto NBA game ids and ignores quotes at or
# after tip. The late job stamps any ticket this pass leaves open.
# launchd fires this as com.nba.pretip. The Mac clock should be Eastern:
# StartCalendarInterval uses the system timezone, not TZ.
cd "$HOME/VSCODE/nba-projection-model" || exit 1
source .venv/bin/activate
set -a; [ -f .env ] && source .env; set +a

TODAY=$(TZ=America/New_York date +%Y-%m-%d)
python -m src.pipeline.cli pretip-check --date "$TODAY" --bankroll 10000 --record --discord

python - <<PY
from src.markets.odds import OddsClient

with OddsClient() as client:
    snapshot = client.fetch_snapshot(
        regions="us,eu",
        markets=("h2h", "spreads", "totals"),
    )
with open("/tmp/close_${TODAY}.json", "w", encoding="utf-8") as handle:
    handle.write(snapshot.model_dump_json())
PY
python -m src.pipeline.cli close --date "$TODAY" --snapshot "/tmp/close_${TODAY}.json"
