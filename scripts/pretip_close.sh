#!/bin/bash
cd "$HOME/VSCODE/nba-projection-model" || exit 1
source .venv/bin/activate
set -a; [ -f .env ] && source .env; set +a

TODAY=$(TZ=America/New_York date +%Y-%m-%d)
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
