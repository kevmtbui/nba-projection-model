#!/bin/bash
cd "$HOME/VSCODE/nba-projection-model" || exit 1
source .venv/bin/activate
export ODDS_API_KEY="df8a39f903b1ee4d0c41b3c2e22785c9"

TODAY=$(date +%Y-%m-%d)
python -c "import json; from src.ingestion.odds_client import OddsClient; json.dump(OddsClient().fetch_odds(regions='us,eu', markets='h2h,spreads,totals'), open('/tmp/close_${TODAY}.json', 'w'))"
python -m src.pipeline.cli close --date "$TODAY" --snapshot "/tmp/close_${TODAY}.json"
