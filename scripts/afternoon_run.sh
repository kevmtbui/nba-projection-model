#!/bin/bash
cd "$HOME/VSCODE/nba-projection-model" || exit 1
source .venv/bin/activate
set -a; [ -f .env ] && source .env; set +a

TODAY=$(date +%Y-%m-%d)
python -m src.pipeline.cli run --date "$TODAY" --bankroll 10000 --record --discord --show-players
