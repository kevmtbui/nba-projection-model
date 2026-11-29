#!/bin/bash
cd "$HOME/VSCODE/nba-projection-model" || exit 1
source .venv/bin/activate
set -a; [ -f .env ] && source .env; set +a

python -m src.ingestion.cli backfill --seasons 2026-27

YESTERDAY=$(date -v-1d +%Y-%m-%d)
python -m src.pipeline.cli grade --date "$YESTERDAY" --discord
