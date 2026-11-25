#!/bin/bash
cd "$HOME/VSCODE/nba-projection-model" || exit 1
source .venv/bin/activate
export ODDS_API_KEY="df8a39f903b1ee4d0c41b3c2e22785c9"
export DISCORD_WEBHOOK_URL="https://discord.com/api/webhooks/1574640331235000450/fgDDruvJBczy5yP0_KtMDRDHQCvWVK-hYcvceko2ULoCq7vOs-vfafdEu9M6Rxxpx0lp"

python -m src.ingestion.cli backfill --seasons 2026-27

YESTERDAY=$(date -v-1d +%Y-%m-%d)
python -m src.pipeline.cli grade --date "$YESTERDAY" --discord
