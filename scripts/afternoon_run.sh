#!/bin/bash
cd "$HOME/VSCODE/nba-projection-model" || exit 1
source .venv/bin/activate
export ODDS_API_KEY="df8a39f903b1ee4d0c41b3c2e22785c9"
export DISCORD_WEBHOOK_URL="https://discord.com/api/webhooks/1574640331235000450/fgDDruvJBczy5yP0_KtMDRDHQCvWVK-hYcvceko2ULoCq7vOs-vfafdEu9M6Rxxpx0lp"
export DISCORD_PICKS_WEBHOOK_URL="https://discord.com/api/webhooks/1574682578143809536/s4NI9T1UDKPKmQE9AHpW6TcbAiIF2SxKVQAjE0-qlXkxbra5VzTaHD9ONero48zd7MAN"

TODAY=$(date +%Y-%m-%d)
python -m src.pipeline.cli run --date "$TODAY" --bankroll 10000 --record --discord --show-players --charts
