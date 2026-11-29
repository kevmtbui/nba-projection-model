#!/bin/bash
# 6:35 PM America/New_York, about 25 minutes before the 7:00 PM tip.
# launchd fires this as com.nba.pretip.late. A scratch that showed up
# after the 4:50 check reruns the slate; an unchanged report does not.
cd "$HOME/VSCODE/nba-projection-model" || exit 1
source .venv/bin/activate
set -a; [ -f .env ] && source .env; set +a

TODAY=$(TZ=America/New_York date +%Y-%m-%d)
python -m src.pipeline.cli pretip-check --date "$TODAY" --bankroll 10000 --record --discord
