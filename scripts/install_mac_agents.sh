#!/bin/bash
# Install the four launchd jobs for this copy of the repo.
# Times follow the Mac clock. Set the Mac timezone to Eastern.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$HOME/Library/LaunchAgents"
DOMAIN="gui/$(id -u)"
mkdir -p "$DEST"

for src in "$ROOT"/launchd/com.nba.*.plist; do
  label="$(basename "$src" .plist)"
  sed "s|/Users/a16479/VSCODE/nba-projection-model|$ROOT|g" "$src" > "$DEST/$label.plist"
  launchctl bootout "$DOMAIN/$label" 2>/dev/null || true
  launchctl bootstrap "$DOMAIN" "$DEST/$label.plist"
  echo "loaded $label"
done
