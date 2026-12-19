#!/bin/bash
# Pause or resume the four jobs on this Mac so a second machine is the only poster.
set -euo pipefail
DOMAIN="gui/$(id -u)"
AGENTS=(com.nba.morning com.nba.afternoon com.nba.pretip com.nba.pretip.late)
ACTION="${1:-}"

case "$ACTION" in
  pause)
    for label in "${AGENTS[@]}"; do
      launchctl bootout "$DOMAIN/$label" 2>/dev/null || true
      echo "paused $label"
    done
    ;;
  resume)
    "$(dirname "$0")/install_mac_agents.sh"
    ;;
  *)
    echo "Usage: $0 pause|resume" >&2
    exit 1
    ;;
esac
