#!/usr/bin/env bash
set +x
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
session="${NIFTY_MONITOR_TMUX_SESSION:-nifty_pullback}"
[[ "$session" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo "Invalid monitor session name." >&2; exit 1; }
# No menu: normal execution starts Telegram monitoring immediately.
# Keep the old explicit "start" spelling working for existing commands.
if [[ "${1:-}" == start ]]; then shift; fi
exec bash "$SCRIPT_DIR/nifty_pullback_monitor.sh" --background "$@"
