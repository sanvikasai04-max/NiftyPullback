#!/usr/bin/env bash
set +x
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
session="${NIFTY_MONITOR_TMUX_SESSION:-nifty_pullback}"
[[ "$session" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo "Invalid monitor session name." >&2; exit 1; }
if [[ $# -gt 0 && "${1:-}" != stop ]]; then
  echo "Usage: bash live/tmux_pullback_stop.sh" >&2
  exit 1
fi
command -v tmux >/dev/null || { echo "Install tmux: sudo apt install tmux" >&2; exit 1; }
if ! tmux has-session -t "=$session" 2>/dev/null; then
  echo "Monitor session is not running: $session"
  exit 0
fi
# send-keys requires a pane target, not an exact-session selector. Resolve
# stable %pane IDs from this session and tolerate a pane exiting during stop.
pane_ids="$(tmux list-panes -s -t "=$session" -F '#{pane_id}' 2>/dev/null || true)"
while IFS= read -r pane_id; do
  if [[ "$pane_id" =~ ^%[0-9]+$ ]]; then
    tmux send-keys -t "$pane_id" C-c 2>/dev/null || true
  fi
done <<< "$pane_ids"
for (( attempt=0; attempt<10; attempt++ )); do
  if ! tmux has-session -t "=$session" 2>/dev/null; then
    echo "Stopped monitor: $session"
    exit 0
  fi
  sleep 0.5
done
# Only this monitor's exact session is eligible for forced termination.
tmux kill-session -t "=$session" 2>/dev/null || true
echo "Stopped monitor session: $session"
