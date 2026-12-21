#!/usr/bin/env bash
set +x
set -euo pipefail
session="${NIFTY_MONITOR_TMUX_SESSION:-nifty_pullback}"
[[ "$session" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'Invalid tmux session name' >&2; exit 2; }
command -v tmux >/dev/null || { echo 'Install tmux first' >&2; exit 2; }
if ! tmux has-session -t "=$session" 2>/dev/null; then
  echo "NIFTY mux is not running: $session"
  exit 0
fi
panes="$(tmux list-panes -s -t "=$session" -F '#{pane_id}' 2>/dev/null || true)"
while IFS= read -r pane; do
  [[ "$pane" =~ ^%[0-9]+$ ]] || continue
  tmux send-keys -t "$pane" C-c 2>/dev/null || true
done <<< "$panes"
for ((attempt=0; attempt<10; attempt++)); do
  if ! tmux has-session -t "=$session" 2>/dev/null; then
    echo "Stopped NIFTY mux: $session"
    exit 0
  fi
  sleep 0.5
done
tmux kill-session -t "=$session" 2>/dev/null || true
echo "Stopped NIFTY mux: $session"
