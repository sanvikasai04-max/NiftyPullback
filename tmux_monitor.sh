#!/usr/bin/env bash
set -euo pipefail
root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
session="${NIFTY_MONITOR_TMUX_SESSION:-nifty_pullback}"
[[ "$session" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'Invalid tmux session name' >&2; exit 2; }
[[ $# -eq 0 || ( $# -eq 1 && "$1" == --follow ) ]] || { echo 'Usage: bash tmux_monitor.sh [--follow]' >&2; exit 2; }
command -v tmux >/dev/null || { echo 'Install tmux first' >&2; exit 2; }
show_status() {
  local day path
  day="$(TZ=Asia/Kolkata date +%F)"
  printf '\n=== PULLBACK + ICT | %s IST ===\n' "$(TZ=Asia/Kolkata date '+%Y-%m-%d %H:%M:%S')"
  if tmux has-session -t "$session" 2>/dev/null; then
    tmux list-windows -t "$session" -F '#{window_name}: #{pane_current_command}'
    for window in nifty_fetch paper live; do
      if tmux list-windows -t "$session" -F '#{window_name}' | grep -Fxq "$window"; then
        printf '\n--- %s pane ---\n' "$window"
        tmux capture-pane -p -t "$session:$window" -S -12 2>/dev/null || true
      fi
    done
  else
    echo 'NIFTY mux session is not running.'
  fi
  for item in \
    "NIFTY fetch|$root_dir/live/logs/nifty_fetch/nifty_fetch_$day.jsonl" \
    "Monitor|$root_dir/live/logs/monitor/nifty_monitor_$day.log" \
    "Entries|$root_dir/live/logs/entries/entries_$day.jsonl" \
    "Telegram|$root_dir/live/logs/telegram/telegram_$day.txt"; do
    path="${item#*|}"
    printf '\n--- %s ---\n' "${item%%|*}"
    if [[ -f "$path" ]]; then tail -n 8 "$path"; else echo 'No log yet.'; fi
  done
}
if [[ "${1:-}" == --follow ]]; then
  while true; do
    clear 2>/dev/null || true
    show_status
    sleep 3
  done
fi
show_status
