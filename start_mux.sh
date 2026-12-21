#!/usr/bin/env bash
set +x
set -euo pipefail
# BEGIN LOCAL CREDENTIALS
root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHON_BIN="${PYTHON_BIN:-$root_dir/.venv/bin/python}"
export DHAN_TRADE_CLIENT_ID="${DHAN_TRADE_CLIENT_ID:-1112606814}"
export DHAN_TRADE_ACCESS_TOKEN="${DHAN_TRADE_ACCESS_TOKEN:-eyJ0eXAiOiJKV1QiLCJhbGciOiJIUzUxMiJ9.eyJpc3MiOiJkaGFuIiwicGFydG5lcklkIjoiIiwiZXhwIjoxNzg2NzY0MzEwLCJpYXQiOjE3ODY2Nzc5MTAsInRva2VuQ29uc3VtZXJUeXBlIjoiU0VMRiIsIndlYmhvb2tVcmwiOiIiLCJkaGFuQ2xpZW50SWQiOiIxMTEyNjA2ODE0In0.09E5Dz9P3EhH8MVYbZYXMHFsR2wnw2WOjrCVTjZuS7aYrx3vDOoefyD1R8pNQo0BKtT3alIg8TtYCZ1KeGx0vg}"
export DHAN_DATA_CLIENT_ID="${DHAN_DATA_CLIENT_ID:-1112606814}"
export DHAN_DATA_ACCESS_TOKEN="${DHAN_DATA_ACCESS_TOKEN:-eyJ0eXAiOiJKV1QiLCJhbGciOiJIUzUxMiJ9.eyJ1c2VyUmVnaW9uIjoiUjEiLCJpc3MiOiJkaGFuIiwicGFydG5lcklkIjoiIiwiZXhwIjoxNzk3OTA5NjI1LCJpYXQiOjE3OTc4MjMyMjUsInRva2VuQ29uc3VtZXJUeXBlIjoiU0VMRiIsIndlYmhvb2tVcmwiOiIiLCJkaGFuQ2xpZW50SWQiOiIxMTEyNjA2ODE0In0.wPKza29cBWGqNhsiinZDkISK3itjFC3mj_dYQBPeFvR9FK0ITZB5aMAywvvgAa-aTXgdE6aF7JOCSmQWmzrHVw}"
export TELEGRAM_BOT_TOKEN="${TELEGRAM_BOT_TOKEN:-8606491695:AAHBk5CBee7TLjH2WJq7S56N9sC-5QfHoWY}"
export TELEGRAM_CHAT_ID="${TELEGRAM_CHAT_ID:--1003761038597}"
# END LOCAL CREDENTIALS
if [[ "${1:-}" == --env-only ]]; then
  return 0 2>/dev/null || exit 0
fi
script_dir="$root_dir/live"
mode="${1:-}"
if [[ -z "$mode" && -t 0 ]]; then
  printf 'Choose mode (paper/live): '
  read -r mode
fi
[[ "$mode" == paper || "$mode" == live ]] || { echo 'Usage: bash start_mux.sh paper|live' >&2; exit 2; }
command -v tmux >/dev/null || { echo 'Install tmux first' >&2; exit 2; }
session="${NIFTY_MONITOR_TMUX_SESSION:-nifty_pullback}"
[[ "$session" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'Invalid tmux session name' >&2; exit 2; }
if tmux has-session -t "$session" 2>/dev/null; then
  active_mode="$(tmux show-option -v -t "$session" @nifty_mode 2>/dev/null || true)"
  [[ "$active_mode" == "$mode" ]] || { echo "Session already runs ${active_mode:-another mode}; use bash stop_mux.sh first." >&2; exit 1; }
  echo "NIFTY $mode session is already running in background: $session"
else
  bash "$script_dir/run_mux_worker.sh" preflight "$mode"
  tmux new-session -d -s "$session" -n nifty_fetch -c "$root_dir" \
    "bash \"$script_dir/mux_pane.sh\" fetch $mode"
  tmux set-option -t "$session" @nifty_mode "$mode"
  tmux new-window -t "$session" -n "$mode" -c "$root_dir" \
    "bash \"$script_dir/mux_pane.sh\" monitor $mode"
  echo "Started NIFTY $mode mode in background: $session"
fi
echo "View status: bash tmux_monitor.sh"
echo "Follow logs: bash tmux_monitor.sh --follow"
echo "Stop: bash stop_mux.sh"
