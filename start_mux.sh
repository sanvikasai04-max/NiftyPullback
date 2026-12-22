#!/usr/bin/env bash
set +x
set -euo pipefail
# BEGIN LOCAL CREDENTIALS
root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHON_BIN="${PYTHON_BIN:-$root_dir/.venv/bin/python}"
runtime_env="$root_dir/telegram_listener/runtime.env"
if [[ ! -f "$runtime_env" ]]; then
  sibling_runtime_env="$(dirname "$root_dir")/telegram_listener/runtime.env"
  [[ ! -f "$sibling_runtime_env" ]] || runtime_env="$sibling_runtime_env"
fi
if [[ -f "$runtime_env" ]]; then source "$runtime_env"; fi
export DHAN_TRADE_CLIENT_ID="${DHAN_TRADE_CLIENT_ID:-}"
export DHAN_TRADE_ACCESS_TOKEN="${DHAN_TRADE_ACCESS_TOKEN:-}"
export DHAN_DATA_CLIENT_ID="${DHAN_DATA_CLIENT_ID:-$DHAN_TRADE_CLIENT_ID}"
export DHAN_DATA_ACCESS_TOKEN="${DHAN_DATA_ACCESS_TOKEN:-$DHAN_TRADE_ACCESS_TOKEN}"
#export TELEGRAM_BOT_TOKEN="${TELEGRAM_BOT_TOKEN:-8606491695:AAHBk5CBee7TLjH2WJq7S56N9sC-5QfHoWY}"
#export TELEGRAM_CHAT_ID="${TELEGRAM_CHAT_ID:--1003761038597}"
export TELEGRAM_BOT_TOKEN="${TELEGRAM_BOT_TOKEN:-8108963445:AAG5Bp5Ed_AnEPWsYCZdn-18Gl-QM425bv8}"
export TELEGRAM_CHAT_ID="${TELEGRAM_CHAT_ID:-1398178666}"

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
  bash "$script_dir/rotate_currentdate_logs.sh"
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
