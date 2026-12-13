#!/usr/bin/env bash
# Reuse the collector's file; never start another Dhan collector.
set +x
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
export TZ=Asia/Kolkata
export PYTHONDONTWRITEBYTECODE=1
if [[ -z "${NIFTY_REFERENCE_ROOT:-}" ]]; then
  search_dir="$ROOT_DIR"
  while [[ "$search_dir" != / ]]; do
    if [[ -d "$search_dir/OptionsGreeksEngine_2/niftyohlcdata" ]]; then
      export NIFTY_REFERENCE_ROOT="$search_dir/OptionsGreeksEngine_2"
      break
    fi
    search_dir="$(dirname "$search_dir")"
  done
  if [[ -z "${NIFTY_REFERENCE_ROOT:-}" ]]; then
    for candidate in /root/optionsgreekspro/OptionsGreeksEngine_2 "$HOME/optionsgreekspro/OptionsGreeksEngine_2"; do
      if [[ -d "$candidate/niftyohlcdata" ]]; then
        export NIFTY_REFERENCE_ROOT="$candidate"
        break
      fi
    done
  fi
fi
# Source trusted assignment-only config; keep secrets off argv and logs.
if [[ -n "${MONITOR_ENV_FILE:-}" ]]; then
  set -a
  source "$MONITOR_ENV_FILE"
  set +a
elif [[ -f "$SCRIPT_DIR/telegram_config.sh" ]]; then
  export MONITOR_ENV_FILE="$SCRIPT_DIR/telegram_config.sh"
  set -a
  source "$MONITOR_ENV_FILE"
  set +a
elif [[ -z "${TELEGRAM_BOT_TOKEN:-}" || -z "${TELEGRAM_CHAT_ID:-}" ]]; then
  reference_config="${NIFTY_REFERENCE_ROOT:-}/liveunbunt/trade_config.sh"
  if [[ -f "$reference_config" ]]; then
    set -a
    source "$reference_config"
    set +a
  fi
fi
set +x
PYTHON_BIN="${PYTHON_BIN:-python3}"
if [[ -z "${NIFTY_DATA_DIR:-}" && -n "${NIFTY_REFERENCE_ROOT:-}" ]]; then
  export NIFTY_DATA_DIR="$NIFTY_REFERENCE_ROOT/niftyohlcdata"
fi
export NIFTY_MONITOR_LOG_DIR="${NIFTY_MONITOR_LOG_DIR:-$SCRIPT_DIR/logs}"
export NIFTY_MONITOR_STATE_DB="${NIFTY_MONITOR_STATE_DB:-$SCRIPT_DIR/state/pullback_alerts.sqlite3}"
# Keep the launcher lock aligned with Python's explicit path overrides.
path_option=""
for arg in "$@"; do
  if [[ -n "$path_option" ]]; then
    export "$path_option=$arg"
    path_option=""
    continue
  fi
  case "$arg" in
    --state-db) path_option=NIFTY_MONITOR_STATE_DB ;;
    --log-dir) path_option=NIFTY_MONITOR_LOG_DIR ;;
    --state-db=*) export NIFTY_MONITOR_STATE_DB="${arg#*=}" ;;
    --log-dir=*) export NIFTY_MONITOR_LOG_DIR="${arg#*=}" ;;
  esac
done
# Optional detached mode; the child reuses this same foreground launcher.
if [[ "${1:-}" == "--background" ]]; then
  shift
  command -v tmux >/dev/null || { echo "Install tmux: sudo apt install tmux" >&2; exit 1; }
  session="${NIFTY_MONITOR_TMUX_SESSION:-nifty_pullback}"
  [[ "$session" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo "Invalid tmux session name." >&2; exit 1; }
  if tmux has-session -t "=$session" 2>/dev/null; then
    echo "Monitor tmux session already exists: $session"
    echo "Attach: tmux attach -t $session"
    exit 0
  fi
  # A pre-existing tmux server need not inherit newly exported credentials.
  # Pass only a trusted config FILE path, never tokens on the command line.
  config_file="${MONITOR_ENV_FILE:-${NIFTY_REFERENCE_ROOT:-}/liveunbunt/trade_config.sh}"
  [[ -f "$config_file" ]] || {
    echo "Background mode needs MONITOR_ENV_FILE or the reference liveunbunt/trade_config.sh." >&2
    exit 1
  }
  config_file="$(cd "$(dirname "$config_file")" && pwd)/$(basename "$config_file")"
  mkdir -p "$NIFTY_MONITOR_LOG_DIR"
  launcher_log="$NIFTY_MONITOR_LOG_DIR/nifty_launcher_$(date +%F).log"
  worker_env=(env
    "MONITOR_ENV_FILE=$config_file"
    "PYTHON_BIN=$PYTHON_BIN"
    "NIFTY_MONITOR_LOG_DIR=$NIFTY_MONITOR_LOG_DIR"
    "NIFTY_MONITOR_STATE_DB=$NIFTY_MONITOR_STATE_DB")
  [[ -z "${NIFTY_REFERENCE_ROOT:-}" ]] || worker_env+=("NIFTY_REFERENCE_ROOT=$NIFTY_REFERENCE_ROOT")
  [[ -z "${NIFTY_DATA_DIR:-}" ]] || worker_env+=("NIFTY_DATA_DIR=$NIFTY_DATA_DIR")
  printf -v worker_command '%q ' "${worker_env[@]}" bash "$SCRIPT_DIR/nifty_pullback_monitor.sh" "$@"
  printf -v quoted_log '%q' "$launcher_log"
  worker_command="set -o pipefail; $worker_command 2>&1 | tee -a $quoted_log"
  printf -v tmux_command '%q ' bash -c "$worker_command"
  # Preserve relative --file/--state-db/--log-dir and virtualenv paths supplied
  # from the caller's directory; the launcher's own paths are already absolute.
  window_id="$(tmux new-session -d -s "$session" -c "$PWD" -P -F '#{window_id}' "$tmux_command")"
  if [[ "$window_id" =~ ^@[0-9]+$ ]]; then
    tmux set-option -w -t "$window_id" remain-on-exit off 2>/dev/null || true
  fi
  echo "Started detached tmux session: $session"
  echo "Stop: bash \"$SCRIPT_DIR/tmux_pullback_stop.sh\""
  echo "Launcher log: $launcher_log"
  exit 0
fi
# Offline checks and replay never send Telegram and work outside market hours.
for arg in "$@"; do
  case "$arg" in
    --check|--replay-at|--replay-at=*|--help|-h)
      exec "$PYTHON_BIN" -B -u "$SCRIPT_DIR/shared_file_monitor.py" "$@"
      ;;
  esac
done
command -v flock >/dev/null || { echo "Install util-linux (flock)." >&2; exit 1; }
command -v timeout >/dev/null || { echo "Install GNU coreutils (timeout)." >&2; exit 1; }
mkdir -p "$NIFTY_MONITOR_LOG_DIR" "$(dirname "$NIFTY_MONITOR_STATE_DB")"
exec 9>"${NIFTY_MONITOR_STATE_DB}.lock"
flock -n 9 || { echo "A pullback monitor is already running for this state database." >&2; exit 1; }
remaining="$(
  "$PYTHON_BIN" -B -c 'from datetime import datetime; from zoneinfo import ZoneInfo; n=datetime.now(ZoneInfo("Asia/Kolkata")); print(max(0,int((n.replace(hour=15,minute=30,second=0,microsecond=0)-n).total_seconds())))'
)"
if (( remaining <= 0 )); then
  echo "15:30 IST cutoff has passed; monitor not started."
  exit 0
fi
echo "NIFTY file monitor: 09:14-15:30 IST. Ctrl+C stops this reader only."
status=0
timeout --signal=TERM --kill-after=5s "${remaining}s" \
  "$PYTHON_BIN" -B -u "$SCRIPT_DIR/shared_file_monitor.py" "$@" || status=$?
if (( status == 124 || status == 143 )); then
  echo "Monitor stopped at session cutoff."
  exit 0
fi
exit "$status"
