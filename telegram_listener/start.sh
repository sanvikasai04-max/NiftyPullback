#!/usr/bin/env bash
set +x
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root_dir="$(cd "$script_dir/.." && pwd)"
if [[ ! -f "$root_dir/start_mux.sh" && -f "$root_dir/pullbackbot/start_mux.sh" ]]; then
  root_dir="$root_dir/pullbackbot"
fi
config="$script_dir/.env"
action="${1:-start}"
session="pullback_telegram_listener"
token_configured=""
admins_configured=""
if [[ -f "$config" ]]; then
  set -a
  source "$config"
  set +a
  session="${TELEGRAM_CONTROL_TMUX_SESSION:-$session}"
  [[ -n "${TELEGRAM_CONTROL_BOT_TOKEN:-}" ]] && token_configured=1
  [[ -n "${TELEGRAM_ADMIN_USER_IDS:-}" ]] && admins_configured=1
fi
unset TELEGRAM_CONTROL_BOT_TOKEN TELEGRAM_ADMIN_USER_IDS TELEGRAM_CONTROL_TMUX_SESSION
[[ "$session" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'Invalid listener tmux session name' >&2; exit 2; }
command -v tmux >/dev/null || { echo 'Install tmux first' >&2; exit 2; }
case "$action" in
  start)
    [[ -f "$config" ]] || { echo 'Create telegram_listener/.env from .env.example first.' >&2; exit 2; }
    [[ "$token_configured" == 1 && "$admins_configured" == 1 ]] || {
      echo 'Set TELEGRAM_CONTROL_BOT_TOKEN and TELEGRAM_ADMIN_USER_IDS in telegram_listener/.env.' >&2; exit 2;
    }
    if tmux has-session -t "=$session" 2>/dev/null; then
      echo "Telegram listener is already running: $session"
    else
      tmux new-session -d -s "$session" -n listener -c "$root_dir" "bash '$script_dir/run.sh'"
      echo "Started Pullback Telegram listener: $session"
    fi
    ;;
  stop)
    if tmux has-session -t "=$session" 2>/dev/null; then
      tmux send-keys -t "=$session" C-c 2>/dev/null || true
      sleep 1
      tmux kill-session -t "=$session" 2>/dev/null || true
      echo "Stopped Pullback Telegram listener: $session"
    else
      echo "Telegram listener is not running: $session"
    fi
    ;;
  status)
    if tmux has-session -t "=$session" 2>/dev/null; then
      echo "Telegram listener is running: $session"
    else
      echo "Telegram listener is stopped: $session"
    fi
    ;;
  *) echo 'Usage: bash telegram_listener/start.sh [start|stop|status]' >&2; exit 2 ;;
esac
