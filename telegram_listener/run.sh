#!/usr/bin/env bash
set +x
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root_dir="$(cd "$script_dir/.." && pwd)"
if [[ ! -f "$root_dir/start_mux.sh" && -f "$root_dir/pullbackbot/start_mux.sh" ]]; then
  root_dir="$root_dir/pullbackbot"
fi
config="$script_dir/.env"
[[ -f "$config" ]] || { echo 'Create telegram_listener/.env from .env.example first.' >&2; exit 2; }
set -a
source "$config"
set +a
[[ -n "${TELEGRAM_CONTROL_BOT_TOKEN:-}" && -n "${TELEGRAM_ADMIN_USER_IDS:-}" ]] || {
  echo 'Set TELEGRAM_CONTROL_BOT_TOKEN and TELEGRAM_ADMIN_USER_IDS in telegram_listener/.env.' >&2; exit 2;
}
unset TELEGRAM_CONTROL_BOT_TOKEN TELEGRAM_ADMIN_USER_IDS TELEGRAM_CONTROL_TMUX_SESSION
python_bin="${PYTHON_BIN:-$root_dir/.venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then python_bin="$(command -v python3 || true)"; fi
[[ -n "$python_bin" ]] || { echo 'Install Python 3 or set PYTHON_BIN in telegram_listener/.env.' >&2; exit 2; }
export PULLBACK_ROOT="$root_dir"
exec "$python_bin" -B -u "$script_dir/listener.py"
