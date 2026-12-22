#!/usr/bin/env bash
set +x
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root_dir="$(cd "$script_dir/.." && pwd)"
mode="${2:-paper}"
[[ "$mode" == paper || "$mode" == live ]] || { echo 'Invalid mode' >&2; exit 2; }
set -a
source "$root_dir/start_mux.sh" --env-only
set +a
set +x
export NIFTY_DATA_DIR="$script_dir/nifty_fetch"
export PYTHONDONTWRITEBYTECODE=1
python_bin="${PYTHON_BIN:-python3}"
if [[ "$python_bin" == python3 && -x "$root_dir/.venv/bin/python" ]]; then
  python_bin="$root_dir/.venv/bin/python"
fi
[[ -n "${DHAN_DATA_CLIENT_ID:-${DHAN_CLIENT_ID:-${DHAN_TRADE_CLIENT_ID:-}}}" && -n "${DHAN_DATA_ACCESS_TOKEN:-${DHAN_ACCESS_TOKEN:-${DHAN_TRADE_ACCESS_TOKEN:-}}}" ]] || {
  echo 'Set Dhan data client ID and token in the credentials config' >&2; exit 2;
}
if [[ "$mode" == live ]]; then
  [[ -n "${DHAN_TRADE_CLIENT_ID:-}" && -n "${DHAN_TRADE_ACCESS_TOKEN:-}" ]] || {
    echo 'Live mode requires DHAN_TRADE_CLIENT_ID and DHAN_TRADE_ACCESS_TOKEN' >&2; exit 2;
  }
fi
case "${1:-}" in
  preflight)
    PYTHONPATH="$root_dir${PYTHONPATH:+:$PYTHONPATH}" "$python_bin" -B -c 'import pandas, openpyxl, dhanhq, requests, joblib, sklearn; from backtest.backtest import _load_live_quality_model; _load_live_quality_model()'
    if [[ "$mode" == live ]]; then
      "$python_bin" -B "$script_dir/broker.py" --refresh-master "$script_dir/broker_data/nifty_options.csv"
    elif ! "$python_bin" -B "$script_dir/broker.py" --refresh-master "$script_dir/broker_data/nifty_options.csv"; then
      echo "Paper option marks unavailable until NIFTY option master refresh succeeds; index alerts continue." >&2
    fi
    echo "NIFTY $mode preflight passed; bundled Excel will only be read."
    ;;
  fetch)
    exec "$python_bin" -B -u "$script_dir/nifty_fetch/fetch.py" --reference "$root_dir/data"
    ;;
  eod)
    exec "$python_bin" -B -u "$script_dir/nifty_fetch/fetch.py" --reference "$root_dir/data" --eod-compare "${@:3}"
    ;;
  monitor)
    # The previous complete session can be read from the original workbook
    # when this private OHLC workbook has not yet been initialized.
    exec bash "$script_dir/nifty_pullback_monitor.sh" --mode "$mode"
    ;;
  *) echo 'Expected preflight, fetch, eod, or monitor worker' >&2; exit 2 ;;
esac
