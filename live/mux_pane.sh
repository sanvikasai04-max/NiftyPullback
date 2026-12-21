#!/usr/bin/env bash
# Leave a pane open after a worker exits so startup errors remain visible.
set +x
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
role="${1:?Expected fetch or monitor}"
mode="${2:?Expected paper or live}"
bash "$script_dir/run_mux_worker.sh" "$role" "$mode"
status=$?
printf '\nNIFTY %s worker stopped (exit %s). Review the message above.\n' "$role" "$status"
printf 'Detach: Ctrl-b then d. Stop both windows: bash stop_mux.sh\n'
exec bash --noprofile --norc -i
