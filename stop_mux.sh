#!/usr/bin/env bash
set +x
set -euo pipefail
session="${NIFTY_MONITOR_TMUX_SESSION:-nifty_pullback}"
root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[[ "$session" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'Invalid tmux session name' >&2; exit 2; }
command -v tmux >/dev/null || { echo 'Install tmux first' >&2; exit 2; }

workspace_worker_pids() {
  local proc pid arg match
  local -a argv
  for proc in /proc/[0-9]*; do
    [[ -r "$proc/cmdline" ]] || continue
    pid="${proc##*/}"
    mapfile -d '' -t argv < "$proc/cmdline" 2>/dev/null || continue
    match=0
    for arg in "${argv[@]}"; do
      if [[ "$arg" == "$root_dir/live/shared_file_monitor.py" ||
            "$arg" == "$root_dir/live/nifty_fetch/fetch.py" ]]; then
        match=1
        break
      fi
    done
    (( match )) && printf '%s\n' "$pid"
  done
}

had_session=0
if tmux has-session -t "=$session" 2>/dev/null; then
  had_session=1
  panes="$(tmux list-panes -s -t "=$session" -F '#{pane_id}' 2>/dev/null || true)"
  while IFS= read -r pane; do
    [[ "$pane" =~ ^%[0-9]+$ ]] || continue
    tmux send-keys -t "$pane" C-c 2>/dev/null || true
  done <<< "$panes"
  for ((attempt=0; attempt<10; attempt++)); do
    tmux has-session -t "=$session" 2>/dev/null || break
    sleep 0.5
  done
  tmux kill-session -t "=$session" 2>/dev/null || true
fi

# tmux can exit before its timeout/Python descendants. Match exact script
# arguments under this workspace, so other bots and services are untouched.
mapfile -t workers < <(workspace_worker_pids)
had_workers=${#workers[@]}
for pid in "${workers[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
for ((attempt=0; attempt<10; attempt++)); do
  mapfile -t workers < <(workspace_worker_pids)
  ((${#workers[@]} == 0)) && break
  sleep 0.5
done
mapfile -t workers < <(workspace_worker_pids)
for pid in "${workers[@]}"; do kill -KILL "$pid" 2>/dev/null || true; done
if (( had_session || had_workers )); then
  echo "Stopped NIFTY mux and workspace workers: $session"
else
  echo "NIFTY mux is not running: $session"
fi
