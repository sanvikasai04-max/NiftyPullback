#!/usr/bin/env bash
set +x
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root_dir="$(cd "$script_dir/.." && pwd)"
active_logs="$script_dir/logs"
active_state="$script_dir/state"
archive_root="$root_dir/currentdate_logs"
date_marker="$archive_root/.active_date"
today="$(TZ=Asia/Kolkata date +%F)"

write_marker() {
  local path="$1" value="$2" temporary
  temporary="$archive_root/.marker.$$"
  printf '%s\n' "$value" > "$temporary"
  mv -f "$temporary" "$path"
}

ensure_active_dirs() {
  local last_date archived_broker_state
  mkdir -p "$active_logs" "$active_state"
  if [[ -f "$archive_root/.last_archived_date" ]]; then
    last_date="$(<"$archive_root/.last_archived_date")"
    if [[ "$last_date" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]]; then
      archived_broker_state="$archive_root/$last_date/state/broker_order.json"
      if [[ -f "$archived_broker_state" && ! -e "$active_state/broker_order.json" ]]; then
        cp -p "$archived_broker_state" "$active_state/broker_order.json"
      fi
    fi
  fi
}

mkdir -p "$archive_root"
if [[ ! -f "$date_marker" ]]; then
  ensure_active_dirs
  write_marker "$date_marker" "$today"
  echo "Initialized active log date: $today"
  exit 0
fi

active_date="$(<"$date_marker")"
[[ "$active_date" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]] || {
  echo "Invalid active date marker: $date_marker" >&2
  exit 1
}

if [[ "$active_date" == "$today" ]]; then
  ensure_active_dirs
  echo "Keeping $today logs and state in the active folders."
  exit 0
fi

archive_dir="$archive_root/$active_date"
for name in logs state; do
  source_dir="$script_dir/$name"
  archived_dir="$archive_dir/$name"
  if [[ -e "$source_dir" && ! -d "$source_dir" ]]; then
    echo "Expected a directory at $source_dir; refusing to rotate." >&2
    exit 1
  fi
  if [[ -e "$source_dir" && -e "$archived_dir" ]]; then
    echo "Both active and archived $name exist for $active_date; refusing to overwrite." >&2
    exit 1
  fi
done

mkdir -p "$archive_dir"
for name in logs state; do
  source_dir="$script_dir/$name"
  archived_dir="$archive_dir/$name"
  if [[ -d "$source_dir" && ! -e "$archived_dir" ]]; then
    mv "$source_dir" "$archived_dir"
  fi
done

write_marker "$archive_root/.last_archived_date" "$active_date"
write_marker "$date_marker" "$today"
ensure_active_dirs

# Keep the tracked empty-folder placeholders in the fresh active log tree.
for name in entries monitor nifty_fetch telegram; do
  mkdir -p "$active_logs/$name"
  touch "$active_logs/$name/.gitkeep"
done

echo "Archived $active_date logs and state; active date is now $today."
