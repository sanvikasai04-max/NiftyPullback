# Shared-file NIFTY Telegram monitor

Run the existing NIFTY collector as usual. This reader never requests Dhan data
or modifies its workbook. It uses this workspace's current live adapter and
strategy. Your existing backtest changes are untouched.

## Ubuntu startup

From this workspace:

    python3 -m pip install -r live/monitor_requirements.txt
    export NIFTY_REFERENCE_ROOT="/path/to/OptionsGreeksEngine_2"
    bash live/nifty_pullback_monitor.sh --check
    bash live/nifty_pullback_monitor.sh

Your server's data location is:

    /root/optionsgreekspro/OptionsGreeksEngine_2/niftyohlcdata

The reader looks for the current and previous monthly files there, for example
nifty_2026_dec_1min.xlsx and nifty_2026_nov_1min.xlsx, sheet 1min. Both the shell
and direct Python reader recognize the supplied server workspace as a fallback
when ancestor discovery does not find a workspace. An explicit environment path
still takes priority:

    export NIFTY_REFERENCE_ROOT=/root/optionsgreekspro/OptionsGreeksEngine_2
    export NIFTY_DATA_DIR=/root/optionsgreekspro/OptionsGreeksEngine_2/niftyohlcdata

The collector's DD-MM-YYYY HH:MM timestamps are parsed day-first as IST.
The server may remain on UTC: the schedule, file comparison and Telegram times
use Asia/Kolkata explicitly. No server-wide timezone change is needed.

## Start and stop (no menus)

From this terminal workspace (not the collector's directory):

    bash live/tmux_pullback_start.sh
    bash live/tmux_pullback_stop.sh

The start script immediately starts Telegram monitoring in the background.
The stop script immediately stops this monitor. There are no choices to select.
These scripts never stop the collector's live/entry sessions or kill all sessions.

Stop sends Ctrl+C to the exact monitor session first, waits up to five seconds,
then removes only that session if it did not close. Pane IDs are resolved before
sending Ctrl+C; a session name is not incorrectly used as a pane ID. Stopping an
already stopped monitor or a pane that just exited is harmless.

The command above runs in the foreground. For a detached tmux session that
survives closing the terminal/SSH connection, run:

    bash live/nifty_pullback_monitor.sh --background

This creates a separate session named nifty_pullback without changing the
existing collector's live/entry sessions. Repeating the command does not start
a second copy. Control it with:

    tmux attach -t nifty_pullback
    bash live/tmux_pullback_stop.sh
    tail -f live/logs/nifty_monitor_YYYY-MM-DD.log

While attached, Ctrl+B followed by D detaches and leaves the monitor running.
Ctrl+C stops the monitor. The normal 15:30 IST cutoff still applies; tmux does
not keep monitoring after the cutoff or automatically restart it the next day.
NIFTY_MONITOR_TMUX_SESSION can override the session name.

Background mode uses live/telegram_config.sh when present, or a custom
MONITOR_ENV_FILE / reference trade_config.sh.
It preserves the caller's working directory so relative source/log/state paths
and relative virtualenv paths work the same way as foreground mode.
It passes the config path rather than secret values to tmux, avoiding reliance
on an old tmux server's credential environment. Launcher errors and output are
also saved to live/logs/nifty_launcher_YYYY-MM-DD.log.

The launcher searches ancestors for OptionsGreeksEngine_2 automatically when
both workspaces share a parent. Set NIFTY_REFERENCE_ROOT if the Ubuntu layout
differs. It discovers the current and previous monthly workbooks in
niftyohlcdata, reads the 1min sheet and understands ISO and DD-MM-YYYY timestamps.
For another location, set NIFTY_DATA_DIR or pass exact paths:

    bash live/nifty_pullback_monitor.sh --file "/path/current.xlsx" "/path/previous.xlsx"

Telegram credentials supplied by the user are hardcoded in the local
live/telegram_config.sh file. It is excluded from Git. Copy this private file
to the same live/ folder on the server as well; a normal Git push/clone will
not include it. On Ubuntu set its permissions with:

    chmod 600 live/telegram_config.sh

The launcher loads it automatically, including under tmux. An explicitly set
MONITOR_ENV_FILE takes priority. If neither local config is present, existing
environment credentials or the reference liveunbunt/trade_config.sh are used.
Credential values are never printed, placed in Telegram text logs, or passed
on argv. This reader does not need a Dhan token.

## Session behavior

- All times are Asia/Kolkata, independent of the host timezone.
- If launched early, wait until 09:14 IST; stop at 15:30 that same day.
- Weekends are skipped. --allow-weekend is available for a confirmed special
  regular-hours session. Weekday holidays cannot produce alerts without fresh data.
- Inspect each new minute from second 05, after the collector's usual second 02.
  Retry file changes every two seconds while waiting for an update.
- If the file is absent/empty or today's completed data has not appeared, keep
  running and retry once per minute. Automatically resume when data is ready.
  The 15:30 cutoff still applies while waiting.
- Replay at most once per fresh completed minute, including when no signal exists.
- A file lock prevents overlapping launchers using the same state database.
- GNU timeout sends TERM at the 15:30 cutoff, including during blocked I/O.
  An unresponsive process is killed after five further seconds.
- Ctrl+C stops this reader only; the shared collector is untouched.

The opening-candle issue in older files has been fixed in the collector by the
user. This monitor is intended for new sessions from December 14, 2026 onward.
It never repairs old files or invents missing candles.

Optional weekday cron startup (not installed automatically): cron uses the
server's clock, unlike the monitor's explicit IST clock. If the server timezone
is UTC, 03:44 UTC is 09:14 IST; use:

    44 3 * * 1-5 NIFTY_REFERENCE_ROOT=/root/optionsgreekspro/OptionsGreeksEngine_2 /bin/bash /path/to/NIFTY_Terminal_Workspace/live/nifty_pullback_monitor.sh >>/tmp/nifty_pullback_launcher.log 2>&1

If the server timezone is IST, use 14 9 instead. Confirm the server timezone
before adding cron; do not assume that setting TZ inside a script changes cron's
trigger time. The monitor itself still waits/stops using IST in either case.

## Signal timing

The collector publishes completed candles only. The strategy requires the next
candle's actual opening price. This reader waits for that entry candle to become
available, then exposes only its OPEN to live.decision(); its HLC are excluded.
No current LTP or previous close is substituted for an unknown opening price.

Example: signal candle 09:26, modeled entry open 09:27. The collector publishes
the completed 09:27 candle around 09:28:02; confirmation occurs around 09:28:05.
Alerts include signal time, modeled entry time/price, SL, setup and confirmation
time. They are delayed shadow notifications, not broker executions. Exact
opening-minute alerts would need a separate current-minute open/tick feed.
An entry candle unavailable before the 15:30 cutoff cannot trigger an alert.

Telegram includes separate full-date IST timestamps to the second for:
data file update, monitor data read, signal detection and Telegram send start.
The file-update timestamp is the shared file's saved modification time, not a
claimed Dhan API fetch time. The reader cannot infer an exact broker fetch time
or Telegram delivery/receipt time from this workbook.

Every genuine monitor process start sends a MONITOR STARTED notification.
Fresh entry and modeled exit notifications are both enabled by default.
Exit messages include the original entry price, exit time/price, exit reason
and net index points. --entries-only disables exit notifications if desired;
--include-exits is retained as an explicit enable flag. No mode places orders.
Starting before 09:14 sends the startup notification and then waits for the
monitoring window. Startup is not sent when the session is already closed.

## Feed validation

Today's completed candles must be contiguous from 09:15. Stale data, live gaps,
duplicates and invalid OHLC block alerts. Files changed during a read are retried.
Forming/future candles are excluded. Restarting does not send old historical
alerts: only the fresh expected minute is eligible.

Previous-day context requires the latest prior regular session to have all 375
candles and be within four calendar days, matching the existing strategy. Prefer
a complete shared session. If it is incomplete, packaged NIFTY_YEAR_1min.csv
history can supply previous-day context only. --previous-file accepts alternate
complete local history. These files never fill today's live candles. Thus old
opening gaps need not block a new correctly collected session.

## Logs and restart behavior

Logs: live/logs/nifty_monitor_YYYY-MM-DD.log and stdout.
Telegram text log: live/logs/telegram_YYYY-MM-DD.txt, dated in IST. It includes
the full alert text, source/read/detection/send-start timestamps and statuses
SIGNAL_DETECTED, TELEGRAM_SENT, DELIVERY_UNKNOWN and DUPLICATE_SUPPRESSED.
Dry-run messages are marked DRY_RUN_NOT_SENT. The file is append-only across
restarts and is created at monitor startup, even before any signal is found.
Startup text and its STARTUP_SENT / STARTUP_DELIVERY_UNKNOWN status are included.
Each process restart sends a new startup notice; entry/exit signal IDs remain
deduplicated across restarts.
No credentials or raw network exception text are written to it. TELEGRAM_SENT
means Telegram accepted the API request, not that the recipient read it.
State: live/state/pullback_alerts.sqlite3. Overrides:
NIFTY_MONITOR_LOG_DIR and NIFTY_MONITOR_STATE_DB.
Keep the state database across restarts; use a local Linux filesystem.

An alert ID is committed before its send attempt. Successful sends are marked
sent. An ambiguous timeout is marked delivery_unknown and logged; it is not
retried automatically because Telegram may already have accepted it. A process
interruption after claiming an ID likewise suppresses automatic retries.
This prevents duplicate automatic send attempts, but is not a delivery guarantee.
Investigate TELEGRAM_DELIVERY_UNKNOWN logs manually.

## Offline checks

    bash live/nifty_pullback_monitor.sh --check
    bash live/nifty_pullback_monitor.sh --dry-run
    python3 -B live/shared_file_monitor.py --file data/NIFTY_2026_1min.csv --replay-at 2026-12-11T09:28:05
    python3 -B -m unittest discover -s live -p test_shared_file_monitor.py -v

--check inspects files and reports missing labels in their latest stored session;
it does not certify current freshness. --replay-at evaluates a historical
confirmation time. Both modes never send Telegram. --dry-run monitors during
normal session hours and logs signals without sending or claiming alert IDs.
