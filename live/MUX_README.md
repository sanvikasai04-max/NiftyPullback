# NIFTY mux in this workspace

This launcher needs no other project folder. Keep the existing `data/` folder
when copying this workspace to the server. Its December 2026 workbook seeds
the private live workbook; future months are fetched from Dhan.

The root `start_mux.sh` loads private runtime values from
`telegram_listener/runtime.env` in the workspace or its parent directory. This
supports a listener folder beside the Pullback workspace. Create this ignored file from
`telegram_listener/runtime.env.example` on the server, then set the Dhan and
alert-bot credentials there. The Telegram listener updates the Dhan access
tokens there without editing tracked shell scripts. Keep the file private;
`start_mux.sh` never asks for credentials.
The separate Telegram control listener and command setup are documented in
`telegram_listener/README.md`.

On Debian/Ubuntu, set up the project's Python environment once. The launcher
uses `.venv/bin/python` for both workers when it is present, even if an older
server copy of `start_mux.sh` still says `PYTHON_BIN=python3`.

```bash
cd /root/optionsgreekspro/pullbackbot
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
./start_mux.sh
```

```bash
cd /path/to/NIFTY_Terminal_Workspace
bash start_mux.sh
bash tmux_monitor.sh
bash tmux_monitor.sh --follow
bash stop_mux.sh
```

The start command returns to your shell; the workers run in the background.
`tmux_monitor.sh` shows both panes and recent logs without attaching.
`--follow` refreshes the view every three seconds; Ctrl+C stops only the view.
Worker windows stay open after an error so the message remains visible.
If the market is closed, the workers stop normally; run `bash stop_mux.sh`
before starting a fresh session the next trading day.

Use `bash start_mux.sh live` only when you want real broker orders. The
launcher prompts for a mode when run interactively with no argument.
It starts a NIFTY fetch window and a mode window in one tmux session. Paper
sends Telegram only. Live mode buys one listed lot of the nearest expiry
NIFTY option at the strike selected by `OPTION_OTM_OFFSET_POINTS` in
`live/broker.py`. It is currently 100 points OTM: CE uses ATM + 100 and PE
uses ATM - 100. Set the declaration to `0.0` to return to ATM. Paper option
marks use the same selector. The bot exits when the strategy's NIFTY index
exit or trailing condition is confirmed.

The fetcher requests only security ID 13, interval 1, with `oi=False`. It
stores datetime, open, high, low, and close in
`live/nifty_fetch/nifty_YEAR_mon_1min.xlsx`. On a mid-session start it
requests missing completed minutes from 09:15 through the latest completed
minute. Existing stored candles stay authoritative. It reads the packaged
history in `data/` but never edits it. At a month or year rollover it creates
the new workbook and a private copy of prior-month history if needed.
It does not fetch VIX, option OI, or a separate volume feed.
The tracked `live/nifty_fetch/seed_nifty_2026_dec_1min.xlsx` provides an
OHLC-only starting copy after deployment. The runtime workbook is ignored by
Git and receives new candles. If Dhan rejects a request, the fetch log records
its sanitized error code and reason; historical seed data alone cannot supply
today's missing candles.
Every newly saved candle gets a `CANDLE_SAVED` JSON line with its timestamp
and OHLC in `live/logs/nifty_fetch/nifty_fetch_YYYY-MM-DD.jsonl`. A polling
minute with no new candle gets `NO_NEW_CANDLE`; request failures get
`FETCH_ERROR`. Requests start on the system clock's `:00` minute boundary.
Each `FETCH_CYCLE` line records `started_at`, `finished_at`, and `duration_ms`
for that minute's request and workbook update. Entry and exit decisions go to
`live/logs/entries/entries_YYYY-MM-DD.jsonl`, Telegram messages and delivery
outcomes to `live/logs/telegram/telegram_YYYY-MM-DD.txt`, and monitor status
to `live/logs/monitor/nifty_monitor_YYYY-MM-DD.log`.
In paper and live modes, the monitor polls Dhan's best ask/bid once per
successfully checked minute while an index position is open. `PAPER MARK` or
`LIVE MARK` lines show the NIFTY move, option symbol, first observed ask,
current bid, and gross one-lot option movement. Live marks use the broker
state's contract. The tmux line is green or red; Telegram uses a green or red
circle for marks sent at most once every five minutes, with live broker status
changes sent sooner. Quote failures do not block index signals. The first ask
is observed after the delayed signal, not a fill price; fees and net P/L are
not modeled. Quote baselines are kept in
`live/state/paper_mark.json` and `live/state/live_mark.json` across restarts.
Entry alerts and marks show the NIFTY candle file update time, monitor read
time, and strategy entry-finalized time. The monitor checks from the minute
boundary once per second. After a completed candle is fetched, it checks an
active NIFTY stop from a small local candle handoff before opening the workbook
or replaying the strategy, then requests the live market exit or sends the
paper exit alert. This fast path applies to exits only; entries keep the full
strategy evaluation. Because the source is a completed one-minute candle, the
exit can run immediately after that candle is fetched, but not at the exact
intraminute crossing. The monitor also warms the workbook and prior-session
history once at startup, then adds newly fetched candles from the handoff to
its in-memory data so entry checks do not reopen the full workbook every
minute. These are local file and monitor
timestamps; the candle provider does not supply a fetch timestamp. Live alerts
and marks also show the local broker request/response times, Dhan order ID and
status, and Dhan order/exchange timestamps when returned. A fill-confirmed
status and Dhan trade update time appear only after Dhan reports `TRADED` and
its trade book returns trade details. The shown Dhan trade update time is the
latest timestamp the public API provides for the trade record; Dhan does not
provide a dedicated fill timestamp in this response. Otherwise the alert says
that fill is not confirmed. Paper alerts and marks do not include broker
order details.

The active `live/logs/` and `live/state/` folders are kept for the current
Asia/Kolkata date. Same-day restarts continue appending to that date's logs.
On the first bot start of a new date, the previous active folders move to
`currentdate_logs/YYYY-MM-DD/logs/` and `currentdate_logs/YYYY-MM-DD/state/`.
The broker order state is copied forward into the new active state folder so
an unfinished order or position is not forgotten during rotation.
After 15:31 IST on weekdays, the fetch worker makes a separate one-day Dhan
request from 09:14, saves only today's 09:15 through 15:10 NIFTY OHLC to
`live/nifty_fetch/one_dayfetch_end_of_day_YYYY-MM-DD.xlsx`, and compares every minute with today's rows in
the live workbook. It does not change the live workbook. The full per-minute
results are in `live/logs/nifty_fetch/eod_compare_YYYY-MM-DD.csv`; the daily
summary or error is in the fetch JSONL log as `EOD_COMPARE` or
`EOD_COMPARE_ERROR`. `MATCH`, `PRICE_MISMATCH`, `MISSING_LIVE`, `MISSING_EOD`,
and `MISSING_BOTH` identify the result for each minute. The CSV has both sets
of OHLC and `different_fields` to show which prices differ. One Telegram
message after 15:30 IST reports matched, mismatched, and missing minute counts;
a persisted claim prevents a restart or manual rerun from sending it twice.
This worker receives Dhan data credentials from `telegram_listener/runtime.env`
through `start_mux.sh` and `run_mux_worker.sh`.
To rerun the audit manually for a date, use
`bash live/run_mux_worker.sh eod paper --date YYYY-MM-DD` from the bot root.
Startup sends `PULLBACK + ICT STARTED` to Telegram with the selected mode.
The fetch log is written after the Excel workbook is saved. Entry and
Telegram logs are written after the broker action and Telegram send attempt,
so optional logging does not hold up either action.

Live mode refreshes a local NIFTY-only option contract master from Dhan's
public instrument list before starting, under `live/broker_data/`. No copied
master from another project is needed. If the refresh or credentials fail,
live mode does not start.

The decision uses completed 1 minute candles and is confirmed after the
entry candle closes, so the broker order is later than the model entry.
`INTERNAL_BOS_CONTINUATION`, `open_price_pullback_1`, and
`open_price_pullback_2` are disabled in both live decisions and historical
backtests. Live startup and yearly backtest output list these disabled entries.
An index based stop cannot be hosted as an option price stop at Dhan. If
the feed, monitor, machine, or API becomes unavailable while a live option
is open, inspect and manage the position manually at Dhan.
Manual Dhan exits are reconciled against the current NIFTY option position
and that contract's order book. Once Dhan reports zero quantity and no
unresolved order, the local broker state is cleared to `FLAT`, so a later
strategy entry is not blocked by an old `OPEN` or `EXIT_UNVERIFIED` record.
The monitor records a `BROKER_POSITION_RECONCILED_FLAT` event when it sees
that transition.
If Telegram refuses `/bot1 stop` or a mode switch because the broker is not
confirmed flat, it sends the last Dhan quantity, order state, and rejection or
reconciliation detail when available. Each refusal is appended to
`live/logs/telegram/control_YYYY-MM-DD.jsonl` for review.
