# NIFTY SMC57 — terminal-only workspace

SMC59 is available with `--profile SMC59` in both backtest and live. Its revised common structural-quality veto uses direction-based continuation/countertrend measurements across setups and runs after SMC57 and SMC58 in the same `strategy_filters.py`; SMC59 is the default; no profile argument is needed. December-only integration validation passed: SMC59 and SMC58 both produce 19 entries, 12 winners, 7 losses and +747.05 points, with all retained trades identical. Signal-time prefix features and targeted live/restart parity passed. No four-year SMC59 run was performed.

Default profile: **SMC59_COMMON_STRUCTURAL_QUALITY**. SMC59 includes all SMC56, SMC57 and SMC58 protections. The following four-year figures describe the validated SMC57 baseline. Fresh four-year validation passed on 926 sessions: **1,633 entries, 486 winners, 1,147 losses, +15,771.63 index points**. Relative to SMC56, exactly 12 losses were removed; no winners, retained trades or entry identities changed, and no new entries appeared. December 2026: 20 entries, 12 winners, 8 losses, +730.45 points.

Backtest and live share `backtest/strategy_filters.py`. It contains SMC57 `ConsolidationGate` and SMC58 `MajorRangeGate`; future filters belong in this same module. SMC57 preserves all SMC56 entry, priority, switching and trade-management conditions. Its gate runs only for an otherwise-qualified fresh entry while flat and outside the daily lock. It uses completed candles, resets per session, and live reconstructs the lock by replaying completed session history after restart. Block and release events print to the terminal. No broker orders are enabled.

SMC58 runs consolidation protection first, then the supplied major swing range rejection. Select it in either CLI with `--profile SMC58`; CORE, SMC56 and SMC57 remain available. SMC58 remains available for optional regression comparison. December-only regression passed: SMC56 22 entries/12 wins/10 losses/+695.40; SMC57 20/12/8/+730.45; SMC58 19/12/7/+747.05. All retained trades are identical. Run `python -B backtest/validate_smc57.py --december` for the same in-memory comparison and targeted live/restart checks. No four-year SMC58 regression was run for this integration.

Select the unchanged baseline with `python -B backtest/backtest.py --profile SMC56`. Run the fresh in-memory acceptance comparison with `python -B backtest/validate_smc57.py`; it generates no result files. SMC59 is also the live adapter default; `--profile SMC56` remains available there.

Final historical regression: **1,645 trades, 486 wins, 1,159 losses, +15,591.33 NIFTY index points**. The complete fresh OHLC replay matches the frozen SMC56 ledger on all 1,645 trade identities and trade fields. This is historical, in-sample research parity, not a guarantee of future results or live order parity.

## Folders

- `data/`: four yearly one-minute NIFTY OHLC CSVs (2023–2026).
- `backtest/backtest.py`: shared strategy engine, candidate generation, filters, exits, and terminal CLI.
- `backtest/_engine/`: required private legacy modules/configuration. Retained to preserve tested behaviour; do not move individual files.
- `live/live.py`: same SMC56 engine, with completed-candle validation, observed opening price, offline replay and optional Telegram shadow alerts.
- `doc/`: latest illustrated SMC56 PDF, static data coverage and precision documentation, regression validation.

No archived trade ledgers, Excel sheets, databases, broker credentials, or output folders are needed or included. Backtests read the candle CSVs afresh, use memory for calculations and print the results; no report, cache or Python bytecode files are created by normal execution. Static `doc/data_coverage.csv` supplies known session gaps for prior-day context, not trading outcomes.

## Install (Windows PowerShell)

Extract the ZIP, open PowerShell inside `NIFTY_Terminal_Workspace`, and install dependencies. Python 3.13.5 was used for validation on Linux; Windows has not been separately tested.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Use your installed Python or activate the virtual environment before running the following commands.

```powershell
.\.venv\Scripts\Activate.ps1
```

## Run from CSV — terminal output only

Before each backtest, the program checks `data/nifty_2026_dec*.xlsx` (case insensitive) and adds complete December 2026 trading dates missing from `data/NIFTY_2026_1min.csv`. Dates already present are left unchanged, including partial dates; repeated runs do not duplicate them. The Excel files stay unchanged. Incomplete or invalid new sessions are skipped with a message. Install the updated requirements for Excel support (`python -m pip install -r requirements.txt`). Close the master CSV in Excel before running so Windows can replace it safely. If replacement is denied but direct writing is allowed, the program keeps a `.bak` copy before writing. If the master is fully locked, the backtest continues using the merged data in memory and prints that the master was not saved; release the lock and run again to save the missing dates. This startup step updates the master CSV; the backtest itself still prints results without report files.

```powershell
# All four years (default SMC59 profile)
python -B backtest/backtest.py
# One year
python -B backtest/backtest.py --year 2026
# One month
python -B backtest/backtest.py --year 2026 --month 9
# Equivalent month syntax
python -B backtest/backtest.py --month sep2026
# One trading day (includes individual trades)
python -B backtest/backtest.py --date 2026-12-11 --print-entries
# One month, including ACTUAL EXECUTED TRADES (ONLY FILLED ENTRIES)
python -B backtest/backtest.py --year 2026 --month 12 --print-trades
# One year, including ACTUAL EXECUTED TRADES (ONLY FILLED ENTRIES)
python -B backtest/backtest.py --year 2026 --print-trades
# Show generated pullback candidates and their standalone hypothetical results
python -B backtest/backtest.py --year 2026 --month 12 --show-candidates --simulate-candidates
# Single CPU worker for a small machine
python -B backtest/backtest.py --year 2026 --workers 1




python -B backtest/backtest.py --year 2026 --month 12 --print-trades
python -B backtest/backtest.py --year 2026 --print-trades


#for pullback info:
python -B backtest/backtest.py --date 2026-12-07 --workers 1 --print-entries --no-pullback-cap --show-candidates --simulate-candidates

```

Monthly and yearly runs print the actual filled trade table only when `--print-trades` (or its alias `--print-entries`) is supplied. A one-day run prints it automatically. For a one-day run, use `--date YYYY-MM-DD`. Run these commands from `NIFTY_SMC56_FINAL_Workspace_15591/NIFTY_Terminal_Workspace`.

For a completed day not yet present in `data/NIFTY_2026_1min.csv`, the dated
command reads `data/nifty_2026_dec_1min.xlsx` (or the matching month in
`live/nifty_fetch/`) automatically. It requires all 375 regular candles from
09:15 through 15:29, reads the workbook without editing it, and keeps the
historical CSV unchanged. Use `--live-workbook PATH` to select a specific
completed monthly workbook.

For an in-progress day, the same `--date YYYY-MM-DD --print-entries` command
reads the available consecutive NIFTY candles and prints completed exits and
the current open entry with its NIFTY stop. It labels this as a partial live
snapshot and does not report final daily P/L. Run it again after new candles
arrive to refresh the snapshot.

The validated December command (`python -B backtest/backtest.py --year 2026 --month 12`) should end with:

```
TOTAL 19 W=12 L=7 FLAT=0 NET=747.05 INDEX POINTS
Terminal only: no report files or cached results written.
```

Monthly, yearly and setup summaries are always printed. Daily summary is printed for up to 31 selected sessions. The annual 2026 data starts March 2 and ends December 11. Each regular session has exactly 375 completed, start-labelled IST candles (09:15–15:29). Known incomplete sessions are excluded. Modeled entries use the next-minute index open; costs are 2 index points per trade. Results are index points, not option premium points or rupees.

Custom data: `python -B backtest/backtest.py --data data/new.csv --date 2026-12-11`. Required columns: `datetime,open,high,low,close`. Include the previous complete session where possible for previous-day context. Do not duplicate sessions across files. Custom datasets will not necessarily reproduce the packaged benchmark.

## Live shadow adapter

Same candidate and position logic as the backtest; no order routing. Check historical prefix behaviour:

```powershell
python -B live/live.py --replay-at 2026-12-11T09:27:00
python -B live/live.py --replay-at 2026-12-11T10:15:00
```

To monitor a separately configured live feed:

```powershell
python -B live/live.py --completed data/today_completed.csv --open-json data/opening.json --previous data/previous_session.csv --watch
```

Completed CSV contains only closed one-minute candles from 09:15. Previous CSV should include the prior complete session. The independent feed must supply current minute opening observations in JSON, with `status: success`, `source: broker_candle_open`, `datetime` (IST minute), `open` (index price), and `published_epoch` (actual publication epoch seconds). A stale observation or unfinished candle is rejected. The default evaluation window is 15 seconds. For optional SHADOW-only Telegram alerts add `--telegram` and set `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` in the environment. Credentials are not included.

This adapter is not a production broker bot. It does not route orders, select option contracts, reconcile fills, or track actual intraminute stop execution. Historical parity does not prove incremental/live execution parity. Complete broker integration, paper testing and independent live validation are still required before trading real money.
