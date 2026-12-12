# Shared SMC57/SMC58 filter validation

## SMC59 December-only integration

Replaced the earlier setup-specific SMC59 rule with the supplied common predicate. The existing `strategy_filters.py` now uses two reusable calculations, `structure()` and `metrics()`, plus `StructuralPullbackGate`. Setup-name restrictions are removed. Countertrend means trade direction opposes channel slope (`side_sign * slope < 0`); flat channels use the continuation branch. Existing impulse, wrong-half reference, boundary buffer and protected-swing checks are retained and selected by direction rather than setup. The predicate requires depth in [0,.25], room/risk <=.40, efficiency <=.10, risk/average range >=1.50; countertrend additionally requires opening <=0, while continuation requires body/average range >=2 and room/risk <=0. The previous body-percentage and setup-specific thresholds are removed. Channels use confirmed k=10 pivots, four alternating pivots, projected boundaries and two-close buffered invalidation, without a time expiry. Signal risk uses the completed signal close. The gate chains MajorRangeGate first and uses only an in-memory session feature mapping. Replay placement, entry generation, SL, exits, switching and daily lock are unchanged. SMC59 is now the default for both CLIs, after December signal-time parity and targeted live/restart validation passed. SMC58 and older profiles remain available for comparison.

`python -B backtest/validate_smc57.py --december` passed across all nine December 2026 sessions and all four SMC profiles. SMC59 equals SMC58: 19 entries, 12 winners, 7 losses, +747.05 points; all 19 trades are identical. Full-session channel state and feature values matched completed signal-time prefixes for every otherwise-qualified candidate tested. Live adapter actions matched shared prefix replay at December 1 13:52 and December 2 11:56, and independent repeated adapter evaluations reconstructed identical state; SMC59 generated no entry at either timestamp. Short startup prefixes are handled by the supplied fewer-than-21-bars safeguard.

Only December was replayed. The supplied SMC59 four-year target (1,615 entries, 486 winners, 1,129 losses, +16,029.38) and the four reported historical loss removals were not independently verified during this integration. No result files or caches were generated.

## December-only SMC58 integration check

The filters now reside in `backtest/strategy_filters.py`. Existing SMC57 implementation and terminal logging are preserved. The supplied original and consolidated SMC58 sources were compared structurally: `pivots()`, `features()` and `MajorRangeGate` match exactly. The redundant production consolidation module is removed; there is no separate major-range module. Both live and backtest select the gate through the shared `run_session()`. Gate invocation, daily lock, position switching, candidate priorities, SL and exits are unchanged.

Fresh December 2026 comparison passed: SMC56 22 entries, 12 winners, 10 losses, +695.40 points; SMC57 20 entries, 12 winners, 8 losses, +730.45; SMC58 19 entries, 12 winners, 7 losses, +747.05. Exactly three SMC56 losses are absent in SMC58: December 1 13:51 DOUBLE PE (-15.30), December 2 11:55 RANGE PE (-16.60), December 4 12:36 SWEEP_MSS_FVG CE (-19.75). All 12 December winners and all retained trade fields are unchanged, with zero replacement entries or new losses. Live adapter actions matched shared prefix replay for all three profiles at December 1 13:52 and December 2 11:56; repeated independent adapter calls reconstructed identical session state. SMC58 generated no entry at either timestamp.

Command: `python -B backtest/validate_smc57.py --december`. Validation reads raw OHLC afresh and writes no report, trade, cache or bytecode files. Only December was replayed for this integration, as requested. The supplied four-year SMC58 result (+15,973.28, 486 winners, 1,133 losses) was not independently rerun here. SMC58 was the shared backtest/live default at that stage; SMC57 remains selectable. This default change was verified with December-only replay.

## Earlier four-year SMC57 validation

Complete fresh raw-OHLC comparison passed on all 926 sessions on December 12, 2026. SMC56: 1,645 entries, 486 winners, 1,159 losses, +15,591.33 points. SMC57: 1,633 entries, 486 winners, 1,147 losses, +15,771.63 points. Exactly 12 original losses removed; zero new entries, removed winners, or changed retained trades. Every retained trade was compared on date, setup, side, signal, entry time/price, initial SL, exit time/price/reason, MFE, MAE and P&L, numeric tolerance 1e-6.

December 2026 passed: 20 entries, 12 winners, 8 losses, +730.45 points. December 1 13:51 SMC_NEW_DOUBLE PE is blocked; the CORE +81.75 winner is preserved. Live shadow replay at 13:52 returns no action or position and logs the block with matching windows [40, 60].

The supplied `SMC57_consolidation_lock.patch` is the reference. Windows: 25/40/60/90 completed minutes; boundaries are detrended by linear close slope, with alternating independent visits spaced at least three bars. Setup groups: DOUBLE, SWEEP_MSS_FVG and SWEEP_MSS_OB use A (two matching windows); REVERSAL_PULLBACK_RELEASE uses B (two); SMC_NEW_FVG uses C (one). A/B/C require at least four visits and width/mean prior ten-bar range >=2; efficiency limits .25/.15/.10, drift .85/.60/.40, breakout .25/.25/.10, and room ranges [-.10,.25]/[-.10,.25]/[-.10,.20]. Other setups cannot activate a lock. An active lock blocks all fresh entries until two consecutive completed closes exceed the projected boundary on the same side by half the activation ten-bar mean range. Activation and release are evaluated only at eligible flat-entry attempts, as in the reference.

SMC57 was the default when this earlier four-year validation was performed. SMC56 remains explicitly selectable. `python -B backtest/validate_smc57.py` reads the raw CSVs afresh, compares in memory and prints acceptance results without saved trades, reports or caches. Historical results are not a guarantee of future performance.

## Preserved SMC56 baseline

The uploaded standalone ZIP contained an older 9355-era engine. Missing SMC feature calculations were reconstructed from the recovered historical research definitions and validated against saved feature snapshots; they are not claimed to be byte-identical original source. All selected SMC56 filters are enabled. The intermediate SMC13 risk_A <= 1.8 and SMC14 daypos <= 0.95 refinements were not retained in the frozen final candidate stream and are therefore not applied in the final profile. No new thresholds were fitted to force aggregate P&L.

## Fresh replay (raw OHLC, in-memory calculations)

| Year | Sessions | Entries | Winners | Losses | Net index points |
|---|---:|---:|---:|---:|---:|
| 2023 | 240 | 403 | 116 | 287 | 2893.68 |
| 2024 | 246 | 428 | 106 | 322 | 3049.86 |
| 2025 | 248 | 463 | 123 | 340 | 1849.33 |
| 2026 | 192 | 351 | 141 | 210 | 7798.45 |
| Total | 926 | 1645 | 486 | 1159 | 15591.33 |

The sum of individually rounded annual display values can differ by 0.01 from the total calculated before rounding. The 2026 annual value in the archived reference was displayed as 7798.46; the unrounded trade-level comparison passed.

Full replay performed in the development workspace before stripping verification-only code and trade fixtures: `REFERENCE PARITY PASS 1645 / 1645`. Comparison keys: date, signal time, side and setup. Compared entry time, entry price, initial SL, exit time, exit price, exit reason, net, MFE, MAE; numeric tolerance 1e-6. All 486 reference winners retained. The runtime strategy logic is unchanged from that run; reference files and verification commands are excluded from the release. Historical in-sample parity only; not a guarantee of performance on new data.

## Restored feature groups

- SMC19, SMC20, SMC21 and SMC22 (including selected extensions).
- SMC39 and SMC43-B (protected swing failure, opposite BOS and failed supportive FVG).
- SMC46-B (failed pullbacks), SMC49 and SMC50 (higher-timeframe sweep and FVG features).
- Existing selected SMC55 and SMC56 filters, legacy guards and exits retained.

## Data and packaging

347,250 one-minute candles, 926 complete sessions. Precision adjustments inherited from original research loader are recorded in `data_precision_corrections.csv`. No missing bars fabricated. `data_coverage.csv` is read-only metadata for prior-session eligibility. The original illustrated rulebook is included unchanged (some images are related references rather than exact rule-specific originals).

No saved entries, trade outcomes, result files, Excel, database or cached strategy results are required in the distributed package. Two public Python entrypoints; private dependencies retained to avoid changing dynamic module behaviour.

## Live limitation

Same shared historical strategy; offline prefix smoke tests on 2026-12-11 reproduce 09:27 CORE CE entry and 10:15 FAILED_SWING_EXIT (+39.40). Full day replay also includes SMC_NEW_DOUBLE CE +138.40, giving +177.80. These checks do not establish complete live parity. Actual broker order placement and option execution are not included. Shadow-only pending production integration and paper validation.
