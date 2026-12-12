# Final SMC56 historical regression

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
