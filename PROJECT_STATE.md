# TradeIntel project state

The existing Windows task launches the Antigravity app through `scripts/run_daily_research.py`. The app has no Git metadata. Recoverable source and ledger checkpoints live under `<RUNTIME_DIR>/phase7/checkpoints`. The exact deployed file hashes and backups are in the Phase 7 deployment receipts.

- Frozen profit forecasts use `phase4/selective_forward.sqlite3`. Direction, relative-return, and friction forecasts use `phase6/shadow.sqlite3`. Their generated rows are immutable.
- The scheduler prioritises verified inputs, pre-cutoff forecasts, and matured direction outcomes before optional collection and legacy jobs. Per-stage checkpoint files and per-cohort ledger commits support interruption and retry.
- NSE prices and index observations carry independent checksums. The market briefing uses a verified NSE benchmark window when available. Provider lookback gaps remain explicit in frozen forecast provenance.
- Phase 7 stores market briefs, event studies and learning diagnostics under `<RUNTIME_DIR>/phase7`. Its proposed ablations require the existing evidence and training gates.
- Paper trading remains isolated. All current forecasts are experimental. Reward simulation and prospective intraday observations have separate interfaces.


## Phase 8 research

- Append-only scenario research uses `<RUNTIME_DIR>/phase8`. The most recent run indexed 2,993 genuine scenarios, with 1,995 verified labels across 2 independent market dates.
- Phase 8 adds a pre-entry evidence critic and fixed ranking and portfolio replay. The frozen outcomes are reserved for forward scoring. Trading rules, allocations and model weights remain in research mode.
- `scripts/phase8_research.py` reads the latest verified report. Use `--symbol NSE:RELIANCE --origin 2026-12-03` for a recorded scenario and comparable evidence.
- Checkpoint `<RUNTIME_DIR>/phase8/checkpoints/20261203T163918Z` includes source, ledgers and task XML.


## Phase 9 research

- The existing scheduled executable writes durable launch, lock and terminal receipts under `<RUNTIME_DIR>/daily/launches`. Stage checkpoints retain critical progress.
- The profit resolver prioritises the latest mature one-session cohort and retains a separate backlog cursor and conflict counts. The reconciliation policy is unchanged. The 3 December one-session cohort is fully reconciled.
- The diagnostic comparison spans two independent market dates. No trade qualified and genuine model fitting remains gated. The earlier Windows startup error is unroot-caused.


## Phase 10 verification · 5 December 2026

- The active checkout now has local source baseline `b250eb03abcf5dcb7058a09db21d3aed27fb924d` and no Git remote.
- The Phase 10 historical archive and Qlib verification live under `<RUNTIME_DIR>/phase10/lab_a`. The archived 60-session sample has 108,554 official EQ price/volume rows. Original publication vintages and strict training inputs remain unverified.
- Importing the dashboard leaves its journal uninitialized. App startup still renders the regular navigation. The isolated ranking and premarket modules do not participate in frozen inference or order execution.


## Sunday V2 research · 6 December 2026

- Sunday research lives under the existing Phase 10 D: lab. The first tranche contains 262 regular NSE dates and a separately verified Muhurat pricing bridge.
- The V2 feature and resource-guard source is isolated. The sealed exploratory models have no production or paper-order connection. The adaptive and existing prospective rules remain authoritative.


## Phase 11 research · 6 December 2026

Phase 11 verified 1000 retrospective NSE sessions in isolated D: storage. It did not change production inference, the scheduler or existing 80-session protocols.


## Phase 11B · 6 December 2026

Seven approved V3 fits completed in the isolated D: research lab. No candidate passed its gate. See the Phase 11B report and receipt in the Phase 11 workspace.


## Phase 12 · 6 December 2026

Phase 12 added 106,143 matched retrospective NSE delivery stock-dates and 68,175 dated research profiles on D:. No new feature passed the fixed screen and no V4 fit or prospective activation occurred.


## Phase 13 · 6 December 2026

Phase 13 archived 259 timestamped historical NSE disclosures from three issuers and recovered a bounded original-filing financial sample. The event and global pilots qualified no V4 signal and remain isolated on D:.


## Phase 14 · 6 December 2026

Phase 14 reached the 25-issuer checkpoint. NSE returned 511 announcement rows and 345 passed the first identity and clock check. The 67.51% result halted expansion under the 90% gate. No V4 candidate qualified. The 80-session study remains blocked on calendar, dated lineage, real capture and approval. The current scheduler, protected outcomes and frozen models remain in place.

## Phase 15 · 6 December 2026

Phase 15 implemented an isolated model collaboration and critic interface. The fixed 60-date, next-open-to-close comparison showed a marginal return MAE gain, weaker ranking than the existing V2/factor blend, and no better probability calibration than prevalence. No model, trained stacking, or adaptation rule qualified. The 80-session study remains dormant.

## Prediction intelligence recovery · 8 December 2026

Frozen replay matched all 4,988 XGBoost rows. UP calls use a 50% probability cutoff, while the training-class mean proxy crosses zero at 46.13%. Forward discrimination and confidence remain weak. The isolated matched-selection research fix leaves production inference, forecasts and the scheduler unchanged. No training was authorized or run.

- **Predictive-engine research run, 8 December 2026.** The isolated implementation is under `research/predictive_engine`. Archive receipts, the corrected 951,045-row panel, fitted bundle, and frozen evaluation are under `<RUNTIME_DIR>/phase10/lab_a/predictive_engine_20261208_calendar_corrected`. The corrected run supersedes the earlier result because a truncated 2021 tranche omitted 31 calendar slots. Both runs used 26 logged research fits combined. On 97 historical dates, 10%-coverage direction accuracy trailed matched always-NOT-UP by 0.006 percentage points. Independent return MAE improved from 1.861% to 1.802% versus zero, but ranking fell below the low-volatility/liquidity baseline and the cash-replay rule made zero proposals. No challenger qualified. See `research/predictive_engine/PREDICTIVE_ENGINE_RESULTS.md` for comparisons and verification.

- **Opportunity-engine research run, 9 December 2026.** Isolated code and results are under `research/opportunity_engine`. The sealed data, nine fits, candidate files and replay receipts live in `<RUNTIME_DIR>/phase10/lab_a/opportunity_engine_20261209`. The five-session, 3% target and 2% stop rule reached 33.46% date-equal target-first precision at 10% coverage on 80 historical scored origins. Price/volume reached 29.45% and ATR reached 31.12%. Counting unresolved selections as non-hits gave 30.21% pooled precision. The ₹1,000 shared-cash replay proposed zero orders. No challenger qualified. See `research/opportunity_engine/OPPORTUNITY_ENGINE_RESULTS.md`.
