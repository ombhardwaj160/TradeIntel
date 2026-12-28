# TradeIntel opportunity engine results

9 December 2026, IST

**No opportunity challenger qualified.** The sealed h5_3_2 policy achieved **33.46% date-equal target-first precision** at the 10% selection target. Price/volume scored 29.45% and ATR scored 31.12% on the common eligible cohort. The model made 0 shared-cash replay proposals.

## Data and study design

Five pinned archive inputs and the corrected 951,045-row NSE EQ panel yielded **4,902,504 stock-origin-policy rows** over 574 origins. Final scoring used 128,732 primary keys over 81 scheduled origins from 2022-10-03 to 2023-01-30. Labels preserve dated exchange identity and share the original source receipt. As-traded prices, known corporate-action exceptions and prior-close continuity gate the horizon. All label ends precede the 28 February 2023 protective cutoff. The source is retrospective and lacks originally observed publication clocks and verified dated sector memberships. The 80–90% prospective precision goal remains unevaluated.

The experiment reused 3-, 5- and 10-session horizons with fixed 2/3/5/8% targets, 1/2/3% stops, an ATR-scaled candidate and a support/resistance candidate. The path API also accepts one and 20 sessions. Entries use an origin-only gap band, with outward barrier rounding on an indicative ₹0.05 tick. The entry counts as day one. An unresolved path crossing a special session is censored. A gap through the stop exits at the open in simulation, a target gap uses the target as a conservative limit assumption, and same-bar dual touches get a distinct label with both sensitivity bounds. The terminal and excursion estimates use complete paths and the study separates canceled, missing, ambiguous and expiry outcomes.

Purging and a 10-regular-session embargo separate train, OOF, calibration, development selection and final analysis. Training had 81,840 sampled variants and 54,854 resolved rows across 339 dates. OOF diagnostics used 104 dates. Calibration used 250,303 rows from 41 dates. Development froze logistic_calibrated and h5_3_2 before final scoring. Models use stock and market inputs only. Volume pressure, breakout, consolidation, pullback and reversal tags are price/volume proxies.

## Matched results

Target PR AUC was **0.3287** and ROC AUC was **0.5269**. Multiclass log loss was 0.8263 and Brier was 0.5112 on 116,218 admitted resolved rows. The model’s expected net is a weighted sum of target, stop and expiry net payoffs. The three competing probabilities sum to one where available, and increasing the otherwise identical fixed target cannot increase its hit probability.

| Coverage target | Issued | Resolved | Model precision | Price/volume | ATR | Pooled unresolved as non-hits |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3% | 3,901 | 3,433 | 33.65% | 29.48% | 29.85% | 29.25% |
| 5% | 6,472 | 5,769 | 33.71% | 28.95% | 30.81% | 29.74% |
| 10% | 12,910 | 11,726 | 33.46% | 29.45% | 31.12% | 30.21% |
| 20% | 25,781 | 23,668 | 32.99% | 29.86% | 31.85% | 30.17% |
| 50% | 64,386 | 59,479 | 32.60% | 30.14% | 32.32% | 30.03% |
| 100% | 128,707 | 116,218 | 30.88% | 30.88% | 30.88% | 27.80% |

The 10% rule resolved 90.83% of selections across 80 dates. Recall was 10.90% and the optimistic pooled dual-touch bound was 34.47%. On the exact selected keys, target Brier was 0.2288 vs 0.2227 for setup prevalence. The 10-date paired interval for the precision difference vs price/volume was 1.72% to 7.35%. The JSON records paired 5-, 10- and 20-date intervals and adjusted gate bounds. The prior direction study and V2 forecasts use an H1 objective. The frozen factor is included in matched multi-session ranking and replay.

| Independent estimate | MAE | Zero baseline MAE |
| --- | ---: | ---: |
| terminal | 4.585% | 4.024% |
| mfe | 3.717% | 4.479% |
| mae | 2.830% | 4.444% |
| one share net | 36.166% | 17.085% |

Return rank IC was -0.0899 vs 0.2054 for the factor on common barrier-return labels. Primary path counts were 5,283 ambiguous, 5,651 cancel, 7,850 expiry, 1,570 missing, 72,598 stop, 35,780 target.

## Historical candidate examples

The sealed model exported 1,668 rows for 2023-01-30. The table shows the entry-band ceiling and indicative levels at that price. The opening check can reduce size or reject the setup. Candidate JSON preserves the origin, policy and model version, expiry, uncertainty and abstention reasons.

| Ticker | Entry band | Stop | Target | Target / stop / expiry | Expected net | Qty | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ATGL | ₹2,260.42–₹2,424.38 | ₹2,375.85 | ₹2,497.15 | 57.93% / 40.00% / 2.07% | ₹-23.93 | 0 | NO TRADE |
| 3MINDIA | ₹22,420.60–₹23,135.80 | ₹22,673.05 | ₹23,829.90 | 29.81% / 55.89% / 14.30% | ₹-229.71 | 0 | NO TRADE |
| MRF | ₹87,289.74–₹91,238.06 | ₹89,413.25 | ₹93,975.20 | 24.22% / 67.36% / 8.42% | ₹-1,065.70 | 0 | NO TRADE |

## Hypothetical shared-cash replay

The replay used 122,378 common eligible origin keys, ₹1,000 of shared capital, ₹200 per position and ₹10 of planned initial risk. Whole-share positions reserve fees and settle after two regular slots in this scenario. Gaps can exceed planned risk. Cash-delivery charges use the schedule reviewed on 9 December 2026, including sell-side DP. A position designed to hold overnight uses delivery fees throughout. Original historical tariffs, contract notes, rounding and executable fill records were unavailable. [Groww pricing](https://groww.in/pricing)

| Replay | Proposed | Filled | Closed | Mean held sessions | Gross | Fees | Net | Drawdown | +15 bp per leg net |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model | 0 | 0 | 0 | — | ₹0.00 | ₹0.00 | ₹0.00 | 0.00% | ₹0.00 |
| Fixed factor | 228 | 14 | 14 | 3.1 | ₹7.80 | ₹109.89 | ₹-102.09 | 10.31% | ₹-97.85 |
| ATR | 228 | 15 | 15 | 1.5 | ₹-4.85 | ₹111.88 | ₹-116.73 | 11.67% | ₹-116.72 |
| No trade | 0 | 0 | 0 | — | ₹0.00 | ₹0.00 | ₹0.00 | 0.00% | ₹0.00 |

The JSON includes turnover, exposure, payoff ratios, blocked orders, settlement and a target-first dual-touch sensitivity. A missing held bar prevents valuation and further trades in that scenario. Every fill is simulated.

## Verification and limits

- Failed gates include target precision, positive adjusted precision and net, positive cash cohort, prospective confirmation. No production or paper orders were placed.
- The fit ledger has 9 attempts and 0 fitting failures. Two classifiers, two calibration attempts, one OOF classifier and four regressors ran. A candidate export shape defect was repaired through a hash-pinned resume, without additional fitting or policy selection.
- Focused suites passed 42 tests. Two relevant legacy sentinels passed with write defaults redirected to disposable storage. The full legacy suite remains unverified.
- Independent reloading reproduced 1,668 candidate rows exactly. The preservation check matched 59,631 earlier shadow and 36,701 profit forecasts and the registered scheduler XML. The checked adaptive thresholds and dormant 80- and 240-session protocols were preserved.
- Guarded data preparation took 166.7s at 1.05 GiB peak commit. Fitting and development took 52.6s at 1.68 GiB. Resumed scoring took 44.0s at 2.33 GiB. Workers used two CPU cores and a 4 GiB committed-memory cap.

The next experiment is a frozen, independently timed test of 5-session target-first precision and after-cost expectancy against the same price/volume and ATR rules. Activate it only through a separately approved prospective contract.

## Skills applied

Repository skills under .agents/skills guided the work. Quant research and prediction diagnostics governed frozen windows, matched measures and calibration. Data integrity and market intelligence informed source checks, breadth and proxy limits. Backtesting and risk engineering informed shared cash, delivery charges and gaps. Adaptive learning and credit optimization informed OOF discipline, preservation and reuse of the earlier panel. TDD, systematic debugging, the test engineer and code review informed fixture tests, runner review and the export correction. Verification before completion required fresh CLI, hash and preservation checks.

## Skill evidence for the 12 December 2026 label repair

The results above describe the original sealed run. The fixed H5 3%/2% model and its saved forecasts remain unchanged. The paths below resolve under `<REPO_ROOT>\.agents\skills\<skill>\SKILL.md`.

- `tradeintel-credit-optimizer` and `tradeintel-quant-research` guided reuse of the sealed forecasts and the purged split check. One retrospective comparison used 80 origins over 81 scheduled slots. No new fits or threshold selection.
- `tradeintel-data-integrity` and `tradeintel-prediction-diagnostics` guided the read-only check with `python -B -P work/check.py <opportunity_engine_20261209>` using the repair workspace script and the checkout as working directory. Source hashes, keys and old labels matched. Integer paise agreed with all 128,732 revised paths. Events changed on 378 and timing alone on 199. On 116,029 jointly resolved admitted keys, date-equal target Brier changed from 0.216287 to 0.216799. Prevalence scored 0.215573.
- `systematic-debugging`, `test-driven-development` and `tradeintel-test-engineer` reproduced the tick and inclusive gap defects with three failing cases before repair. `tradeintel-backtesting` and `tradeintel-risk-engine` guided the exact-touch, conservative dual-touch, fee parity and settlement checks in test_contracts.py and test_path_replay.py.
- `tradeintel-code-review` verified the scoped source diff and unchanged panel, model, score and replay hashes. `verification-before-completion` used `python -B -m pytest -p no:cacheprovider -q research/opportunity_engine/test_contracts.py research/opportunity_engine/test_path_replay.py research/predictive_engine/test_engine.py research/prediction_recovery/test_matched.py` with both engine directories and checkout on PYTHONPATH. All 38 passed. Skipped `tradeintel-adaptive-learning` because no fitting or promotion was attempted.

## Skill evidence for the 12 December 2026 intelligence screen

Paths resolve under `<REPO_ROOT>\.agents\skills\<name>\SKILL.md`. The sealed results above remain unchanged.

- `tradeintel-credit-optimizer`, `tradeintel-market-intelligence` and `tradeintel-data-integrity` guided cache reuse, timing and coverage checks in `work/intel.py`. The pinned EQ bars supported 20-session features. Delivery covered only 72 dates and sector membership was unavailable.
- `tradeintel-prediction-diagnostics` and `tradeintel-quant-research` guided date-level partial ranks and 10-session block intervals. Only overnight versus intraday moves passed both development screens. `work/fit_intel.py` logged one fit on 64,815 rows.
- `tradeintel-backtesting` and `verification-before-completion` guided matched comparisons and reload checks in `work/eval_intel.py`. The 80-date retrospective rank IC changed from 0.06145 to 0.06903, with 16 matching exported scores. No trading-policy rerun, risk change or model promotion. No separate feature-engineering skill was installed.
