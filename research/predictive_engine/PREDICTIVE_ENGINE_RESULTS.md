# TradeIntel predictive engine results

8 December 2026, IST

**No research challenger qualified.** On the matched exploratory evaluation, the frozen rule reached **67.55%** direction accuracy at the 10% coverage target, with **50.00%** balanced accuracy. Always NOT-UP scored **67.55%** on those same rows. The independent return estimate reduced MAE from **1.861%** to **1.802%**, a **3.13%** relative decrease. It ranked stocks worse than low-volatility plus liquidity. The strategy proposed 0 paper orders.

## Dataset and experiment

- Five SHA-256-pinned NSE archive inputs contained 1,234,910 source rows. The feature panel retained 951,045 rows and 946,913 observed H1 archive labels over 779 scored-or-empty calendar slots. The panel excludes 0 ambiguous eligible-identity rows and 0 invalid candidate bars at the raw-bar gate. There are 32 expected sessions with no archive input. Venue, ISIN, ticker, series, decision date and source version are preserved. As-traded prices require positive OHLCV, prior-close continuity to ₹0.005 and a complete 31-session stock path.
- The first run treated 31 uncollected January–February 2021 dates as absent from the calendar. The corrected run restores their scheduled slots with missing data. The original receipts and results remain available for audit and were superseded because of that continuity defect. The data correction used no performance results. The target, windows, estimator configuration, selection rules and gates stayed fixed. The original run used 13 fits and the corrected run used 13, for **26/32** attempts across both.
- Training used 479,620 labelled rows on 356 dates (2020-03-02 to 2021-12-28). OOF weighting used 157,371 predictions on 115 dates. Separate calibration used 84,266 rows on 58 dates. Development selection used 90,264 on 59 dates. The sealed final exploratory sample covered 97 trading slots (2022-10-03 to 2023-02-22), 157,156 stock-date keys, and 156,984 eligible labelled decisions. There were 137 unresolved labels before the uncertainty screen.
- The target is next regular-session open-to-close direction, with zero counted as NOT-UP. Features use completed origin bars only, with a pre-09:00 IST decision clock. Special-session bars contribute to historical lookbacks and special origins and entries are omitted. Chronological partitions group stocks by date, purge forward label ends and apply a two-session embargo. The latest label is 27 February 2023. The stricter research boundary excludes both quarantine windows and all December outcomes. No historical period is claimed untouched.
- Median origin universe was 1,367 stocks in training and 1,609 in evaluation. Median lagged 20-session market proxy return changed from 5.24% to -1.05%. The market proxy is equal-weight eligible NSE EQ, and the sector flag is missing on every row. Original release-time vintages and dated sector membership were unavailable. These data support stock-only exploratory work, with no strict point-in-time rows.
- A research-only official benchmark assembler includes clocked special-session evidence and fails closed on a missing or late print. The archived 8 November 2026 official NIFTY 50 print was observed on 3 December in TradeIntel. It cannot establish availability for the original November decision window. The fixture covers that exact session slot and the as-of rejection. [NSE archive index report](https://nsearchives.nseindia.com/content/indices/ind_close_all_08112026.csv)

## Matched results

| Metric | Baseline | Research result |
| --- | ---: | ---: |
| Direction accuracy at 10% target | Price/volume 67.55% | 67.55% |
| Full eligible date-equal ROC AUC | Price/volume 0.5223 | 0.5146 |
| Full eligible date-equal PR AUC | Price/volume 0.3836 | 0.3794 |
| Brier | Price/volume 0.23253 | 0.23294 |
| Log loss | Price/volume 0.65780 | 0.65864 |
| Calibration error | Price/volume 10.18% | 10.30% |
| Return MAE | Zero-return 1.861% | 1.802% |
| Return RMSE | Zero-return 2.690% | 2.635% |
| Rank IC | Low-volatility/liquidity 0.1425 | 0.1165 |
| Top 20 minus bottom 20 return | Low-volatility/liquidity 1.218% | 1.216% |
| Downside breach rate | 10% target | 8.01% overall, 5.90% in high volatility |

At the registered 10% coverage target, the matched price/volume accuracy gain was -0.006% and the issued directions appeared on 1 UP dates and 97 NOT-UP dates. All six coverage targets used the same eligible-universe denominator and compared baselines on identical resolved keys. The JSON includes per-side precision and recall, confusion counts, reliability bins and separate close-to-close diagnostics.

| Target | Issued | Resolved | Accuracy | Always NOT-UP | Always UP | Balanced accuracy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3% | 4,768 | 4,743 | 68.61% | 68.61% | 31.39% | 50.00% |
| 5% | 7,900 | 7,865 | 68.58% | 68.58% | 31.42% | 50.00% |
| 10% | 15,760 | 15,716 | 67.55% | 67.55% | 32.45% | 50.00% |
| 20% | 31,470 | 31,407 | 66.51% | 66.51% | 33.49% | 50.00% |
| 50% | 78,602 | 78,511 | 64.38% | 64.37% | 35.63% | 50.01% |
| 100% | 157,115 | 156,984 | 63.43% | 63.39% | 36.61% | 50.08% |

The descriptive 10-date paired block interval for the MAE reduction is **0.032% to 0.084%** in absolute return units. The rank-IC change versus low-volatility/liquidity was -0.0259 with a 10-date 95% interval of -0.0398 to -0.0043. The registered directional and ranking gates use 5-, 10- and 20-date paired moving blocks with four-endpoint Bonferroni adjustment. Exploratory uncertainty does not validate the 65/70/80/90% prospective tiers.

The sealed H1 Phase 11 match covers 36,752 rows on 22 sessions. The new return estimate scored 0.1230 rank IC versus 0.1598 for V2 and 0.1732 for the V2/factor blend. V2 XGBoost return MAE was 1.871% on that subset. The December production AI and calibrated XGBoost use a separate close-to-close target and published snapshot contract, which prevent a before/after comparison.

## Models and failed approaches

- The daily market model had one training row per date. The residual specialist used historical beta and next-session residual labels strictly in training. The fixed collaboration had Brier 0.23294, versus 0.23234 for the stock specialist and 0.23244 for constant training prevalence. The registered selection rule kept `raw_p`. The collaboration failed the matched performance gate.
- Chronological Platt Brier was 0.23268 and calibration error was 10.46%. Development Brier was 0.23743 calibrated and 0.23698 raw. The calibration choice was made before final scoring.
- The capped mistake-weighted fit had final Brier 0.23234. It missed the preregistered development improvement threshold and was kept as a comparison. This OOF analysis provides no adaptive eligibility evidence.
- The downside head fell below 10% coverage overall, with conditional results in the machine-readable output. The separate one-share net and profitability heads had 31,439 evaluated scenario labels, including 760 positive labels. The long rule selected 0 profitable-opportunity calls, with recall 0.00% and precision —. The sector specialist was excluded for missing historical membership evidence.

## Hypothetical shared-cash replay

The native replay reserves ₹1,000 in shared capital, caps each allocation at ₹200 and all-in initial stop risk at ₹10, and limits entry to whole shares. Prior-close sizing sets the quantity ceiling before entry. The opening gap, cash, risk and liquidity checks can reduce or reject that size. Long positions close intraday, stop touches take precedence, and sale proceeds remain unavailable until a later session. The dated cost scenario uses the charge schedule reviewed on 8 December 2026, including brokerage, sell STT, buy stamp duty, exchange, SEBI, investor-protection and GST charges. Delivery-side DP applies to the conservative stop-risk reserve. Actual product charges are intraday. Fee totals are continuous estimates pending historical tariffs and contract-note rounding. There are zero observed fills. [Groww pricing](https://groww.in/pricing)

| Strategy | Proposed | Fills | Fill dates | Gross ₹ | Charges ₹ | Net ₹ | Max drawdown | Turnover ₹ | +15 bp/leg net ₹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Research rule | 0 | 0 | 0 | 0.00 | 0.00 | 0.00 | 0.00% | 0.00 | 0.00 |
| Price/volume | 291 | 41 | 21 | 22.12 | 117.38 | -95.26 | 10.13% | 3820.32 | -97.28 |
| Low-volatility/liquidity | 291 | 26 | 14 | 1.17 | 102.88 | -101.71 | 10.17% | 3353.27 | -100.44 |
| No trade | 0 | 0 | 0 | 0.00 | 0.00 | 0.00 | 0.00% | 0.00 | 0.00 |

Adverse runs can take different fills because fee-aware sizing and drawdown can reject earlier orders. The machine-readable result includes rejection reasons, trade dates, per-leg cost totals and settlement balances. Gross minus charges reconciles to net, and ending settled plus unsettled cash reconciles to starting capital plus net.

## Verification and governance

- The corrected dataset took 55.7 s and peaked at 0.85 GiB committed. Fitting and scoring took 141.8 s and peaked at 1.34 GiB committed. The guarded workers used a two-CPU affinity and 4 GiB Windows job limit. No paid services were used.
- All 13 corrected fit attempts are accounted for in the receipt and all 512 checked predictions matched a fresh CLI reload exactly. Independent verification checked 951,045 unique panel keys, hash pins, and simulated cash reconciliation. The focused suite passed 20 tests. The optional legacy suite was stopped at 283 of 467 progress markers after it reached unrelated fixture estimators and showed 11 failure indicators. Its fixture fits were not instrumented. See testing_receipt.json for the mapped tests.
- The read-only before/after check verified all 59,631 original shadow rows and 36,701 profit rows, pinned model files, project policies, and the enabled scheduler XML. The existing 120-origin and 3,000-outcome learning thresholds, 20-origin cooldown and three-failure limit remain in force. The 240-session and 80-session protocols remain dormant. No research model enters production.
- Corrected dataset SHA-256 `74323ecfb67ebab08bf82f8574c506f3233d1ed5c43377a9de191fc53d220cdb`. Model and preprocessing SHA-256 `8389c924194aafa0ad64e4d2f2af149736582ab0be1baa729a3bc20a779f5cca`.

The best observed improvement was expected-return MAE versus zero on this exploratory cohort. The next experiment should compare a frozen return model with the existing V2 Ridge and XGBoost return estimators on the same independently timed future observations, after the separate prospective protocol is approved.

## Skill evidence

Skill files were resolved under the checkout’s `.agents/skills/<skill>/SKILL.md`. The fallback host copies supplied test-driven development, test engineering and code review guidance where applicable.

| Skill | Applied evidence |
| --- | --- |
| Quant research, prediction diagnostics | `experiment_manifest.json` freezes purged date splits, candidates, exact matching and block inference. `evaluation.json` records calibration, residual errors and regime/missingness slices. |
| Data integrity, systematic debugging | `dataset_manifest.json` records five source pins, missing slots and calendar exceptions. The archive-gap fixture catches the cause of the superseded run. The special-session fixture tests missing or late official index prints. |
| Adaptive learning | OOF weights use earlier residuals only. Read-only hashes protect existing policies and prospective drafts. No research outcome counted toward live eligibility. |
| Backtesting, risk engine | `paper_simulation_receipt.json` records native orders and settlement simulation. An adverse-cost scenario and independent cash/risk assertions cover the affected replay path. |
| Market intelligence | Lagged breadth and aggregate market conditions were built from the archived eligible NSE EQ universe. A standalone current-market briefing was outside this experiment. |
| Credit optimizer | Reused the prior recovery and Phase 11 receipts, stored large artifacts on D:, and skipped the completed inference audit. |
| Test-driven development, test engineer, code review | Ran new regression contracts and existing matched evaluator, fee and accounting tests. Reviewed normal inference, source hashes, risk and late-price boundaries. |
| Verification before completion | `verify_run.py` and `preservation.py after` checked hashes, fits, outputs and scheduler. The inference CLI produced bit-for-bit identical published fixture scores. |
