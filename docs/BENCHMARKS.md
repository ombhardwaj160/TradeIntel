# TradeIntel Benchmarks & Empirical Results

TradeIntel separates **reproducible offline benchmarks** (executable on any clean installation with zero external data) from **historical Indian-market research benchmarks** (conducted on local pinned NSE archives).

> [!IMPORTANT]
> **Scientific Integrity Policy**: TradeIntel does not manufacture profitable backtests or tune thresholds on test partitions. Historical NSE experiments demonstrate that after realistic Indian statutory friction, **no tested model currently qualifies for trading**, and the system correctly outputs `NO TRADE`.

---

## 1. Reproducible Offline Benchmark (`scripts/run_benchmark.py`)

Run this command on any clean installation to reproduce the exact metrics below:

```bash
python scripts/run_benchmark.py --horizon 5 --seed 42 --json
```

### Measured Output (`synthetic_nse_seed_42`, `H=5`, `546` evaluated samples)

#### 1.1 Direction Classification & Calibration (3-class: `UP`, `DOWN`, `SIDEWAYS`)

| Model | CV Acc | CV Bal. Acc | CV Macro F1 | CV Brier | Holdout Acc | Holdout Brier | Holdout LogLoss | Holdout ECE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `MajorityClassBaseline` | 0.3369 | 0.3333 | 0.1634 | 0.6725 | 0.4074 | 0.6621 | 1.0914 | 0.0386 |
| `SoftmaxLogisticRegression (L2=0.05)` | 0.2772 | 0.2852 | 0.2635 | 0.6990 | 0.3827 | 0.6557 | 1.0845 | 0.0333 |
| `DecisionStumpEnsemble (25 trees)` | 0.3696 | 0.4050 | 0.3594 | 0.6685 | 0.3827 | 0.6819 | 1.1034 | 0.0701 |

**Logistic Regression Holdout Confusion Matrix** (`UP`, `DOWN`, `SIDEWAYS`):
```
[[12,  3,  9],
 [13, 16,  4],
 [16,  5,  3]]
```
- **Per-Class Holdout F1**: `UP=0.3692`, `DOWN=0.5614`, `SIDEWAYS=0.1500`
- **Regime-Sliced Holdout Accuracy (Logistic)**: Low volatility `0.4857` (35 samples), High volatility `0.3404` (47 samples)

#### 1.2 Return Magnitude & Conformal Interval Validation
- **Ridge Return Forecaster (`l2_reg=1.0`, 80% target coverage)**:
  - CV Mean MAE: `2.1594%` vs. Zero-Return Baseline MAE: `2.0920%` (CV interval coverage: `75.20%`)
  - Holdout MAE: `1.8465%` vs. Zero-Return Baseline MAE: `2.0017%` (`beats_zero_baseline=True`, directional accuracy `62.96%`, interval coverage `80.25%`)

#### 1.3 Transaction-Cost-Aware Paper Backtest & Micro-Capital Check
- **Strategy**: `SMA Trend Cross (10/30)` (₹1,00,000 capital, 1% risk/trade, Equity Delivery costs)
  - Total Trades: `8` | Win Rate: `25.0%` | Net P&L: `-₹2,091.26` | Statutory Costs Paid: `₹502.71` | Max Drawdown: `2.94%` | Profit Factor: `0.57`
- **₹1,000 Micro-Capital Check** (`₹10` max risk/trade, entry `₹250`, stop `₹242`):
  - `sized_quantity = 0` (correctly abstains when whole-share risk + ₹15.93 sell-side DP charge exceeds the ₹10 budget).

---

## 2. Historical NSE Research Benchmarks (Archived Studies)

These benchmarks were measured on local pinned NSE EQ archives (`D:/Users/.../TradeIntelRuntime/phase10/lab_a/`) and are preserved as historical reference figures in `research/`:

### 2.1 Opportunity Engine (`research/opportunity_engine`, Dec 2026)
- **Dataset**: 951,045-row NSE EQ panel (`2020-03-02` to `2023-02-27`), scored over `81` calendar slots / `80` active dates (`2022-10-03` to `2023-01-30`), `128,732` primary scored rows (`116,218` resolved in original evaluation; `116,029` jointly resolved after the 12 Dec integer-paise tick repair affecting `378` event outcomes).
- **Policy**: `h5_3_2` (5-session horizon, +3% target, -2% stop, ₹0.05 tick, next-open band, adverse stop priority).
- **Metrics**:
  - **10% Coverage Target-First Precision**: `33.46%` (model) vs. `29.45%` (price/volume) and `31.12%` (ATR).
  - **Target Brier Score (100% / matched keys)**:
    - Pre-repair (`evaluation.json`): `0.216099` (`p_target`) vs. `0.214619` (prevalence baseline) and `0.214987` (constant probability).
    - Post-12-Dec label repair (`OPPORTUNITY_ENGINE_RESULTS.md`, 116,029 jointly resolved keys): `0.216287 -> 0.216799` vs. `0.215573` (prevalence baseline).
    - *(Historical user note cited `0.214282` Brier and 38 passing contract tests; running the preserved contract/replay tests in this session confirmed **47/47 passed** across `research/opportunity_engine/` + `predictive_engine/` + `prediction_recovery/`).*
  - **₹1,000 Shared-Cash Replay (₹200 cap, ₹10 max risk)**: Proposed `0` orders (`₹0.00` net P&L) vs. Fixed Factor (`14` fills, `-₹102.09` net) and ATR (`15` fills, `-₹116.73` net). **Verdict: No challenger qualified.**

### 2.2 Predictive Engine (`research/predictive_engine`, Dec 2026)
- **Dataset**: `951,045` panel rows across `779` calendar slots; `97` final evaluation slots (`156,984` eligible labelled decisions).
- **Metrics**: 10% coverage direction accuracy `67.55%` vs. matched Always-NOT-UP `67.55%`; independent return MAE `1.802%` vs. zero-return `1.861%`; rank IC `0.1165` vs. low-volatility/liquidity `0.1425`. **₹1,000 replay proposed 0 orders.**

### 2.3 Quant Lab Single-Stock Validation (`reports/QUANT_FEATURE_STATUS.md`)
- **RELIANCE 5-session tree ensemble** (`120` non-overlapping test origins through Nov 2026): Direction accuracy `40.83%` vs. `45.83%` baseline; Brier `0.6007` vs. `0.5808` baseline; MAE `2.6719%` vs. `2.2839%` zero baseline. **Decision: `NO TRADE`.**

### 2.4 Live Forward Shadow Ledgers (As of 27 Dec 2026)
- **Selective Profit Ledger (`phase4/selective_forward.sqlite3`)**: `61,224` forecasts recorded across `15` origin dates; `12,694` matured outcomes.
- **Phase 6 Direction Ledger (`phase6/shadow.sqlite3`)**: `118,075` predictions across `13` origin dates; `54,703` matured outcomes (`9` independent matured dates in `FORWARD_SCORECARD.json`, all models `qualified: false`).
