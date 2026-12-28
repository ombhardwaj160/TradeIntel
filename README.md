# TradeIntel — Indian Market AI Quantitative Research & Forecasting Platform

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Paper Trading Only](https://img.shields.io/badge/Execution-Paper%20Only%20(Live%20Disabled)-success.svg)](SECURITY.md)

**TradeIntel** is an open-source, offline-first AI quantitative research, probability calibration, and transaction-cost-aware backtesting platform built for **Indian financial markets (NSE & BSE, INR, `Asia/Kolkata` IST)**.

> [!IMPORTANT]
> **RESEARCH & EDUCATIONAL SOFTWARE ONLY — LIVE TRADING IS STRICTLY DISABLED.**
> TradeIntel contains zero live brokerage order-routing APIs and zero stored credentials (`paper_only = true`, `live_execution_enabled = false`). Nothing in this repository constitutes financial advice or a guarantee of trading returns.

---

## Why TradeIntel Exists

Most retail quantitative scripts fail in real Indian market conditions because they:
1. Leak future bar closes, scaling statistics, or cross-sectional splits into historical validation.
2. Report raw uncalibrated classifier outputs instead of calibrated probabilities and prediction intervals.
3. Ignore Indian statutory execution friction (STT, GST, stamp duty, exchange turnover fees, SEBI charges, slippage, and `₹15.93` sell-side DP charges)—which can completely erase apparent edges on small accounts (such as `₹1,000` paper capital with `₹10` max all-in risk).

TradeIntel enforces **chronological purging**, **training-only preprocessing**, **probability calibration**, **conformal uncertainty**, **explicit `NO TRADE` abstention gates**, and **honest reporting of negative results**.

---

## Architecture Overview

```mermaid
flowchart LR
    Data["Market Data & Provenance<br/>(CSV, Yahoo, NSE Bhavcopy, Parquet + SHA-256)"] --> Features["Causal Feature Engineering<br/>(RSI, ATR, MACD, BB, Regime, Liquidity)"]
    Features --> Models["Forecasting Models<br/>(Logit, Stump Ensemble, Ridge, LGBM/XGB/CatBoost)"]
    Models --> Calibration["Calibration & OOD<br/>(Platt/Temp Scaling, Conformal Bounds, Ledoit-Wolf)"]
    Calibration --> Risk["Risk & Cost Engine<br/>(Indian Statutory Fees, Whole-Share Sizing, NO TRADE Gate)"]
    Risk --> Sim["Next-Bar Simulator & Paper Journal<br/>(Adverse Collision, SQLite Audit Trail)"]
    Sim --> UI["Streamlit Dashboard (127.0.0.1:8501) & Benchmark CLI"]
```

For module-level details, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`docs/MODEL_INVENTORY.md`](docs/MODEL_INVENTORY.md).

---

## Core Capabilities

| Domain | Modules | Highlights |
| :--- | :--- | :--- |
| **Forecasting & AI Models** | `src/ml/`, `src/intelligence/selective/`, `src/quant/` | Native deterministic `SoftmaxLogisticRegression`, `DecisionStumpEnsemble`, `RidgeRegressionReturnModel`; multi-horizon `AdaptiveMixture` (Logistic + LightGBM + XGBoost + CatBoost); optional local CPU LSTM and `Chronos-Bolt Tiny` adapters. |
| **Probability Calibration & OOD** | `src/intelligence/validation.py`, `src/quant/validation.py`, `src/intelligence/models.py` | Chronological Platt & temperature scaling, conformal quantile intervals, Brier score, Log Loss, Expected Calibration Error (ECE), and Ledoit-Wolf Mahalanobis OOD detection. |
| **Backtesting & Execution** | `src/backtesting/`, `src/analysis/opportunity_validation.py` | Strict next-bar open execution, gap-through-stop fills, adverse same-candle stop/target collision priority, and chronological multi-stock splits. |
| **Risk & Indian Statutory Costs** | `src/risk/`, `src/intelligence/selective/costs.py`, `src/intelligence/small_capital.py` | Whole-share & lot-aware sizing, `₹1,000` / `₹10` micro-capital risk gates, and full NSE delivery/intraday/F&O cost modeling (brokerage, STT, exchange, SEBI, stamp duty, 18% GST, DP ₹15.93, slippage). |
| **Paper Trading & Monitoring** | `src/paper_trading/`, `src/monitoring/`, `src/evaluation/` | 11-step causal signal pipeline, cash-conserving SQLite `PaperJournal`, exposure-adjusted Nifty 50 benchmark comparison, and GST/cost audit checks. |
| **Local UI & Security** | `src/dashboard/`, `src/utils/security.py` | Loopback-only (`127.0.0.1:8501`) Streamlit workspace, SHA-256 artifact manifests, path traversal defense, and telemetry disabled. |

---

## Supported Markets & Operating Defaults

- **Exchanges**: NSE and BSE (`.NS` / `.BO`, Nifty 50 benchmark `^NSEI`)
- **Currency & Timezone**: `INR` (`₹`), `Asia/Kolkata` (`IST`) presentation / `UTC` internal storage
- **Paper-Trading Constraints**:
  - Live trading: **DISABLED** (`live_execution_enabled = false`)
  - Paper trading: **ENABLED** (`paper_only = true`)
  - Research micro-capital preset: **₹1,000** capital, **₹10** max all-in simulated risk per trade (standard dashboard preset: ₹1,00,000 / 1% risk)

---

## Quickstart & Installation

```bash
git clone https://github.com/<your-github-username>/TradeIntel.git
cd TradeIntel

python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```

Optional environment setup:

```bash
cp .env.example .env
cp config/quant_runtime.example.json config/quant_runtime.json
```

See [`docs/INSTALLATION.md`](docs/INSTALLATION.md) for optional `[neural]` workers and runtime paths.

---

## Usage Commands

### 1. Run the Standalone Forecast & Paper-Sizing Quickstart
```bash
python examples/quickstart_forecast_and_backtest.py
```

### 2. Reproduce Benchmarks & Calibration Diagnostics
```bash
python scripts/run_benchmark.py --horizon 5 --seed 42
```

### 3. Run the Test Suite
```bash
# Core, integration, risk, ML, and UI tests (offline)
pytest -c pyproject.toml tests -q

# Research engine contract and path-replay tests
PYTHONPATH=".:research/opportunity_engine:research/predictive_engine" \
  pytest -q research/opportunity_engine/test_contracts.py \
            research/opportunity_engine/test_path_replay.py \
            research/predictive_engine/test_engine.py \
            research/prediction_recovery/test_matched.py
```

### 4. Launch the Local Dashboard (`127.0.0.1:8501`)
```bash
streamlit run dashboard.py --server.address 127.0.0.1 --server.port 8501
```

---

## Summary of Measured Benchmarks

On the deterministic offline benchmark (`python scripts/run_benchmark.py --horizon 5 --seed 42 --json`):
- `MajorityClassBaseline`: Holdout Brier `0.6621`, LogLoss `1.0914`, Accuracy `0.4074`
- `SoftmaxLogisticRegression`: Holdout Brier `0.6557`, LogLoss `1.0845`, Accuracy `0.3827`, ECE `0.0333`
- `DecisionStumpEnsemble`: Holdout Brier `0.6819`, LogLoss `1.1034`, Accuracy `0.3827`, ECE `0.0701`
- `RidgeRegressionReturnModel`: Holdout MAE `1.8465%` vs. Zero-Return Baseline `2.0017%` (80.25% interval coverage)

On historical NSE archive evaluations (`research/opportunity_engine`, `research/predictive_engine`, `reports/QUANT_FEATURE_STATUS.md`), **no evaluated model beat naive baselines after Indian statutory friction** and all `₹1,000` shared-cash replays proposed `0` trades. Full tables and methodology live in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

---

## Documentation Index

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — System design and module boundaries
- [`docs/MODEL_INVENTORY.md`](docs/MODEL_INVENTORY.md) — Complete inventory of all AI/ML models and weights status
- [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) — Model purpose, features, weaknesses, and scope
- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) — Reproducible & historical empirical metrics
- [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) — Purged CV, calibration, conformal bounds, and fee math
- [`docs/DATA_SOURCES.md`](docs/DATA_SOURCES.md) — Data provenance and bias disclosures
- [`docs/INSTALLATION.md`](docs/INSTALLATION.md) — Setup, runtime variables, and optional workers
- [`docs/SECURITY.md`](docs/SECURITY.md) & [`SECURITY.md`](SECURITY.md) — Security posture and disclosure policy
- [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) & [`docs/FAQ.md`](docs/FAQ.md) — Known constraints and common questions
- [`docs/ROADMAP.md`](docs/ROADMAP.md) & [`CONTRIBUTING.md`](CONTRIBUTING.md) — Milestones, good first issues, and PR workflow

---

## Licence & Attribution

TradeIntel is licensed under the **Apache License 2.0** ([`LICENSE`](LICENSE)). Third-party attributions and model weight restrictions (including the exclusion of noncommercial `ProsusAI/finbert` CC-BY-NC-SA-4.0 weights) are documented in [`NOTICE`](NOTICE).
