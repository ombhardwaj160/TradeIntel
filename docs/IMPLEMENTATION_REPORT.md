# TradeIntel v1.0.0 — Open-Source Implementation Report

This document summarizes the engineering changes performed to transform **TradeIntel** into a clean, reproducible, security-audited open-source release on `release/open-source-v1`.

---

## 1. Preserved Identity & Operating Boundaries

All changes preserve TradeIntel's core identity and safety invariants:
- **Markets & Timezone**: Indian equities and indices (`NSE` and `BSE`, `INR`, `Asia/Kolkata` / `IST` presentation, `UTC` Parquet storage, Nifty 50 `^NSEI` benchmark, Groww-modelled statutory tariffs).
- **Execution Safety**: `paper_only = true`, `live_execution_enabled = false`. Research replays retain the `₹1,000` micro-capital / `₹10` max all-in risk constraint.
- **No Metric Fabrication**: Existing negative empirical findings across historical NSE datasets (`NO TRADE` / `EDGE_NOT_DEMONSTRATED`) are preserved intact and documented transparently.

---

## 2. Major Code & Infrastructure Modifications

### 2.1 Portability & Runtime Decoupling
- Parameterized hardcoded local workstation paths across `src/quant/control.py`, `src/intelligence/alpha_research.py`, `src/intelligence/selective/data.py`, `src/intelligence/paths.py`, `src/data/on_demand.py`, and `scripts/` using `TRADEINTEL_RUNTIME`, `TRADEINTEL_MARKET_DATA`, and `TRADEINTEL_RESEARCH_HOME`.
- Added `.env.example` and `config/quant_runtime.example.json` templates while gitignoring real local `config/quant_runtime.json`, `.env`, SQLite journals, and Parquet/checkpoint binaries.
- Unignored `data/samples/*.csv` and `data/master/nse_equities.csv` in `.gitignore` so clean clones run the full offline suite immediately.

### 2.2 Scientific & Statistical Repairs
- **`src/analysis/opportunity_validation.py`**:
  - Switched bar entry from close `t` to next-bar open (`forward_slice["open"].iloc[0]`) with explicit opening gap-through-stop fills (`GAP_STOP_HIT`).
  - Priced statutory transaction costs on realized `exit_price` plus `₹15.93` sell-side DP charge rather than target estimates.
  - Enforced chronological sorting across symbols `(entry_date, symbol)` prior to the 70/30 walk-forward vs. holdout split.
  - Replaced constant `0.55` Brier probabilities with calibrated composite-score probabilities from `FiveDayForecaster` and fixed net-P&L profit factor calculation.
- **`src/ml/forecasting.py`**: Fixed `TargetHittingProbabilityModel.estimate_probabilities` insufficient-data fallback returning concrete resolved barrier prices instead of `None`.
- **`src/ml/models.py`**: Replaced global `np.random.seed()` calls in `SoftmaxLogisticRegression.fit()` with isolated `np.random.default_rng(self.random_state)`.
- **`src/dashboard/pages/ai_analysis.py`**: Fixed missing Plotly chart theme definitions (`plot_bg`, `paper_bg`, `text_c`) caught by Ruff `F821`.

### 2.3 Test Isolation & Reproducible Tooling
- Created `tests/conftest.py` (`pytest_configure`) redirecting runtime/storage write targets into an ephemeral `tempfile.mkdtemp` sandbox so `pytest` never pollutes the checkout with `runtime/`, `data/processed/`, or SQLite journals.
- Updated `PaperJournal`, `InstrumentRegistry`, `ParquetCandleStore`, `ManifestManager`, and `PaperTradingJournal` constructors so default config paths evaluate at instantiation time rather than import time.
- Isolated `tests/test_analysis_integration.py`, `tests/test_daily_research.py`, `tests/test_five_day_opportunities.py`, and `tests/test_phase12f_forward_paper_trading.py` cleanly.
- Created `scripts/run_benchmark.py` (deterministic CLI for walk-forward classification, calibration ECE/Brier/LogLoss, conformal return MAE/coverage, volatility regime splits, and fee-aware backtest/₹1,000 sizing checks) and `examples/quickstart_forecast_and_backtest.py`.

### 2.4 Packaging, CI/CD & Documentation
- Added `pyproject.toml`, `requirements.txt`, `requirements-dev.txt`, `LICENSE` (`Apache-2.0`), `NOTICE`, `CITATION.cff`, `CODE_OF_CONDUCT.md`, `CONTRIBUTING.md`, `SECURITY.md`, and `CHANGELOG.md`.
- Created GitHub Actions workflows in `.github/workflows/{tests.yml, lint.yml, security.yml}` and templates in `.github/ISSUE_TEMPLATE/` and `.github/PULL_REQUEST_TEMPLATE.md`.
- Authored technical, scientific, security, and OSS-programme docs under `docs/`:
  - `ARCHITECTURE.md`, `MODEL_INVENTORY.md`, `MODEL_CARD.md`, `DATA_SOURCES.md`, `BENCHMARKS.md`, `METHODOLOGY.md`, `SECURITY.md`, `INSTALLATION.md`, `FAQ.md`, `ROADMAP.md`, `LIMITATIONS.md`
  - `OPENAI_OSS_APPLICATION.md`, `ANTHROPIC_OSS_APPLICATION.md`, `GITHUB_STUDENT_PACK.md`
  - `RELEASE_AUDIT.md`, `IMPLEMENTATION_REPORT.md`, `OPEN_SOURCE_READINESS.md`

---

## 3. Reproducible Benchmark Reference Output (`H=5`, `seed=42`)

Executed via `python scripts/run_benchmark.py --horizon 5 --seed 42 --json`:
- **Classification (`546` samples)**:
  - `MajorityClassBaseline`: Holdout Acc `0.4074`, Brier `0.6621`, LogLoss `1.091365`, ECE `0.038605`
  - `SoftmaxLogisticRegression (L2=0.05)`: Holdout Acc `0.3827`, Brier `0.6557`, LogLoss `1.084458`, ECE `0.033303`; Regime Acc: Low-Vol `0.4857` (`n=35`), High-Vol `0.3404` (`n=47`)
  - `DecisionStumpEnsemble (25 trees)`: Holdout Acc `0.3827`, Brier `0.6819`, LogLoss `1.103416`, ECE `0.070053`
- **Return & Conformal Calibration (`RidgeRegressionReturnModel`)**:
  - Holdout MAE `1.8465%` vs. Zero Baseline `2.0017%`, directional accuracy `62.96%`, 80%-target empirical coverage `80.25%`.
- **Micro-Capital Paper Check (`₹1,000` capital, `₹10` max risk)**:
  - Entry `₹250`, Stop `₹242` -> `sized_quantity = 0` (`total_risk_including_costs_inr = 0.0`).
