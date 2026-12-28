# Changelog

All notable changes to **TradeIntel** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed
- Removed internal application-preparation drafts and genericized benchmark runtime paths in `docs/BENCHMARKS.md` and `docs/OPEN_SOURCE_READINESS.md`.
- Documented Windows PowerShell `PYTHONPATH` instructions in `CONTRIBUTING.md` for running the research engine test suite.

## [1.0.0] - 2026-12-28

### Added
- Public open-source release packaging (`pyproject.toml`, `requirements.txt`, `requirements-dev.txt`, `LICENSE` Apache-2.0, `NOTICE`, `CITATION.cff`).
- Comprehensive developer documentation under `docs/` (`ARCHITECTURE.md`, `MODEL_INVENTORY.md`, `MODEL_CARD.md`, `DATA_SOURCES.md`, `BENCHMARKS.md`, `METHODOLOGY.md`, `INSTALLATION.md`, `SECURITY.md`, `FAQ.md`, `ROADMAP.md`, `LIMITATIONS.md`).
- Reproducible benchmark CLI (`scripts/run_benchmark.py`) and standalone quickstart example (`examples/quickstart_forecast_and_backtest.py`).
- GitHub Actions CI workflows for automated tests, Ruff linting, and Bandit/pip-audit security checks, plus issue and PR templates.
- Portable runtime configuration via `TRADEINTEL_RUNTIME`, `.env.example`, and `config/quant_runtime.example.json`.

### Fixed
- **Backtesting & Validation (`src/analysis/opportunity_validation.py`)**:
  - Replaced same-bar-close entry with causal next-bar-open entry and gap-through-stop handling.
  - Computed transaction costs against actual realized exit price (including sell-side DP charge for equity delivery) instead of target price.
  - Sorted cross-symbol trades chronologically before splitting walk-forward vs. untouched holdout partitions, eliminating cross-sectional temporal leakage.
  - Replaced hardcoded `0.55` Brier probability with per-trade `FiveDayForecaster` `probability_up` and computed net-P&L profit factor.
- **Target Probability Validation (`src/ml/forecasting.py`)**: Fixed insufficient-sample fallback in `TargetHittingProbabilityModel.estimate_probabilities` returning `None` fields when `target_pct`/`downside_pct` were supplied.
- **Deterministic RNG Isolation (`src/ml/models.py`)**: Replaced global `np.random.seed()` mutation in `SoftmaxLogisticRegression.fit()` with local `np.random.default_rng()`.
- **Portability & CI Reliability**: Removed hardcoded user/machine paths across `src/quant/control.py`, `src/intelligence/alpha_research.py`, `src/intelligence/selective/data.py`, `scripts/`, and `research/`, and isolated `tests/test_five_day_opportunities.py` and `tests/test_daily_research.py` from machine-specific data and working directories.

### Security
- Verified zero secrets, zero live broker credentials, and clean public git history on `release/open-source-v1`.
- Excluded private SQLite journals, local Parquet datasets, and noncommercial `ProsusAI/finbert` (CC-BY-NC-SA-4.0) model weights from public distribution.
