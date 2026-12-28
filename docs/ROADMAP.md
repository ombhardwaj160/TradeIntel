# TradeIntel Roadmap & Good First Issues

This roadmap reflects verified engineering work and real unfinished milestones in TradeIntel.

## Milestones

### v1.0.0 — Open-Source Foundation (Current Release)
- [x] Apache-2.0 licensing, `NOTICE`, `CITATION.cff`, and contributor/security policies.
- [x] Portable runtime configuration (`TRADEINTEL_RUNTIME`) and clean `pyproject.toml` packaging.
- [x] Deterministic offline test suite and reproducible benchmark CLI (`scripts/run_benchmark.py`).
- [x] GitHub Actions CI workflows for tests, Ruff linting, and Bandit security checks.

### v1.1.0 — Data Provenance & Corporate Actions
- [ ] **Point-in-Time Corporate Action Adjuster**: Automate split/bonus/dividend factor verification from official NSE corporate-action filings so multi-year EOD backtests carry verified adjustment factors (`src/quant/adapters.py`).
- [ ] **Historical Index Membership Registry**: Track historical Nifty 50 / Nifty 500 constituent entry/exit dates to mitigate survivorship bias in cross-sectional studies.
- [ ] **DuckDB Panel Builder CLI**: Document and expose a single CLI command to build clean daily Parquet panels from user-fetched NSE bhavcopies.

### v1.2.0 — Calibration, Benchmarks & Developer UX
- [ ] **Cross-Platform Docker / Devcontainer**: Provide a reproducible container image for running Quant Lab and Streamlit without host setup.
- [ ] **Interactive Calibration Reliability Plots**: Export static SVG/PNG reliability diagrams and confusion matrices from `scripts/run_benchmark.py`.
- [ ] **PyPI Release Automation**: Publish tagged wheel releases once corporate-action fixtures and packaging smoke tests stabilize.

## Good First Issues (Real Open Work)

1. **Add type annotations & Ruff cleanup across `src/ml/` and `src/risk/`** — Incrementally tighten `ruff` rules beyond syntax/undefined-name checks and add unit tests for boundary rounding.
2. **Add synthetic multi-session gap/split regression fixtures in `tests/`** — Expand `tests/test_accounting_invariants.py` and `tests/test_backtesting_scenarios.py` with corporate-action split scenarios.
3. **Create a Jupyter / Marimo notebook in `examples/`** — Walk through Brier score decomposition, reliability diagrams, and ₹1,000 fee-drag sensitivity using `scripts/run_benchmark.py`.
4. **Support BSE derivative fee schedule validation in `src/quant/market.py`** — Currently `charges()` restricts `exchange='NSE'`; add explicit configurable BSE derivative tariff validation with tests.
5. **Improve CLI progress output in `scripts/run_benchmark.py`** — Add Markdown table export (`--markdown`) so benchmark runs can be pasted directly into PRs.
