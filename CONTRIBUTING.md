# Contributing to TradeIntel

Thank you for considering contributing to **TradeIntel**! We welcome bug reports,
reproducible research improvements, calibration and risk engine fixes, test coverage
expansions, and documentation enhancements.

## Core Project Principles

1. **Paper-Only & No Live Execution**: TradeIntel is strictly a quantitative research,
   forecasting evaluation, and paper-trading platform. Pull requests that add live
   brokerage order routing, automated real-money execution, or credential storage will
   be rejected.
2. **Scientific Honesty**: Never modify evaluation logic, calibration, or test assertions
   to manufacture higher accuracy, lower Brier scores, or artificial profitability.
   Report negative results transparently.
3. **Chronological & Leakage Hygiene**: Any new feature, target, or backtest change
   must preserve strict temporal ordering, training-only preprocessing, and purge/embargo
   boundaries.
4. **Cost & Risk Realism**: All strategy simulations must account for Indian market
   friction (brokerage, STT, exchange fees, GST, SEBI charges, stamp duty, DP charges,
   and slippage) and integer share/lot constraints.

## Development Setup

```bash
git clone https://github.com/ombhardwaj160/TradeIntel.git
cd TradeIntel
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```

## Running Tests, Linting & Benchmarks

```bash
# Run full test suite (offline & deterministic)
pytest -c pyproject.toml tests -q

# Run research engine contract & replay tests (Linux/macOS):
PYTHONPATH=".:research/opportunity_engine:research/predictive_engine" \
  pytest -q research/opportunity_engine/test_contracts.py \
            research/opportunity_engine/test_path_replay.py \
            research/predictive_engine/test_engine.py \
            research/prediction_recovery/test_matched.py

# Windows PowerShell:
# $env:PYTHONPATH = ".;research/opportunity_engine;research/predictive_engine"
# pytest -q research/opportunity_engine/test_contracts.py research/opportunity_engine/test_path_replay.py research/predictive_engine/test_engine.py research/prediction_recovery/test_matched.py

# Run reproducible benchmark
python scripts/run_benchmark.py

# Lint & security check
ruff check src scripts tests --select E9,F63,F7,F82
bandit -r src scripts -c pyproject.toml -ll
```

## Pull Request Guidelines

- Branch from `main` using `fix/<short-name>`, `feat/<short-name>`, or `docs/<short-name>`.
- Keep commits atomic and focused on a single concern.
- Include unit or regression tests for any bug fix or new capability.
- Ensure no secrets, API tokens, SQLite databases, `.parquet` datasets, or machine-specific
  paths appear in your diff.
- Complete the PR checklist in `.github/PULL_REQUEST_TEMPLATE.md`.

## Community & Support

- Use GitHub Issues with the appropriate Bug Report or Feature Request template.
- See [`docs/ROADMAP.md`](docs/ROADMAP.md) for current milestones and contributor tasks.
- Review [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) and [`SECURITY.md`](SECURITY.md).
