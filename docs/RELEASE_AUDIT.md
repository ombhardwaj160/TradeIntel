# TradeIntel v1.0.0 — Release Audit Report

**Release Branch**: `release/open-source-v1`  
**Audit Date**: 2026-12-28  
**Licence**: Apache-2.0 (`LICENSE`, `NOTICE`)  
**Execution Mode**: Strictly Paper-Only (`paper_only = true`, `live_execution_enabled = false`)

---

## 1. Scope & Safety Invariants Verified

1. **Original Repository Protection**: The upstream local checkout and scheduled research runtime (`<LOCAL_WORKSPACE>`) were preserved untouched behind a verified cold backup snapshot and recovery checkpoint tag (`checkpoint-pre-oss-20261228`), with all open-source preparation isolated on a clean scrubbed branch (`release/open-source-v1`).
2. **Live Trading Disabled**: Static scans confirm zero live order-routing SDKs (`kiteconnect`, `smartapi`, `breeze_connect`, `fyers_apiv3`, `upstox_client`) in `src/`, no stored brokerage credentials, and strict paper-only configuration defaults (`₹1,000` micro-capital research replay, `₹10` max all-in risk constraint).
3. **Privacy & Secret Scrubbing**: Zero matches for workstation home paths, machine hostnames, `.env` secrets, private `.sqlite3` journals, `.parquet` datasets, or API tokens across tracked source, test, config, and Markdown files.

---

## 2. Scientific & Backtesting Defects Audited and Fixed

| Area | File | Root Defect Discovered | Verified Fix |
| :--- | :--- | :--- | :--- |
| **Opportunity Backtesting** | `src/analysis/opportunity_validation.py` | Entry used bar close `t` (same-bar look-ahead); fees calculated on theoretical `target` without delivery DP charge; unsorted cross-symbol split leaked future dates across symbols; Brier used constant `0.55`; profit factor mixed gross and net terms. | Switched entry to next-bar open (`forward_slice["open"].iloc[0]`) with gap-through-stop handling (`GAP_STOP_HIT`); computed statutory costs at actual `exit_price` plus `₹15.93` equity delivery DP charge; sorted all trades by `(entry_date, symbol)` before 70/30 chronological split; used `FiveDayForecaster.probability_up`; computed net-P&L profit factor. |
| **Target Probability Model** | `src/ml/forecasting.py` | Insufficient-data fallback in `estimate_probabilities` returned `None` target/downside prices when percentage barriers were provided. | Resolved and returned concrete `tgt_p` / `dn_p` barrier levels in the fallback `TargetProbabilityResult`. |
| **Deterministic RNG** | `src/ml/models.py` | `SoftmaxLogisticRegression.fit()` mutated global NumPy RNG via `np.random.seed()`. | Replaced global seed mutation with an instance-local `np.random.default_rng(self.random_state)`. |
| **Engine Dependency Injection** | `src/analysis/forward_paper_trading.py`, `src/data/instrument_registry.py`, `src/data/storage.py`, `src/data/manifest.py`, `src/paper_trading/journal.py` | Default DB/storage arguments bound `config.settings` paths at import time, risking dirty writes outside sandbox overrides. | Deferred default resolution to `__init__` (`None` -> resolve current `config.settings` / `DB_PATH`) and injected optional `journal`/`store` into `ForwardPaperTradingEngine`. |
| **Dashboard Plot Theme** | `src/dashboard/pages/ai_analysis.py` | Calibration chart referenced undefined theme variables (`plot_bg`, `paper_bg`, `text_c`), flagged by Ruff `F821`. | Resolved theme palette dynamically from `st.session_state["theme"]` consistently with `analytics.py`. |

---

## 3. Security & Dependency Audit Results

### 3.1 Static Security Scan (`Bandit`)
- **Command**: `bandit -r src scripts -c pyproject.toml -ll -q`
- **Before Hardening**: `14` Medium findings (`8` `B310` `urllib.request.urlopen`, `4` `B314` `xml.etree.ElementTree`, `2` `B615` `from_pretrained`), `0` High, `25` Low (`exit 1`).
- **Hardening Applied**:
  - Enforced explicit HTTPS scheme/host allowlist checks before `urlopen` in `src/data/providers/nse_eod.py`, `src/intelligence/acquisition.py`, `src/intelligence/providers.py`, and kept loopback health checks bounded (`127.0.0.1`) in `scripts/`.
  - Verified DTD and external entity rejection (`<!DOCTYPE`, `<!ENTITY`) prior to XML parsing in `src/intelligence/{p7_information_sources.py, p7_public_feeds.py, selective/intake.py}` and `scripts/write_daily_verification.py`.
  - Documented verified local-only Hugging Face loading (`local_files_only=True, trust_remote_code=False`) in `src/quant/adapters.py`.
- **After Hardening**: **Exit `0`** (`0` High, `0` Medium, `0` nosec warnings; `25` Low-severity findings intentionally filtered out at `-ll` threshold).

### 3.2 Dependency Vulnerability Audit (`pip-audit`)
- Audited the local Python 3.12 runtime (`pip-audit -l`) against PyPI/OSV advisories:
  - `lightgbm 4.7.0`: `CVE-2026-92786` (no upstream fix version published in OSV at audit time)
  - `pillow 13.0.0`: `CVE-2026-137940` (no upstream fix version published in OSV at audit time)
  - `transformers 5.24.1`: `CVE-2026-145808` (upstream fix `5.25.0` available; updated `pyproject.toml` `[neural]` optional floor to `transformers>=5.25.0`)
  - `torch 2.15.0+cpu`: Skipped by `pip-audit` due to local `+cpu` PyPI suffix.
- **Note**: `requirements.txt` uses minimum lower-bound constraints (`>=`), so clean installations pull the latest non-vulnerable compatible releases; `pip-audit -r requirements.txt --disable-pip` requires hash-pinned lockfiles, documented as a future CI hardening task.

---

## 4. Model & Data Redistribution Gate

| Asset | Licence | Public Release Action |
| :--- | :--- | :--- |
| TradeIntel Python codebase (`src/`, `research/`, `scripts/`) | Apache-2.0 | **Published** in full. |
| `third_party/trader_skills_india/` | MIT | **Published** with original copyright & attribution (`NOTICE`). |
| Native `src/ml/` models | Apache-2.0 | **Published** (train deterministically from scratch in seconds). |
| Local fitted `.joblib`, `.cbm`, `.ubj`, `.txt`, `.safetensors` checkpoints | Private fit artifacts | **Excluded** from Git via `.gitignore`; reproducible training scripts provided. |
| `amazon/chronos-bolt-tiny` | Apache-2.0 | **Excluded** binary weights; adapter code included (`src/quant/adapters.py`). |
| `ProsusAI/finbert` | **CC-BY-NC-SA-4.0 (Noncommercial ONLY)** | **Strictly Excluded**; guarded by explicit `noncommercial=True` flag (`src/quant/adapters.py`) and disclosed in `NOTICE`, `README.md`, and `docs/MODEL_INVENTORY.md`. |
| Synthetic sample CSVs (`data/samples/`) & public ticker catalog (`data/master/`) | Safe sample / public symbol catalog | **Included** for offline tests and quickstart. |
| Local `.sqlite3` ledgers & historical NSE `.parquet` archives | Private / third-party terms | **Excluded** via `.gitignore`. |

---

## 5. Verification Summary

| Check | Command | Outcome | Notes |
| :--- | :--- | :--- | :--- |
| **Syntax & Undefined Names** | `ruff check --no-cache src scripts tests --select E9,F63,F7,F82` | **Passed (`exit 0`)** | Zero critical/syntax/F821 errors (`F401`/`W293` style cleanup remains tracked in `docs/ROADMAP.md`). |
| **Security Scan** | `bandit -r src scripts -c pyproject.toml -ll -q` | **Passed (`exit 0`)** | `0` High, `0` Medium findings. |
| **Core & Integration Suite** | `pytest -c pyproject.toml tests -q --tb=short -p no:cacheprovider` | **`465 passed, 2 skipped` (`exit 0`)** | Two skips in `tests/test_phase12a_universe.py` are expected when optional full local NSE benchmark archives/corporate action bundles are absent. Isolated via `tests/conftest.py` sandbox (zero dirty repo files). |
| **Research Contract & Replay** | `pytest -p no:cacheprovider -q research/opportunity_engine/test_contracts.py research/opportunity_engine/test_path_replay.py research/predictive_engine/test_engine.py research/prediction_recovery/test_matched.py` | **`47 passed` (`exit 0`)** | Verifies integer-paise tick collision, gap fills, and cost parity. |
| **Benchmark CLI** | `python scripts/run_benchmark.py --horizon 5 --seed 42 --json` | **Passed (`exit 0`)** | Deterministic metrics across 546 samples documented in `docs/BENCHMARKS.md`. |
| **Quickstart Example** | `python examples/quickstart_forecast_and_backtest.py` | **Passed (`exit 0`)** | Exercises native ML forecast + ₹1,000 / ₹10 paper sizing guard (`Qty=0`). |
