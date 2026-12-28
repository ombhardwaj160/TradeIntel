# Security Architecture & Audit Controls

## 1. Core Security Invariants

1. **Zero Live Execution**: No live order-routing endpoints, brokerage trading SDKs (`kiteconnect`, `smartapi-python`, `upstox-python-sdk`, `fyers-apiv3`, `breeze-connect`), or real-money capital interfaces exist in the codebase.
2. **Loopback-Only UI**: `.streamlit/config.toml` binds strictly to `127.0.0.1:8501` with `gatherUsageStats = false`, CORS/XSRF protection enabled, and upload size capped at 25 MB.
3. **Path Traversal Protection**: `src/utils/security.py::validate_safe_path()` resolves symlinks and rejects any file path escaping the authorized root directory.
4. **SQL Injection Prevention**: Every SQLite query uses parameterized prepared statements; append-only research ledgers (`EvidenceStore`, `ShadowLedger`, `selective_forward.sqlite3`) enforce database-level `UPDATE`/`DELETE` triggers.
5. **Artifact Deserialization Safety**:
   - Production `AdaptiveMixture`, `SharedModels`, and `AlphaForecaster` serialize models in native formats (JSON + LightGBM `.txt` + XGBoost `.ubj`/`.json` + CatBoost `.cbm` + `safetensors`) guarded by SHA-256 integrity manifests (`integrity.json`, `mixture_integrity.json`).
   - Hugging Face loaders enforce `local_files_only=True` and `trust_remote_code=False`.
6. **Error Sanitization**: `sanitize_error_message()` strips local user home paths before displaying errors in the UI or logs.

## 2. Public Release Scrubbing & History Hygiene

Prior to preparing `release/open-source-v1`:
- Audited all source files, scripts, configs, and commit history for API keys, tokens, passwords, private `.sqlite3` journals, `.parquet` datasets, and machine-specific paths.
- Replaced hardcoded workstation paths with portable environment variables (`TRADEINTEL_RUNTIME`, `TRADEINTEL_MARKET_DATA`, `TRADEINTEL_RESEARCH_HOME`) and relative repository paths.
- Created a clean, scrubbed public branch (`release/open-source-v1`) excluding private databases, runtime logs, backup snapshots, and noncommercial FinBERT weights.

## 3. Continuous Automated Checks

- **Bandit** (`.github/workflows/security.yml`): Scans `src/` and `scripts/` on every push/PR.
- **Broker SDK Guard**: CI verifies prohibited live-brokerage SDKs are absent from `src/`.
- **Disclosure**: See [`SECURITY.md`](../SECURITY.md) for responsible disclosure via GitHub Security Advisories.
