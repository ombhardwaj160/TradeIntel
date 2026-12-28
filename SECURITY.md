# Security Policy

## Scope & Safety Boundaries

TradeIntel is an **offline-first, paper-only** quantitative research and market
forecasting platform:

- **Live trading is disabled** (`live_execution_enabled = false`, `paper_only = true`).
- The repository contains **zero live broker order-routing endpoints** and **zero API keys**.
- The Streamlit local dashboard binds strictly to loopback `127.0.0.1:8501` with
  usage telemetry disabled (`gatherUsageStats = false`).
- Native model serialization (`SharedModels`, `AlphaForecaster`, `AdaptiveMixture`)
  uses SHA-256 verified JSON, LightGBM `.txt`, XGBoost `.ubj`/`.json`, CatBoost `.cbm`,
  and `safetensors` formats rather than arbitrary unpickling.

## Reporting a Vulnerability

If you discover a security vulnerability (such as path traversal, unsafe deserialization,
SQL injection, accidental credential exposure, or broken paper-only guardrails):

1. **Do not open a public GitHub issue** for unpatched security vulnerabilities.
2. Report it privately via **GitHub Security Advisories** (`Security` tab -> `Report a vulnerability`
   on the repository) with:
   - Affected file(s) and line numbers
   - Reproduction steps or proof-of-concept
   - Potential impact assessment
3. We aim to acknowledge reports within 72 hours and coordinate a fix before public disclosure.

## Supported Versions

| Version | Supported | Notes |
| :--- | :--- | :--- |
| `1.0.x` (`release/open-source-v1`) | Yes | Active public release |
| Pre-1.0 private snapshots | No | Upgrade to `1.0.0` |

## Contributor Security Checklist

- Never commit `.env`, `*.sqlite3`, `*.key`, `*.pem`, or broker tokens.
- Never load untrusted `.pkl` / `.joblib` files from external sources.
- Never use `trust_remote_code=True` when loading Hugging Face models.
- Always validate user-supplied paths with `src/utils/security.py::validate_safe_path()`.
