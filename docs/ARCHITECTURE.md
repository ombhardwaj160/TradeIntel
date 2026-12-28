# TradeIntel Architecture

TradeIntel is designed as a modular, local-first quantitative research and paper-trading platform tailored to Indian equity markets (`NSE` and `BSE`, `INR`, `Asia/Kolkata` timezone).

## High-Level System Diagram

```mermaid
flowchart LR
    subgraph Data["1. Market Data & Provenance (src/data)"]
        CSV["CSV / Sample Fixtures"]
        YF["Yahoo Finance Adapter"]
        NSE["NSE EOD Bhavcopy Adapter"]
        REG["SQLite Instrument Registry"]
        PQ["Atomic Parquet Store + SHA-256 Manifests"]
        CSV --> PQ
        YF --> PQ
        NSE --> PQ
        REG <--> PQ
    end

    subgraph Features["2. Causal Features & Targets (src/ml, src/analysis)"]
        IND["Deterministic Indicators (RSI, ATR, MACD, BB)"]
        FEAT["Causal Feature Extractor"]
        TGT["Forward Horizon & Barrier Labels"]
        IND --> FEAT
    end

    subgraph Models["3. Forecasting & Calibration (src/ml, src/intelligence, src/quant)"]
        BASE["Native ML (Logit, Stump Ensemble, Ridge)"]
        ENS["AdaptiveMixture (Logit, LGBM, XGB, CatBoost)"]
        CAL["Platt / Temperature Calibration + Conformal Bounds"]
        OOD["Ledoit-Wolf OOD Detector"]
        BASE --> CAL
        ENS --> CAL
        CAL --> OOD
    end

    subgraph Risk["4. Risk, Costs & Paper Execution (src/risk, src/backtesting, src/paper_trading)"]
        COST["Indian Statutory Costs (STT, GST, Stamp, SEBI, DP)"]
        SIZE["Whole-Share Fee-Aware Sizing"]
        SIM["Next-Bar Open Simulator (Adverse Collision)"]
        JRN["Append-Only SQLite Paper Journal"]
        COST --> SIZE --> SIM --> JRN
    end

    subgraph UI["5. Localhost Interfaces (src/dashboard, scripts)"]
        DASH["Streamlit Dashboard (127.0.0.1:8501)"]
        BENCH["Benchmark & Research CLIs"]
    end

    PQ --> FEAT --> Models --> Risk --> UI
    Data --> UI
```

## Package Structure

| Package / Path | Responsibility |
| :--- | :--- |
| `config/` | Application settings (`settings.py`), portable runtime template (`quant_runtime.example.json`), lint/tooling configs. |
| `src/data/` | Pydantic schemas (`schemas.py`), SQLite `InstrumentRegistry`, atomic UTC `ParquetCandleStore`, SHA-256 `ManifestManager`, NSE/Yahoo/mock data providers, and security-validated CSV ingestion. |
| `src/analysis/` | Technical indicators, candlestick geometry, support/resistance clustering, market regime classification, 5-day opportunity scoring, and walk-forward opportunity validator. |
| `src/ml/` | Pure-NumPy deterministic ML models (`SoftmaxLogisticRegression`, `DecisionStumpEnsemble`, `RidgeRegressionReturnModel`), causal walk-forward CV with temporal embargo, target probability modeling, and abstention policy. |
| `src/risk/` | Whole-share position sizing (`calculate_position_size`), portfolio risk limits, ATR stops, R:R targets, and Indian equity/F&O statutory cost calculation. |
| `src/backtesting/` | Next-bar open event-driven `BacktestEngine`, adverse stop/target collision execution simulator (`evaluate_bar_exit`), and trade/equity metrics. |
| `src/paper_trading/` | `SignalGenerator` (11-step causal pipeline), `PaperPortfolio` (cash conservation invariants), `PaperJournal` (SQLite persistence), and watchlist manager. |
| `src/intelligence/` | Multi-horizon `AdaptiveMixture` (`selective/`), daily scheduled research workflow (`daily/`), official NSE/index reconciliation (`reliability.py`), phase 6–10 direction & alpha challengers. |
| `src/quant/` | Quant Lab engine (`core.py`, `market.py`, `validation.py`, `deep.py`, `adapters.py`, `replay.py`, `control.py`), append-only `EvidenceStore`, Qlib/FinBERT/Chronos/LSTM adapters. |
| `src/evaluation/` | Exposure-adjusted NIFTY 50 benchmark comparison, regime analysis, concentration & verdict diagnostics. |
| `src/monitoring/` | Market regime monitor, position risk monitor, transaction cost / GST audit monitor, and strategy health monitor. |
| `src/dashboard/` | Localhost-bound (`127.0.0.1:8501`) Streamlit multi-page application. |
| `src/utils/` | Path traversal defense (`validate_safe_path`), upload validation, error path masking, and SHA-256 backup/restore (`backup.py`). |
| `research/` | Isolated retrospective experiments (Phases 11–15, `predictive_engine`, `opportunity_engine`, `prediction_recovery`). |
| `scripts/` | Reproducible benchmark CLI (`run_benchmark.py`), scheduled research entry point (`run_daily_research.py`), and setup helpers. |

## Safety & Isolation Boundaries

- **No Live Broker Routing**: Zero order-placement APIs exist in the codebase (`live_execution_enabled = false`, `paper_only = true`).
- **Loopback Only**: `.streamlit/config.toml` binds strictly to `127.0.0.1:8501` with telemetry disabled.
- **Immutable Audit Trails**: Research ledgers (`EvidenceStore`, `ShadowLedger`, `selective_forward.sqlite3`) enforce SQLite `UPDATE`/`DELETE` abort triggers.
