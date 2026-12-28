# TradeIntel AI Model Inventory

This document catalogs every AI, machine learning, and statistical model discovered in the TradeIntel codebase and its companion local runtime environment, including model architectures, serialization formats, input/output contracts, dependencies, training provenance, and redistribution status.

> [!NOTE]
> Private filesystem usernames and local host paths have been generalized as `<RUNTIME_DIR>` (configured via `TRADEINTEL_RUNTIME`, defaulting to `./runtime`) and `<REPO_ROOT>`.

---

## 1. Summary Inventory

| # | Model / System | Role | Architecture & Algorithm | Format | Weights Redistributable? | Status in Public Repo |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | **Selective Profit Ensemble (`AdaptiveMixture`)** | Daily frozen multi-horizon profit classifier (1d, 3d, 5d, 10d, 20d, 60d) | 4-component mixture: Regularized Logistic Regression + LightGBM (+ quantile net-return heads) + XGBoost + CatBoost, Platt calibration, conformal prediction, Ledoit-Wolf OOD | Native JSON + LightGBM `.txt` + XGBoost `.ubj` + CatBoost `.cbm` + SHA-256 integrity manifest | Code: Yes (Apache-2.0); Local fitted checkpoints excluded (trained on private historical NSE archive) | Code included (`src/intelligence/selective/models.py`); local checkpoints excluded |
| 2 | **Phase 6 Direction & Control Shadows** | Multi-horizon direction (`close_{1,3,5,10,20}`), `open_1`, `market_relative_1`, `sector_relative_1`, `friction_1`, baseline control | Regularized Logistic, Regime Logistic, LightGBM, XGBoost, CatBoost, Hierarchical Market+Sector Residual Ridge/Logit | `.joblib` | Code: Yes; `.joblib` artifacts excluded | Code included (`src/intelligence/direction_models.py`) |
| 3 | **Native Core ML Models (`src/ml/`)** | Lightweight deterministic direction & return forecasting | `MajorityClassBaseline`, `SoftmaxLogisticRegression` (L2), `DecisionStumpEnsemble` (bagged trees), `RidgeRegressionReturnModel`, `ConditionalTargetProbabilityModel` | Pure NumPy in-memory | Yes (Apache-2.0, trained on demand) | Fully included (`src/ml/models.py`, `src/ml/forecasting.py`) |
| 4 | **Quant Lab Tree Ensemble** | On-demand single-symbol 5-session direction & return ensemble | XGBoost + LightGBM + CatBoost classifier/regressor pairs + TreeExplainer SHAP + temperature calibration | Native `.txt`, `.json`, `.cbm` | Code: Yes; local fit artifacts excluded | Code included (`src/quant/market.py`, `src/quant/validation.py`) |
| 5 | **Quant Lab CPU LSTM** | Optional sequential return challenger | 2-tensor PyTorch `nn.LSTM(n_features, 32)` + `nn.Linear(32, 1)`, 20-bar sequences, Huber loss, Gaussian CDF + temperature calibration | `.safetensors` | Code: Yes; local checkpoints excluded | Code included (`src/quant/deep.py`, `src/quant/adapters.py`) |
| 6 | **Amazon Chronos-Bolt Tiny** | Optional zero-shot time-series quantile forecaster | `amazon/chronos-bolt-tiny` (pinned rev `a0e552de83495b5c28c14c71c374f3e33280b340`, ~34.6 MB) | `model.safetensors` | **Apache-2.0** (separately downloadable from Hugging Face; not bundled in Git) | Adapter included (`src/quant/adapters.py`) |
| 7 | **ProsusAI FinBERT** | Optional local financial headline sentiment classifier | `ProsusAI/finbert` BERT-base sequence classifier (pinned rev `0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031`, ~438 MB) | `model.safetensors` | **NO — CC-BY-NC-SA-4.0 (Noncommercial ONLY)** | Adapter included with explicit `noncommercial=True` guard; weights strictly excluded |
| 8 | **Alpha & Shared Research Models (`SharedModels`, `AlphaForecaster`)** | Cross-sectional residual & return challengers | LightGBM, XGBoost, Ridge, BayesianRidge, Regime MoE + Platt calibration & conformal intervals | Native `.txt`, `.json`, SHA-256 `state.json` | Code: Yes; local fit checkpoints excluded | Code included (`src/intelligence/models.py`, `src/intelligence/alpha_models.py`) |
| 9 | **Research Lab Bundles (Phases 10–15, Predictive & Opportunity Engines)** | Isolated retrospective NSE EQ studies (H1 direction & H5 3%/2% barrier) | Logistic, Ridge, LightGBM, XGBoost, Rankers (`h5_3_2`, `logistic_calibrated`) | `.joblib` | Code: Yes; local research `.joblib` bundles excluded | Code included (`research/predictive_engine/`, `research/opportunity_engine/`, `research/phase11/`–`phase15/`) |

---

## 2. Primary Production / Daily Frozen Model Details

### 2.1 `AdaptiveMixture` (Daily Scheduled Frozen Profit Ensemble)
- **Implementation**: `src/intelligence/selective/models.py` (`ProbabilityModel`, `AdaptiveMixture`), invoked by `src/intelligence/daily/workflow.py`.
- **Runtime Checkpoint Location**: `<RUNTIME_DIR>/phase4/shadow_models/shadow_{1,3,5,10,20,60}d_*/mixture/`
  - Manifest: `<RUNTIME_DIR>/daily/frozen_evaluation.json`
  - Pinned horizons & IDs discovered in local runtime:
    - `1d`: `shadow_1d_bb50868799ae` (`99,542` fit rows)
    - `3d`: `shadow_3d_d8423a60bb0c` (`99,951` fit rows)
    - `5d`: `shadow_5d_3956d6c2bb74` (`99,947` fit rows)
    - `10d`: `shadow_10d_2f120261b746` (`100,047` fit rows)
    - `20d`: `shadow_20d_a6ed9a578772` (`100,011` fit rows)
    - `60d`: `shadow_60d_da92b76ba3bf` (`100,026` fit rows)
- **Components per Horizon**:
  - `component_0`: Regularized `LogisticRegression(C=0.1)` (`state.json`)
  - `component_1`: `LGBMClassifier` + `LGBMRegressor` net-return mean & `0.1`/`0.9` quantile heads (`classifier.txt`, `mean.txt`, `low.txt`, `high.txt`)
  - `component_2`: `XGBClassifier` (`classifier.ubj`)
  - `component_3`: `CatBoostClassifier` (`classifier.cbm`)
- **Feature Inputs**: Causal technical, liquidity, volatility, breadth, and macro context features defined in `src/intelligence/selective/features.py` (IQR-scaled, clipped to `[-12, 12]`, NaNs imputed with training median via `FeatureSchema`).
- **Output Schema**:
  - `raw_p`, calibrated `p` (Platt scaling), `disagreement` (std across components), `expected_net`, `net_low`, `net_high` (conformalized quantiles), `positive_set` / `negative_set`, `ood` / `ood_distance` (Ledoit-Wolf Mahalanobis distance), `decision` (hard-gated `NO TRADE` until qualification passes).
- **Training Data Provenance**: Historical NSE equity panel (`<RUNTIME_DIR>/phase3/research_data/alpha_panel.parquet` + `phase4/research_data/labels_{h}d.parquet`), purged chronologically across fit/weight/calibration/conformal windows.
- **External LLM / Paid API**: **None.** Zero external LLM or paid inference calls.

### 2.2 Pretrained External Models (Optional Quant Lab Adapters)
1. **Amazon Chronos-Bolt Tiny (`amazon/chronos-bolt-tiny`)**
   - Local cache: `<RUNTIME_DIR>/models/chronos-bolt-tiny/model.safetensors` (~34.6 MB, revision `a0e552de83495b5c28c14c71c374f3e33280b340`).
   - Licence: **Apache-2.0**.
   - Pretraining cutoff for Indian equities is unverified (`pretraining_cutoff_verified: false`), so outputs are flagged `calibrated=False`, `validated_oos=False`, `decision='NO TRADE'`.
2. **ProsusAI FinBERT (`ProsusAI/finbert`)**
   - Local cache: `<RUNTIME_DIR>/models/finbert/model.safetensors` (~438 MB, revision `0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031`).
   - Licence: **CC-BY-NC-SA-4.0** (noncommercial use only).
   - `src/quant/adapters.py::finbert()` requires explicit `noncommercial=True` and `local_files_only=True` with `trust_remote_code=False`. Weights are **never bundled or redistributed** with TradeIntel.

---

## 3. Hardware & Runtime Requirements

- **Core Pipeline (`src/ml/`, `src/risk/`, `src/backtesting/`, `src/paper_trading/`)**:
  - CPU-only Python 3.11/3.12 (`numpy`, `pandas`, `scipy`, `scikit-learn`, `pydantic`, `pyarrow`).
  - Runs comfortably in < 512 MB RAM without GPU.
- **Tree Ensembles & DuckDB Research (`src/intelligence/`, `src/quant/`)**:
  - CPU multi-threading capped at 2 threads (`OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`).
  - Peak memory ~1.3–2.3 GiB for full multi-year NSE panel studies.
- **Optional Neural Workers (`LSTM`, `Chronos-Bolt Tiny`, `FinBERT`)**:
  - CPU-capable (`torch` CPU wheel supported) or optional CUDA GPU (< 2 GB VRAM for inference).
