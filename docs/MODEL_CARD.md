# Model Card — TradeIntel Forecasting Models

## 1. Model Purpose & Scope

TradeIntel provides probabilistic directional classifiers, expected return regressors, conformal prediction intervals, and path-dependent target/stop barrier estimators for **Indian equity research (NSE & BSE)** in a **strictly paper-only** environment.

- **Intended Use**: Quantitative research, out-of-sample probability calibration studies, walk-forward backtest methodology verification, and educational paper-trading simulation.
- **Out-of-Scope Use**: Live capital deployment, automated brokerage order routing, intraday high-frequency execution, financial advice, or claims of guaranteed alpha.

---

## 2. Model Architectures

1. **Native Deterministic Models (`src/ml/`)**
   - `SoftmaxLogisticRegression`: Multinomial logistic regression with L2 regularization, training-only standardization, and deterministic `np.random.default_rng` initialization.
   - `DecisionStumpEnsemble`: Native bagged tree ensemble (Gini impurity, `sqrt(d)` feature subsampling).
   - `RidgeRegressionReturnModel`: Closed-form L2 linear regression with homoskedastic or volatility-scaled empirical residual quantile intervals.
   - `ConditionalTargetProbabilityModel`: L2-regularized binary logistic regression for path target-hitting probabilities.
2. **Gradient-Boosted & Mixture Ensembles (`src/intelligence/selective/models.py`, `src/quant/market.py`)**
   - `AdaptiveMixture`: Four-family classifier mixture (`LogisticRegression`, `LGBMClassifier`, `XGBClassifier`, `CatBoostClassifier`) with regime-conditional log-loss weighting, Platt scaling (`ProbabilityCalibration`), conformal prediction bounds, and Ledoit-Wolf Mahalanobis OOD detection.
3. **Optional Neural / Foundation Research Workers (`src/quant/deep.py`, `src/quant/adapters.py`)**
   - Small CPU LSTM (`nn.LSTM(n_features, 32)` + `nn.Linear(32, 1)`, 20-bar trailing sequences, Huber loss).
   - External adapters (weights not bundled): `amazon/chronos-bolt-tiny` (Apache-2.0) and `ProsusAI/finbert` (CC-BY-NC-SA-4.0, noncommercial local research only).

---

## 3. Training Methodology & Data Provenance

- **Chronological Partitioning**: All evaluations enforce strict temporal ordering with multi-session purge/embargo gaps (`horizon_bars` or 60-session purges in `selective/production.py`) between fit, ensemble weighting, probability calibration, conformal scoring, and test slices.
- **Training-Only Preprocessing**: Feature medians, IQRs, missingness indicators, and standardization statistics are fit exclusively on training partitions.
- **Data Provenance**:
  - Bundled sample CSVs (`data/samples/`): Synthetic OHLCV fixtures for testing and reproducible benchmarks.
  - Real Indian market workflows: Official NSE daily bhavcopy/equity catalogs and delayed Yahoo Finance `.NS`/`.BO` candles (user-fetched locally; not redistributed in Git).

---

## 4. Input Features & Output Interpretation

- **Core Technical Features (`src/ml/features.py`)**: 16 strictly causal features (`ret_1`, `ret_3`, `ret_5`, `sma_20_dist_pct`, `sma_50_dist_pct`, `ema_9_dist_pct`, `rsi_14`, `atr_14_pct`, `macd_hist`, `bb_bandwidth`, `bb_pct_b`, `adx_14`, `rvol_20`, `body_to_range`, `upper_wick_ratio`, `lower_wick_ratio`).
- **Outputs**:
  - Calibrated class probabilities ($P(\text{UP}), P(\text{DOWN}), P(\text{SIDEWAYS})$ or binary $P(\text{Profit})$).
  - Point return estimates + conformalized lower/upper bounds.
  - Explicit **NO TRADE** abstention gate (`src/ml/prediction.py`, `src/quant/core.py::decide`) when freshness, calibration, sample size ($\ge 60$), risk/reward ($\ge 2.0$), or after-cost expected net edge checks fail.

---

## 5. Observed Performance & Known Weaknesses

- **Honest Baseline Finding**: Across historical NSE studies documented in `research/predictive_engine/PREDICTIVE_ENGINE_RESULTS.md`, `research/opportunity_engine/OPPORTUNITY_ENGINE_RESULTS.md`, and `reports/QUANT_FEATURE_STATUS.md`, tested models **did not establish a tradable after-cost edge** over simple baselines (majority/prevalence/zero-return) and consistently return `NO TRADE` under ₹1,000 shared-cash replay constraints.
- **Known Weaknesses**:
  - Survivorship bias and missing historical index membership / corporate-action adjustment factors in free public EOD feeds.
  - Small-capital sensitivity: ₹15.93 sell-side DP charge plus statutory taxes (STT, GST, stamp duty, exchange/SEBI fees) dominate expected returns on ₹1,000 accounts.
  - Non-stationarity across Indian market volatility regimes.

---

## 6. Licensing

- **TradeIntel Source Code**: Apache License 2.0 (`LICENSE`).
- **Excluded Weights**: Pretrained `ProsusAI/finbert` weights are CC-BY-NC-SA-4.0 (noncommercial) and are **not distributed** in this repository. Private locally fitted checkpoints are also excluded.
