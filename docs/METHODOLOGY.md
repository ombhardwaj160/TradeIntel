# Methodology — Forecasting, Calibration, Backtesting & Risk

## 1. Chronological Validation & Leakage Controls

Financial time series violate i.i.d. assumptions due to overlapping forward horizons and regime shifts. TradeIntel enforces:

1. **No Random Shuffling**: Splits are strictly chronological across `origin_time`.
2. **Purging & Temporal Embargo**: Training slices terminate at least `horizon_bars` (or 60 sessions in multi-horizon `selective/production.py`) before the next validation, calibration, or conformal slice begins.
3. **Training-Only Preprocessing**: Feature scaling (`mean`, `std`, `median`, `IQR`), missing-value imputation, and OOD covariance matrices (`LedoitWolf`) are fit solely on training folds.
4. **Untouched Final Holdout**: Model selection and hyperparameter trials (`Optuna` in `src/intelligence/alpha_research.py`) operate strictly on development folds; final holdout evaluation runs once.

---

## 2. Probability Calibration & Uncertainty

Raw classifier scores (especially from boosted trees or imbalanced classes) are frequently miscalibrated. TradeIntel uses:

- **Platt Scaling / Temperature Scaling (`src/intelligence/validation.py`, `src/quant/validation.py`)**: Fit on a chronological post-training calibration partition separate from both model fitting and final testing.
- **Conformal Prediction Intervals (`src/intelligence/models.py`, `src/intelligence/selective/models.py`)**: Non-conformity residuals scored on a dedicated chronological conformal slice yield distribution-free prediction intervals (`[low, high]`).
- **Out-of-Distribution (OOD) Guard**: Ledoit-Wolf shrinkage covariance Mahalanobis distance flags observations exceeding the 99.5th training percentile or `>20%` missing features.

---

## 3. Evaluation Metrics & Baselines

Every model is compared on identical resolved keys against naive baselines:

- **Probabilistic Scoring**:
  - **Brier Score**: $\text{BS} = \frac{1}{N}\sum_{i=1}^N (p_i - y_i)^2$ (or multiclass $\frac{1}{N}\sum_i \sum_k (p_{i,k} - \mathbb{1}[y_i=k])^2$).
  - **Log Loss**: $-\frac{1}{N}\sum_i \log(\text{clip}(p_{i, y_i}, 10^{-8}, 1))$.
  - **Expected Calibration Error (ECE)**: Sample-weighted $| \text{confidence} - \text{accuracy} |$ across probability bins.
- **Baselines**: `MajorityClassBaseline` / training class prevalence, `Always-UP`, `Always-NOT-UP`, and `ZeroReturnBaseline` (0.0% return).
- **Decision Abstention Gate**: Any model failing sample-size ($\ge 60$ independent observations), calibration, risk/reward ($\ge 2.0$), or positive net-of-cost edge checks outputs **`NO TRADE`**.

---

## 4. Backtesting & Indian Statutory Friction

TradeIntel simulates Indian cash-equity execution with strict realism:

1. **Next-Bar Open Execution**: Signals formed at bar $t$ close fill at bar $t+1$ open plus slippage.
2. **Gap-Through-Stop Rule**: If bar open breaches stop-loss, fill occurs at the worse opening price (`GAP_STOP_HIT`).
3. **Adverse Collision Priority**: If both stop-loss and target are breached within the same candle, stop-loss is assumed hit first (`COLLISION_STOP_HIT`).
4. **Statutory Cost Schedule (`src/risk/costs.py`, `src/intelligence/selective/costs.py`)**:
   - Brokerage: ₹0 delivery / `min(₹20, 0.03%)` per order intraday & F&O
   - STT: `0.1%` buy+sell delivery; `0.025%` sell-side intraday
   - Exchange turnover fees, SEBI charges (`₹10/crore`), state stamp duty (buy side), `18%` GST on `(brokerage + exchange + SEBI)`, slippage, and `₹15.93` sell-side DP charge (incl. GST) for delivery trades.
5. **Micro-Capital Paper Constraint**: Research replays enforce **₹1,000 paper capital** and **₹10 maximum all-in initial risk per trade** (whole shares only, zero leverage).
