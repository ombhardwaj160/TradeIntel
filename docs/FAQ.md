# Frequently Asked Questions (FAQ)

### 1. Does TradeIntel execute real trades or connect to Groww?
**No.** TradeIntel is strictly an offline-first quantitative research and paper-trading platform. Live trading is permanently disabled (`live_execution_enabled = false`, `paper_only = true`). Statutory brokerage/fee calculations model typical Indian discount-broker tariffs (such as Groww equity delivery and intraday schedules) purely for realistic simulation.

### 2. Why do the models often output `NO TRADE`?
TradeIntel enforces a strict abstention gate (`src/quant/core.py::decide`, `src/ml/prediction.py`). If out-of-sample performance does not beat naive baselines after transaction costs, if sample size is below 60 independent observations, or if corporate-action / benchmark provenance is incomplete, the system refuses to fabricate a buy signal and outputs **`NO TRADE`**.

### 3. Why is the paper-trading experiment configured with ₹1,000 capital and ₹10 max risk?
Micro-capital constraints force models and strategies to confront real Indian statutory friction—especially fixed sell-side DP charges (`₹15.93` incl. GST) and STT—rather than hiding behind unrealistic large-account averages.

### 4. Are pretrained AI weights included in this repository?
No. Local fitted checkpoints and large pretrained weights (`amazon/chronos-bolt-tiny`, `ProsusAI/finbert`) are excluded from Git. In particular, `ProsusAI/finbert` weights carry a **CC-BY-NC-SA-4.0** (noncommercial only) licence and are never bundled. Native models in `src/ml/` train deterministically from scratch in seconds on CPU.

### 5. Can I run TradeIntel without a GPU?
Yes. All core ML models (`SoftmaxLogisticRegression`, `DecisionStumpEnsemble`, `RidgeRegressionReturnModel`, LightGBM, XGBoost, CatBoost), backtesting, and the Streamlit dashboard run deterministically on CPU.

### 6. Is TradeIntel financial advice?
No. TradeIntel is research and educational software only. Nothing in this repository constitutes investment advice or a promise of profitability.
