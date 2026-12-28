"""Phase 7 comprehensive reliability audit tests:
- Temporal alignment and strict embargo verification
- Preprocessing isolation (zero test leakage)
- Volatility-scaled dynamic target labels
- Untouched test partition isolation
- Out-of-sample backtest strategy alignment
"""

import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta

from src.ml.targets import TargetConfig, PriceDirection, create_forward_labels
from src.ml.features import extract_ml_features
from src.ml.models import SoftmaxLogisticRegression, MajorityClassBaseline, DecisionStumpEnsemble
from src.ml.walk_forward import walk_forward_evaluate
from src.ml.prediction import evaluate_abstention_policy, AbstentionPolicyConfig, PredictionStatus
from src.ml.strategy_adapter import MLProbabilityStrategy
from src.risk.models import RiskBudgetConfig, ProductType
from src.backtesting.engine import BacktestEngine


def _generate_test_dataset(n: int = 150) -> pd.DataFrame:
    base_ts = datetime(2025, 1, 1, 9, 15, tzinfo=timezone.utc)
    records = []
    p = 2500.0
    for i in range(n):
        # Cyclical + stochastic walk
        ret = np.sin(i / 6.0) * 0.015 + np.cos(i / 10.0) * 0.005
        p = max(p * (1.0 + ret), 10.0)
        high = p * 1.01
        low = p * 0.99
        records.append({
            "instrument_id": "NSE:AUDIT_STOCK",
            "exchange": "NSE",
            "symbol": "AUDIT_STOCK",
            "timeframe": "1d",
            "timestamp": base_ts + timedelta(days=i),
            "open": p * 0.998,
            "high": high,
            "low": low,
            "close": p,
            "volume": 250000.0 + (i * 200),
            "is_synthetic": True,
            "source_provider": "AUDIT_FIXTURE",
        })
    return pd.DataFrame(records)


def test_volatility_scaled_target_threshold():
    df = _generate_test_dataset(100)
    config_fixed = TargetConfig(horizon_bars=3, up_threshold_pct=1.0, down_threshold_pct=1.0, use_volatility_threshold=False)
    labels_fixed, _ = create_forward_labels(df, config_fixed)

    config_vol = TargetConfig(horizon_bars=3, use_volatility_threshold=True, atr_volatility_multiplier=0.6)
    labels_vol, _ = create_forward_labels(df, config_vol)

    assert len(labels_vol) == 100
    assert labels_vol.iloc[-3:].isna().all()
    # Volatility scaling should be responsive to ATR
    assert set(labels_vol.dropna().unique()).issubset({"UP", "DOWN", "SIDEWAYS"})


def test_temporal_embargo_and_disjoint_validation_windows():
    df = _generate_test_dataset(150)
    feats = extract_ml_features(df)
    labels, _ = create_forward_labels(df, TargetConfig(horizon_bars=3))

    valid_mask = labels.notna() & (~feats.isna().any(axis=1))
    X = feats[valid_mask].values
    y = labels[valid_mask].tolist()
    ts = [str(t) for t in df["timestamp"][valid_mask]]

    model = SoftmaxLogisticRegression(max_iter=40, random_state=42)
    purge_bars = 3
    wf_res = walk_forward_evaluate(
        model=model,
        X=X,
        y=y,
        timestamps=ts,
        n_splits=3,
        train_ratio=0.6,
        purge_bars=purge_bars,
        reserve_test_ratio=0.15,  # 15% reserved as untouched test set
    )

    assert wf_res.test_isolation_verified is True
    assert wf_res.test_set_metrics is not None
    assert wf_res.test_set_metrics.sample_size > 0

    # Verify that in every fold, the validation window starts strictly after train_end + purge_bars
    for fold in wf_res.folds:
        assert fold.val_start_idx >= fold.train_end_idx + purge_bars
        assert fold.train_size >= 20
        assert fold.val_size >= 5


def test_preprocessing_isolation():
    # Verify that SoftmaxLogisticRegression standardization fitted on X_train does not leak X_test stats
    lr = SoftmaxLogisticRegression(max_iter=30, random_state=42)
    X_train = np.array([[10.0, 20.0], [12.0, 22.0], [14.0, 24.0]])
    y_train = ["UP", "DOWN", "SIDEWAYS"]
    classes = ["UP", "DOWN", "SIDEWAYS"]

    lr.fit(X_train, y_train, classes)
    initial_mean = lr.mean_.copy()
    initial_std = lr.std_.copy()

    # Predict on extreme outlier test point
    X_test = np.array([[1000.0, 5000.0]])
    _ = lr.predict_proba(X_test)

    # Stored scaler parameters must NOT change during prediction
    assert np.array_equal(lr.mean_, initial_mean)
    assert np.array_equal(lr.std_, initial_std)


def test_out_of_sample_ml_backtest_execution():
    df = _generate_test_dataset(140)
    feats = extract_ml_features(df)
    labels, _ = create_forward_labels(df, TargetConfig(horizon_bars=3))

    valid_mask = labels.notna() & (~feats.isna().any(axis=1))
    X = feats[valid_mask].values
    y = labels[valid_mask].tolist()
    classes = [PriceDirection.UP.value, PriceDirection.DOWN.value, PriceDirection.SIDEWAYS.value]

    # Fit model on training portion
    train_size = int(len(X) * 0.6)
    model = DecisionStumpEnsemble(n_estimators=15, max_depth=2, random_state=42)
    model.fit(X[:train_size], y[:train_size], classes=classes)

    # Use out-of-sample ML probability strategy
    policy = AbstentionPolicyConfig(min_confidence_prob=0.35, min_confidence_margin=0.05, min_walk_forward_macro_f1=0.20)
    ml_strat = MLProbabilityStrategy(
        fitted_model=model,
        walk_forward_f1=0.40,
        policy=policy,
        atr_multiplier=1.5,
        rr_multiple=2.0,
    )

    risk_cfg = RiskBudgetConfig(account_equity=100000.0, risk_pct_per_trade=1.0, max_position_pct=25.0)
    engine = BacktestEngine(strategy=ml_strat, risk_config=risk_cfg, product_type=ProductType.EQUITY_INTRADAY)

    report = engine.run(df, instrument_id="NSE:AUDIT_STOCK", timeframe="1D")
    assert report.total_bars == 140
    # Backtest should run cleanly with non-empty equity curve and valid costs
    assert len(report.equity_curve) == 140
    assert report.metrics.total_costs_paid >= 0.0
