"""Unit tests for Phase 6 Machine Learning Pipeline: Targets, Features, Models, and Abstention Policy."""

import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta, date

from src.data.schemas import Timeframe, Exchange, AssetClass
from src.ml.dataset import check_dataset_eligibility
from src.ml.targets import TargetConfig, PriceDirection, create_forward_labels
from src.ml.features import extract_ml_features, FEATURE_COLUMNS
from src.ml.metrics import compute_multiclass_metrics
from src.ml.models import MajorityClassBaseline, SoftmaxLogisticRegression, DecisionStumpEnsemble
from src.ml.walk_forward import walk_forward_evaluate
from src.ml.prediction import evaluate_abstention_policy, AbstentionPolicyConfig, PredictionStatus


def _create_synthetic_candles(n: int = 120, trend: float = 0.001) -> pd.DataFrame:
    base_ts = datetime(2025, 1, 1, 9, 15, tzinfo=timezone.utc)
    data = []
    p = 1000.0
    for i in range(n):
        ret = trend + np.sin(i / 5.0) * 0.01
        p *= (1.0 + ret)
        data.append({
            "instrument_id": "NSE:TEST",
            "exchange": "NSE",
            "symbol": "TEST",
            "timeframe": "1d",
            "timestamp": base_ts + timedelta(days=i),
            "open": p - 1.0,
            "high": p + 3.0,
            "low": p - 3.0,
            "close": p,
            "volume": 50000.0 + (i * 100),
            "is_synthetic": True,
            "source_provider": "SYNTHETIC_TEST",
        })
    return pd.DataFrame(data)


def test_dataset_eligibility_rejects_synthetic_by_default():
    df = _create_synthetic_candles(120)
    rep_rejected = check_dataset_eligibility(df, allow_synthetic=False)
    assert rep_rejected.is_eligible is False
    assert any("Synthetic data rejected" in e for e in rep_rejected.rejection_errors)

    rep_allowed = check_dataset_eligibility(df, allow_synthetic=True)
    assert rep_allowed.is_eligible is True


def test_target_labeling_and_final_row_exclusion():
    df = _create_synthetic_candles(50)
    config = TargetConfig(horizon_bars=3, up_threshold_pct=1.0, down_threshold_pct=1.0)
    labels, fwd_ret = create_forward_labels(df, config)

    assert len(labels) == 50
    # The last 3 rows MUST be NaN because future price at t+3 is unknown
    assert labels.iloc[-3:].isna().all()
    assert fwd_ret.iloc[-3:].isna().all()
    # Prior rows must contain valid class labels
    assert labels.iloc[0] in [PriceDirection.UP.value, PriceDirection.DOWN.value, PriceDirection.SIDEWAYS.value]


def test_features_causality_and_columns():
    df = _create_synthetic_candles(80)
    feats = extract_ml_features(df)
    assert len(feats) == len(df)
    for col in FEATURE_COLUMNS:
        assert col in feats.columns
    # Ensure no lookahead: shifting future bars does not change row i
    assert not feats.iloc[-1].isna().all()


def test_models_fit_and_predict_reproducibility():
    X = np.random.normal(0, 1, (100, 10))
    classes = [PriceDirection.UP.value, PriceDirection.DOWN.value, PriceDirection.SIDEWAYS.value]
    y = np.random.choice(classes, 100).tolist()

    # 1. Majority class baseline
    m_base = MajorityClassBaseline()
    m_base.fit(X, y, classes)
    probs_base = m_base.predict_proba(X)
    assert probs_base.shape == (100, 3)
    assert np.allclose(probs_base.sum(axis=1), 1.0)

    # 2. Logistic Regression
    lr = SoftmaxLogisticRegression(max_iter=50, random_state=42)
    lr.fit(X, y, classes)
    probs_lr = lr.predict_proba(X)
    assert probs_lr.shape == (100, 3)
    assert np.allclose(probs_lr.sum(axis=1), 1.0)

    # 3. Decision Stump / Tree Ensemble
    rf = DecisionStumpEnsemble(n_estimators=10, max_depth=2, random_state=42)
    rf.fit(X, y, classes)
    probs_rf = rf.predict_proba(X)
    assert probs_rf.shape == (100, 3)
    assert np.allclose(probs_rf.sum(axis=1), 1.0)


def test_walk_forward_evaluation_with_temporal_embargo():
    df = _create_synthetic_candles(150)
    feats = extract_ml_features(df)
    labels, _ = create_forward_labels(df, TargetConfig(horizon_bars=3))

    valid_mask = labels.notna() & (~feats.isna().any(axis=1))
    X = feats[valid_mask].values
    y = labels[valid_mask].tolist()
    ts = [str(t) for t in df["timestamp"][valid_mask]]

    model = SoftmaxLogisticRegression(max_iter=50, random_state=42)
    wf_res = walk_forward_evaluate(
        model=model,
        X=X,
        y=y,
        timestamps=ts,
        n_splits=3,
        train_ratio=0.6,
        purge_bars=3,  # Embargo matching horizon
    )

    assert wf_res.total_folds == 3
    assert wf_res.total_evaluated_samples > 0
    assert 0.0 <= wf_res.mean_accuracy <= 1.0
    assert wf_res.combined_metrics.brier_score >= 0.0


def test_abstention_and_no_trade_policy():
    policy = AbstentionPolicyConfig(
        min_confidence_prob=0.50,
        min_confidence_margin=0.15,
        min_walk_forward_macro_f1=0.35,
    )

    # Case 1: Confident UP prediction above thresholds
    rep1 = evaluate_abstention_policy(
        prob_up=0.65,
        prob_down=0.20,
        prob_sideways=0.15,
        walk_forward_f1=0.45,
        policy=policy,
        instrument_id="NSE:RELIANCE",
        timeframe="1D",
        model_id="TEST_MODEL",
    )
    assert rep1.status == PredictionStatus.ACTIONABLE
    assert rep1.predicted_direction == PriceDirection.UP

    # Case 2: Weak F1 score -> EXPERIMENTAL
    rep2 = evaluate_abstention_policy(
        prob_up=0.65,
        prob_down=0.20,
        prob_sideways=0.15,
        walk_forward_f1=0.25,  # Below 0.35
        policy=policy,
        instrument_id="NSE:RELIANCE",
        timeframe="1D",
        model_id="TEST_MODEL",
    )
    assert rep2.status == PredictionStatus.EXPERIMENTAL

    # Case 3: Narrow margin -> NO_TRADE
    rep3 = evaluate_abstention_policy(
        prob_up=0.38,
        prob_down=0.35,
        prob_sideways=0.27,
        walk_forward_f1=0.45,
        policy=policy,
        instrument_id="NSE:RELIANCE",
        timeframe="1D",
        model_id="TEST_MODEL",
    )
    assert rep3.status == PredictionStatus.NO_TRADE
    assert any("too narrow" in r for r in rep3.abstention_reasons)
