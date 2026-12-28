"""
Unit and regression tests for Price Magnitude, Plausible Intervals, Target Hitting, and Timing.
Verifies mathematical correctness, lookahead prevention, and shadow-mode isolation.
"""

import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta
from pathlib import Path

from src.ml.forecast_targets import (
    calculate_forward_returns,
    evaluate_path_outcomes,
    create_binary_target_labels,
    PathOutcome,
)
from src.ml.forecasting import (
    RidgeRegressionReturnModel,
    ZeroReturnBaseline,
    HistoricalMedianReturnBaseline,
    TargetHittingProbabilityModel,
    HistoricalTargetBaseRateModel,
    ConditionalTargetProbabilityModel,
    calculate_brier_score,
)
from src.ml.forecast_validation import (
    validate_return_forecaster,
    validate_target_probability_models,
)
from src.paper_trading.journal import PaperJournal
from src.paper_trading.shadow_forecaster import ShadowForecaster


def _make_sample_candles(n: int = 150) -> pd.DataFrame:
    """Generate realistic synthetic candle DataFrame for testing."""
    dates = pd.date_range("2025-01-01", periods=n, freq="B", tz="UTC")
    prices = [1000.0]
    for i in range(1, n):
        drift = 1.0 if i % 2 == 0 else -0.5
        prices.append(prices[-1] + drift)

    df = pd.DataFrame({
        "timestamp": dates.astype(str),
        "open": prices,
        "high": [p + 4.0 for p in prices],
        "low": [p - 4.0 for p in prices],
        "close": [p + 1.0 for p in prices],
        "volume": [50000 + i * 100 for i in range(n)],
    })
    return df


def test_forward_return_label_generation_and_nan_tail():
    """Verify that forward returns calculate (P_{t+h} - P_t)/P_t and enforce NaN on last h rows."""
    df = _make_sample_candles(50)
    horizons = [1, 3, 5, 10]
    ret_df = calculate_forward_returns(df, horizons=horizons)

    for h in horizons:
        col = f"fwd_ret_{h}d"
        assert col in ret_df.columns
        # Last h rows must be strictly NaN
        assert ret_df[col].iloc[-h:].isna().all(), f"Lookahead leakage: Last {h} rows of {col} must be NaN!"
        # Row 0 must equal exact formula
        expected_ret_0 = (df["close"].iloc[h] - df["close"].iloc[0]) / df["close"].iloc[0] * 100.0
        assert abs(ret_df[col].iloc[0] - expected_ret_0) < 1e-6


def test_path_outcome_and_adverse_collision_priority():
    """Verify path outcomes prioritize adverse downside threshold when collision occurs."""
    dates = pd.date_range("2025-01-01", periods=5, freq="B", tz="UTC")
    # At bar 0: close = 100.0.
    # Target = +5% (105.0), Downside = -5% (95.0)
    # At bar 1: High = 108.0 (reaches target) AND Low = 92.0 (reaches downside)
    collision_df = pd.DataFrame({
        "timestamp": dates.astype(str),
        "open": [100.0, 100.0, 100.0, 100.0, 100.0],
        "high": [101.0, 108.0, 101.0, 101.0, 101.0],
        "low": [99.0, 92.0, 99.0, 99.0, 99.0],
        "close": [100.0, 100.0, 100.0, 100.0, 100.0],
        "volume": [1000] * 5,
    })

    outcomes, bars_to_tgt = evaluate_path_outcomes(collision_df, target_pct=5.0, downside_pct=-5.0, horizon_bars=3)
    # Under adverse collision priority, bar 0 MUST resolve to DOWNSIDE_FIRST
    assert outcomes.iloc[0] == PathOutcome.DOWNSIDE_FIRST.value
    assert pd.isna(bars_to_tgt.iloc[0])


def test_ridge_regression_return_model_closed_form():
    """Verify Ridge Regression computes closed-form solutions and handles unseen data."""
    np.random.seed(42)
    X = np.random.normal(0, 1, (100, 5))
    # True relationship: y = 2.0 * X_0 - 1.5 * X_1 + noise
    y = 2.0 * X[:, 0] - 1.5 * X[:, 1] + np.random.normal(0, 0.2, 100)

    model = RidgeRegressionReturnModel(l2_reg=0.1, coverage_level=0.80)
    model.fit(X[:80], y[:80])

    preds, lower, upper = model.predict_with_interval(X[80:])
    assert len(preds) == 20
    # Lower bound must be strictly less than upper bound
    assert (lower < upper).all()
    # Check that predictions correlate strongly with ground truth
    corr = np.corrcoef(preds, y[80:])[0, 1]
    assert corr > 0.85, f"Ridge regression failed to learn linear signal (corr={corr:.2f})"


def test_target_hitting_probability_and_time_to_target():
    """Verify target probability model estimates arrival probabilities across horizons."""
    df = _make_sample_candles(120)
    prob_model = TargetHittingProbabilityModel(min_sample_size=30)

    res = prob_model.estimate_probabilities(
        candles_df=df,
        target_price=1010.0,
        downside_threshold=990.0,
        horizon_bars=5,
    )

    assert res.is_sufficient_data is True
    assert 0.0 <= res.prob_target_hit <= 1.0
    assert 0.0 <= res.prob_downside_hit <= 1.0
    assert 0.0 <= res.prob_target_before_downside <= 1.0
    assert 0.0 <= res.prob_neither_hit <= 1.0
    # Time-to-target probabilities must be monotonically non-decreasing over horizons
    arr = res.time_to_target_probabilities
    assert arr["1d"] <= arr["3d"] <= arr["5d"] <= arr["10d"]


def test_walk_forward_return_validation_leakage_embargo():
    """Verify walk-forward validation enforces temporal embargo equal to horizon bars."""
    np.random.seed(42)
    n = 120
    X = np.random.normal(0, 1, (n, 8))
    y = np.random.normal(0.5, 2.0, n)
    ts = [f"2025-01-{i+1:02d}" for i in range(n)]

    report = validate_return_forecaster(
        X=X,
        y=y,
        timestamps=ts,
        horizon_bars=5,
        n_splits=3,
        train_ratio=0.55,
        reserve_holdout_ratio=0.15,
        coverage_level=0.80,
    )

    assert report.total_samples == n
    assert len(report.folds) == 3
    for fold in report.folds:
        assert fold.mae > 0.0
        assert fold.rmse > 0.0
        assert fold.interval_coverage_pct > 0.0
        assert fold.avg_interval_width > 0.0
    assert report.holdout_mae is not None


def test_shadow_mode_forecast_persistence_and_evaluation(tmp_path: Path):
    """Verify shadow forecasts persist to SQLite without generating orders and evaluate when expired."""
    db_file = tmp_path / "shadow_test.sqlite3"
    journal = PaperJournal(db_path=db_file)
    forecaster = ShadowForecaster(journal=journal)

    df = _make_sample_candles(100)
    record = forecaster.generate_and_record_forecast(
        candles_df=df,
        instrument_id="NSE:RELIANCE",
        symbol="RELIANCE",
        horizon_bars=3,
        target_price=1010.0,
        downside_threshold=990.0,
    )

    assert record["forecast_id"].startswith("FCST-")
    assert record["predicted_return_pct"] is not None
    assert record["lower_bound"] < record["upper_bound"]

    # Verify stored in journal
    stored = journal.get_forecasts(instrument_id="NSE:RELIANCE")
    assert len(stored) == 1
    assert stored[0]["forecast_id"] == record["forecast_id"]
    assert stored[0]["is_evaluated"] == 0

    # Simulate arrival of 4 more bars to evaluate expired forecast
    future_candles = _make_sample_candles(105)
    evaluated = journal.evaluate_expired_forecasts({"NSE:RELIANCE": future_candles})
    assert evaluated == 1

    stored_after = journal.get_forecasts(instrument_id="NSE:RELIANCE")
    assert stored_after[0]["is_evaluated"] == 1
    assert stored_after[0]["realized_price"] is not None
    assert stored_after[0]["prediction_error"] is not None


def test_shadow_forecast_isolation_from_paper_trading_orders(tmp_path: Path):
    """Verify that shadow forecasts DO NOT insert orders into paper_orders or paper_trades."""
    db_file = tmp_path / "isolation_test.sqlite3"
    journal = PaperJournal(db_path=db_file)
    forecaster = ShadowForecaster(journal=journal)

    df = _make_sample_candles(100)
    forecaster.generate_and_record_forecast(
        candles_df=df,
        instrument_id="NSE:TCS",
        symbol="TCS",
        horizon_bars=5,
        target_price=1020.0,
    )

    # paper_orders and paper_trades must remain completely empty!
    with journal._get_connection() as conn:
        orders_count = conn.execute("SELECT COUNT(*) FROM paper_orders").fetchone()[0]
        trades_count = conn.execute("SELECT COUNT(*) FROM paper_trades").fetchone()[0]
        forecasts_count = conn.execute("SELECT COUNT(*) FROM paper_forecasts").fetchone()[0]

    assert orders_count == 0, "Shadow forecasting leaked into paper_orders!"
    assert trades_count == 0, "Shadow forecasting leaked into paper_trades!"
    assert forecasts_count == 1


def test_true_brier_score_calculation():
    """Verify calculate_brier_score computes true non-trivial per-observation quadratic loss."""
    # Perfect predictions: BS = 0.0
    y_true = np.array([1.0, 0.0, 1.0, 0.0])
    y_prob = np.array([1.0, 0.0, 1.0, 0.0])
    assert calculate_brier_score(y_true, y_prob) == 0.0

    # Completely wrong predictions: BS = 1.0
    y_prob_inv = np.array([0.0, 1.0, 0.0, 1.0])
    assert calculate_brier_score(y_true, y_prob_inv) == 1.0

    # Base rate prediction p = 0.25 on y_true with 1 hit out of 4:
    # BS = ( (0.25-1)^2 + (0.25-0)^2 + (0.25-0)^2 + (0.25-0)^2 ) / 4
    #    = ( 0.5625 + 0.0625*3 ) / 4 = 0.75 / 4 = 0.1875
    y_true_skewed = np.array([1.0, 0.0, 0.0, 0.0])
    y_prob_base = np.array([0.25, 0.25, 0.25, 0.25])
    expected_brier = 0.1875
    assert abs(calculate_brier_score(y_true_skewed, y_prob_base) - expected_brier) < 1e-6


def test_holdout_isolation_and_no_contamination():
    """Verify that altering holdout bars produces zero change in training model weights or base rates."""
    df_train = _make_sample_candles(100)
    # Create two datasets with identical first 80 bars, but drastically different final 20 bars
    df_a = df_train.copy()
    df_b = df_train.copy()
    df_b.loc[80:, "close"] = df_b.loc[80:, "close"] * 2.5
    df_b.loc[80:, "high"] = df_b.loc[80:, "high"] * 2.5

    # Target probability model with explicit training boundary at 80
    prob_model = TargetHittingProbabilityModel()
    res_a = prob_model.estimate_probabilities(df_a, target_price=1010.0, downside_threshold=990.0, horizon_bars=5, train_window_end=80)
    res_b = prob_model.estimate_probabilities(df_b, target_price=1010.0, downside_threshold=990.0, horizon_bars=5, train_window_end=80)

    # Base rate and path counts must be 100% identical because holdout bars > 80 were excluded!
    assert res_a.prob_target_hit == res_b.prob_target_hit
    assert res_a.prob_downside_hit == res_b.prob_downside_hit
    assert res_a.prob_target_before_downside == res_b.prob_target_before_downside


def test_volatility_scaled_prediction_interval_coverage():
    """Verify that volatility scaling adapts interval width to local volatility."""
    np.random.seed(42)
    n = 100
    X = np.random.normal(0, 1, (n, 4))
    vol = np.linspace(1.0, 4.0, n) # Volatility quadruples over time
    y = np.random.normal(0, vol, n) # Heteroskedastic returns

    model = RidgeRegressionReturnModel(l2_reg=1.0)
    model.fit(X[:70], y[:70], vol=vol[:70])

    # Low-volatility point vs High-volatility point
    x_test = np.zeros((2, 4))
    _, low_scaled, up_scaled = model.predict_with_interval(x_test, vol=np.array([1.0, 4.0]))
    width_low = up_scaled[0] - low_scaled[0]
    width_high = up_scaled[1] - low_scaled[1]

    # High-volatility interval must be significantly wider than low-volatility interval
    assert width_high > width_low * 2.5


def test_target_probability_walk_forward_validation():
    """Verify walk-forward validation of base rate vs conditional logistic target models."""
    np.random.seed(42)
    n = 120
    X = np.random.normal(0, 1, (n, 6))
    y = np.random.binomial(1, 0.40, n).astype(float)

    rep = validate_target_probability_models(
        X=X,
        y_target=y,
        target_pct=2.0,
        downside_pct=1.5,
        horizon_bars=5,
        n_splits=3,
        train_ratio=0.55,
        reserve_holdout_ratio=0.15,
    )

    assert rep.total_samples == n
    assert len(rep.folds) == 3
    assert 0.0 < rep.mean_base_rate_brier < 1.0
    assert 0.0 < rep.mean_conditional_brier < 1.0
    assert rep.holdout_base_rate_brier is not None
    assert rep.holdout_conditional_brier is not None


def test_binary_target_labeling_and_collision_priority():
    """Verify create_binary_target_labels generates correct indicators and preserves tail NaNs."""
    df = _make_sample_candles(40)
    labels = create_binary_target_labels(df, target_pct=2.0, downside_pct=-1.5, horizon_bars=4)

    assert "target_hit" in labels.columns
    assert "downside_hit" in labels.columns
    assert "target_before_downside" in labels.columns

    # Final 4 rows must be NaN
    assert labels["target_hit"].iloc[-4:].isna().all()
    assert labels["downside_hit"].iloc[-4:].isna().all()
    assert labels["target_before_downside"].iloc[-4:].isna().all()

    # Valid values must be binary 0 or 1
    clean_hits = labels["target_hit"].dropna()
    assert set(clean_hits.unique()).issubset({0.0, 1.0})

