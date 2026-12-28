"""
Chronological walk-forward validation and evaluation engine for price-magnitude and target forecasts.
Strictly prevents look-ahead leakage via temporal embargoes and training-only fitting.
"""

from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ConfigDict

from src.ml.forecasting import (
    RidgeRegressionReturnModel,
    ZeroReturnBaseline,
    HistoricalMedianReturnBaseline,
    HistoricalTargetBaseRateModel,
    ConditionalTargetProbabilityModel,
    calculate_brier_score,
)


class RegressionFoldMetrics(BaseModel):
    model_config = ConfigDict(frozen=True)

    fold_index: int
    train_size: int
    val_size: int
    mae: float
    rmse: float
    directional_accuracy_pct: float
    interval_coverage_pct: float
    avg_interval_width: float
    zero_baseline_mae: float
    zero_baseline_rmse: float


class ForecastValidationReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    instrument_id: str
    horizon_bars: int
    total_samples: int
    n_splits: int
    mean_mae: float
    mean_rmse: float
    mean_directional_accuracy_pct: float
    mean_interval_coverage_pct: float
    nominal_coverage_target: float = 80.0
    zero_baseline_mae: float
    zero_baseline_rmse: float
    beats_zero_baseline: bool
    holdout_mae: Optional[float] = None
    holdout_rmse: Optional[float] = None
    holdout_coverage_pct: Optional[float] = None
    holdout_baseline_mae: Optional[float] = None
    holdout_baseline_rmse: Optional[float] = None
    holdout_directional_accuracy_pct: Optional[float] = None
    holdout_beats_baseline: Optional[bool] = None
    holdout_sample_count: int = 0
    holdout_majority_accuracy_pct: Optional[float] = None
    holdout_predictions: List[Dict[str, Any]] = Field(default_factory=list)
    interval_reliability_status: str = "CALIBRATED"
    folds: List[RegressionFoldMetrics]


class TargetFoldMetrics(BaseModel):
    model_config = ConfigDict(frozen=True)

    fold_index: int
    train_size: int
    val_size: int
    base_rate_brier: float
    conditional_brier: float
    target_hit_frequency_pct: float
    base_rate_prob_pct: float
    conditional_beats_base_rate: bool


class TargetProbabilityValidationReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    instrument_id: str
    horizon_bars: int
    target_pct: float
    downside_pct: float
    total_samples: int
    n_splits: int
    mean_base_rate_brier: float
    mean_conditional_brier: float
    conditional_beats_base_rate: bool
    holdout_base_rate_brier: Optional[float] = None
    holdout_conditional_brier: Optional[float] = None
    holdout_conditional_beats_base_rate: Optional[bool] = None
    folds: List[TargetFoldMetrics]


def validate_return_forecaster(
    X: np.ndarray,
    y: np.ndarray,
    timestamps: List[str],
    vol: Optional[np.ndarray] = None,
    horizon_bars: int = 5,
    n_splits: int = 4,
    train_ratio: float = 0.60,
    reserve_holdout_ratio: float = 0.15,
    coverage_level: float = 0.80,
    instrument_id: str = "NSE:EQUITY",
) -> ForecastValidationReport:
    """Execute rigorous forward-chaining cross-validation for return forecasting.
    
    Guarantees:
    - Chronological ordering strictly preserved.
    - An embargo of `horizon_bars` separates training and validation to prevent overlapping horizon leakage.
    - Standardization, residual quantiles, and volatility normalizers fitted strictly on training data.
    - Final holdout partition reserved untouched until after CV.
    """
    if X.ndim != 2 or len(X) != len(y) or len(timestamps) != len(y):
        raise ValueError("Features, targets and timestamps must have matching rows.")
    valid_mask = np.isfinite(y) & np.isfinite(X).all(axis=1)
    X_clean = X[valid_mask]
    y_clean = y[valid_mask]
    vol_clean = vol[valid_mask] if vol is not None else None
    ts_clean = [timestamps[i] for i, v in enumerate(valid_mask) if v]

    n_samples = len(y_clean)
    if n_samples < 80:
        raise ValueError(f"Insufficient samples for validation (got {n_samples}, need >= 80).")

    # Reserve final untouched holdout
    n_holdout = int(n_samples * reserve_holdout_ratio)
    cv_samples = n_samples - n_holdout
    X_cv = X_clean[:cv_samples]
    y_cv = y_clean[:cv_samples]
    vol_cv = vol_clean[:cv_samples] if vol_clean is not None else None

    X_holdout = X_clean[cv_samples:]
    y_holdout = y_clean[cv_samples:]
    vol_holdout = vol_clean[cv_samples:] if vol_clean is not None else None

    initial_train_size = int(cv_samples * train_ratio)
    val_total_size = cv_samples - initial_train_size
    fold_val_size = int(val_total_size / n_splits)

    if fold_val_size < 10:
        raise ValueError("Validation window too small; reduce n_splits or increase samples.")

    folds_metrics: List[RegressionFoldMetrics] = []
    zero_model = ZeroReturnBaseline()

    for fold_i in range(n_splits):
        val_start = initial_train_size + (fold_i * fold_val_size)
        val_end = val_start + fold_val_size if fold_i < n_splits - 1 else cv_samples

        # Enforce temporal embargo: train end is val_start - horizon_bars
        train_end = max(20, val_start - horizon_bars)

        X_tr = X_cv[:train_end]
        y_tr = y_cv[:train_end]
        vol_tr = vol_cv[:train_end] if vol_cv is not None else None

        X_vl = X_cv[val_start:val_end]
        y_vl = y_cv[val_start:val_end]
        vol_vl = vol_cv[val_start:val_end] if vol_cv is not None else None

        # Fit model on training slice only
        model = RidgeRegressionReturnModel(l2_reg=1.0, coverage_level=coverage_level)
        model.fit(X_tr, y_tr, vol=vol_tr)

        # Predictions on validation slice
        preds, lower, upper = model.predict_with_interval(X_vl, vol=vol_vl)
        zero_preds = zero_model.predict(X_vl)

        # Calculate metrics
        err = y_vl - preds
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))

        zero_err = y_vl - zero_preds
        z_mae = float(np.mean(np.abs(zero_err)))
        z_rmse = float(np.sqrt(np.mean(zero_err ** 2)))

        # Directional accuracy
        dir_correct = ((preds > 0) & (y_vl > 0)) | ((preds < 0) & (y_vl < 0)) | ((preds == 0) & (y_vl == 0))
        dir_acc = float(np.mean(dir_correct) * 100.0)

        # Interval coverage & width
        in_interval = (y_vl >= lower) & (y_vl <= upper)
        cov_pct = float(np.mean(in_interval) * 100.0)
        avg_width = float(np.mean(upper - lower))

        folds_metrics.append(
            RegressionFoldMetrics(
                fold_index=fold_i + 1,
                train_size=len(y_tr),
                val_size=len(y_vl),
                mae=round(mae, 4),
                rmse=round(rmse, 4),
                directional_accuracy_pct=round(dir_acc, 2),
                interval_coverage_pct=round(cov_pct, 2),
                avg_interval_width=round(avg_width, 4),
                zero_baseline_mae=round(z_mae, 4),
                zero_baseline_rmse=round(z_rmse, 4),
            )
        )

    # Aggregate cross-validation performance
    mean_mae = round(float(np.mean([f.mae for f in folds_metrics])), 4)
    mean_rmse = round(float(np.mean([f.rmse for f in folds_metrics])), 4)
    mean_dir_acc = round(float(np.mean([f.directional_accuracy_pct for f in folds_metrics])), 2)
    mean_cov = round(float(np.mean([f.interval_coverage_pct for f in folds_metrics])), 2)
    mean_z_mae = round(float(np.mean([f.zero_baseline_mae for f in folds_metrics])), 4)
    mean_z_rmse = round(float(np.mean([f.zero_baseline_rmse for f in folds_metrics])), 4)

    # Evaluate on final untouched holdout
    h_mae = None
    h_rmse = None
    h_cov = None
    h_z_mae = None
    h_z_rmse = None
    h_dir_acc = None
    h_beats = None
    holdout_predictions = []
    majority_accuracy = None

    if len(y_holdout) >= 10:
        # Fit on all CV data (with embargo prior to holdout)
        holdout_train_end = cv_samples - horizon_bars
        model_final = RidgeRegressionReturnModel(l2_reg=1.0, coverage_level=coverage_level)
        vol_tr_final = vol_clean[:holdout_train_end] if vol_clean is not None else None
        model_final.fit(X_clean[:holdout_train_end], y_clean[:holdout_train_end], vol=vol_tr_final)

        h_preds, h_lower, h_upper = model_final.predict_with_interval(X_holdout, vol=vol_holdout)
        h_err = y_holdout - h_preds
        h_mae = round(float(np.mean(np.abs(h_err))), 4)
        h_rmse = round(float(np.sqrt(np.mean(h_err ** 2))), 4)
        h_cov = round(float(np.mean((y_holdout >= h_lower) & (y_holdout <= h_upper)) * 100.0), 2)

        h_zero_preds = zero_model.predict(X_holdout)
        h_z_err = y_holdout - h_zero_preds
        h_z_mae = round(float(np.mean(np.abs(h_z_err))), 4)
        h_z_rmse = round(float(np.sqrt(np.mean(h_z_err ** 2))), 4)

        h_dir_correct = ((h_preds > 0) & (y_holdout > 0)) | ((h_preds < 0) & (y_holdout < 0)) | ((h_preds == 0) & (y_holdout == 0))
        h_dir_acc = round(float(np.mean(h_dir_correct) * 100.0), 2)
        h_beats = bool(h_mae <= h_z_mae)
        majority_up = np.mean(y_clean[:holdout_train_end] > 0) >= 0.5
        majority_accuracy = round(float(np.mean((y_holdout > 0) == majority_up) * 100), 2)
        holdout_predictions = [
            {"date": ts_clean[cv_samples + i], "actual": float(actual),
             "predicted": float(predicted), "lower": float(lower), "upper": float(upper)}
            for i, (actual, predicted, lower, upper) in enumerate(zip(y_holdout, h_preds, h_lower, h_upper))
        ]

    reliability = "CALIBRATED" if abs(mean_cov - coverage_level * 100) <= 10 else "LOW_CONFIDENCE_UNRELIABLE"

    return ForecastValidationReport(
        instrument_id=instrument_id,
        horizon_bars=horizon_bars,
        total_samples=n_samples,
        n_splits=n_splits,
        mean_mae=mean_mae,
        mean_rmse=mean_rmse,
        mean_directional_accuracy_pct=mean_dir_acc,
        mean_interval_coverage_pct=mean_cov,
        nominal_coverage_target=coverage_level * 100.0,
        zero_baseline_mae=mean_z_mae,
        zero_baseline_rmse=mean_z_rmse,
        beats_zero_baseline=(mean_mae <= mean_z_mae),
        holdout_mae=h_mae,
        holdout_rmse=h_rmse,
        holdout_coverage_pct=h_cov,
        holdout_baseline_mae=h_z_mae,
        holdout_baseline_rmse=h_z_rmse,
        holdout_directional_accuracy_pct=h_dir_acc,
        holdout_beats_baseline=h_beats,
        holdout_sample_count=len(y_holdout),
        holdout_majority_accuracy_pct=majority_accuracy,
        holdout_predictions=holdout_predictions,
        interval_reliability_status=reliability,
        folds=folds_metrics,
    )


def validate_target_probability_models(
    X: np.ndarray,
    y_target: np.ndarray,
    target_pct: float = 2.0,
    downside_pct: float = 1.5,
    horizon_bars: int = 5,
    n_splits: int = 4,
    train_ratio: float = 0.60,
    reserve_holdout_ratio: float = 0.15,
    instrument_id: str = "NSE:EQUITY",
) -> TargetProbabilityValidationReport:
    """Perform rigorous walk-forward cross-validation comparing base rate vs conditional target models.
    
    Guarantees:
    - Final holdout partition is strictly untouched during CV.
    - Temporal embargo of horizon_bars prevents overlapping path label leakage.
    - True per-observation Brier score: (1/N) * sum((p_i - y_i)^2).
    """
    valid_mask = (~np.isnan(y_target)) & (~np.isnan(X).all(axis=1))
    X_clean = X[valid_mask]
    y_clean = y_target[valid_mask]

    n_samples = len(y_clean)
    if n_samples < 80:
        raise ValueError(f"Insufficient samples for target probability validation (got {n_samples}, need >= 80).")

    n_holdout = int(n_samples * reserve_holdout_ratio)
    cv_samples = n_samples - n_holdout
    X_cv = X_clean[:cv_samples]
    y_cv = y_clean[:cv_samples]

    X_holdout = X_clean[cv_samples:]
    y_holdout = y_clean[cv_samples:]

    initial_train_size = int(cv_samples * train_ratio)
    val_total_size = cv_samples - initial_train_size
    fold_val_size = int(val_total_size / n_splits)

    target_folds: List[TargetFoldMetrics] = []

    for fold_i in range(n_splits):
        val_start = initial_train_size + (fold_i * fold_val_size)
        val_end = val_start + fold_val_size if fold_i < n_splits - 1 else cv_samples
        train_end = max(20, val_start - horizon_bars)

        X_tr = X_cv[:train_end]
        y_tr = y_cv[:train_end]

        X_vl = X_cv[val_start:val_end]
        y_vl = y_cv[val_start:val_end]

        # Model 1: Historical Base Rate
        base_model = HistoricalTargetBaseRateModel()
        base_model.fit(y_tr)
        base_probs = base_model.predict_proba(len(y_vl))
        brier_base = calculate_brier_score(y_vl, base_probs)

        # Model 2: Conditional Regularized Logistic
        cond_model = ConditionalTargetProbabilityModel(l2_reg=1.0)
        cond_model.fit(X_tr, y_tr)
        cond_probs = cond_model.predict_proba(X_vl)
        brier_cond = calculate_brier_score(y_vl, cond_probs)

        tgt_freq = float(np.mean(y_vl) * 100.0)

        target_folds.append(
            TargetFoldMetrics(
                fold_index=fold_i + 1,
                train_size=len(y_tr),
                val_size=len(y_vl),
                base_rate_brier=round(brier_base, 4),
                conditional_brier=round(brier_cond, 4),
                target_hit_frequency_pct=round(tgt_freq, 2),
                base_rate_prob_pct=round(base_model.base_rate_ * 100.0, 2),
                conditional_beats_base_rate=bool(brier_cond <= brier_base),
            )
        )

    mean_base_brier = round(float(np.mean([f.base_rate_brier for f in target_folds])), 4)
    mean_cond_brier = round(float(np.mean([f.conditional_brier for f in target_folds])), 4)

    # Evaluate on final untouched holdout
    h_base_brier = None
    h_cond_brier = None
    h_cond_beats = None

    if len(y_holdout) >= 10:
        holdout_train_end = cv_samples - horizon_bars
        final_base_model = HistoricalTargetBaseRateModel()
        final_base_model.fit(y_clean[:holdout_train_end])
        h_base_preds = final_base_model.predict_proba(len(y_holdout))
        h_base_brier = round(calculate_brier_score(y_holdout, h_base_preds), 4)

        final_cond_model = ConditionalTargetProbabilityModel(l2_reg=1.0)
        final_cond_model.fit(X_clean[:holdout_train_end], y_clean[:holdout_train_end])
        h_cond_preds = final_cond_model.predict_proba(X_holdout)
        h_cond_brier = round(calculate_brier_score(y_holdout, h_cond_preds), 4)
        h_cond_beats = bool(h_cond_brier <= h_base_brier)

    return TargetProbabilityValidationReport(
        instrument_id=instrument_id,
        horizon_bars=horizon_bars,
        target_pct=target_pct,
        downside_pct=downside_pct,
        total_samples=n_samples,
        n_splits=n_splits,
        mean_base_rate_brier=mean_base_brier,
        mean_conditional_brier=mean_cond_brier,
        conditional_beats_base_rate=bool(mean_cond_brier <= mean_base_brier),
        holdout_base_rate_brier=h_base_brier,
        holdout_conditional_brier=h_cond_brier,
        holdout_conditional_beats_base_rate=h_cond_beats,
        folds=target_folds,
    )

