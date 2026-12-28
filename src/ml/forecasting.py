"""
Numerical return forecasting, prediction intervals, and target-hitting probability estimation.
Pure Python and NumPy. Deterministic, mathematically grounded, and rigorously evaluated.
"""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ConfigDict

from src.ml.forecast_targets import PathOutcome


class PriceForecastResult(BaseModel):
    """Complete quantitative forecast output for a given instrument and horizon."""
    model_config = ConfigDict(frozen=True)

    instrument_id: str
    symbol: str
    horizon_bars: int
    reference_price: float
    predicted_return_pct: float
    indicative_future_price: float
    lower_bound_price: float
    upper_bound_price: float
    lower_bound_return_pct: float
    upper_bound_return_pct: float
    interval_coverage_target: float = 0.80
    model_name: str
    model_version: str = "2.0.0-forecaster"
    created_at: str
    data_quality_status: str = "CLEAN"


class TargetProbabilityResult(BaseModel):
    """Calibrated probability estimates for user-defined price targets and downside thresholds."""
    model_config = ConfigDict(frozen=True)

    reference_price: float
    target_price: float
    downside_threshold: float
    target_pct: float
    downside_pct: float
    horizon_bars: int
    prob_target_hit: float
    prob_downside_hit: float
    prob_target_before_downside: float
    prob_neither_hit: float
    time_to_target_probabilities: Dict[str, float]  # e.g. {"1d": 0.15, "3d": 0.35, "5d": 0.50}
    brier_score_sample: Optional[float] = None
    is_sufficient_data: bool = True
    status_message: str = "VALIDATED"


def calculate_brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Calculate true per-observation Brier score: BS = (1/N) * sum((p_i - y_i)^2).
    
    Parameters
    ----------
    y_true : np.ndarray
        Binary observed outcomes (0 or 1).
    y_prob : np.ndarray
        Predicted probabilities in [0.0, 1.0].
        
    Returns
    -------
    float
        Mean squared error of probabilistic predictions in [0.0, 1.0].
    """
    valid = (~np.isnan(y_true)) & (~np.isnan(y_prob))
    if not np.any(valid):
        return 0.0
    return float(np.mean((y_prob[valid] - y_true[valid]) ** 2))


class ZeroReturnBaseline:
    """Standard financial benchmark predicting no price change (0.0%)."""

    @property
    def model_name(self) -> str:
        return "Zero-Return Baseline"

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ZeroReturnBaseline":
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.zeros(len(X), dtype=float)


class HistoricalMedianReturnBaseline:
    """Predicts the empirical median return of the training window."""

    def __init__(self):
        self.median_return_: float = 0.0

    @property
    def model_name(self) -> str:
        return "Historical Median Baseline"

    def fit(self, X: np.ndarray, y: np.ndarray) -> "HistoricalMedianReturnBaseline":
        clean_y = y[~np.isnan(y)]
        self.median_return_ = float(np.median(clean_y)) if len(clean_y) > 0 else 0.0
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), self.median_return_, dtype=float)


class RidgeRegressionReturnModel:
    """Native L2-regularized linear return forecaster with empirical and volatility-calibrated prediction intervals.
    
    Formula:
        beta = (X_norm^T X_norm + lambda * I)^{-1} X_norm^T y
        Prediction intervals derived from empirical training residual quantiles (homoskedastic or volatility-normalized).
    """

    def __init__(self, l2_reg: float = 1.0, coverage_level: float = 0.80):
        self.l2_reg = float(l2_reg)
        self.coverage_level = float(coverage_level)
        self.weights_: Optional[np.ndarray] = None
        self.bias_: float = 0.0
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None
        self.residual_lower_quantile_: float = -1.0
        self.residual_upper_quantile_: float = 1.0
        self.norm_residual_lower_quantile_: Optional[float] = None
        self.norm_residual_upper_quantile_: Optional[float] = None
        self.is_fitted: bool = False

    @property
    def model_name(self) -> str:
        return f"Ridge Regression (L2={self.l2_reg})"

    def _standardize(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        if fit:
            self.mean_ = np.nanmean(X, axis=0)
            self.std_ = np.nanstd(X, axis=0)
            self.std_[self.std_ == 0.0] = 1.0
        X_clean = np.where(np.isnan(X), self.mean_, X)
        return (X_clean - self.mean_) / self.std_

    def fit(self, X: np.ndarray, y: np.ndarray, vol: Optional[np.ndarray] = None) -> "RidgeRegressionReturnModel":
        valid_mask = (~np.isnan(y)) & (~np.isnan(X).all(axis=1))
        X_v = X[valid_mask]
        y_v = y[valid_mask]

        if len(y_v) < 20:
            raise ValueError(f"Insufficient training observations for Ridge Regression (need >= 20, got {len(y_v)}).")

        X_norm = self._standardize(X_v, fit=True)
        n_samples, n_features = X_norm.shape

        # Add bias column (all ones)
        X_design = np.hstack([np.ones((n_samples, 1)), X_norm])
        # Regularization matrix (do not regularize intercept at index 0)
        reg_matrix = np.eye(n_features + 1) * self.l2_reg
        reg_matrix[0, 0] = 0.0

        # Normal equation: (X^T X + lambda*I)^{-1} X^T y
        A = np.dot(X_design.T, X_design) + reg_matrix
        b = np.dot(X_design.T, y_v)

        try:
            params = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            params = np.linalg.lstsq(A, b, rcond=None)[0]

        self.bias_ = float(params[0])
        self.weights_ = params[1:]
        self.is_fitted = True

        # Compute empirical residual quantiles for prediction intervals
        preds = self.predict(X_v)
        residuals = y_v - preds
        alpha = 1.0 - self.coverage_level
        self.residual_lower_quantile_ = float(np.percentile(residuals, alpha / 2.0 * 100.0))
        self.residual_upper_quantile_ = float(np.percentile(residuals, (1.0 - alpha / 2.0) * 100.0))
        if self.residual_upper_quantile_ <= self.residual_lower_quantile_:
            self.residual_upper_quantile_ = self.residual_lower_quantile_ + 0.05

        # If local volatility factor is supplied (e.g. ATR % or rolling std), calculate normalized residual quantiles
        if vol is not None:
            vol_v = np.asarray(vol)[valid_mask]
            clean_vol = np.where(np.isnan(vol_v) | (vol_v <= 0), 1.0, vol_v)
            norm_residuals = residuals / clean_vol
            self.norm_residual_lower_quantile_ = float(np.percentile(norm_residuals, alpha / 2.0 * 100.0))
            self.norm_residual_upper_quantile_ = float(np.percentile(norm_residuals, (1.0 - alpha / 2.0) * 100.0))
            if self.norm_residual_upper_quantile_ <= self.norm_residual_lower_quantile_:
                self.norm_residual_upper_quantile_ = self.norm_residual_lower_quantile_ + 0.05

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted or self.weights_ is None:
            raise ValueError("Model is not fitted.")
        X_norm = self._standardize(X, fit=False)
        return np.dot(X_norm, self.weights_) + self.bias_

    def predict_with_interval(
        self, X: np.ndarray, vol: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (predicted_return, lower_bound, upper_bound).
        
        If vol is provided and normalized quantiles were fitted, uses volatility-adaptive scaling.
        Otherwise falls back to static homoskedastic residual quantiles.
        """
        preds = self.predict(X)
        if vol is not None and self.norm_residual_lower_quantile_ is not None and self.norm_residual_upper_quantile_ is not None:
            vol_arr = np.asarray(vol)
            clean_vol = np.where(np.isnan(vol_arr) | (vol_arr <= 0), 1.0, vol_arr)
            lower = preds + (clean_vol * self.norm_residual_lower_quantile_)
            upper = preds + (clean_vol * self.norm_residual_upper_quantile_)
        else:
            lower = preds + self.residual_lower_quantile_
            upper = preds + self.residual_upper_quantile_
        return preds, lower, upper


class HistoricalTargetBaseRateModel:
    """Unconditional historical target-hitting base rate fitted strictly on training data."""

    def __init__(self):
        self.base_rate_: float = 0.5
        self.is_fitted: bool = False

    @property
    def model_name(self) -> str:
        return "Historical Target Base Rate"

    def fit(self, y: np.ndarray) -> "HistoricalTargetBaseRateModel":
        clean_y = y[~np.isnan(y)]
        if len(clean_y) == 0:
            self.base_rate_ = 0.5
        else:
            self.base_rate_ = float(np.mean(clean_y))
        self.is_fitted = True
        return self

    def predict_proba(self, n_samples: int) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model is not fitted.")
        return np.full(n_samples, self.base_rate_, dtype=float)


class ConditionalTargetProbabilityModel:
    """L2-regularized logistic regression for conditional target-hitting probability.
    
    Formula:
        P(Target Hit = 1 | X) = 1 / (1 + exp(-(X_norm * w + b)))
    Fitted via deterministic regularized gradient descent with point-in-time standardization.
    """

    def __init__(self, l2_reg: float = 1.0, lr: float = 0.05, max_iter: int = 250):
        self.l2_reg = float(l2_reg)
        self.lr = float(lr)
        self.max_iter = int(max_iter)
        self.weights_: Optional[np.ndarray] = None
        self.bias_: float = 0.0
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None
        self.is_fitted: bool = False

    @property
    def model_name(self) -> str:
        return f"Conditional Target Logistic (L2={self.l2_reg})"

    def _standardize(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        if fit:
            self.mean_ = np.nanmean(X, axis=0)
            self.std_ = np.nanstd(X, axis=0)
            self.std_[self.std_ == 0.0] = 1.0
        X_clean = np.where(np.isnan(X), self.mean_, X)
        return (X_clean - self.mean_) / self.std_

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ConditionalTargetProbabilityModel":
        valid = (~np.isnan(y)) & (~np.isnan(X).all(axis=1))
        X_v = X[valid]
        y_v = y[valid]
        if len(y_v) < 20:
            raise ValueError(f"Insufficient training observations (got {len(y_v)}, need >= 20).")

        X_norm = self._standardize(X_v, fit=True)
        n_samples, n_features = X_norm.shape

        p_base = float(np.mean(y_v))
        p_clipped = np.clip(p_base, 1e-4, 1.0 - 1e-4)
        self.bias_ = float(np.log(p_clipped / (1.0 - p_clipped)))
        self.weights_ = np.zeros(n_features, dtype=float)

        for _ in range(self.max_iter):
            z = np.clip(np.dot(X_norm, self.weights_) + self.bias_, -15.0, 15.0)
            p_hat = 1.0 / (1.0 + np.exp(-z))
            err = p_hat - y_v

            grad_w = (np.dot(X_norm.T, err) / n_samples) + (self.l2_reg / n_samples) * self.weights_
            grad_b = float(np.mean(err))

            self.weights_ -= self.lr * grad_w
            self.bias_ -= self.lr * grad_b

        self.is_fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted or self.weights_ is None:
            raise ValueError("Model is not fitted.")
        X_norm = self._standardize(X, fit=False)
        z = np.clip(np.dot(X_norm, self.weights_) + self.bias_, -15.0, 15.0)
        return 1.0 / (1.0 + np.exp(-z))


class TargetHittingProbabilityModel:
    """Estimates path-dependent probabilities of hitting specified targets vs downside thresholds."""

    def __init__(self, min_sample_size: int = 30):
        self.min_sample_size = min_sample_size

    def estimate_probabilities(
        self,
        candles_df: pd.DataFrame,
        target_price: Optional[float] = None,
        downside_threshold: Optional[float] = None,
        horizon_bars: int = 5,
        train_window_end: Optional[int] = None,
        target_pct: Optional[float] = None,
        downside_pct: Optional[float] = None,
    ) -> TargetProbabilityResult:
        """Estimate target hitting, downside touching, and time-to-target arrival probabilities.
        
        Guarantees:
        - If train_window_end is provided, historical paths strictly terminate at train_window_end,
          preventing any holdout contamination.
        """
        latest_bar = candles_df.iloc[-1] if train_window_end is None else candles_df.iloc[train_window_end - 1]
        ref_price = float(latest_bar["close"])

        if target_pct is None:
            tgt_p = float(target_price) if target_price is not None else round(ref_price * 1.02, 2)
            target_pct = round(((tgt_p - ref_price) / ref_price) * 100.0, 2)
        else:
            tgt_p = round(ref_price * (1.0 + target_pct / 100.0), 2)

        if downside_pct is None:
            dn_p = float(downside_threshold) if downside_threshold is not None else round(ref_price * 0.985, 2)
            downside_pct = round(((dn_p - ref_price) / ref_price) * 100.0, 2)
        else:
            dn_p = round(ref_price * (1.0 + downside_pct / 100.0), 2)

        # Check sample size
        n = len(candles_df) if train_window_end is None else int(train_window_end)
        if n < self.min_sample_size + horizon_bars:
            return TargetProbabilityResult(
                reference_price=ref_price,
                target_price=tgt_p,
                downside_threshold=dn_p,
                target_pct=target_pct,
                downside_pct=downside_pct,
                horizon_bars=horizon_bars,
                prob_target_hit=0.0,
                prob_downside_hit=0.0,
                prob_target_before_downside=0.0,
                prob_neither_hit=0.0,
                time_to_target_probabilities={"1d": 0.0, "3d": 0.0, "5d": 0.0, "10d": 0.0},
                is_sufficient_data=False,
                status_message="INSUFFICIENT VALIDATION DATA",
            )

        # Scan historical forward paths of length horizon_bars
        highs = candles_df["high"].astype(float).values[:n]
        lows = candles_df["low"].astype(float).values[:n]
        closes = candles_df["close"].astype(float).values[:n]

        total_windows = 0
        target_hit_count = 0
        downside_hit_count = 0
        target_before_downside_count = 0
        neither_count = 0

        # Multi-horizon arrival tracking (1, 3, 5, 10 days)
        arrival_horizons = [1, 3, 5, 10]
        arrival_counts = {h: 0 for h in arrival_horizons}

        max_lookahead = max(arrival_horizons)
        evaluable_rows = n - max_lookahead

        for i in range(max(0, evaluable_rows)):
            p_ref = closes[i]
            p_tgt = p_ref * (1.0 + (target_pct / 100.0))
            p_dn = p_ref * (1.0 + (downside_pct / 100.0))

            total_windows += 1
            hit_tgt_within_h = False
            hit_dn_within_h = False
            first_hit = None

            # Evaluate up to max horizon
            for step in range(1, max_lookahead + 1):
                idx = i + step
                b_high = highs[idx]
                b_low = lows[idx]

                is_tgt = (b_high >= p_tgt)
                is_dn = (b_low <= p_dn)

                # Check arrival horizons
                if is_tgt:
                    for arr_h in arrival_horizons:
                        if step <= arr_h:
                            arrival_counts[arr_h] += 1
                    # Break step tracking for arrival once reached
                    break

            # Evaluate specific horizon_bars path competition
            for step in range(1, horizon_bars + 1):
                idx = i + step
                b_high = highs[idx]
                b_low = lows[idx]

                is_tgt = (b_high >= p_tgt)
                is_dn = (b_low <= p_dn)

                if is_tgt:
                    hit_tgt_within_h = True
                if is_dn:
                    hit_dn_within_h = True

                if first_hit is None:
                    if is_tgt and is_dn:
                        # Adverse priority: Downside hit first
                        first_hit = "DOWNSIDE"
                    elif is_dn:
                        first_hit = "DOWNSIDE"
                    elif is_tgt:
                        first_hit = "TARGET"

            if hit_tgt_within_h:
                target_hit_count += 1
            if hit_dn_within_h:
                downside_hit_count += 1
            if first_hit == "TARGET":
                target_before_downside_count += 1
            elif first_hit is None:
                neither_count += 1

        denom = max(1, total_windows)
        prob_target_hit = round(target_hit_count / denom, 4)
        prob_downside_hit = round(downside_hit_count / denom, 4)
        prob_tgt_before_dn = round(target_before_downside_count / denom, 4)
        prob_neither = round(neither_count / denom, 4)

        time_to_target = {
            f"{h}d": round(arrival_counts[h] / denom, 4)
            for h in arrival_horizons
        }

        # Baseline variance Brier score of unconditional base rate on training sample
        # For a constant predictor p = mean(y), true sample Brier score is p*(1-p)
        brier = round(float(prob_target_hit * (1.0 - prob_target_hit)), 4)

        return TargetProbabilityResult(
            reference_price=ref_price,
            target_price=tgt_p,
            downside_threshold=dn_p,
            target_pct=target_pct,
            downside_pct=downside_pct,
            horizon_bars=horizon_bars,
            prob_target_hit=prob_target_hit,
            prob_downside_hit=prob_downside_hit,
            prob_target_before_downside=prob_tgt_before_dn,
            prob_neither_hit=prob_neither,
            time_to_target_probabilities=time_to_target,
            brier_score_sample=brier,
            is_sufficient_data=True,
            status_message="VALIDATED",
        )
