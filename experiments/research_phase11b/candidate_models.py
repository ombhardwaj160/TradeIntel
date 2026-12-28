"""
Candidate decision engines and baselines for Phase 11C experiment.
Includes M0, M1, M2, M4, M7 with strict NO TRADE gating and adverse collision handling.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, Optional


class CandidateModel:
    def fit(self, X: np.ndarray, y: np.ndarray) -> "CandidateModel":
        raise NotImplementedError
        
    def evaluate_bar(self, row_features: pd.Series) -> Tuple[str, float]:
        """Returns (Decision, Confidence/ExpectedReturn). Decision in {'LONG', 'NO_TRADE'}."""
        raise NotImplementedError


class M1_RidgeBaseline(CandidateModel):
    """Existing baseline using linear Ridge regression on returns."""
    def __init__(self, l2_reg: float = 1.0, return_threshold_pct: float = 0.50):
        self.l2_reg = l2_reg
        self.return_threshold_pct = return_threshold_pct
        self.weights = None
        self.mean = None
        self.std = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "M1_RidgeBaseline":
        self.mean = np.mean(X, axis=0)
        self.std = np.std(X, axis=0) + 1e-8
        X_s = (X - self.mean) / self.std
        X_b = np.hstack([np.ones((len(X_s), 1)), X_s])
        I = np.eye(X_b.shape[1])
        I[0, 0] = 0.0
        self.weights = np.linalg.solve(X_b.T @ X_b + self.l2_reg * I, X_b.T @ y)
        return self

    def predict_return(self, feat_vec: np.ndarray) -> float:
        x_s = (feat_vec - self.mean) / self.std
        x_b = np.hstack([[1.0], x_s])
        return float(x_b @ self.weights)

    def evaluate_bar(self, row_features: pd.Series) -> Tuple[str, float]:
        pred_ret = self.predict_return(row_features.values)
        if pred_ret > self.return_threshold_pct:
            return "LONG", pred_ret
        return "NO_TRADE", 0.0


class M2_SMACrossover(CandidateModel):
    """Deterministic 20/50 SMA trend following baseline."""
    def fit(self, X: np.ndarray, y: np.ndarray) -> "M2_SMACrossover":
        return self  # No parameter estimation

    def evaluate_bar(self, row_features: pd.Series) -> Tuple[str, float]:
        # 'trend_spread_pct' is (SMA20 - SMA50) / SMA50 * 100
        spread = row_features.get("trend_spread_pct", 0.0)
        dist_20 = row_features.get("sma_20_dist_pct", 0.0)
        if spread > 0.0 and dist_20 > 0.0:
            return "LONG", spread
        return "NO_TRADE", 0.0


class M4_VolatilityGatedClassifier(CandidateModel):
    """Parametric Logistic probability model with volatility percentile gating."""
    def __init__(self, prob_threshold: float = 0.55, max_vol_pct_rank: float = 0.85, l2_reg: float = 1.0):
        self.prob_threshold = prob_threshold
        self.max_vol_pct_rank = max_vol_pct_rank
        self.l2_reg = l2_reg
        self.weights = None
        self.mean = None
        self.std = None

    def fit(self, X: np.ndarray, y_target_hit: np.ndarray) -> "M4_VolatilityGatedClassifier":
        self.mean = np.mean(X, axis=0)
        self.std = np.std(X, axis=0) + 1e-8
        X_s = (X - self.mean) / self.std
        
        # Logistic regression with L2 regularization
        n_samples, n_features = X_s.shape
        w = np.zeros(n_features)
        b = 0.0
        lr = 0.05
        
        for _ in range(300):
            z = np.clip(X_s @ w + b, -15.0, 15.0)
            p = 1.0 / (1.0 + np.exp(-z))
            err = p - y_target_hit
            dw = (X_s.T @ err) / n_samples + (self.l2_reg * w) / n_samples
            db = np.mean(err)
            w -= lr * dw
            b -= lr * db

        self.weights = w
        self.intercept = b
        return self

    def predict_proba(self, feat_vec: np.ndarray) -> float:
        x_s = (feat_vec - self.mean) / self.std
        z = np.clip(np.dot(x_s, self.weights) + self.intercept, -15.0, 15.0)
        return float(1.0 / (1.0 + np.exp(-z)))

    def evaluate_bar(self, row_features: pd.Series) -> Tuple[str, float]:
        # Volatility regime gate: Reject if ATR is in high tail regime
        vol_rank = row_features.get("vol_pct_rank_252", 0.5)
        if vol_rank > self.max_vol_pct_rank:
            return "NO_TRADE", 0.0
            
        prob = self.predict_proba(row_features.values)
        if prob >= self.prob_threshold:
            return "LONG", prob
        return "NO_TRADE", 0.0


class M7_MultiTierRegimeHybrid(CandidateModel):
    """
    Multi-Tier Regime-Conditioned Decision Engine:
    Tier 1: Macro & Local Volatility Filter (vol rank between 0.15 and 0.85).
    Tier 2: Trend Alignment (Close > SMA50 and 20d momentum > 0).
    Tier 3: Volume & Effort Confirmation (RVOL > 1.0 and volume confirmed trend > 0).
    Tier 4: Support / Resistance Clearance (Distance to overhead resistance > target).
    Tier 5: Probability-Based Decision Gating (Conditional Logistic Probability > dynamic threshold).
    """
    def __init__(
        self,
        target_pct: float = 2.0,
        stop_pct: float = 1.5,
        min_vol_rank: float = 0.15,
        max_vol_rank: float = 0.85,
        min_rvol: float = 1.0,
        prob_threshold: float = 0.52,
        l2_reg: float = 1.0,
    ):
        self.target_pct = target_pct
        self.stop_pct = stop_pct
        self.min_vol_rank = min_vol_rank
        self.max_vol_rank = max_vol_rank
        self.min_rvol = min_rvol
        self.prob_threshold = prob_threshold
        self.classifier = M4_VolatilityGatedClassifier(prob_threshold=prob_threshold, max_vol_pct_rank=max_vol_rank, l2_reg=l2_reg)

    def fit(self, X: np.ndarray, y_target_hit: np.ndarray) -> "M7_MultiTierRegimeHybrid":
        self.classifier.fit(X, y_target_hit)
        return self

    def evaluate_bar(self, row_features: pd.Series) -> Tuple[str, float]:
        # Tier 1: Volatility filter (Reject stagnant dead markets and extreme crashes)
        vol_rank = row_features.get("vol_pct_rank_252", 0.5)
        if vol_rank < self.min_vol_rank or vol_rank > self.max_vol_rank:
            return "NO_TRADE", 0.0

        # Tier 2: Trend alignment (Must be above 50-day moving average)
        sma_50_dist = row_features.get("sma_50_dist_pct", 0.0)
        norm_mom_10 = row_features.get("norm_mom_10d", 0.0)
        if sma_50_dist < 0.0 or norm_mom_10 < 0.0:
            return "NO_TRADE", 0.0

        # Tier 3: Volume confirmation (Must have active institutional participation)
        rvol = row_features.get("rvol_20", 1.0)
        vol_conf = row_features.get("vol_confirmed_trend", 0.0)
        if rvol < self.min_rvol or vol_conf < 0.0:
            return "NO_TRADE", 0.0

        # Tier 4: Overhead resistance clearance (Must have room to run to target)
        dist_res = row_features.get("dist_to_res_pct", 5.0)
        if dist_res < (self.target_pct * 0.75):
            return "NO_TRADE", 0.0

        # Tier 5: Probabilistic gating
        prob = self.classifier.predict_proba(row_features.values)
        if prob >= self.prob_threshold:
            return "LONG", prob

        return "NO_TRADE", 0.0
