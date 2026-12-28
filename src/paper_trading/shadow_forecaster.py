"""
Shadow-mode price forecasting service.
Runs forecasting in shadow mode, persisting predictions to paper_forecasts without order side-effects.
"""

import uuid
from typing import Optional, Dict, Any, List
from datetime import datetime, timezone
import pandas as pd
import numpy as np

from src.ml.features import extract_ml_features
from src.ml.forecast_targets import calculate_forward_returns
from src.ml.forecasting import (
    RidgeRegressionReturnModel,
    TargetHittingProbabilityModel,
    PriceForecastResult,
    TargetProbabilityResult,
)
from src.paper_trading.journal import PaperJournal


class ShadowForecaster:
    """Orchestrates shadow-mode price forecasting and historical outcome tracking."""

    def __init__(self, journal: PaperJournal):
        self.journal = journal
        self.target_prob_model = TargetHittingProbabilityModel()

    def generate_and_record_forecast(
        self,
        candles_df: pd.DataFrame,
        instrument_id: str,
        symbol: str,
        horizon_bars: int = 5,
        target_price: Optional[float] = None,
        downside_threshold: Optional[float] = None,
        evaluation_time: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Generate a complete quantitative forecast and persist to shadow table."""
        if candles_df.empty or len(candles_df) < 60:
            raise ValueError(f"Insufficient history for forecasting (need >= 60 bars, got {len(candles_df)}).")

        latest_bar = candles_df.iloc[-1]
        ref_price = float(latest_bar["close"])
        latest_candle_ts = str(latest_bar["timestamp"])
        created_at = (evaluation_time or datetime.now(timezone.utc)).isoformat()

        # 1. Feature extraction
        feats = extract_ml_features(candles_df)
        fwd_returns_df = calculate_forward_returns(candles_df, horizons=[horizon_bars])
        y = fwd_returns_df[f"fwd_ret_{horizon_bars}d"].values

        # Valid training mask (past rows where future horizon has already resolved)
        valid_mask = (~np.isnan(y)) & (~feats.isna().any(axis=1))
        if valid_mask.sum() < 15:
            raise ValueError(f"Insufficient resolved training observations ({valid_mask.sum()} < 15).")

        X_train = feats[valid_mask].values
        y_train = y[valid_mask]
        vol_train = feats["atr_14_pct"].values[valid_mask] if "atr_14_pct" in feats.columns else None

        # 2. Fit Ridge Regression model with volatility normalization
        model = RidgeRegressionReturnModel(l2_reg=1.0, coverage_level=0.80)
        model.fit(X_train, y_train, vol=vol_train)

        # 3. Forecast for the latest bar
        latest_feat = feats.iloc[-1:].values
        latest_vol = feats["atr_14_pct"].iloc[-1:].values if "atr_14_pct" in feats.columns else None
        pred_ret, lower_ret, upper_ret = model.predict_with_interval(latest_feat, vol=latest_vol)
        pred_ret_val = round(float(pred_ret[0]), 2)
        lower_ret_val = round(float(lower_ret[0]), 2)
        upper_ret_val = round(float(upper_ret[0]), 2)

        indicative_price = round(ref_price * (1.0 + (pred_ret_val / 100.0)), 2)
        lower_bound_price = round(ref_price * (1.0 + (lower_ret_val / 100.0)), 2)
        upper_bound_price = round(ref_price * (1.0 + (upper_ret_val / 100.0)), 2)
        if upper_bound_price <= lower_bound_price:
            upper_bound_price = round(lower_bound_price + 0.10, 2)

        # 4. Target Probability calculation if requested
        prob_target_hit = None
        prob_downside_hit = None
        prob_target_before_downside = None
        prob_neither_hit = None

        if target_price is not None:
            dn_thresh = downside_threshold or round(ref_price * 0.98, 2)
            prob_res = self.target_prob_model.estimate_probabilities(
                candles_df=candles_df,
                target_price=target_price,
                downside_threshold=dn_thresh,
                horizon_bars=horizon_bars,
            )
            prob_target_hit = prob_res.prob_target_hit
            prob_downside_hit = prob_res.prob_downside_hit
            prob_target_before_downside = prob_res.prob_target_before_downside
            prob_neither_hit = prob_res.prob_neither_hit

        forecast_id = f"FCST-{uuid.uuid4().hex[:8]}"
        record = {
            "forecast_id": forecast_id,
            "created_at": created_at,
            "latest_candle_timestamp": latest_candle_ts,
            "instrument_id": instrument_id,
            "symbol": symbol,
            "horizon_bars": horizon_bars,
            "reference_price": ref_price,
            "predicted_return_pct": pred_ret_val,
            "indicative_future_price": indicative_price,
            "lower_bound": lower_bound_price,
            "upper_bound": upper_bound_price,
            "target_price": target_price,
            "downside_threshold": downside_threshold,
            "prob_target_hit": prob_target_hit,
            "prob_downside_hit": prob_downside_hit,
            "prob_target_before_downside": prob_target_before_downside,
            "prob_neither_hit": prob_neither_hit,
            "model_name": model.model_name,
            "model_version": "2.0.0-forecaster",
        }

        self.journal.record_forecast(record)
        return record
