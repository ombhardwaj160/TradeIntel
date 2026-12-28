"""
Feature engineering module for Phase 11C experimental research.
All calculations are strictly causal and rely only on information available at decision time (bar close t).
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple


def calculate_causal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract causal features from daily OHLCV series.
    
    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'open', 'high', 'low', 'close', 'volume'.
        
    Returns
    -------
    pd.DataFrame
        DataFrame of engineered features aligned with df index.
    """
    close = df["close"].astype(float)
    open_p = df["open"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    volume = df["volume"].astype(float)

    feat = pd.DataFrame(index=df.index)

    # 1. Classical True Range & ATR (14-period Wilder RMA)
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr_14 = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    feat["atr_14"] = atr_14
    feat["atr_14_pct"] = (atr_14 / close) * 100.0

    # 2. ATR-Normalized Momentum (3, 5, 10, 20 days)
    # Form: (Close_t - Close_{t-k}) / ATR_{14, t}
    for k in [3, 5, 10, 20]:
        feat[f"norm_mom_{k}d"] = (close - close.shift(k)) / (atr_14 + 1e-8)

    # 3. Short vs Long Volatility Ratio (5-day vs 30-day log return volatility)
    log_ret = np.log(close / close.shift(1))
    vol_5d = log_ret.rolling(window=5, min_periods=5).std()
    vol_30d = log_ret.rolling(window=30, min_periods=30).std()
    feat["vol_ratio_5_30"] = vol_5d / (vol_30d + 1e-8)

    # 4. Rolling Volatility Percentile Rank (252-day rank of ATR% / Close)
    # Identifies volatility regime [0.0 to 1.0]
    atr_pct = feat["atr_14_pct"]
    feat["vol_pct_rank_252"] = atr_pct.rolling(window=252, min_periods=60).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1] if len(x) > 0 else 0.5,
        raw=False
    )

    # 5. Range Expansion Factor
    # (High_t - Low_t) / 20-day SMA(High - Low)
    bar_range = high - low
    sma_range_20 = bar_range.rolling(window=20, min_periods=20).mean()
    feat["range_expansion"] = bar_range / (sma_range_20 + 1e-8)

    # 6. Normalized Overnight Gap
    # (Open_t - Close_{t-1}) / ATR_{14, t}
    feat["norm_overnight_gap"] = (open_p - prev_close) / (atr_14 + 1e-8)

    # 7. Relative Volume (RVOL)
    sma_vol_20 = volume.rolling(window=20, min_periods=20).mean()
    feat["rvol_20"] = volume / (sma_vol_20 + 1e-8)

    # 8. Volume-Confirmed Price Movement (Directional Effort vs Result)
    # sign(Close - Open) * (|Close - Open| / Range) * RVOL_20
    candle_body = (close - open_p).abs()
    body_ratio = np.where(bar_range > 0, candle_body / bar_range, 0.0)
    direction = np.sign(close - open_p)
    feat["vol_confirmed_trend"] = direction * body_ratio * feat["rvol_20"]

    # 9. Trend Strength (20-day & 50-day SMA alignment and slope)
    sma_20 = close.rolling(window=20, min_periods=20).mean()
    sma_50 = close.rolling(window=50, min_periods=50).mean()
    feat["sma_20_dist_pct"] = (close - sma_20) / (sma_20 + 1e-8) * 100.0
    feat["sma_50_dist_pct"] = (close - sma_50) / (sma_50 + 1e-8) * 100.0
    feat["trend_spread_pct"] = (sma_20 - sma_50) / (sma_50 + 1e-8) * 100.0

    # 10. Distance to Recent Swing Support & Resistance (20-day rolling high / low)
    roll_max_20 = high.shift(1).rolling(window=20, min_periods=20).max()
    roll_min_20 = low.shift(1).rolling(window=20, min_periods=20).min()
    feat["dist_to_res_pct"] = (roll_max_20 - close) / (close + 1e-8) * 100.0
    feat["dist_to_sup_pct"] = (close - roll_min_20) / (close + 1e-8) * 100.0

    return feat
