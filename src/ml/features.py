"""Feature engineering pipeline computing indicators strictly at decision time without look-ahead leakage."""

from typing import List, Tuple
import numpy as np
import pandas as pd

from src.analysis.indicators import (
    calculate_sma,
    calculate_ema,
    calculate_rsi,
    calculate_atr,
    calculate_macd,
    calculate_bollinger_bands,
    calculate_adx,
    calculate_relative_volume,
)


FEATURE_COLUMNS = [
    "ret_1",
    "ret_3",
    "ret_5",
    "sma_20_dist_pct",
    "sma_50_dist_pct",
    "ema_9_dist_pct",
    "rsi_14",
    "atr_14_pct",
    "macd_hist",
    "bb_bandwidth",
    "bb_pct_b",
    "adx_14",
    "rvol_20",
    "body_to_range",
    "upper_wick_ratio",
    "lower_wick_ratio",
]


def extract_ml_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract strictly causal technical, volatility, and geometry features.
    
    Guarantees:
    - Every calculation uses historical and current bar values only.
    - Zero future look-ahead bias.
    """
    if df.empty or len(df) < 50:
        raise ValueError("Insufficient data for ML feature computation (minimum 50 bars required).")

    df_feat = pd.DataFrame(index=df.index)
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    open_p = df["open"].astype(float)
    volume = df["volume"].astype(float)

    # 1. Lagged Returns (%)
    df_feat["ret_1"] = close.pct_change(1) * 100.0
    df_feat["ret_3"] = close.pct_change(3) * 100.0
    df_feat["ret_5"] = close.pct_change(5) * 100.0

    # 2. Moving Average Distance (%)
    sma20 = calculate_sma(close, 20)
    sma50 = calculate_sma(close, 50)
    ema9 = calculate_ema(close, 9)

    df_feat["sma_20_dist_pct"] = (close - sma20) / sma20 * 100.0
    df_feat["sma_50_dist_pct"] = (close - sma50) / sma50 * 100.0
    df_feat["ema_9_dist_pct"] = (close - ema9) / ema9 * 100.0

    # 3. Oscillators & Volatility
    df_feat["rsi_14"] = calculate_rsi(close, 14)
    atr = calculate_atr(high, low, close, 14)
    df_feat["atr_14_pct"] = (atr / close) * 100.0

    # 4. MACD & Bollinger Bands
    _, _, macd_hist = calculate_macd(close, fast=12, slow=26, signal=9)
    df_feat["macd_hist"] = macd_hist

    bb_upper, bb_mid, bb_lower = calculate_bollinger_bands(close, period=20, std_dev=2.0)
    df_feat["bb_bandwidth"] = (bb_upper - bb_lower) / bb_mid * 100.0
    denom = bb_upper - bb_lower
    df_feat["bb_pct_b"] = np.where(denom > 0, (close - bb_lower) / denom, 0.5)

    # 5. Trend Strength & Volume
    adx_val, _, _ = calculate_adx(high, low, close, period=14)
    df_feat["adx_14"] = adx_val
    df_feat["rvol_20"] = calculate_relative_volume(volume, 20)

    # 6. Candlestick Geometry
    candle_range = high - low
    body = (close - open_p).abs()
    upper_wick = high - np.maximum(open_p, close)
    lower_wick = np.minimum(open_p, close) - low

    df_feat["body_to_range"] = np.where(candle_range > 0, body / candle_range, 0.0)
    df_feat["upper_wick_ratio"] = np.where(candle_range > 0, upper_wick / candle_range, 0.0)
    df_feat["lower_wick_ratio"] = np.where(candle_range > 0, lower_wick / candle_range, 0.0)

    return df_feat[FEATURE_COLUMNS]
