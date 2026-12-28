"""
Deterministic Technical Indicators Calculation Engine.
Pure functions, rigorous mathematical definitions, Wilder smoothing,
and session-aligned VWAP. Does not mutate input DataFrames.
"""

from typing import Tuple, Optional, Union
import numpy as np
import pandas as pd


def calculate_sma(series: pd.Series, period: int) -> pd.Series:
    """
    Simple Moving Average (SMA).
    SMA_t = (1 / N) * sum_{i=0}^{N-1} P_{t-i}
    Warm-up: Initial N-1 values are NaN (never filled with zero).
    """
    if period <= 0:
        raise ValueError("Period must be a positive integer.")
    return series.rolling(window=period, min_periods=period).mean()


def calculate_ema(series: pd.Series, period: int) -> pd.Series:
    """
    Exponential Moving Average (EMA).
    Multiplier alpha = 2 / (N + 1).
    Initial value at index N-1 is initialized as the SMA of the first N periods.
    """
    if period <= 0:
        raise ValueError("Period must be a positive integer.")
    if len(series) < period:
        return pd.Series(np.nan, index=series.index)

    # Standard EMA using pandas ewm with adjust=False
    # To guarantee exact SMA initialization for the first period:
    res = pd.Series(np.nan, index=series.index, dtype=float)
    sma_first = series.iloc[:period].mean()
    res.iloc[period - 1] = sma_first

    multiplier = 2.0 / (period + 1.0)
    for i in range(period, len(series)):
        res.iloc[i] = (series.iloc[i] - res.iloc[i - 1]) * multiplier + res.iloc[i - 1]

    return res


def calculate_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """
    Relative Strength Index (RSI) using Wilder's Smoothing.
    RSI = 100 - (100 / (1 + RS))
    where RS = AvgGain / AvgLoss
    Warm-up: Initial period values are NaN.
    """
    if period <= 0:
        raise ValueError("Period must be a positive integer.")
    if len(series) <= period:
        return pd.Series(np.nan, index=series.index, dtype=float)

    delta = series.diff()
    gains = delta.clip(lower=0.0)
    losses = (-delta).clip(lower=0.0)

    rsi = pd.Series(np.nan, index=series.index, dtype=float)

    # First average is simple mean of first 'period' deltas (from index 1 to period)
    avg_gain = gains.iloc[1 : period + 1].mean()
    avg_loss = losses.iloc[1 : period + 1].mean()

    if avg_loss == 0.0:
        rsi.iloc[period] = 100.0 if avg_gain > 0 else 50.0
    else:
        rs = avg_gain / avg_loss
        rsi.iloc[period] = 100.0 - (100.0 / (1.0 + rs))

    # Wilder's smoothing for subsequent values
    for i in range(period + 1, len(series)):
        avg_gain = (avg_gain * (period - 1) + gains.iloc[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses.iloc[i]) / period

        if avg_loss == 0.0:
            rsi.iloc[i] = 100.0 if avg_gain > 0 else 50.0
        else:
            rs = avg_gain / avg_loss
            rsi.iloc[i] = 100.0 - (100.0 / (1.0 + rs))

    return rsi


def calculate_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """
    Average True Range (ATR) using Wilder's Smoothing.
    TR_t = max(High_t - Low_t, abs(High_t - Close_{t-1}), abs(Low_t - Close_{t-1}))
    First TR_0 = High_0 - Low_0.
    First ATR is simple mean of first N TRs; subsequent values use Wilder smoothing.
    """
    if period <= 0:
        raise ValueError("Period must be a positive integer.")
    if len(close) < period:
        return pd.Series(np.nan, index=close.index, dtype=float)

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = pd.Series(np.nan, index=close.index, dtype=float)
    # First ATR is simple average of first 'period' TRs
    first_atr = tr.iloc[:period].mean()
    atr.iloc[period - 1] = first_atr

    for i in range(period, len(close)):
        atr.iloc[i] = (atr.iloc[i - 1] * (period - 1) + tr.iloc[i]) / period

    return atr


def calculate_macd(
    series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """
    Moving Average Convergence Divergence (MACD).
    MACD Line = EMA(fast) - EMA(slow)
    Signal Line = EMA(signal) of MACD Line
    Histogram = MACD Line - Signal Line
    """
    if fast >= slow:
        raise ValueError("Fast period must be strictly less than slow period.")

    ema_fast = calculate_ema(series, fast)
    ema_slow = calculate_ema(series, slow)
    macd_line = ema_fast - ema_slow

    # Compute signal line on the valid portion of macd_line
    signal_line = calculate_ema(macd_line.dropna(), signal)
    # Realign with original series index
    signal_line = signal_line.reindex(series.index)
    histogram = macd_line - signal_line

    return macd_line, signal_line, histogram


def calculate_bollinger_bands(
    series: pd.Series, period: int = 20, std_dev: float = 2.0
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """
    Bollinger Bands.
    Middle = SMA(period)
    Upper = Middle + std_dev * rolling_std
    Lower = Middle - std_dev * rolling_std
    """
    if period <= 0:
        raise ValueError("Period must be a positive integer.")

    middle = calculate_sma(series, period)
    std = series.rolling(window=period, min_periods=period).std()
    upper = middle + (std_dev * std)
    lower = middle - (std_dev * std)
    return upper, middle, lower


def calculate_adx(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """
    Average Directional Index (ADX) & Directional Movement (+DI, -DI).
    Calculated strictly using Wilder's directional movement smoothing.
    Returns: (ADX, Plus_DI, Minus_DI)
    """
    if period <= 0:
        raise ValueError("Period must be a positive integer.")
    if len(close) < 2 * period:
        nan_s = pd.Series(np.nan, index=close.index, dtype=float)
        return nan_s, nan_s.copy(), nan_s.copy()

    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    # True Range
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    # Initial sums for Wilder smoothing
    plus_di = pd.Series(np.nan, index=close.index, dtype=float)
    minus_di = pd.Series(np.nan, index=close.index, dtype=float)
    dx = pd.Series(np.nan, index=close.index, dtype=float)
    adx = pd.Series(np.nan, index=close.index, dtype=float)

    sm_tr = tr.iloc[1 : period + 1].sum()
    sm_pdm = pd.Series(plus_dm).iloc[1 : period + 1].sum()
    sm_mdm = pd.Series(minus_dm).iloc[1 : period + 1].sum()

    if sm_tr > 0:
        p_di = 100.0 * (sm_pdm / sm_tr)
        m_di = 100.0 * (sm_mdm / sm_tr)
    else:
        p_di, m_di = 0.0, 0.0

    plus_di.iloc[period] = p_di
    minus_di.iloc[period] = m_di
    denom = p_di + m_di
    dx.iloc[period] = 100.0 * (abs(p_di - m_di) / denom) if denom > 0 else 0.0

    for i in range(period + 1, len(close)):
        sm_tr = sm_tr - (sm_tr / period) + tr.iloc[i]
        sm_pdm = sm_pdm - (sm_pdm / period) + plus_dm[i]
        sm_mdm = sm_mdm - (sm_mdm / period) + minus_dm[i]

        if sm_tr > 0:
            p_di = 100.0 * (sm_pdm / sm_tr)
            m_di = 100.0 * (sm_mdm / sm_tr)
        else:
            p_di, m_di = 0.0, 0.0

        plus_di.iloc[i] = p_di
        minus_di.iloc[i] = m_di
        denom = p_di + m_di
        dx.iloc[i] = 100.0 * (abs(p_di - m_di) / denom) if denom > 0 else 0.0

    # ADX is Wilder smooth of DX starting after 2*period - 1
    start_adx_idx = 2 * period - 1
    if len(close) > start_adx_idx:
        first_adx = dx.iloc[period : start_adx_idx + 1].mean()
        adx.iloc[start_adx_idx] = first_adx
        for i in range(start_adx_idx + 1, len(close)):
            adx.iloc[i] = (adx.iloc[i - 1] * (period - 1) + dx.iloc[i]) / period

    return adx, plus_di, minus_di


def calculate_relative_volume(volume: pd.Series, period: int = 20) -> pd.Series:
    """
    Relative Volume (RVOL) = Volume / SMA(Volume, period).
    """
    vol_sma = calculate_sma(volume, period)
    # Avoid zero division
    rvol = volume / vol_sma.replace(0.0, np.nan)
    return rvol


def calculate_vwap(df: pd.DataFrame, tz_presentation: str = "Asia/Kolkata") -> pd.Series:
    """
    Volume Weighted Average Price (VWAP).
    VWAP = cumsum(Typical Price * Volume) / cumsum(Volume)
    Strict session alignment: Resets accumulation to 0 at the start of each
    trading calendar date in the target timezone (e.g., Asia/Kolkata).
    Never carries cumulative sums across unrelated sessions.
    """
    for col in ("timestamp", "high", "low", "close", "volume"):
        if col not in df.columns:
            raise ValueError(f"VWAP requires column '{col}' in DataFrame.")

    if df.empty:
        return pd.Series(dtype=float)

    ts = pd.to_datetime(df["timestamp"])
    if ts.dt.tz is None:
        local_dates = ts.dt.date
    else:
        local_dates = ts.dt.tz_convert(tz_presentation).dt.date

    typical_price = (df["high"] + df["low"] + df["close"]) / 3.0
    vol = df["volume"]
    pv = typical_price * vol

    vwap = pd.Series(np.nan, index=df.index, dtype=float)

    # Group by trading calendar date and calculate cumulative sum within session
    for d, idxs in df.groupby(local_dates).groups.items():
        cum_pv = pv.loc[idxs].cumsum()
        cum_vol = vol.loc[idxs].cumsum()
        # Avoid zero division
        vwap.loc[idxs] = cum_pv / cum_vol.replace(0.0, np.nan)

    return vwap


def calculate_all_indicators(df: pd.DataFrame, tz: str = "Asia/Kolkata") -> pd.DataFrame:
    """
    Convenience function that calculates all technical indicators and appends them.
    Immutability guarantee: Does not modify the caller's original DataFrame.
    """
    out = df.copy()

    for col in ("open", "high", "low", "close", "volume"):
        if col not in out.columns:
            raise ValueError(f"Missing required price column: {col}")

    c = out["close"]
    h = out["high"]
    l = out["low"]
    v = out["volume"]

    # Moving averages
    out["sma_20"] = calculate_sma(c, 20)
    out["sma_50"] = calculate_sma(c, 50)
    out["sma_200"] = calculate_sma(c, 200)
    out["ema_9"] = calculate_ema(c, 9)
    out["ema_21"] = calculate_ema(c, 21)

    # Momentum & Volatility
    out["rsi_14"] = calculate_rsi(c, 14)
    out["atr_14"] = calculate_atr(h, l, c, 14)

    # MACD
    macd, sig, hist = calculate_macd(c, fast=12, slow=26, signal=9)
    out["macd_line"] = macd
    out["macd_signal"] = sig
    out["macd_hist"] = hist

    # Bollinger Bands
    bb_up, bb_mid, bb_low = calculate_bollinger_bands(c, period=20, std_dev=2.0)
    out["bb_upper"] = bb_up
    out["bb_middle"] = bb_mid
    out["bb_lower"] = bb_low

    # ADX & Directional Movement
    adx, p_di, m_di = calculate_adx(h, l, c, period=14)
    out["adx"] = adx
    out["plus_di"] = p_di
    out["minus_di"] = m_di

    # Relative Volume
    out["rvol"] = calculate_relative_volume(v, period=20)

    # VWAP (if timestamp exists)
    if "timestamp" in out.columns:
        out["vwap"] = calculate_vwap(out, tz_presentation=tz)

    return out
