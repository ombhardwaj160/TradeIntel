"""
Unit tests for deterministic Technical Indicators.
Verifies hand calculations, Wilder smoothing, VWAP session reset, and DataFrame immutability.
"""

from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import pytz
import pytest

from src.analysis.indicators import (
    calculate_sma,
    calculate_ema,
    calculate_rsi,
    calculate_atr,
    calculate_macd,
    calculate_bollinger_bands,
    calculate_adx,
    calculate_relative_volume,
    calculate_vwap,
    calculate_all_indicators,
)


def test_sma_hand_calculation():
    s = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0])
    sma = calculate_sma(s, 3)
    assert np.isnan(sma.iloc[0])
    assert np.isnan(sma.iloc[1])
    assert sma.iloc[2] == 20.0  # (10+20+30)/3
    assert sma.iloc[3] == 30.0  # (20+30+40)/3
    assert sma.iloc[4] == 40.0  # (30+40+50)/3


def test_ema_initialization_and_smoothing():
    s = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0])
    ema = calculate_ema(s, 3)
    # Period 3: Initial value at index 2 is SMA of first 3 = 20.0
    assert np.isnan(ema.iloc[0])
    assert np.isnan(ema.iloc[1])
    assert ema.iloc[2] == 20.0

    # Multiplier = 2 / (3 + 1) = 0.5
    # EMA_3 = (40.0 - 20.0) * 0.5 + 20.0 = 30.0
    # EMA_4 = (50.0 - 30.0) * 0.5 + 30.0 = 40.0
    assert ema.iloc[3] == 30.0
    assert ema.iloc[4] == 40.0


def test_rsi_calculation_and_insufficient_history():
    # Insufficient history
    s_short = pd.Series([10.0, 11.0, 12.0])
    rsi_short = calculate_rsi(s_short, 14)
    assert rsi_short.isna().all()

    # Monotonic rise -> RSI should be 100
    prices = [10.0 + i for i in range(25)]
    s_up = pd.Series(prices)
    rsi_up = calculate_rsi(s_up, 14)
    assert rsi_up.iloc[14] == 100.0
    assert rsi_up.iloc[-1] == 100.0


def test_atr_hand_calculation():
    # Construct exact TRs:
    # Day 0: H=105, L=95, C=100 -> TR=10
    # Day 1: H=110, L=102, C=108 -> TR=max(8, |110-100|, |102-100|) = 10
    # Day 2: H=112, L=106, C=110 -> TR=max(6, |112-108|, |106-108|) = 6
    high = pd.Series([105.0, 110.0, 112.0])
    low = pd.Series([95.0, 102.0, 106.0])
    close = pd.Series([100.0, 108.0, 110.0])

    atr = calculate_atr(high, low, close, period=2)
    assert np.isnan(atr.iloc[0])
    assert atr.iloc[1] == 10.0  # mean(10, 10)
    # Day 2: Wilder smooth = (10.0 * 1 + 6.0) / 2 = 8.0
    assert atr.iloc[2] == 8.0


def test_macd_alignment():
    prices = pd.Series([100.0 + i * 0.5 for i in range(40)])
    macd, sig, hist = calculate_macd(prices, fast=12, slow=26, signal=9)
    assert len(macd) == 40
    assert len(sig) == 40
    assert len(hist) == 40
    # Histogram is macd - sig
    valid_idx = ~hist.isna()
    assert np.allclose(hist[valid_idx], macd[valid_idx] - sig[valid_idx])


def test_bollinger_bands_calculation():
    prices = pd.Series([10.0] * 25)  # Constant price -> std = 0
    up, mid, low = calculate_bollinger_bands(prices, period=20, std_dev=2.0)
    assert mid.iloc[-1] == 10.0
    assert up.iloc[-1] == 10.0
    assert low.iloc[-1] == 10.0


def test_adx_directional_movement():
    high = pd.Series([100.0 + i * 2 for i in range(40)])
    low = pd.Series([95.0 + i * 2 for i in range(40)])
    close = pd.Series([98.0 + i * 2 for i in range(40)])

    adx, plus_di, minus_di = calculate_adx(high, low, close, period=14)
    # Strong upward trend should have +DI > -DI
    assert plus_di.dropna().iloc[-1] > minus_di.dropna().iloc[-1]
    assert adx.dropna().iloc[-1] > 20.0


def test_vwap_session_reset():
    ist = pytz.timezone("Asia/Kolkata")
    # Day 1: 2 bars
    d1_t1 = ist.localize(datetime(2026, 10, 26, 9, 15)).astimezone(timezone.utc)
    d1_t2 = ist.localize(datetime(2026, 10, 26, 9, 20)).astimezone(timezone.utc)
    # Day 2: 1 bar
    d2_t1 = ist.localize(datetime(2026, 10, 27, 9, 15)).astimezone(timezone.utc)

    df = pd.DataFrame([
        {"timestamp": d1_t1, "high": 105.0, "low": 95.0, "close": 100.0, "volume": 1000.0}, # typ=100
        {"timestamp": d1_t2, "high": 115.0, "low": 105.0, "close": 110.0, "volume": 2000.0}, # typ=110
        {"timestamp": d2_t1, "high": 205.0, "low": 195.0, "close": 200.0, "volume": 500.0}, # typ=200
    ])

    vwap = calculate_vwap(df, tz_presentation="Asia/Kolkata")
    # Day 1 bar 1: 100.0
    assert vwap.iloc[0] == 100.0
    # Day 1 bar 2: (100*1000 + 110*2000) / 3000 = (100000 + 220000)/3000 = 320000/3000 = 106.6667
    assert np.isclose(vwap.iloc[1], 106.66667)
    # Day 2 bar 1: MUST reset to Day 2 price only = 200.0 (NOT carry Day 1 volume!)
    assert vwap.iloc[2] == 200.0


def test_dataframe_immutability():
    df = pd.DataFrame({
        "timestamp": [datetime.now(timezone.utc) + timedelta(minutes=i) for i in range(30)],
        "open": [100.0 + i for i in range(30)],
        "high": [105.0 + i for i in range(30)],
        "low": [98.0 + i for i in range(30)],
        "close": [102.0 + i for i in range(30)],
        "volume": [1000.0 + i * 10 for i in range(30)],
    })
    orig_cols = list(df.columns)
    df_with_ind = calculate_all_indicators(df)

    # Input dataframe must NOT be modified
    assert list(df.columns) == orig_cols
    assert len(df_with_ind.columns) > len(orig_cols)
    assert "rsi_14" in df_with_ind.columns
    assert "macd_line" in df_with_ind.columns
