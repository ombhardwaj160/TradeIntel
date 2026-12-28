"""
Tests for Timeframe Resampling, Aggregation Rules, and Session Boundary Alignment.
"""

from datetime import datetime, timezone, timedelta
import pandas as pd
import pytz
import pytest

from src.data.schemas import Timeframe
from src.data.timeframes import resample_candles, can_resample


def test_can_resample_rules():
    assert can_resample("1m", "5m") is True
    assert can_resample("1m", "15m") is True
    assert can_resample("5m", "15m") is True
    assert can_resample("15m", "1h") is True
    assert can_resample("1m", "1d") is True
    # Downsampling/inventing bars is forbidden
    assert can_resample("1d", "1m") is False
    assert can_resample("15m", "5m") is False


def test_resample_intraday_aggregation_rules():
    # 5 one-minute candles from 09:15 to 09:19 IST on 2026-10-26
    ist = pytz.timezone("Asia/Kolkata")
    base_ist = ist.localize(datetime(2026, 10, 26, 9, 15))

    rows = []
    prices = [
        (100.0, 105.0, 99.0, 102.0, 1000, 50000), # 09:15
        (102.0, 108.0, 101.0, 104.0, 1200, 50500), # 09:16
        (104.0, 106.0, 103.0, 105.0, 800, 51000),  # 09:17
        (105.0, 109.0, 104.0, 107.0, 1500, 51200), # 09:18
        (107.0, 110.0, 106.0, 108.0, 2000, 52000), # 09:19
    ]
    for i, (o, h, l, c, v, oi) in enumerate(prices):
        t = (base_ist + timedelta(minutes=i)).astimezone(timezone.utc)
        rows.append({
            "timestamp": t,
            "open": o,
            "high": h,
            "low": l,
            "close": c,
            "volume": v,
            "open_interest": oi,
        })
    df_1m = pd.DataFrame(rows)

    df_5m = resample_candles(df_1m, target_timeframe="5m", source_timeframe="1m")
    assert len(df_5m) == 1
    candle = df_5m.iloc[0]

    # Open = first open (100.0)
    assert candle["open"] == 100.0
    # High = max high (110.0)
    assert candle["high"] == 110.0
    # Low = min low (99.0)
    assert candle["low"] == 99.0
    # Close = last close (108.0)
    assert candle["close"] == 108.0
    # Volume = sum (1000 + 1200 + 800 + 1500 + 2000 = 6500)
    assert candle["volume"] == 6500.0
    # Open interest = LAST observation (52000, NOT sum!)
    assert candle["open_interest"] == 52000.0


def test_session_boundary_no_cross_contamination():
    # Candles from Monday afternoon (15:25 IST) and Tuesday morning (09:15 IST)
    ist = pytz.timezone("Asia/Kolkata")
    mon_time = ist.localize(datetime(2026, 10, 26, 15, 25)).astimezone(timezone.utc)
    tue_time = ist.localize(datetime(2026, 10, 27, 9, 15)).astimezone(timezone.utc)

    df = pd.DataFrame([
        {"timestamp": mon_time, "open": 100.0, "high": 102.0, "low": 99.0, "close": 101.0, "volume": 500, "open_interest": 1000},
        {"timestamp": tue_time, "open": 105.0, "high": 107.0, "low": 104.0, "close": 106.0, "volume": 600, "open_interest": 1100},
    ])

    # Resampling to 1h or 1d must NOT combine these two across session boundaries
    df_1h = resample_candles(df, target_timeframe="1h")
    assert len(df_1h) == 2

    df_1d = resample_candles(df, target_timeframe="1d")
    assert len(df_1d) == 2
    assert df_1d.iloc[0]["close"] == 101.0
    assert df_1d.iloc[1]["close"] == 106.0
