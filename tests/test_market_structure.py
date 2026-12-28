"""
Unit tests for Market Structure Engine.
Verifies confirmation delays, lookahead bias prevention, and structural breaks.
"""

from datetime import datetime, timezone, timedelta
import pandas as pd
import pytest

from src.analysis.market_structure import (
    find_swing_points,
    analyze_market_structure,
)


def test_swing_point_confirmation_delay():
    # Construct peak at index 2 (high=120) with left=2, right=2:
    # idx 0: H=100
    # idx 1: H=110
    # idx 2: H=120 (Peak)
    # idx 3: H=110
    # idx 4: H=105 (Confirmation bar!)
    base_t = datetime(2026, 10, 26, 9, 15, tzinfo=timezone.utc)
    rows = []
    highs = [100.0, 110.0, 120.0, 110.0, 105.0]
    lows = [90.0, 95.0, 100.0, 95.0, 92.0]
    for i in range(5):
        rows.append({
            "timestamp": base_t + timedelta(minutes=5 * i),
            "open": (highs[i] + lows[i]) / 2,
            "high": highs[i],
            "low": lows[i],
            "close": (highs[i] + lows[i]) / 2,
            "volume": 1000,
        })
    df = pd.DataFrame(rows)

    sh_list, sl_list = find_swing_points(df, left_bars=2, right_bars=2)
    assert len(sh_list) == 1
    sh = sh_list[0]
    assert sh.price == 120.0
    assert sh.candle_index == 2
    assert sh.confirmation_index == 4
    # Candle timestamp is 09:25 (idx 2), confirmation timestamp is 09:35 (idx 4)
    assert sh.candle_timestamp == base_t + timedelta(minutes=10)
    assert sh.confirmation_timestamp == base_t + timedelta(minutes=20)


def test_historical_replay_without_future_information():
    base_t = datetime(2026, 10, 26, 9, 15, tzinfo=timezone.utc)
    highs = [100.0, 110.0, 120.0, 110.0, 105.0]
    lows = [90.0, 95.0, 100.0, 95.0, 92.0]
    rows = [
        {
            "timestamp": base_t + timedelta(minutes=5 * i),
            "open": (highs[i] + lows[i]) / 2,
            "high": highs[i],
            "low": lows[i],
            "close": (highs[i] + lows[i]) / 2,
            "volume": 1000,
        }
        for i in range(5)
    ]
    df = pd.DataFrame(rows)

    # 1. As of candle 2 (when the peak occurred): swing is NOT yet confirmed!
    state_as_of_peak = analyze_market_structure(df, as_of_timestamp=base_t + timedelta(minutes=10))
    assert len(state_as_of_peak.confirmed_swing_highs) == 0

    # 2. As of candle 3: still within confirmation window -> NOT confirmed!
    state_as_of_c3 = analyze_market_structure(df, as_of_timestamp=base_t + timedelta(minutes=15))
    assert len(state_as_of_c3.confirmed_swing_highs) == 0

    # 3. As of candle 4: confirmation window closes -> swing point becomes available!
    state_as_of_c4 = analyze_market_structure(df, as_of_timestamp=base_t + timedelta(minutes=20))
    assert len(state_as_of_c4.confirmed_swing_highs) == 1
    assert state_as_of_c4.confirmed_swing_highs[0].price == 120.0


def test_break_of_structure_bullish():
    # Build confirmed swing high at 120, then subsequent candle breaks above 120
    base_t = datetime(2026, 10, 26, 9, 15, tzinfo=timezone.utc)
    highs = [100.0, 110.0, 120.0, 110.0, 105.0, 125.0] # Candle 5 breaks 120
    lows = [90.0, 95.0, 100.0, 95.0, 92.0, 104.0]
    closes = [95.0, 105.0, 115.0, 105.0, 100.0, 122.0] # Candle 5 closes above 120
    rows = [
        {
            "timestamp": base_t + timedelta(minutes=5 * i),
            "open": (highs[i] + lows[i]) / 2,
            "high": highs[i],
            "low": lows[i],
            "close": closes[i],
            "volume": 1000,
        }
        for i in range(6)
    ]
    df = pd.DataFrame(rows)

    state = analyze_market_structure(df)
    assert state.recent_swing_high == 120.0
    assert state.last_break_type == "BULLISH_BOS"
