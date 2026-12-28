"""
Unit tests for Candlestick Geometry and Pattern Detection.
"""

from datetime import datetime, timezone, timedelta
import pandas as pd
import pytest

from src.analysis.candles import (
    calculate_candle_geometry,
    detect_candle_patterns,
)


def test_zero_range_candle_safety():
    df = pd.DataFrame([{
        "open": 100.0,
        "high": 100.0,
        "low": 100.0,
        "close": 100.0,
        "volume": 0.0,
    }])
    geo = calculate_candle_geometry(df)
    assert geo["total_range"].iloc[0] == 0.0
    assert geo["body_to_range_ratio"].iloc[0] == 0.0
    assert geo["close_position"].iloc[0] == 0.5


def test_doji_detection():
    # Range 10, open=100, close=100.2 (body 0.2, ratio 0.02 <= 0.10)
    df = pd.DataFrame([
        {"timestamp": datetime(2026, 10, 26, 9, 15, tzinfo=timezone.utc), "open": 100.0, "high": 105.0, "low": 95.0, "close": 101.0, "volume": 100},
        {"timestamp": datetime(2026, 10, 26, 9, 20, tzinfo=timezone.utc), "open": 100.0, "high": 105.0, "low": 95.0, "close": 100.2, "volume": 100},
    ])
    patterns = detect_candle_patterns(df)
    doji_matches = [p for p in patterns if p.pattern_name == "DOJI"]
    assert len(doji_matches) == 1
    assert doji_matches[0].direction == "NEUTRAL"


def test_hammer_detection():
    # Hammer: open=104, high=105, low=90, close=104.5
    # range=15, body=0.5, lower_wick=14 (>= 2*body), upper_wick=0.5 (<= 0.15*15=2.25)
    df = pd.DataFrame([
        {"timestamp": datetime(2026, 10, 26, 9, 15, tzinfo=timezone.utc), "open": 110.0, "high": 112.0, "low": 108.0, "close": 109.0, "volume": 100},
        {"timestamp": datetime(2026, 10, 26, 9, 20, tzinfo=timezone.utc), "open": 104.0, "high": 105.0, "low": 90.0, "close": 104.5, "volume": 200},
    ])
    patterns = detect_candle_patterns(df)
    hammers = [p for p in patterns if p.pattern_name == "HAMMER"]
    assert len(hammers) == 1
    assert hammers[0].direction == "BULLISH"
    assert hammers[0].relevant_price == 90.0


def test_shooting_star_detection():
    # Shooting star: open=96, high=110, low=95, close=95.5
    # range=15, body=0.5, upper_wick=14 (>= 2*body), lower_wick=0.5 (<= 2.25)
    df = pd.DataFrame([
        {"timestamp": datetime(2026, 10, 26, 9, 15, tzinfo=timezone.utc), "open": 90.0, "high": 95.0, "low": 89.0, "close": 94.0, "volume": 100},
        {"timestamp": datetime(2026, 10, 26, 9, 20, tzinfo=timezone.utc), "open": 96.0, "high": 110.0, "low": 95.0, "close": 95.5, "volume": 200},
    ])
    patterns = detect_candle_patterns(df)
    stars = [p for p in patterns if p.pattern_name == "SHOOTING_STAR"]
    assert len(stars) == 1
    assert stars[0].direction == "BEARISH"
    assert stars[0].relevant_price == 110.0


def test_bullish_and_bearish_engulfing():
    # Bullish engulfing
    df_bull = pd.DataFrame([
        {"timestamp": datetime(2026, 10, 26, 9, 15, tzinfo=timezone.utc), "open": 105.0, "high": 106.0, "low": 99.0, "close": 100.0, "volume": 100}, # bearish
        {"timestamp": datetime(2026, 10, 26, 9, 20, tzinfo=timezone.utc), "open": 99.0, "high": 108.0, "low": 98.0, "close": 107.0, "volume": 200},  # bullish engulf
    ])
    p_bull = detect_candle_patterns(df_bull)
    assert any(p.pattern_name == "BULLISH_ENGULFING" for p in p_bull)

    # Bearish engulfing
    df_bear = pd.DataFrame([
        {"timestamp": datetime(2026, 10, 26, 9, 15, tzinfo=timezone.utc), "open": 100.0, "high": 106.0, "low": 99.0, "close": 105.0, "volume": 100}, # bullish
        {"timestamp": datetime(2026, 10, 26, 9, 20, tzinfo=timezone.utc), "open": 106.0, "high": 107.0, "low": 97.0, "close": 98.0, "volume": 200},   # bearish engulf
    ])
    p_bear = detect_candle_patterns(df_bear)
    assert any(p.pattern_name == "BEARISH_ENGULFING" for p in p_bear)


def test_inside_and_outside_bars():
    # Inside bar: bar 2 within bar 1
    df_in = pd.DataFrame([
        {"timestamp": datetime(2026, 10, 26, 9, 15, tzinfo=timezone.utc), "open": 100.0, "high": 110.0, "low": 90.0, "close": 105.0, "volume": 100},
        {"timestamp": datetime(2026, 10, 26, 9, 20, tzinfo=timezone.utc), "open": 102.0, "high": 108.0, "low": 92.0, "close": 103.0, "volume": 100},
    ])
    p_in = detect_candle_patterns(df_in)
    assert any(p.pattern_name == "INSIDE_BAR" for p in p_in)

    # Outside bar: bar 2 expands past bar 1
    df_out = pd.DataFrame([
        {"timestamp": datetime(2026, 10, 26, 9, 15, tzinfo=timezone.utc), "open": 100.0, "high": 105.0, "low": 95.0, "close": 102.0, "volume": 100},
        {"timestamp": datetime(2026, 10, 26, 9, 20, tzinfo=timezone.utc), "open": 98.0, "high": 110.0, "low": 90.0, "close": 108.0, "volume": 100},
    ])
    p_out = detect_candle_patterns(df_out)
    assert any(p.pattern_name == "OUTSIDE_BAR" for p in p_out)
