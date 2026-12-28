"""
Unit tests for Trend Analysis and Rule-Based Signal Generation.
"""

from datetime import datetime, timezone, timedelta
import pandas as pd
import pytest

from src.analysis.trend import analyze_trend
from src.analysis.signals import evaluate_technical_setup


def make_trending_df(trend_type="BULLISH", n=35):
    rows = []
    base_t = datetime(2026, 10, 26, 9, 15, tzinfo=timezone.utc)
    for i in range(n):
        if trend_type == "BULLISH":
            p = 100.0 + i * 1.5
            o, h, l, c = p, p + 2.0, p - 0.5, p + 1.2
        elif trend_type == "BEARISH":
            p = 200.0 - i * 1.5
            o, h, l, c = p, p + 0.5, p - 2.0, p - 1.2
        else:
            # Sideways
            p = 100.0 + (i % 3) * 0.5
            o, h, l, c = p, p + 1.0, p - 1.0, p + 0.2

        rows.append({
            "timestamp": base_t + timedelta(minutes=5 * i),
            "open": o,
            "high": h,
            "low": l,
            "close": c,
            "volume": 1000.0 + (i * 50 if trend_type != "SIDEWAYS" else 0),
        })
    return pd.DataFrame(rows)


def test_trend_classification_bullish_and_bearish():
    df_bull = make_trending_df("BULLISH", n=35)
    trend_bull = analyze_trend(df_bull)
    assert trend_bull.trend_state == "BULLISH"
    assert trend_bull.ma_alignment == "BULLISH_STACK"

    df_bear = make_trending_df("BEARISH", n=35)
    trend_bear = analyze_trend(df_bear)
    assert trend_bear.trend_state == "BEARISH"
    assert trend_bear.ma_alignment == "BEARISH_STACK"


def test_setup_defaults_to_no_clear_setup_when_mixed():
    df_side = make_trending_df("SIDEWAYS", n=35)
    setup = evaluate_technical_setup(df_side, instrument_id="NSE:TEST")
    assert setup.setup_classification in ("NO_CLEAR_SETUP", "SIDEWAYS")
    assert "explicit_reason" in setup.model_dump()


def test_breakout_watch_on_volume_spike():
    # Build a consolidation and then a breakout bar with volume spike
    df = make_trending_df("BULLISH", n=30)
    # Add a huge volume breakout candle at the end
    last_p = df["close"].iloc[-1]
    breakout_row = {
        "timestamp": df["timestamp"].iloc[-1] + timedelta(minutes=5),
        "open": last_p + 1.0,
        "high": last_p + 10.0, # Breaks high
        "low": last_p + 0.5,
        "close": last_p + 9.5,
        "volume": 50000.0, # 25x volume spike!
    }
    df_bo = pd.concat([df, pd.DataFrame([breakout_row])], ignore_index=True)

    setup = evaluate_technical_setup(df_bo, instrument_id="NSE:BREAKOUT")
    assert setup.setup_classification in ("BREAKOUT_WATCH", "POTENTIAL_BULLISH_SETUP")
