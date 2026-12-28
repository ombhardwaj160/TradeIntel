"""
Unit tests for Volume Analysis Engine.
"""

from datetime import datetime, timezone, timedelta
import pandas as pd
import pytest

from src.analysis.volume import analyze_volume


def test_volume_spike_and_confirmation():
    # 20 bars of volume 1000, then 21st bar volume 3000 (RVOL ~ 3.0) and price up
    rows = []
    base_t = datetime(2026, 10, 26, 9, 15, tzinfo=timezone.utc)
    for i in range(21):
        p = 100.0 + i
        v = 1000.0 if i < 20 else 3000.0
        rows.append({
            "timestamp": base_t + timedelta(minutes=5 * i),
            "open": p,
            "high": p + 2,
            "low": p - 1,
            "close": p + 1.5,
            "volume": v,
        })
    df = pd.DataFrame(rows)

    res = analyze_volume(df, period=20)
    assert res.is_volume_spike is True
    assert res.relative_volume >= 2.5
    assert res.price_volume_confirmation == "CONFIRMED_BULLISH"
    assert res.breakout_volume_confirmed is True


def test_volume_divergence_warning():
    # Price rises strongly on declining volume
    rows = []
    base_t = datetime(2026, 10, 26, 9, 15, tzinfo=timezone.utc)
    for i in range(21):
        p = 100.0 + i * 2
        # Volume drops from 2000 down to 400 on last bar
        v = 2000.0 if i < 20 else 400.0
        rows.append({
            "timestamp": base_t + timedelta(minutes=5 * i),
            "open": p,
            "high": p + 3,
            "low": p - 1,
            "close": p + 2.5, # Strong price rise
            "volume": v,
        })
    df = pd.DataFrame(rows)

    res = analyze_volume(df, period=20)
    assert res.price_volume_confirmation == "DIVERGENCE_BEARISH"
    assert "divergence" in res.summary.lower()


def test_insufficient_volume_data():
    df = pd.DataFrame([
        {"timestamp": datetime.now(timezone.utc), "open": 100, "high": 105, "low": 95, "close": 102, "volume": 100}
    ])
    res = analyze_volume(df, period=20)
    assert "INSUFFICIENT_DATA" in res.summary
