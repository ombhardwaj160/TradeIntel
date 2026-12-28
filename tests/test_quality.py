"""
Unit tests for data quality verification and anomaly detection.
"""

from datetime import datetime, timezone, timedelta
import pandas as pd
import pytest

from src.data.quality import validate_market_data
from src.data.schemas import Timeframe


def test_validate_market_data_empty():
    df = pd.DataFrame()
    report = validate_market_data(df)
    assert not report.is_valid
    assert "empty" in report.issues[0].lower()


def test_validate_market_data_missing_columns():
    df = pd.DataFrame({
        "timestamp": [datetime.now()],
        "open": [100.0],
        # missing high, low, close, volume
    })
    report = validate_market_data(df)
    assert not report.is_valid
    assert any("Missing required columns" in issue for issue in report.issues)


def test_validate_market_data_valid_clean():
    base_time = datetime(2026, 10, 26, 9, 15, tzinfo=timezone.utc)
    data = []
    for i in range(10):
        t = base_time + timedelta(minutes=5 * i)
        data.append({
            "timestamp": t,
            "open": 100.0 + i,
            "high": 105.0 + i,
            "low": 98.0 + i,
            "close": 102.0 + i,
            "volume": 1000 + i * 100,
        })
    df = pd.DataFrame(data)
    report = validate_market_data(df, timeframe=Timeframe.M5)
    assert report.is_valid
    assert report.total_rows == 10
    assert report.duplicate_timestamps == 0
    assert report.high_low_violations == 0
    assert report.negative_volume == 0
    assert report.gap_intervals_detected == 0


def test_validate_market_data_detects_violations():
    base_time = datetime(2026, 10, 26, 9, 15, tzinfo=timezone.utc)
    data = [
        {"timestamp": base_time, "open": 100.0, "high": 105.0, "low": 95.0, "close": 102.0, "volume": 500},
        {"timestamp": base_time, "open": 102.0, "high": 108.0, "low": 98.0, "close": 104.0, "volume": 600}, # duplicate timestamp
        {"timestamp": base_time + timedelta(minutes=5), "open": 100.0, "high": 90.0, "low": 95.0, "close": 92.0, "volume": 500}, # high < low
        {"timestamp": base_time + timedelta(minutes=10), "open": -10.0, "high": 100.0, "low": 90.0, "close": 95.0, "volume": 500}, # negative price
        {"timestamp": base_time + timedelta(minutes=15), "open": 95.0, "high": 100.0, "low": 90.0, "close": 95.0, "volume": -50}, # negative volume
    ]
    df = pd.DataFrame(data)
    report = validate_market_data(df)
    assert not report.is_valid
    assert report.duplicate_timestamps == 1
    assert report.high_low_violations >= 1
    assert report.negative_or_zero_prices >= 1
    assert report.negative_volume >= 1


def test_validate_market_data_strict_mode():
    ts = datetime(2026, 10, 26, 9, 15, tzinfo=timezone.utc)
    df = pd.DataFrame({
        "timestamp": [ts, ts],
        "open": [100.0, 101.0],
        "high": [105.0, 106.0],
        "low": [95.0, 96.0],
        "close": [102.0, 103.0],
        "volume": [100, 200]
    })
    # Duplicates will trigger ValueError in strict mode
    with pytest.raises(ValueError) as exc:
        validate_market_data(df, strict=True)
    assert "validation failed" in str(exc.value).lower()
