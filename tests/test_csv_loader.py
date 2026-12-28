"""
Unit tests for CSV Ingestion Engine.
"""

from pathlib import Path
import pytest
import pandas as pd

from src.data.csv_loader import load_candles_from_csv
from src.data.schemas import Timeframe
from config.settings import SAMPLES_DIR, DEFAULT_TIMEZONE


def test_load_nifty_daily_csv():
    file_path = SAMPLES_DIR / "sample_nifty50_daily.csv"
    assert file_path.exists(), "Sample file must exist"

    df = load_candles_from_csv(file_path, timeframe=Timeframe.D1)
    assert not df.empty
    assert len(df) == 120
    assert list(df.columns) == ["timestamp", "open", "high", "low", "close", "volume", "open_interest"]

    # Verify timezone
    assert df["timestamp"].dt.tz is not None
    assert str(df["timestamp"].dt.tz) == DEFAULT_TIMEZONE

    # Verify price boundaries
    assert (df["high"] >= df["low"]).all()
    assert (df["high"] >= df["open"]).all()
    assert (df["high"] >= df["close"]).all()
    assert (df["low"] <= df["open"]).all()
    assert (df["low"] <= df["close"]).all()


def test_load_reliance_5min_csv():
    file_path = SAMPLES_DIR / "sample_reliance_5min.csv"
    assert file_path.exists(), "Sample file must exist"

    df = load_candles_from_csv(file_path, timeframe=Timeframe.M5)
    assert not df.empty
    assert len(df) == 75
    assert (df["open_interest"] > 0).all()

    # Monotonic timestamps
    assert df["timestamp"].is_monotonic_increasing


def test_load_non_existent_file():
    with pytest.raises(FileNotFoundError):
        load_candles_from_csv("non_existent_file_xyz.csv")


def test_load_missing_price_columns(tmp_path):
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("timestamp,open,volume\n2026-10-26 09:15:00,100,500\n", encoding="utf-8")

    with pytest.raises(ValueError) as exc:
        load_candles_from_csv(bad_csv)
    assert "missing required price columns" in str(exc.value).lower()


def test_load_anomalous_dataset_drops_bad_rows():
    file_path = SAMPLES_DIR / "sample_with_anomalies.csv"
    assert file_path.exists()

    # Normal loading will sanitize NaN prices and duplicates
    df = load_candles_from_csv(file_path, validate=False)
    assert not df.empty
    # Duplicate timestamp should be removed (keeping last)
    assert df["timestamp"].duplicated().sum() == 0
    # Should be sorted chronologically
    assert df["timestamp"].is_monotonic_increasing
