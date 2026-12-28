"""
Unit tests for data schemas and validation rules.
"""

from datetime import datetime, timezone
import pytest
from pydantic import ValidationError

from src.data.schemas import (
    Candle,
    InstrumentMetadata,
    Timeframe,
    AssetClass,
    Exchange,
    OptionType,
    DataFreshnessReport,
    DataQualityReport,
)


def test_valid_candle():
    candle = Candle(
        timestamp=datetime(2026, 10, 26, 9, 15, tzinfo=timezone.utc),
        open=2500.0,
        high=2520.0,
        low=2490.0,
        close=2510.0,
        volume=10000.0,
        open_interest=50000.0,
    )
    assert candle.open == 2500.0
    assert candle.high == 2520.0
    assert candle.low == 2490.0
    assert candle.close == 2510.0
    assert candle.volume == 10000.0
    assert candle.open_interest == 50000.0


def test_invalid_candle_high_less_than_low():
    with pytest.raises(ValidationError) as exc:
        Candle(
            timestamp=datetime(2026, 10, 26, 9, 15, tzinfo=timezone.utc),
            open=2500.0,
            high=2480.0,  # High lower than Low
            low=2490.0,
            close=2500.0,
            volume=100.0,
        )
    assert "High (2480.0) cannot be less than Low (2490.0)" in str(exc.value)


def test_invalid_candle_high_less_than_open_or_close():
    with pytest.raises(ValidationError) as exc:
        Candle(
            timestamp=datetime(2026, 10, 26, 9, 15, tzinfo=timezone.utc),
            open=2520.0,
            high=2510.0,  # High less than open
            low=2490.0,
            close=2500.0,
            volume=100.0,
        )
    assert "High (2510.0) must be >= Open" in str(exc.value)


def test_invalid_candle_low_greater_than_close():
    with pytest.raises(ValidationError) as exc:
        Candle(
            timestamp=datetime(2026, 10, 26, 9, 15, tzinfo=timezone.utc),
            open=2500.0,
            high=2520.0,
            low=2495.0,  # Low higher than close
            close=2490.0,
            volume=100.0,
        )
    assert "Low (2495.0) must be <=" in str(exc.value)


def test_invalid_candle_negative_volume():
    with pytest.raises(ValidationError):
        Candle(
            timestamp=datetime(2026, 10, 26, 9, 15, tzinfo=timezone.utc),
            open=2500.0,
            high=2520.0,
            low=2490.0,
            close=2510.0,
            volume=-1.0,
        )


def test_invalid_candle_zero_or_negative_price():
    with pytest.raises(ValidationError):
        Candle(
            timestamp=datetime(2026, 10, 26, 9, 15, tzinfo=timezone.utc),
            open=0.0,
            high=2520.0,
            low=2490.0,
            close=2510.0,
            volume=100.0,
        )


def test_instrument_metadata():
    equity = InstrumentMetadata(
        symbol="RELIANCE",
        name="Reliance Industries Ltd.",
        exchange=Exchange.NSE,
        asset_class=AssetClass.EQUITY,
        lot_size=1,
    )
    assert equity.symbol == "RELIANCE"
    assert equity.asset_class == AssetClass.EQUITY

    opt = InstrumentMetadata(
        symbol="NIFTY26OCT25000CE",
        exchange=Exchange.NSE,
        asset_class=AssetClass.OPTIONS,
        lot_size=25,
        strike_price=25000.0,
        option_type=OptionType.CALL,
        underlying="NIFTY",
    )
    assert opt.strike_price == 25000.0
    assert opt.option_type == OptionType.CALL
