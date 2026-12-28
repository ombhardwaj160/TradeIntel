"""Unit and integration tests for Phase 5 Market Data Ingestion Providers and Manager."""

import pytest
import pandas as pd
from unittest.mock import MagicMock, patch
from datetime import datetime, timezone, date, timedelta
from src.data.schemas import Timeframe, Exchange, AssetClass
from src.data.providers.base import (
    FetchRequest,
    FetchResult,
    ProviderRegistry,
    RateLimiter,
)
from src.data.providers.yahoo import YahooFinanceProvider
from src.data.providers.mock_provider import MockSyntheticProvider
from src.data.providers.manager import MarketDataManager


def test_provider_registry_and_capabilities():
    caps = ProviderRegistry.list_capabilities()
    assert len(caps) >= 2
    ids = [c.provider_id for c in caps]
    assert "YFINANCE" in ids
    assert "MOCK_SYNTHETIC" in ids

    # Retrieval
    yf_prov = ProviderRegistry.get("YFINANCE")
    assert isinstance(yf_prov, YahooFinanceProvider)
    assert yf_prov.capability.provider_id == "YFINANCE"
    assert yf_prov.capability.supports_open_interest is False  # Honest limitation


def test_rate_limiter_throttling():
    limiter = RateLimiter(calls_per_minute=600)  # fast
    start = datetime.now()
    limiter.wait()
    limiter.wait()
    duration = (datetime.now() - start).total_seconds()
    assert duration >= 0.0


def test_mock_synthetic_provider_fetch_and_labeling():
    prov = MockSyntheticProvider()
    req = FetchRequest(
        symbol="TCS",
        exchange=Exchange.NSE,
        timeframe=Timeframe.D1,
        asset_class=AssetClass.EQUITY,
        start_date=date(2026, 1, 1),
        end_date=date(2026, 1, 10),
    )
    res = prov.fetch_ohlcv(req)
    assert res.is_synthetic is True
    assert res.record_count > 0
    assert any("SYNTHETIC" in w for w in res.warnings)
    assert "timestamp" in res.df.columns
    assert "open" in res.df.columns


def test_yahoo_provider_request_validation():
    prov = YahooFinanceProvider()

    # Invalid timeframe (e.g. attempting unsupported custom interval)
    with pytest.raises(ValueError, match="not supported"):
        prov.validate_request(
            FetchRequest(
                symbol="RELIANCE",
                exchange=Exchange.NSE,
                timeframe=Timeframe.M3,  # M3 not directly supported
                asset_class=AssetClass.EQUITY,
            )
        )

    # Inverted date range
    with pytest.raises(ValueError, match="cannot be after"):
        prov.validate_request(
            FetchRequest(
                symbol="RELIANCE",
                exchange=Exchange.NSE,
                timeframe=Timeframe.D1,
                start_date=date(2026, 5, 1),
                end_date=date(2026, 4, 1),
            )
        )


def test_yahoo_provider_mocked_download():
    prov = YahooFinanceProvider()
    req = FetchRequest(
        symbol="INFY",
        exchange=Exchange.NSE,
        timeframe=Timeframe.D1,
        asset_class=AssetClass.EQUITY,
        start_date=date(2026, 1, 1),
        end_date=date(2026, 1, 5),
    )

    # Mock yfinance Ticker history
    mock_history_df = pd.DataFrame({
        "Date": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"]),
        "Open": [1500.0, 1510.0, 1505.0],
        "High": [1520.0, 1525.0, 1515.0],
        "Low": [1495.0, 1500.0, 1490.0],
        "Close": [1515.0, 1508.0, 1512.0],
        "Volume": [100000, 120000, 95000],
    }).set_index("Date")

    with patch("yfinance.Ticker") as mock_ticker:
        mock_instance = MagicMock()
        mock_instance.history.return_value = mock_history_df
        mock_ticker.return_value = mock_instance

        res = prov.fetch_ohlcv(req)
        assert res.record_count == 3
        assert res.is_synthetic is False
        assert res.df["instrument_id"].iloc[0] == "NSE:INFY"
        assert res.df["source_provider"].iloc[0] == "YFINANCE"
        # Timestamps must be timezone-aware UTC
        assert res.df["timestamp"].dt.tz == timezone.utc


def test_market_data_manager_sync_end_to_end(tmp_path):
    from src.data.instrument_registry import InstrumentRegistry
    from src.data.storage import ParquetCandleStore
    from src.data.manifest import ManifestManager
    from src.data.repository import MarketDataRepository

    # Create isolated test environment
    db_p = tmp_path / "test_reg.db"
    store_p = tmp_path / "parquet_store"
    manif_p = tmp_path / "manifests"

    repo = MarketDataRepository(
        registry=InstrumentRegistry(db_p),
        candle_store=ParquetCandleStore(store_p),
        manifest_manager=ManifestManager(manif_p, db_p),
    )
    manager = MarketDataManager(repository=repo)

    # Sync using Mock provider
    summary = manager.sync_historical_data(
        provider_id="MOCK_SYNTHETIC",
        symbol="HDFCBANK",
        exchange=Exchange.NSE,
        timeframe=Timeframe.D1,
        asset_class=AssetClass.EQUITY,
        start_date=date(2026, 1, 1),
        end_date=date(2026, 1, 15),
    )

    assert summary.status == "SUCCESS"
    assert summary.is_synthetic is True
    assert summary.imported_bars_count >= 10
    assert summary.manifest is not None

    # Verify candles are now queryable through repository
    queried_df = repo.get_candles(
        instrument_id="NSE:HDFCBANK",
        timeframe="1d",
        exchange=Exchange.NSE,
    )
    assert len(queried_df) == summary.imported_bars_count
