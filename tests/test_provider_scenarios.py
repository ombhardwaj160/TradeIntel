"""Comprehensive mock tests covering timeouts, partial data, retries, and errors."""

import pytest
import pandas as pd
from unittest.mock import MagicMock, patch
from datetime import datetime, timezone, date, timedelta
from src.data.schemas import Timeframe, Exchange, AssetClass
from src.data.providers.base import FetchRequest, RateLimiter
from src.data.providers.yahoo import YahooFinanceProvider
from src.data.providers.manager import MarketDataManager
from src.data.instrument_registry import InstrumentRegistry
from src.data.storage import ParquetCandleStore
from src.data.manifest import ManifestManager
from src.data.repository import MarketDataRepository


def test_yahoo_provider_timeout_and_retries():
    prov = YahooFinanceProvider(rate_limiter=RateLimiter(calls_per_minute=6000))
    req = FetchRequest(
        symbol="TCS",
        exchange=Exchange.NSE,
        timeframe=Timeframe.D1,
        start_date=date(2026, 1, 1),
        end_date=date(2026, 1, 5),
    )

    with patch("yfinance.Ticker") as mock_ticker:
        mock_instance = MagicMock()
        mock_instance.history.side_effect = TimeoutError("Gateway Timeout from Yahoo")
        mock_ticker.return_value = mock_instance

        with pytest.raises(ConnectionError, match="Failed to fetch data"):
            prov.fetch_ohlcv(req, max_retries=2)


def test_yahoo_provider_empty_response():
    prov = YahooFinanceProvider(rate_limiter=RateLimiter(calls_per_minute=6000))
    req = FetchRequest(
        symbol="NONEXISTENT_XYZ",
        exchange=Exchange.NSE,
        timeframe=Timeframe.D1,
        start_date=date(2026, 1, 1),
        end_date=date(2026, 1, 5),
    )

    with patch("yfinance.Ticker") as mock_ticker:
        mock_instance = MagicMock()
        mock_instance.history.return_value = pd.DataFrame()
        mock_ticker.return_value = mock_instance

        res = prov.fetch_ohlcv(req, max_retries=1)
        assert res.record_count == 0
        assert res.df.empty
        assert any("No candles returned" in w for w in res.warnings)


def test_manager_preserves_existing_data_on_failed_sync(tmp_path):
    # Setup temp repo
    db_p = tmp_path / "test_reg.db"
    store_p = tmp_path / "parquet_store"
    manif_p = tmp_path / "manifests"

    repo = MarketDataRepository(
        registry=InstrumentRegistry(db_p),
        candle_store=ParquetCandleStore(store_p),
        manifest_manager=ManifestManager(manif_p, db_p),
    )
    manager = MarketDataManager(repository=repo)

    # 1. Sync valid initial batch using Mock
    res1 = manager.sync_historical_data(
        provider_id="MOCK_SYNTHETIC",
        symbol="RELIANCE",
        exchange=Exchange.NSE,
        timeframe=Timeframe.D1,
        start_date=date(2026, 1, 1),
        end_date=date(2026, 1, 10),
    )
    assert res1.status == "SUCCESS"
    orig_count = res1.imported_bars_count

    # 2. Attempt sync with invalid / failing provider
    res2 = manager.sync_historical_data(
        provider_id="INVALID_PROVIDER_ID",
        symbol="RELIANCE",
        exchange=Exchange.NSE,
        timeframe=Timeframe.D1,
    )
    assert res2.status == "FAILED"

    # 3. Verify original data was preserved and not corrupted
    preserved_df = repo.get_candles(
        instrument_id="NSE:RELIANCE",
        timeframe="1d",
        exchange=Exchange.NSE,
    )
    assert len(preserved_df) == orig_count
