"""
Unit tests for Global Stock Discovery, On-Demand Data Ingestion, and Watchlist Management.
Verifies multi-criteria search, caching awareness, transparent failure handling, and zero silent substitution.
"""

import numpy as np
import pandas as pd
import pytest

from src.data.schemas import Exchange
from src.data.instrument_registry import InstrumentRegistry
from src.data.storage import ParquetCandleStore
from src.data.manifest import ManifestManager
from src.data.discovery import GlobalStockDiscoveryEngine
from src.data.on_demand import OnDemandDataService
from src.paper_trading.watchlist import WatchlistManager


def _synthetic_candles(periods: int = 2100, start: str = "2018-01-01", base: float = 1500.0) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range(start, periods=periods, freq="B", tz="UTC")
    closes = base * np.cumprod(1.0 + rng.normal(0.0003, 0.01, size=periods))
    opens = np.roll(closes, 1)
    opens[0] = base
    highs = np.maximum(opens, closes) * 1.005
    lows = np.minimum(opens, closes) * 0.995
    return pd.DataFrame({
        "timestamp": dates,
        "open": np.round(opens, 2),
        "high": np.round(highs, 2),
        "low": np.round(lows, 2),
        "close": np.round(closes, 2),
        "volume": np.full(periods, 250000.0),
    })


@pytest.fixture
def isolated_env(tmp_path):
    db_path = tmp_path / "test_discovery.sqlite3"
    reg = InstrumentRegistry(db_path)
    store = ParquetCandleStore(tmp_path / "processed")
    store.write_candles_atomic(_synthetic_candles(), "NSE:INFY", "NSE", "1d")
    manifests = ManifestManager(tmp_path / "manifests", db_path)
    return reg, store, manifests


@pytest.fixture
def discovery_engine(isolated_env):
    reg, store, _ = isolated_env
    return GlobalStockDiscoveryEngine(registry=reg, candle_store=store)


@pytest.fixture
def on_demand_service(isolated_env):
    reg, store, manifests = isolated_env
    return OnDemandDataService(registry=reg, candle_store=store, manifest_mgr=manifests)


@pytest.fixture
def watchlist_manager(tmp_path):
    wl_file = tmp_path / "test_watchlist.json"
    return WatchlistManager(file_path=wl_file)


def test_offline_master_search_by_symbol(discovery_engine):
    results = discovery_engine.search("HAL", limit=5)
    assert len(results) > 0
    top_match = results[0]
    assert top_match.symbol == "HAL"
    assert "HINDUSTAN AERONAUTICS" in top_match.name.upper()
    assert top_match.exchange == "NSE"


def test_offline_master_search_by_company_name(discovery_engine):
    results = discovery_engine.search("DMART", limit=5)
    assert len(results) > 0
    assert any(item.symbol == "DMART" for item in results)


def test_search_bse_securities(discovery_engine):
    results = discovery_engine.search("BOMDYEING", limit=5)
    assert len(results) > 0
    assert any(item.symbol == "BOMDYEING" for item in results)


def test_cached_inventory_flag(discovery_engine):
    # RELIANCE, TCS, INFY are cached in Parquet
    results = discovery_engine.search("INFY", limit=5)
    assert len(results) > 0
    infy_match = next(r for r in results if r.symbol == "INFY")
    assert infy_match.is_cached is True
    assert infy_match.bars_count > 2000


def test_invalid_symbol_transparency(discovery_engine, on_demand_service):
    # Invalid symbol query should return no fabricated matches
    results = discovery_engine.search("XYZNONEXISTENT999", limit=5)
    assert len(results) == 0

    # On-demand fetch must report DATA_UNAVAILABLE without silent substitution
    fetch_res = on_demand_service.get_or_fetch("XYZNONEXISTENT999", exchange=Exchange.NSE)
    assert fetch_res["status"] == "DATA_UNAVAILABLE"
    assert fetch_res["bars_count"] == 0
    assert "DATA UNAVAILABLE" in fetch_res["message"]
    assert fetch_res["symbol"] == "XYZNONEXISTENT999"


def test_on_demand_cached_reuse(on_demand_service):
    # INFY is already in Parquet, should load without re-fetching
    res = on_demand_service.get_or_fetch("INFY", exchange=Exchange.NSE, force_refresh=False)
    assert res["status"] == "CACHED_AVAILABLE"
    assert res["source"] == "LOCAL_PARQUET"
    assert res["bars_count"] > 2000
    assert res["df"] is not None


def test_watchlist_management_dynamic(watchlist_manager):
    assert len(watchlist_manager.get_watchlist()) > 0
    
    # Add newly discovered stock
    watchlist_manager.add_symbol("HAL", exchange=Exchange.NSE, description="Hindustan Aeronautics")
    wl = watchlist_manager.get_watchlist()
    assert any(item.symbol == "HAL" and item.exchange == Exchange.NSE for item in wl)

    # Remove stock
    watchlist_manager.remove_symbol("HAL", exchange=Exchange.NSE)
    wl_after = watchlist_manager.get_watchlist()
    assert not any(item.symbol == "HAL" for item in wl_after)
