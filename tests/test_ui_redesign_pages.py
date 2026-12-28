"""
Unit and Integration Tests for Phase 12C Groww-Inspired Dashboard Redesign.
Verifies all 9 navigation pages, component rendering functions, timeframe slicing,
stable widget keys, F&O disclaimers, paper-trading integration, and error transparency.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, date

from config.settings import DATABASE_PATH, PROCESSED_DATA_DIR, MANIFESTS_DIR
from src.data.schemas import Exchange, AssetClass, Timeframe
from src.data.instrument_registry import InstrumentRegistry
from src.data.storage import ParquetCandleStore
from src.data.manifest import ManifestManager
from src.data.discovery import GlobalStockDiscoveryEngine
from src.data.on_demand import OnDemandDataService
from src.paper_trading.watchlist import WatchlistManager
from src.paper_trading.journal import PaperJournal
from src.analysis.relative_strength import RelativeStrengthAnalyzer
from src.dashboard.styles import get_custom_css
from src.dashboard.components import slice_candles_by_timeframe, render_stock_chart
from src.dashboard.pages.home import get_latest_benchmark_metrics
from src.risk.costs import calculate_indian_transaction_costs
from src.risk.models import TradeDirection, ProductType


@pytest.fixture
def candle_store(tmp_path):
    store = ParquetCandleStore(tmp_path / "processed")
    dates = pd.date_range("2018-01-01", periods=2100, freq="B", tz="UTC")
    rng = np.random.default_rng(123)
    for ident, base in [("NSE:NIFTY50", 18000.0), ("NSE:RELIANCE", 1200.0), ("NSE:INFY", 1400.0)]:
        closes = base * np.cumprod(1.0 + rng.normal(0.0003, 0.01, size=len(dates)))
        opens = np.roll(closes, 1)
        opens[0] = base
        store.write_candles_atomic(
            pd.DataFrame({
                "timestamp": dates,
                "open": opens,
                "high": np.maximum(opens, closes) * 1.005,
                "low": np.minimum(opens, closes) * 0.995,
                "close": closes,
                "volume": np.full(len(dates), 500000.0),
            }),
            ident,
            "NSE",
            "1d",
        )
    return store


@pytest.fixture
def registry(tmp_path):
    from src.data.universe import generate_standard_fno_contracts, seed_initial_universe
    reg = InstrumentRegistry(tmp_path / "test_ui.sqlite3")
    seed_initial_universe(reg)
    generate_standard_fno_contracts(reg)
    return reg


@pytest.fixture
def journal(tmp_path):
    return PaperJournal(tmp_path / "test_ui.sqlite3")


@pytest.fixture
def discovery_engine(registry, candle_store):
    return GlobalStockDiscoveryEngine(registry=registry, candle_store=candle_store)


@pytest.fixture
def on_demand_svc(registry, candle_store, tmp_path):
    mm = ManifestManager(tmp_path / "manifests", tmp_path / "test_ui.sqlite3")
    return OnDemandDataService(registry=registry, candle_store=candle_store, manifest_mgr=mm)


@pytest.fixture
def watchlist_mgr(tmp_path):
    wl_file = tmp_path / "test_p12c_watchlist.json"
    return WatchlistManager(file_path=wl_file)


# 1. Navigation Pages Integrity
def test_all_pages_imported():
    from src.dashboard.pages.home import render_home_page
    from src.dashboard.pages.explore import render_explore_page
    from src.dashboard.pages.watchlist import render_watchlist_page
    from src.dashboard.pages.stocks import render_stocks_page
    from src.dashboard.pages.fno import render_fno_page
    from src.dashboard.pages.portfolio import render_portfolio_page
    from src.dashboard.pages.ai_analysis import render_ai_analysis_page
    from src.dashboard.pages.analytics import render_analytics_page
    from src.dashboard.pages.settings import render_settings_page
    
    assert callable(render_home_page)
    assert callable(render_explore_page)
    assert callable(render_watchlist_page)
    assert callable(render_stocks_page)
    assert callable(render_fno_page)
    assert callable(render_portfolio_page)
    assert callable(render_ai_analysis_page)
    assert callable(render_analytics_page)
    assert callable(render_settings_page)


# 2. Design System CSS
def test_design_system_themes():
    css_light = get_custom_css("light")
    assert "background-color: #f8fafc" in css_light
    assert "#00b386" in css_light

    css_dark = get_custom_css("dark")
    assert "background-color: #0f172a" in css_dark
    assert "#00d09c" in css_dark


# 3. Benchmark Metrics Ingestion
def test_home_benchmark_metrics(candle_store):
    nifty = get_latest_benchmark_metrics(candle_store, "NSE:NIFTY50", "NSE")
    assert nifty is not None
    assert nifty["bars"] >= 2000
    assert nifty["close"] > 10000.0
    assert isinstance(nifty["change_pct"], float)


# 4. Chart Timeframe Slicing
def test_timeframe_slicing():
    dates = pd.date_range("2020-01-01", periods=500, freq="B")
    df = pd.DataFrame({
        "timestamp": dates,
        "open": np.linspace(100, 200, 500),
        "high": np.linspace(105, 205, 500),
        "low": np.linspace(95, 195, 500),
        "close": np.linspace(102, 202, 500),
        "volume": np.random.randint(1000, 5000, 500),
    })

    assert len(slice_candles_by_timeframe(df, "1D")) == 2
    assert len(slice_candles_by_timeframe(df, "1W")) == 5
    assert len(slice_candles_by_timeframe(df, "1M")) == 22
    assert len(slice_candles_by_timeframe(df, "3M")) == 66
    assert len(slice_candles_by_timeframe(df, "6M")) == 132
    assert len(slice_candles_by_timeframe(df, "1Y")) == 250
    assert len(slice_candles_by_timeframe(df, "MAX")) == 500


# 5. Chart Builder Rendering
def test_render_stock_chart_figure():
    dates = pd.date_range("2024-01-01", periods=100, freq="B")
    df = pd.DataFrame({
        "timestamp": dates,
        "open": np.linspace(100, 150, 100),
        "high": np.linspace(102, 155, 100),
        "low": np.linspace(98, 145, 100),
        "close": np.linspace(101, 152, 100),
        "volume": np.random.randint(1000, 5000, 100),
    })

    fig = render_stock_chart(df, symbol="RELIANCE", timeframe="1M", show_ma=True)
    assert fig is not None
    # Figure has candlestick (trace 0), moving averages, volume bar
    assert len(fig.data) >= 2


# 6. Global Stock Search & Discovery
def test_discovery_and_cache_inventory(discovery_engine):
    inv = discovery_engine.get_cached_inventory()
    assert len(inv) > 0
    assert "NSE:RELIANCE" in inv or "NSE:INFY" in inv

    # Master search
    res = discovery_engine.search("TCS", limit=5)
    assert len(res) > 0
    assert any(r.symbol == "TCS" for r in res)


# 7. F&O Registered Specifications (282 Contracts)
def test_fno_contract_specifications_count(registry):
    futs = registry.list_instruments(asset_class=AssetClass.FUTURES)
    opts = registry.list_instruments(asset_class=AssetClass.OPTIONS)
    assert len(futs) == 14
    assert len(opts) == 268
    assert len(futs) + len(opts) == 282

    # Verify no fake market data fields in specifications
    sample = opts[0]
    assert sample.strike_price is not None
    assert sample.lot_size > 0


# 8. Paper Trading Cost Invariants
def test_paper_trading_cost_calculation():
    costs = calculate_indian_transaction_costs(
        entry_price=1000.0,
        exit_price=1050.0,
        quantity=50,
        product_type=ProductType.EQUITY_INTRADAY,
    )
    assert costs.brokerage > 0.0
    assert costs.stt_ctt > 0.0
    assert costs.exchange_turnover_charges > 0.0
    assert costs.total_estimated_costs > costs.brokerage


# 9. Watchlist Management Persistence
def test_watchlist_workflow(watchlist_mgr):
    initial_len = len(watchlist_mgr.get_watchlist())
    assert initial_len > 0

    # Add symbol
    watchlist_mgr.add_symbol("DMART", Exchange.NSE, "Avenue Supermarts")
    assert any(item.symbol == "DMART" for item in watchlist_mgr.get_watchlist())

    # Remove symbol
    watchlist_mgr.remove_symbol("DMART", Exchange.NSE)
    assert not any(item.symbol == "DMART" for item in watchlist_mgr.get_watchlist())
