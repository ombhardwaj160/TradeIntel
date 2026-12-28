"""
Unit and Integration tests for Phase 12A Market Data Foundation & Universe Expansion.
Covers instrument uniqueness, sector mapping, genuine benchmarks, relative strength,
F&O derivative specifications, data quality gating, and database migration safety.
"""

import pytest
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path
import pandas as pd
import numpy as np

from config.settings import DATABASE_PATH, PROCESSED_DATA_DIR
from src.data.schemas import Exchange, AssetClass, Timeframe, OptionType, InstrumentMetadata
from src.data.instrument_registry import InstrumentRegistry
from src.data.storage import ParquetCandleStore
from src.data.quality import validate_market_data
from src.data.universe import (
    EQUITY_UNIVERSE_50,
    BENCHMARK_INDICES,
    SECTOR_INDICES,
    seed_initial_universe,
    generate_standard_fno_contracts,
)
from src.analysis.relative_strength import RelativeStrengthAnalyzer


@pytest.fixture
def test_registry(tmp_path):
    db_file = tmp_path / "test_universe.sqlite3"
    reg = InstrumentRegistry(db_file)
    return reg


def test_instrument_uniqueness(test_registry):
    counts = seed_initial_universe(test_registry)
    assert counts["equities"] == 50
    assert counts["benchmarks"] == 4
    assert counts["sectors"] == 8

    universe = test_registry.list_universe()
    assert len(universe) == 62

    # Verify no duplicate symbols
    symbols = [inst.symbol for inst in universe]
    assert len(symbols) == len(set(symbols)), "Duplicate symbols found in universe"

    # Verify no duplicate canonical IDs
    ids = [inst.instrument_id for inst in universe]
    assert len(ids) == len(set(ids)), "Duplicate canonical instrument IDs found"


def test_sector_mapping_integrity(test_registry):
    seed_initial_universe(test_registry)
    sectors = test_registry.list_sectors()
    assert len(sectors) >= 10, f"Expected at least 10 sectors, got {len(sectors)}"

    # Check each equity has a non-empty sector and industry
    for eq in EQUITY_UNIVERSE_50:
        inst = test_registry.get_instrument(f"NSE:{eq['symbol']}")
        assert inst is not None
        assert inst.sector is not None and len(inst.sector) > 0
        assert inst.industry is not None and len(inst.industry) > 0
        assert inst.is_fno is True
        assert inst.series == "EQ"


def test_database_migration_safety(tmp_path):
    db_file = tmp_path / "legacy.sqlite3"
    # Create legacy table without sector/industry/is_fno
    with sqlite3.connect(db_file) as conn:
        conn.execute("""
            CREATE TABLE instruments (
                instrument_id TEXT PRIMARY KEY,
                exchange TEXT NOT NULL,
                symbol TEXT NOT NULL,
                name TEXT,
                asset_class TEXT NOT NULL,
                underlying TEXT,
                lot_size INTEGER NOT NULL DEFAULT 1,
                tick_size REAL NOT NULL DEFAULT 0.05,
                expiry_date TEXT,
                strike_price REAL,
                option_type TEXT,
                is_active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            INSERT INTO instruments (instrument_id, exchange, symbol, asset_class, created_at, updated_at)
            VALUES ('NSE:LEGACY', 'NSE', 'LEGACY', 'EQUITY', '2026-01-01', '2026-01-01')
        """)
        conn.commit()

    # Instantiate registry on legacy db -> triggers migration
    reg = InstrumentRegistry(db_file)
    legacy_inst = reg.get_instrument("NSE:LEGACY")
    assert legacy_inst is not None
    assert legacy_inst.symbol == "LEGACY"
    assert legacy_inst.sector is None
    assert legacy_inst.is_fno is False
    assert legacy_inst.series == "EQ"


def test_fno_derivative_registry_contracts(test_registry):
    seed_initial_universe(test_registry)
    fno_count = generate_standard_fno_contracts(test_registry)
    assert fno_count > 100

    # Query a specific future
    fut = test_registry.get_instrument("NSE:NIFTY50:FUT:2026-11-26")
    assert fut is not None
    assert fut.asset_class == AssetClass.FUTURES
    assert fut.lot_size == 25
    assert fut.underlying == "NIFTY50"

    # Query a specific option strike
    opt = test_registry.get_instrument("NSE:RELIANCE:OPT:2026-11-26:2750.0:CE")
    assert opt is not None
    assert opt.asset_class == AssetClass.OPTIONS
    assert opt.strike_price == 2750.0
    assert opt.option_type == OptionType.CALL
    assert opt.lot_size == 250


def _has_full_local_benchmark_archive() -> bool:
    p = PROCESSED_DATA_DIR / "NSE" / "1d" / "NSE_NIFTY50.parquet"
    if not p.exists():
        return False
    df = ParquetCandleStore(PROCESSED_DATA_DIR).load_candles("NSE:NIFTY50", "1d", "NSE")
    return df is not None and len(df) >= 2000


@pytest.mark.skipif(
    not _has_full_local_benchmark_archive(),
    reason="Full local downloaded NSE benchmark archive (>=2000 bars) not present in clean checkout",
)
def test_genuine_benchmark_data_integrity():
    store = ParquetCandleStore(PROCESSED_DATA_DIR)
    benchmarks = ["NSE:NIFTY50", "NSE:BANKNIFTY", "NSE:NIFTYNEXT50", "NSE:INDIAVIX"]

    for b in benchmarks:
        df = store.load_candles(b, "1d", "NSE")
        assert df is not None, f"Benchmark {b} data not found"
        assert len(df) >= 2000, f"Expected >= 2000 bars for {b}, got {len(df)}"

        # Check strictly monotonic timestamps
        ts = pd.to_datetime(df["timestamp"])
        assert ts.is_monotonic_increasing, f"Timestamps not monotonic for {b}"

        # Quality check
        qr = validate_market_data(df, strict=True)
        assert qr.is_valid, f"Quality validation failed for {b}: {qr.errors}"


def test_relative_strength_calculations(test_registry, tmp_path):
    store = ParquetCandleStore(tmp_path / "processed")
    dates = pd.date_range("2025-01-01", periods=100, freq="B", tz="UTC")
    rng = np.random.default_rng(7)
    for ident, base in [("NSE:NIFTY50", 22000.0), ("NSE:NIFTYIT", 35000.0), ("NSE:INFY", 1500.0)]:
        closes = base * np.cumprod(1.0 + rng.normal(0.0005, 0.01, size=100))
        df = pd.DataFrame({
            "timestamp": dates,
            "open": closes * 0.998,
            "high": closes * 1.006,
            "low": closes * 0.994,
            "close": closes,
            "volume": np.full(100, 500000.0),
        })
        store.write_candles_atomic(df, ident, "NSE", "1d")

    seed_initial_universe(test_registry)
    registry = test_registry
    analyzer = RelativeStrengthAnalyzer(store, registry)

    rs = analyzer.compute_relative_strength("INFY", windows=[20, 50])
    assert rs["symbol"] == "INFY"
    assert rs["sector"] == "Information Technology"
    assert "20d" in rs["benchmark_rs"]
    assert "alpha_spread_pct" in rs["benchmark_rs"]["20d"]
    assert "20d" in rs["sector_rs"]
    assert rs["volatility"]["stock_ann_vol_20d_pct"] > 0
    assert rs["volatility"]["nifty_ann_vol_20d_pct"] > 0


@pytest.mark.skipif(
    not Path("data/corporate_actions").exists()
    or len(list(Path("data/corporate_actions").glob("*_actions.json"))) < 45,
    reason="Local corporate actions directory (>=45 files) not bundled in clean open-source checkout",
)
def test_corporate_actions_files_exist():
    corp_dir = Path("data/corporate_actions")
    assert corp_dir.exists()
    actions_files = list(corp_dir.glob("*_actions.json"))
    assert len(actions_files) >= 45, f"Expected corporate action records for >= 45 stocks, got {len(actions_files)}"
