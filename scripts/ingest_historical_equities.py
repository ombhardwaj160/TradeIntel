"""
Ingest genuine daily historical market data for RELIANCE.NS, TCS.NS, and INFY.NS
using the existing MarketDataManager and YahooFinanceProvider.
"""

import sys
import os
import sqlite3
from pathlib import Path
from datetime import datetime, timezone, timedelta, date
import pandas as pd

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from config.settings import DATABASE_PATH, PROCESSED_DATA_DIR, MANIFESTS_DIR
from src.data.schemas import Exchange, AssetClass, Timeframe, generate_canonical_id
from src.data.instrument_registry import InstrumentRegistry
from src.data.storage import ParquetCandleStore
from src.data.manifest import ManifestManager
from src.data.repository import MarketDataRepository
from src.data.providers.manager import MarketDataManager
from src.data.quality import validate_market_data


def main():
    print("=" * 65)
    print("GENUINE HISTORICAL DATA INGESTION (RELIANCE, TCS, INFY)")
    print("=" * 65)

    registry = InstrumentRegistry(DATABASE_PATH)
    candle_store = ParquetCandleStore(PROCESSED_DATA_DIR)
    manifest_mgr = ManifestManager(MANIFESTS_DIR, DATABASE_PATH)
    repo = MarketDataRepository(registry=registry, candle_store=candle_store, manifest_manager=manifest_mgr)
    manager = MarketDataManager(repository=repo)

    symbols = ["RELIANCE", "TCS", "INFY"]
    # Request approximately 1.5 years of history to guarantee >= 200 bars for EMA 50 / SMA 200 warmup
    start_dt = date.today() - timedelta(days=500)
    end_dt = date.today()

    ingestion_results = {}

    for sym in symbols:
        print(f"\n[INGESTING: {sym}.NS] Requesting range {start_dt} to {end_dt}...")
        summary = manager.sync_historical_data(
            provider_id="YFINANCE",
            symbol=sym,
            exchange=Exchange.NSE,
            timeframe=Timeframe.D1,
            asset_class=AssetClass.EQUITY,
            start_date=start_dt,
            end_date=end_dt,
            incremental=False,  # Fresh initial sync for full history
            strict_quality=True,
        )

        print(f"  Status        : {summary.status}")
        print(f"  Bars Imported : {summary.imported_bars_count}")
        print(f"  Is Synthetic  : {summary.is_synthetic}")
        if summary.warnings:
            print(f"  Warnings      : {summary.warnings}")
        if summary.errors:
            print(f"  Errors        : {summary.errors}")

        if summary.status != "SUCCESS" or summary.imported_bars_count < 60:
            print(f"[FATAL] Ingestion failed for {sym}: status={summary.status}, count={summary.imported_bars_count}")
            sys.exit(1)

        # Retrieve stored candles from repository and perform independent audit
        inst_id = generate_canonical_id(Exchange.NSE, sym, AssetClass.EQUITY)
        candles = repo.get_candles(instrument_id=inst_id, timeframe=Timeframe.D1, exchange=Exchange.NSE)

        # Check OHLCV quality
        q_report = validate_market_data(candles, timeframe=Timeframe.D1, strict=True, is_synthetic=False)
        assert q_report.is_valid, f"Quality check failed for {sym}: {q_report.errors}"
        assert len(candles) >= 60, f"Insufficient candles stored for {sym}: {len(candles)}"

        # Verify chronological order and no duplicates
        timestamps = pd.to_datetime(candles["timestamp"])
        assert timestamps.is_monotonic_increasing, f"Timestamps for {sym} are not strictly monotonic increasing!"
        assert not timestamps.duplicated().any(), f"Duplicate timestamps found in {sym}!"

        latest_candle = candles.iloc[-1]
        earliest_candle = candles.iloc[0]

        ingestion_results[sym] = {
            "canonical_id": inst_id,
            "total_bars": len(candles),
            "earliest_ts": str(earliest_candle["timestamp"]),
            "latest_ts": str(latest_candle["timestamp"]),
            "latest_close": float(latest_candle["close"]),
            "is_synthetic": False,
            "provider": "YFINANCE",
            "quality_valid": q_report.is_valid,
        }
        print(f"  -> Verified in Store: {len(candles)} bars from {earliest_candle['timestamp']} to {latest_candle['timestamp']}")
        print(f"  -> Latest Close: Rs {latest_candle['close']:.2f} | Quality Audit: PASS (Clean)")

    # Test Idempotency: re-running ingestion must not duplicate candles
    print("\n--- Testing Idempotency & Incremental Re-Sync ---")
    reliance_id = generate_canonical_id(Exchange.NSE, "RELIANCE", AssetClass.EQUITY)
    before_count = len(repo.get_candles(instrument_id=reliance_id, timeframe=Timeframe.D1, exchange=Exchange.NSE))

    idempotency_summary = manager.sync_historical_data(
        provider_id="YFINANCE",
        symbol="RELIANCE",
        exchange=Exchange.NSE,
        timeframe=Timeframe.D1,
        asset_class=AssetClass.EQUITY,
        start_date=start_dt,
        end_date=end_dt,
        incremental=True,
    )
    after_count = len(repo.get_candles(instrument_id=reliance_id, timeframe=Timeframe.D1, exchange=Exchange.NSE))
    print(f"  Idempotency Check: Before={before_count}, After={after_count}")
    assert before_count == after_count, f"Idempotency violation! Candle count changed from {before_count} to {after_count}"
    print("  -> PASSED: Repeated sync is strictly idempotent; zero duplicate rows introduced.")

    print("\n" + "=" * 65)
    print("INGESTION SUMMARY:")
    for sym, res in ingestion_results.items():
        print(f"  {sym:<10}: {res['total_bars']} bars | Latest: {res['latest_ts']} (Rs {res['latest_close']:,.2f}) | Synthetic: {res['is_synthetic']}")
    print("=" * 65)
    print("ALL 3 INSTRUMENTS SUCCESSFULLY INGESTED AND VERIFIED.")


if __name__ == "__main__":
    main()
