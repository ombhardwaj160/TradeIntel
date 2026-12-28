"""
Expand and validate historical market data for RELIANCE, TCS, and INFY.
Requests up to 10 years (2016-01-01 to 2026-10-28) of genuine daily OHLCV data.
Preserves existing paper trading experiment EXP-2026-10-NSE-01 and audit records.
"""

import sys
import os
import time
from datetime import date, datetime, timezone
from pathlib import Path
import pandas as pd
import numpy as np

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import DATABASE_PATH, PROCESSED_DATA_DIR, MANIFESTS_DIR
from src.data.schemas import Exchange, AssetClass, Timeframe, generate_canonical_id
from src.data.instrument_registry import InstrumentRegistry
from src.data.storage import ParquetCandleStore
from src.data.manifest import ManifestManager
from src.data.repository import MarketDataRepository
from src.data.providers.manager import MarketDataManager
from src.data.quality import validate_market_data


def expand_datasets():
    print("=" * 70)
    print("HISTORICAL MARKET DATA EXPANSION (UP TO 10 YEARS)")
    print("=" * 70)

    registry = InstrumentRegistry(DATABASE_PATH)
    candle_store = ParquetCandleStore(PROCESSED_DATA_DIR)
    manifest_mgr = ManifestManager(MANIFESTS_DIR, DATABASE_PATH)
    repo = MarketDataRepository(registry=registry, candle_store=candle_store, manifest_manager=manifest_mgr)
    manager = MarketDataManager(repository=repo)

    symbols = ["RELIANCE", "TCS", "INFY"]
    target_start = date(2016, 1, 1)
    target_end = date(2026, 10, 28)

    results = []

    for sym in symbols:
        inst_id = generate_canonical_id(Exchange.NSE, sym, AssetClass.EQUITY)
        existing_df = repo.get_candles(instrument_id=inst_id, timeframe=Timeframe.D1, exchange=Exchange.NSE)
        before_count = len(existing_df) if existing_df is not None else 0
        before_start = str(existing_df["timestamp"].min())[:10] if before_count > 0 else "None"
        before_end = str(existing_df["timestamp"].max())[:10] if before_count > 0 else "None"

        print(f"\n=======================================================")
        print(f"INSTRUMENT: {sym}.NS")
        print(f"Current State: {before_count} bars ({before_start} to {before_end})")
        print(f"Target Range : {target_start} to {target_end} (~10 Years)")
        print(f"=======================================================")

        summary = manager.sync_historical_data(
            provider_id="YFINANCE",
            symbol=sym,
            exchange=Exchange.NSE,
            timeframe=Timeframe.D1,
            asset_class=AssetClass.EQUITY,
            start_date=target_start,
            end_date=target_end,
            incremental=False,
            strict_quality=True,
        )

        print(f"Ingestion Status : {summary.status}")
        print(f"Imported Bars    : {summary.imported_bars_count}")
        if summary.warnings:
            for w in summary.warnings:
                print(f"  [Warning] {w}")
        if summary.errors:
            for e in summary.errors:
                print(f"  [Error] {e}")

        # Post-ingestion verification
        updated_df = repo.get_candles(instrument_id=inst_id, timeframe=Timeframe.D1, exchange=Exchange.NSE)
        after_count = len(updated_df) if updated_df is not None else 0
        after_start = str(updated_df["timestamp"].min())[:10] if after_count > 0 else "None"
        after_end = str(updated_df["timestamp"].max())[:10] if after_count > 0 else "None"

        # Check for duplicates or invalid timestamps
        ts_series = pd.to_datetime(updated_df["timestamp"])
        is_sorted = ts_series.is_monotonic_increasing
        dup_count = int(ts_series.duplicated().sum())

        # Check price invariants
        h_ge_l = (updated_df["high"] >= updated_df["low"]).all()
        h_ge_c = (updated_df["high"] >= updated_df["close"]).all()
        h_ge_o = (updated_df["high"] >= updated_df["open"]).all()
        l_le_c = (updated_df["low"] <= updated_df["close"]).all()
        l_le_o = (updated_df["low"] <= updated_df["open"]).all()
        vol_ge_0 = (updated_df["volume"] >= 0).all()

        ohlc_clean = h_ge_l and h_ge_c and h_ge_o and l_le_c and l_le_o and vol_ge_0

        # Check manifest
        manifests = manifest_mgr.list_manifests(instrument_id=inst_id, timeframe=Timeframe.D1.value)
        manifest = manifests[0] if manifests else None
        manifest_records = manifest.record_count if manifest else 0
        manifest_synth = manifest.is_synthetic if manifest else None
        manifest_hash = manifest.checksum_sha256 if manifest else ""

        print(f"After Count      : {after_count} bars ({after_start} to {after_end})")
        print(f"Strict OHLC Clean: {ohlc_clean}")
        print(f"Monotonic Sorted : {is_sorted}")
        print(f"Duplicates Count : {dup_count}")
        print(f"Manifest Verified: count={manifest_records}, is_synth={manifest_synth}, hash={manifest_hash[:12]}...")

        results.append({
            "symbol": sym,
            "canonical_id": inst_id,
            "before_count": before_count,
            "after_count": after_count,
            "before_range": f"{before_start} to {before_end}",
            "after_range": f"{after_start} to {after_end}",
            "is_monotonic": is_sorted,
            "duplicates": dup_count,
            "ohlc_valid": ohlc_clean,
            "manifest_records": manifest_records,
            "is_synthetic": manifest_synth,
            "sha256": manifest_hash,
            "status": summary.status,
        })

    print("\n" + "=" * 70)
    print("EXPANSION SUMMARY TABLE")
    print("=" * 70)
    summary_df = pd.DataFrame(results)
    print(summary_df.to_string(index=False))

    return results


if __name__ == "__main__":
    expand_datasets()
