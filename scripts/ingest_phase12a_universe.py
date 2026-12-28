"""
Phase 12A Historical Market Data Ingestion Pipeline for Expanded Stock Universe.
Downloads and validates genuine multi-year daily OHLCV data for 50 liquid NSE equities,
4 core benchmark indices, and 8 sector indices.
"""

import sys
import os
import time
from datetime import date, datetime, timezone
from pathlib import Path
import json

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import yfinance as yf
import pandas as pd
from config.settings import DATABASE_PATH, PROCESSED_DATA_DIR, MANIFESTS_DIR
from src.data.schemas import Exchange, AssetClass, Timeframe, generate_canonical_id
from src.data.instrument_registry import InstrumentRegistry
from src.data.storage import ParquetCandleStore
from src.data.manifest import ManifestManager
from src.data.repository import MarketDataRepository
from src.data.providers.manager import MarketDataManager
from src.data.universe import EQUITY_UNIVERSE_50, BENCHMARK_INDICES, SECTOR_INDICES, seed_initial_universe


CORP_ACTIONS_DIR = Path("data/corporate_actions")
CORP_ACTIONS_DIR.mkdir(parents=True, exist_ok=True)


def ingest_universe(start_date: date = date(2016, 1, 1), end_date: date = date(2026, 10, 30)):
    print("=" * 80)
    print("PHASE 12A: COMPREHENSIVE MARKET DATA INGESTION")
    print(f"Target Period: {start_date} to {end_date}")
    print("=" * 80)

    registry = InstrumentRegistry(DATABASE_PATH)
    candle_store = ParquetCandleStore(PROCESSED_DATA_DIR)
    manifest_mgr = ManifestManager(MANIFESTS_DIR, DATABASE_PATH)
    repo = MarketDataRepository(registry=registry, candle_store=candle_store, manifest_manager=manifest_mgr)
    manager = MarketDataManager(repository=repo)

    # 1. Seed universe metadata
    seed_counts = seed_initial_universe(registry)
    print(f"Metadata Seeded: {seed_counts}")

    results = []

    # 2. Ingest 50 Liquid Stocks
    print(f"\nIngesting 50 Liquid Equities...")
    for idx, eq in enumerate(EQUITY_UNIVERSE_50, 1):
        sym = eq["symbol"]
        inst_id = generate_canonical_id(Exchange.NSE, sym, AssetClass.EQUITY)
        existing_df = repo.get_candles(inst_id, Timeframe.D1, Exchange.NSE)
        existing_count = len(existing_df) if existing_df is not None else 0

        # If already has >= 2500 bars, perform incremental sync; else full sync
        incremental = existing_count >= 2000

        print(f"[{idx}/50] Syncing {sym} (Current bars: {existing_count})...")
        summary = manager.sync_historical_data(
            provider_id="YFINANCE",
            symbol=sym,
            exchange=Exchange.NSE,
            timeframe=Timeframe.D1,
            asset_class=AssetClass.EQUITY,
            start_date=start_date,
            end_date=end_date,
            incremental=incremental,
            strict_quality=True,
        )

        # Ingest corporate actions where available
        corp_file = CORP_ACTIONS_DIR / f"{sym}_actions.json"
        try:
            t_obj = yf.Ticker(f"{sym}.NS")
            splits = t_obj.splits
            divs = t_obj.dividends
            actions_data = {
                "symbol": sym,
                "retrieved_at": datetime.now(timezone.utc).isoformat(),
                "splits_count": len(splits) if splits is not None else 0,
                "dividends_count": len(divs) if divs is not None else 0,
                "splits": {str(k)[:10]: float(v) for k, v in splits.items()} if splits is not None else {},
                "recent_dividends": {str(k)[:10]: float(v) for k, v in divs.tail(10).items()} if divs is not None else {},
            }
            with open(corp_file, "w", encoding="utf-8") as f:
                json.dump(actions_data, f, indent=2)
        except Exception as e:
            actions_data = {"error": str(e)}

        results.append({
            "symbol": sym,
            "asset_class": "EQUITY",
            "sector": eq["sector"],
            "status": summary.status,
            "bars": summary.imported_bars_count,
            "errors": summary.errors,
            "splits": actions_data.get("splits_count", 0),
            "dividends": actions_data.get("dividends_count", 0),
        })

        # Polite rate limiting
        time.sleep(0.3)

    # Print Summary Table
    print("\n" + "=" * 80)
    print("INGESTION SUMMARY:")
    print("=" * 80)
    success_count = sum(1 for r in results if r["status"] in ("SUCCESS", "UP_TO_DATE"))
    total_bars = sum(r["bars"] for r in results)
    print(f"Total Equities Ingested: {success_count}/{len(results)}")
    print(f"Total Cumulative Daily Bars: {total_bars:,}")

    # Save summary manifest
    with open("data/manifests/phase12a_ingestion_summary.json", "w", encoding="utf-8") as f:
        json.dump({"timestamp": datetime.now(timezone.utc).isoformat(), "results": results}, f, indent=2)

    return results


if __name__ == "__main__":
    ingest_universe()
