"""
On-Demand Data Fetching and Incremental Refresh Service.
Handles on-the-fly resolution, validation, corporate action tracking, and local Parquet storage
for newly discovered Indian equities, ETFs, and indices.
"""

from typing import Dict, Any, Optional
from datetime import date, datetime, timezone
from pathlib import Path
import json
import yfinance as yf
import pandas as pd

from config.settings import DATA_DIR, DATABASE_PATH, PROCESSED_DATA_DIR, MANIFESTS_DIR
from src.data.schemas import Exchange, AssetClass, Timeframe, generate_canonical_id, InstrumentMetadata
from src.data.instrument_registry import InstrumentRegistry
from src.data.storage import ParquetCandleStore
from src.data.manifest import ManifestManager
from src.data.repository import MarketDataRepository
from src.data.providers.manager import MarketDataManager
from src.data.quality import validate_market_data

CORP_ACTIONS_DIR = DATA_DIR / "corporate_actions"


class OnDemandDataService:
    """
    On-demand ingestion engine that resolves, downloads, validates, and caches
    historical market data when a user inspects a previously unregistered stock.
    """

    def __init__(
        self,
        registry: Optional[InstrumentRegistry] = None,
        candle_store: Optional[ParquetCandleStore] = None,
        manifest_mgr: Optional[ManifestManager] = None,
    ):
        self.registry = registry or InstrumentRegistry(DATABASE_PATH)
        self.candle_store = candle_store or ParquetCandleStore(PROCESSED_DATA_DIR)
        self.manifest_mgr = manifest_mgr or ManifestManager(MANIFESTS_DIR, DATABASE_PATH)
        self.repo = MarketDataRepository(
            registry=self.registry,
            candle_store=self.candle_store,
            manifest_manager=self.manifest_mgr,
        )
        self.manager = MarketDataManager(repository=self.repo)

    def get_or_fetch(
        self,
        symbol: str,
        exchange: Exchange = Exchange.NSE,
        asset_class: AssetClass = AssetClass.EQUITY,
        start_date: date = date(2016, 1, 1),
        end_date: Optional[date] = None,
        force_refresh: bool = False,
        sector: Optional[str] = None,
        industry: Optional[str] = None,
        name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Retrieves cached data if available, or fetches from provider on-demand.
        Guarantees transparency: reports DATA UNAVAILABLE if symbol is not found.
        """
        clean_sym = symbol.strip().upper()
        inst_id = generate_canonical_id(exchange, clean_sym, asset_class)

        # 1. Check existing local cache
        existing_df = self.repo.get_candles(inst_id, Timeframe.D1, exchange)
        has_local_data = existing_df is not None and not existing_df.empty

        if has_local_data and not force_refresh:
            meta = self.registry.get_instrument(inst_id)
            return {
                "status": "CACHED_AVAILABLE",
                "symbol": clean_sym,
                "exchange": exchange.value,
                "asset_class": asset_class.value,
                "instrument_id": inst_id,
                "bars_count": len(existing_df),
                "start_date": str(existing_df["timestamp"].min())[:10],
                "latest_date": str(existing_df["timestamp"].max())[:10],
                "is_synthetic": False,
                "source": "LOCAL_PARQUET",
                "message": f"Loaded {len(existing_df)} cached bars from local storage.",
                "df": existing_df,
                "metadata": meta,
            }

        # 2. On-Demand Fetch from Provider
        is_incremental = (has_local_data and force_refresh
                          and existing_df.iloc[0]["timestamp"].date() <= start_date
                          and existing_df.iloc[-1]["timestamp"].date() <= (end_date or date.today()))
        summary = self.manager.sync_historical_data(
            provider_id="YFINANCE",
            symbol=clean_sym,
            exchange=exchange,
            timeframe=Timeframe.D1,
            asset_class=asset_class,
            start_date=None if is_incremental else start_date,
            end_date=end_date or date.today(),
            incremental=is_incremental,
            strict_quality=True,
        )

        # Repair a missing completed NSE session from the official exchange report.
        from src.operations.calendar import NSEMarketCalendar
        target = end_date or date.today()
        settled, _ = NSEMarketCalendar.is_session_settled_for_date(target)
        if exchange == Exchange.NSE and asset_class == AssetClass.EQUITY and settled:
            current = self.repo.get_candles(inst_id, Timeframe.D1, exchange)
            present = not current.empty and (current["timestamp"].dt.date == target).any()
            if not present:
                try:
                    from src.data.providers.nse_eod import fetch_nse_eod_candle
                    candle = fetch_nse_eod_candle(clean_sym, target)
                    self.repo.import_dataframe(
                        df=candle, symbol=clean_sym, exchange=exchange, timeframe=Timeframe.D1,
                        asset_class=asset_class, source_provider="NSE_EOD", is_synthetic=False,
                        allow_correction=True,
                    )
                    return self.get_or_fetch(clean_sym, exchange=exchange, asset_class=asset_class)
                except (ValueError, OSError, ConnectionError):
                    pass

        if summary.status == "UP_TO_DATE" and has_local_data:
            return self.get_or_fetch(clean_sym, exchange=exchange, asset_class=asset_class)
        if summary.status == "FAILED" or summary.imported_bars_count == 0:
            return {
                "status": "DATA_UNAVAILABLE",
                "symbol": clean_sym,
                "exchange": exchange.value,
                "asset_class": asset_class.value,
                "instrument_id": inst_id,
                "bars_count": 0,
                "errors": summary.errors or ["Provider returned 0 bars for requested symbol."],
                "warnings": summary.warnings,
                "message": f"DATA UNAVAILABLE: Symbol '{clean_sym}' could not be fetched from {exchange.value}.",
                "df": None,
                "metadata": None,
            }

        # 3. Retrieve corporate actions & company info where available
        ticker_str = f"{clean_sym}.NS" if exchange == Exchange.NSE else f"{clean_sym}.BO"
        company_name = name or clean_sym
        resolved_sector = sector
        resolved_industry = industry

        try:
            t = yf.Ticker(ticker_str)
            splits = t.splits
            divs = t.dividends
            info = t.info or {}

            if not resolved_sector:
                resolved_sector = info.get("sector", "General")
            if not resolved_industry:
                resolved_industry = info.get("industry", "General")
            if not name:
                company_name = info.get("shortName") or info.get("longName") or clean_sym

            CORP_ACTIONS_DIR.mkdir(parents=True, exist_ok=True)
            corp_file = CORP_ACTIONS_DIR / f"{clean_sym}_actions.json"
            actions_data = {
                "symbol": clean_sym,
                "exchange": exchange.value,
                "retrieved_at": datetime.now(timezone.utc).isoformat(),
                "splits_count": len(splits) if splits is not None else 0,
                "dividends_count": len(divs) if divs is not None else 0,
                "splits": {str(k)[:10]: float(v) for k, v in splits.items()} if splits is not None else {},
                "recent_dividends": {str(k)[:10]: float(v) for k, v in divs.tail(10).items()} if divs is not None else {},
            }
            with open(corp_file, "w", encoding="utf-8") as f:
                json.dump(actions_data, f, indent=2)
        except Exception:
            pass

        # 4. Register newly discovered instrument into SQLite
        new_meta = InstrumentMetadata(
            symbol=clean_sym,
            name=company_name,
            exchange=exchange,
            asset_class=asset_class,
            sector=resolved_sector,
            industry=resolved_industry,
            lot_size=1,
            tick_size=0.05,
            series="EQ" if asset_class == AssetClass.EQUITY else "INDEX",
            is_active=True,
        )
        if self.registry.get_instrument(inst_id) is None:
            self.registry.register_instrument(new_meta)

        # Reload newly written candles
        updated_df = self.repo.get_candles(inst_id, Timeframe.D1, exchange)

        return {
            "status": "FETCH_SUCCESS",
            "symbol": clean_sym,
            "exchange": exchange.value,
            "asset_class": asset_class.value,
            "instrument_id": inst_id,
            "bars_count": len(updated_df) if updated_df is not None else summary.imported_bars_count,
            "start_date": str(updated_df["timestamp"].min())[:10] if updated_df is not None else str(start_date),
            "latest_date": str(updated_df["timestamp"].max())[:10] if updated_df is not None else str(date.today()),
            "is_synthetic": False,
            "source": "PROVIDER_FETCH",
            "message": f"Successfully ingested {summary.imported_bars_count} historical candles for {clean_sym}.",
            "df": updated_df,
            "metadata": new_meta,
        }
