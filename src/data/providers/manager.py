"""Market data manager service orchestrating downloads, quality gating, storage, and incremental updates."""

from typing import Optional, List, Dict, Any
from datetime import datetime, timezone, timedelta, date
import pandas as pd
from pydantic import BaseModel, Field, ConfigDict

from src.data.schemas import Timeframe, Exchange, AssetClass, generate_canonical_id
from src.data.quality import validate_market_data, DataQualityReport
from src.data.manifest import DatasetManifest
from src.data.repository import MarketDataRepository
from src.data.providers.base import (
    BaseMarketDataProvider,
    ProviderRegistry,
    FetchRequest,
    FetchResult,
    ProviderCapability,
)


class DataIngestionSummary(BaseModel):
    """Immutable audit report of an automatic ingestion operation."""
    model_config = ConfigDict(frozen=True)

    status: str  # "SUCCESS", "PARTIAL", "FAILED", "UP_TO_DATE"
    provider_id: str
    symbol: str
    exchange: str
    timeframe: str
    asset_class: str
    is_synthetic: bool
    imported_bars_count: int
    quality_report: Optional[DataQualityReport] = None
    manifest: Optional[DatasetManifest] = None
    warnings: List[str] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)
    execution_time_seconds: float = 0.0


class MarketDataManager:
    """Service providing end-to-end historical market data synchronization."""

    def __init__(self, repository: MarketDataRepository):
        self.repository = repository

    def list_available_providers(self) -> List[ProviderCapability]:
        """Return capabilities and terms of all registered market data providers."""
        return ProviderRegistry.list_capabilities()

    def sync_historical_data(
        self,
        provider_id: str,
        symbol: str,
        exchange: Exchange,
        timeframe: Timeframe,
        asset_class: AssetClass = AssetClass.EQUITY,
        start_date: Optional[date] = None,
        end_date: Optional[date] = None,
        incremental: bool = True,
        strict_quality: bool = True,
    ) -> DataIngestionSummary:
        """Fetch, validate, audit, and store historical market data."""
        start_t = datetime.now()
        warnings: List[str] = []
        errors: List[str] = []

        try:
            provider = ProviderRegistry.get(provider_id)
        except KeyError as e:
            return DataIngestionSummary(
                status="FAILED",
                provider_id=provider_id,
                symbol=symbol.upper(),
                exchange=exchange.value,
                timeframe=timeframe.value,
                asset_class=asset_class.value,
                is_synthetic=False,
                imported_bars_count=0,
                errors=[str(e)],
            )

        # 1. Determine date range for incremental update
        actual_start = start_date
        if incremental and not actual_start:
            # Check existing dataset
            inst_id = generate_canonical_id(exchange, symbol.upper(), asset_class)
            existing_df = self.repository.get_candles(
                instrument_id=inst_id,
                timeframe=timeframe,
                exchange=exchange,
            )
            if not existing_df.empty:
                last_ts = existing_df["timestamp"].max()
                # Resume from last timestamp date
                actual_start = last_ts.date()
                warnings.append(f"Incremental mode: Resuming fetch from {actual_start}.")

        request = FetchRequest(
            symbol=symbol.upper(),
            exchange=exchange,
            timeframe=timeframe,
            asset_class=asset_class,
            start_date=actual_start,
            end_date=end_date or date.today(),
        )

        # 2. Download from provider
        try:
            fetch_result = provider.fetch_ohlcv(request)
        except Exception as e:
            return DataIngestionSummary(
                status="FAILED",
                provider_id=provider_id,
                symbol=symbol.upper(),
                exchange=exchange.value,
                timeframe=timeframe.value,
                asset_class=asset_class.value,
                is_synthetic=False,
                imported_bars_count=0,
                errors=[f"Provider fetch failure: {e}"],
            )

        warnings.extend(fetch_result.warnings)

        if fetch_result.df.empty:
            return DataIngestionSummary(
                status="UP_TO_DATE" if incremental else "FAILED",
                provider_id=provider_id,
                symbol=symbol.upper(),
                exchange=exchange.value,
                timeframe=timeframe.value,
                asset_class=asset_class.value,
                is_synthetic=fetch_result.is_synthetic,
                imported_bars_count=0,
                warnings=warnings + ["No new bars returned by provider."],
            )

        # 3. Quality Control Gating
        quality_report = validate_market_data(fetch_result.df, strict=strict_quality)
        if not quality_report.is_valid:
            return DataIngestionSummary(
                status="FAILED",
                provider_id=provider_id,
                symbol=symbol.upper(),
                exchange=exchange.value,
                timeframe=timeframe.value,
                asset_class=asset_class.value,
                is_synthetic=fetch_result.is_synthetic,
                imported_bars_count=0,
                quality_report=quality_report,
                errors=[f"Data quality validation failed: {quality_report.errors}"],
                warnings=warnings,
            )

        # 4. Storage & Manifest Archival
        try:
            manifest = self.repository.import_dataframe(
                df=fetch_result.df,
                symbol=symbol.upper(),
                exchange=exchange,
                timeframe=timeframe,
                asset_class=asset_class,
                source_provider=provider_id.upper(),
                is_synthetic=fetch_result.is_synthetic,
                allow_correction=True,
            )
        except Exception as e:
            return DataIngestionSummary(
                status="FAILED",
                provider_id=provider_id,
                symbol=symbol.upper(),
                exchange=exchange.value,
                timeframe=timeframe.value,
                asset_class=asset_class.value,
                is_synthetic=fetch_result.is_synthetic,
                imported_bars_count=0,
                quality_report=quality_report,
                errors=[f"Storage ingestion failed: {e}"],
                warnings=warnings,
            )

        exec_time = (datetime.now() - start_t).total_seconds()

        return DataIngestionSummary(
            status="SUCCESS",
            provider_id=provider_id,
            symbol=symbol.upper(),
            exchange=exchange.value,
            timeframe=timeframe.value,
            asset_class=asset_class.value,
            is_synthetic=fetch_result.is_synthetic,
            imported_bars_count=manifest.record_count,
            quality_report=quality_report,
            manifest=manifest,
            warnings=warnings,
            execution_time_seconds=round(exec_time, 2),
        )
