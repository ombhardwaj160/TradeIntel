"""
Unified Market Data Repository.
Coordinates Parquet storage, SQLite instrument registry, manifest tracking,
and timeframe resampling into a clean, testable quantitative interface.
"""

from pathlib import Path
from datetime import datetime, timezone, date
from typing import Optional, List, Dict, Any, Union, IO
import pandas as pd

from config.settings import DEFAULT_TIMEZONE, STORAGE_TIMEZONE
from src.data.schemas import (
    Timeframe,
    Exchange,
    AssetClass,
    OptionType,
    InstrumentMetadata,
    DataQualityReport,
    generate_canonical_id,
)
from src.data.instrument_registry import InstrumentRegistry
from src.data.storage import ParquetCandleStore
from src.data.manifest import ManifestManager, DatasetManifest, compute_file_sha256
from src.data.timeframes import resample_candles, can_resample
from src.data.csv_loader import load_candles_from_csv
from src.data.quality import validate_market_data


class MarketDataRepository:
    def __init__(
        self,
        registry: Optional[InstrumentRegistry] = None,
        candle_store: Optional[ParquetCandleStore] = None,
        manifest_manager: Optional[ManifestManager] = None,
    ):
        self.registry = registry or InstrumentRegistry()
        self.candle_store = candle_store or ParquetCandleStore()
        self.manifest_manager = manifest_manager or ManifestManager()

    def import_csv_dataset(
        self,
        file_path_or_buffer: Union[str, Path, IO[str], IO[bytes]],
        symbol: str,
        exchange: Union[str, Exchange] = Exchange.NSE,
        timeframe: Union[str, Timeframe] = Timeframe.D1,
        asset_class: Union[str, AssetClass] = AssetClass.EQUITY,
        underlying: Optional[str] = None,
        expiry_date: Optional[Any] = None,
        strike_price: Optional[float] = None,
        option_type: Optional[Any] = None,
        source_provider: str = "CSV",
        is_synthetic: bool = False,
        allow_correction: bool = False,
    ) -> DatasetManifest:
        """
        Imports historical candles from a CSV file into canonical Parquet storage,
        registers the instrument, audits data quality, and produces a dataset manifest.
        """
        exch_enum = Exchange(exchange) if isinstance(exchange, str) else exchange
        ac_enum = AssetClass(asset_class) if isinstance(asset_class, str) else asset_class
        tf_enum = Timeframe(timeframe) if isinstance(timeframe, str) else timeframe

        # 1. Register instrument
        canonical_id = generate_canonical_id(
            exchange=exch_enum,
            symbol=symbol,
            asset_class=ac_enum,
            underlying=underlying,
            expiry_date=expiry_date,
            strike_price=strike_price,
            option_type=option_type,
        )

        metadata = InstrumentMetadata(
            instrument_id=canonical_id,
            symbol=symbol.upper(),
            exchange=exch_enum,
            asset_class=ac_enum,
            underlying=underlying,
            expiry_date=expiry_date,
            strike_price=strike_price,
            option_type=option_type,
        )
        self.registry.register_instrument(metadata)

        # 2. Ingest CSV
        df = load_candles_from_csv(
            file_path_or_buffer=file_path_or_buffer,
            timeframe=tf_enum,
            validate=False,
        )

        # Ensure timezone-aware (UTC at storage boundary)
        if df["timestamp"].dt.tz is None:
            df["timestamp"] = df["timestamp"].dt.tz_localize(DEFAULT_TIMEZONE).dt.tz_convert(STORAGE_TIMEZONE)
        else:
            df["timestamp"] = df["timestamp"].dt.tz_convert(STORAGE_TIMEZONE)

        # 3. Data Quality Audit
        q_report = validate_market_data(
            df=df,
            timeframe=tf_enum,
            strict=False,
            is_synthetic=is_synthetic,
            check_session_hours=True,
        )

        # 4. Atomic Parquet Store Write
        write_res = self.candle_store.write_candles_atomic(
            df=df,
            instrument_id=canonical_id,
            exchange=exch_enum,
            timeframe=tf_enum,
            allow_correction=allow_correction,
        )

        # 5. Manifest creation
        sha256 = compute_file_sha256(write_res["file_path"])
        src_name = Path(file_path_or_buffer).name if isinstance(file_path_or_buffer, (str, Path)) else "memory_buffer"
        dataset_id = f"{canonical_id}_{tf_enum.value}_{sha256[:8]}"

        manifest = DatasetManifest(
            dataset_id=dataset_id,
            instrument_id=canonical_id,
            exchange=exch_enum.value,
            symbol=symbol.upper(),
            timeframe=tf_enum.value,
            start_timestamp_utc=write_res["start_timestamp_utc"],
            end_timestamp_utc=write_res["end_timestamp_utc"],
            record_count=write_res["total_records"],
            source_provider=source_provider,
            source_filename=src_name,
            file_path=write_res["file_path"],
            checksum_sha256=sha256,
            validation_summary=q_report.model_dump(),
            is_synthetic=is_synthetic,
            known_limitations=["Synthetic test data - not real exchange trades"] if is_synthetic else [],
        )

        self.manifest_manager.save_manifest(manifest)
        return manifest

    def import_dataframe(
        self,
        df: pd.DataFrame,
        symbol: str,
        exchange: Union[str, Exchange] = Exchange.NSE,
        timeframe: Union[str, Timeframe] = Timeframe.D1,
        asset_class: Union[str, AssetClass] = AssetClass.EQUITY,
        underlying: Optional[str] = None,
        expiry_date: Optional[date] = None,
        strike_price: Optional[float] = None,
        option_type: Optional[OptionType] = None,
        source_provider: str = "DATAFRAME_IMPORT",
        is_synthetic: bool = False,
        allow_correction: bool = False,
    ) -> DatasetManifest:
        """
        Directly imports an in-memory normalized DataFrame into the canonical repository.
        Registers metadata, validates quality, writes Parquet partition atomically, and persists manifest.
        """
        exch_enum = Exchange(exchange) if isinstance(exchange, str) else exchange
        tf_enum = Timeframe(timeframe) if isinstance(timeframe, str) else timeframe
        ac_enum = AssetClass(asset_class) if isinstance(asset_class, str) else asset_class

        # 1. Register canonical instrument
        canonical_id = generate_canonical_id(
            symbol=symbol,
            exchange=exch_enum,
            asset_class=ac_enum,
            expiry_date=expiry_date,
            strike_price=strike_price,
            option_type=option_type,
        )

        metadata = InstrumentMetadata(
            instrument_id=canonical_id,
            symbol=symbol.upper(),
            exchange=exch_enum,
            asset_class=ac_enum,
            underlying=underlying,
            expiry_date=expiry_date,
            strike_price=strike_price,
            option_type=option_type,
        )
        self.registry.register_instrument(metadata)

        # 2. Ensure timezone-aware (UTC at storage boundary)
        df_clean = df.copy()
        if "timestamp" in df_clean.columns:
            ts_series = pd.to_datetime(df_clean["timestamp"])
            if ts_series.dt.tz is None:
                df_clean["timestamp"] = ts_series.dt.tz_localize(DEFAULT_TIMEZONE).dt.tz_convert(STORAGE_TIMEZONE)
            else:
                df_clean["timestamp"] = ts_series.dt.tz_convert(STORAGE_TIMEZONE)

        # 3. Data Quality Audit
        q_report = validate_market_data(
            df=df_clean,
            timeframe=tf_enum,
            strict=False,
            is_synthetic=is_synthetic,
            check_session_hours=(tf_enum != Timeframe.D1 and tf_enum != Timeframe.W1),
        )

        # 4. Atomic Parquet Store Write
        write_res = self.candle_store.write_candles_atomic(
            df=df_clean,
            instrument_id=canonical_id,
            exchange=exch_enum,
            timeframe=tf_enum,
            allow_correction=allow_correction,
        )

        # 5. Manifest creation
        sha256 = compute_file_sha256(write_res["file_path"])
        dataset_id = f"{canonical_id}_{tf_enum.value}_{sha256[:8]}"

        manifest = DatasetManifest(
            dataset_id=dataset_id,
            instrument_id=canonical_id,
            exchange=exch_enum.value,
            symbol=symbol.upper(),
            timeframe=tf_enum.value,
            start_timestamp_utc=write_res["start_timestamp_utc"],
            end_timestamp_utc=write_res["end_timestamp_utc"],
            record_count=write_res["total_records"],
            source_provider=source_provider,
            source_filename=f"{source_provider.lower()}_download",
            file_path=write_res["file_path"],
            checksum_sha256=sha256,
            validation_summary=q_report.model_dump(),
            is_synthetic=is_synthetic,
            known_limitations=["Synthetic test data - not real exchange trades"] if is_synthetic else [],
        )

        self.manifest_manager.save_manifest(manifest)
        return manifest

    def get_candles(
        self,
        instrument_id: str,
        timeframe: Union[str, Timeframe],
        exchange: Union[str, Exchange] = Exchange.NSE,
        start_dt: Optional[datetime] = None,
        end_dt: Optional[datetime] = None,
        auto_resample: bool = True,
        tz_presentation: str = DEFAULT_TIMEZONE,
    ) -> pd.DataFrame:
        """
        Retrieves candles. If requested timeframe is not stored directly but a finer
        compatible timeframe exists, resamples on-the-fly respecting session bounds.
        """
        tf_str = timeframe.value if isinstance(timeframe, Timeframe) else str(timeframe)
        exch_enum = Exchange(exchange) if isinstance(exchange, str) else exchange

        # Try direct load
        df = self.candle_store.load_candles(
            instrument_id=instrument_id,
            timeframe=tf_str,
            exchange=exch_enum,
            start_dt=start_dt,
            end_dt=end_dt,
            tz_presentation=tz_presentation,
        )

        if not df.empty or not auto_resample:
            return df

        # Attempt to find finer compatible timeframe to resample from
        candidate_timeframes = ["1m", "5m", "15m", "30m", "1h"]
        for base_tf in candidate_timeframes:
            if can_resample(base_tf, tf_str):
                df_base = self.candle_store.load_candles(
                    instrument_id=instrument_id,
                    timeframe=base_tf,
                    exchange=exch_enum,
                    start_dt=start_dt,
                    end_dt=end_dt,
                    tz_presentation=tz_presentation,
                )
                if not df_base.empty:
                    return resample_candles(
                        df=df_base,
                        target_timeframe=tf_str,
                        source_timeframe=base_tf,
                        tz_presentation=tz_presentation,
                    )

        return df

    def list_datasets(self) -> List[DatasetManifest]:
        return self.manifest_manager.list_manifests()
