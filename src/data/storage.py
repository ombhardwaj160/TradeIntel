"""
High-performance, Atomic Parquet Storage for Normalized Market Data.
Guarantees UTC storage, atomic writes, idempotency, and predicate filtering.
"""

import os
import tempfile
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional, List, Dict, Any, Union
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import config.settings as _settings
from config.settings import DEFAULT_TIMEZONE, STORAGE_TIMEZONE
from src.data.schemas import Timeframe, Exchange, AssetClass, generate_canonical_id, DataQualityReport
from src.data.quality import validate_market_data


def sanitize_filename(identifier: str) -> str:
    """Replaces characters like ':' and '/' for safe cross-platform file paths."""
    return identifier.replace(":", "_").replace("/", "_").replace("\\", "_")


class ParquetCandleStore:
    def __init__(self, root_dir: Optional[Union[str, Path]] = None):
        self.root_dir = Path(root_dir) if root_dir is not None else Path(_settings.PROCESSED_DATA_DIR)
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def _get_file_path(self, exchange: Union[str, Exchange], timeframe: Union[str, Timeframe], instrument_id: str) -> Path:
        exch_str = exchange.value if isinstance(exchange, Exchange) else str(exchange).upper()
        tf_str = timeframe.value if isinstance(timeframe, Timeframe) else str(timeframe)
        safe_id = sanitize_filename(instrument_id)
        target_dir = self.root_dir / exch_str / tf_str
        target_dir.mkdir(parents=True, exist_ok=True)
        return target_dir / f"{safe_id}.parquet"

    def write_candles_atomic(
        self,
        df: pd.DataFrame,
        instrument_id: str,
        exchange: Union[str, Exchange],
        timeframe: Union[str, Timeframe],
        allow_correction: bool = False,
    ) -> Dict[str, Any]:
        """
        Writes or merges candles atomically into a Parquet file.
        Idempotent: Re-importing identical candles does not duplicate records.
        Detects exact and conflicting duplicates.
        """
        if df.empty:
            return {"status": "empty", "inserted": 0, "total": 0, "exact_duplicates": 0, "conflicts": 0}

        file_path = self._get_file_path(exchange, timeframe, instrument_id)
        df_new = df.copy()

        # Enforce UTC timezone for storage
        ts = pd.to_datetime(df_new["timestamp"])
        if ts.dt.tz is None:
            raise ValueError(
                "Storage boundary rejection: Ambiguous naive timestamp provided. Timestamps must be timezone-aware."
            )
        df_new["timestamp"] = ts.dt.tz_convert(STORAGE_TIMEZONE)

        # Ensure required columns
        for req in ["open", "high", "low", "close", "volume"]:
            if req not in df_new.columns:
                raise ValueError(f"Missing required numeric column: {req}")
            df_new[req] = pd.to_numeric(df_new[req], errors="coerce")

        if "open_interest" not in df_new.columns:
            df_new["open_interest"] = 0.0
        else:
            df_new["open_interest"] = pd.to_numeric(df_new["open_interest"], errors="coerce").fillna(0.0)

        # Standard metadata columns
        df_new["instrument_id"] = instrument_id
        df_new["exchange"] = exchange.value if isinstance(exchange, Exchange) else str(exchange)
        df_new["timeframe"] = timeframe.value if isinstance(timeframe, Timeframe) else str(timeframe)

        exact_dups = 0
        conflicts = 0

        # If existing parquet exists, merge idempotently
        if file_path.exists():
            df_existing = pq.read_table(file_path).to_pandas()
            # Normalize existing timestamps to UTC
            df_existing["timestamp"] = pd.to_datetime(df_existing["timestamp"]).dt.tz_convert(STORAGE_TIMEZONE)

            # Check overlap
            combined = pd.concat([df_existing, df_new], ignore_index=True)
            ts_dups = combined["timestamp"].duplicated(keep=False)

            if ts_dups.any():
                dup_sub = combined[ts_dups]
                grouped = dup_sub.groupby("timestamp")
                for _, group in grouped:
                    price_cols = ["open", "high", "low", "close", "volume"]
                    first_p = group[price_cols].iloc[0]
                    all_same = True
                    for _, r in group[price_cols].iloc[1:].iterrows():
                        if not (r == first_p).all():
                            all_same = False
                            break
                    if all_same:
                        exact_dups += len(group) - 1
                    else:
                        conflicts += len(group) - 1

            if allow_correction:
                # Keep latest imported record for conflicting or exact duplicates
                df_final = combined.drop_duplicates(subset=["timestamp"], keep="last").copy()
            else:
                # Keep existing record if conflicting, drop exact duplicate
                df_final = combined.drop_duplicates(subset=["timestamp"], keep="first").copy()
        else:
            # Check internal duplicates within new batch
            ts_dups = df_new["timestamp"].duplicated(keep=False)
            if ts_dups.any():
                exact_dups = int(df_new["timestamp"].duplicated().sum())
            df_final = df_new.drop_duplicates(subset=["timestamp"], keep="last").copy()

        # Sort strictly chronologically
        df_final = df_final.sort_values(by="timestamp").reset_index(drop=True)

        # Validate non-finite and price boundaries
        validate_market_data(df_final, timeframe=timeframe, strict=True)

        # Convert to PyArrow table
        table = pa.Table.from_pandas(df_final, preserve_index=False)

        # Atomic write: write to temp file first in target directory
        temp_dir = file_path.parent
        fd, temp_file_path = tempfile.mkstemp(prefix=".tmp_candle_", suffix=".parquet", dir=temp_dir)
        os.close(fd)

        try:
            pq.write_table(table, temp_file_path, compression="snappy")
            # Atomic rename / replace
            os.replace(temp_file_path, file_path)
        except Exception as e:
            if os.path.exists(temp_file_path):
                os.remove(temp_file_path)
            raise IOError(f"Atomic parquet write failed: {e}")

        inserted_count = len(df_final) - (len(df_existing) if file_path.exists() and 'df_existing' in locals() else 0)

        return {
            "status": "success",
            "file_path": str(file_path),
            "total_records": len(df_final),
            "inserted": max(0, inserted_count),
            "exact_duplicates": exact_dups,
            "conflicts": conflicts,
            "start_timestamp_utc": str(df_final["timestamp"].iloc[0]),
            "end_timestamp_utc": str(df_final["timestamp"].iloc[-1]),
        }

    def load_candles(
        self,
        instrument_id: str,
        timeframe: Union[str, Timeframe],
        exchange: Union[str, Exchange] = Exchange.NSE,
        start_dt: Optional[datetime] = None,
        end_dt: Optional[datetime] = None,
        tz_presentation: str = DEFAULT_TIMEZONE,
    ) -> pd.DataFrame:
        """
        Loads candles with predicate filtering and converts to presentation timezone.
        """
        file_path = self._get_file_path(exchange, timeframe, instrument_id)
        if not file_path.exists():
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume", "open_interest"])

        filters = []
        if start_dt:
            if start_dt.tzinfo is None:
                start_dt = start_dt.replace(tzinfo=timezone.utc)
            start_utc = start_dt.astimezone(timezone.utc)
            filters.append(("timestamp", ">=", start_utc))

        if end_dt:
            if end_dt.tzinfo is None:
                end_dt = end_dt.replace(tzinfo=timezone.utc)
            end_utc = end_dt.astimezone(timezone.utc)
            filters.append(("timestamp", "<=", end_utc))

        if filters:
            table = pq.read_table(file_path, filters=filters)
        else:
            table = pq.read_table(file_path)

        df = table.to_pandas()
        if df.empty:
            return df

        # Convert timestamp to presentation timezone
        df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_convert(tz_presentation)
        return df.sort_values(by="timestamp").reset_index(drop=True)
