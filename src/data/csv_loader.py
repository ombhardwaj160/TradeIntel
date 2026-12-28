"""
Robust CSV Ingestion Engine for NSE/BSE Equity & F&O historical data.
Handles diverse column namings, timezone normalization, and strict schema compliance.
"""

from pathlib import Path
from typing import Union, Optional, IO
import io
import pandas as pd
import pytz

from config.settings import DEFAULT_TIMEZONE
from src.data.schemas import Timeframe
from src.data.quality import validate_market_data


COLUMN_ALIASES = {
    "timestamp": [
        "timestamp", "datetime", "date_time", "time", "date",
        "<date>", "<datetime>", "trade_date", "Date", "DateTime", "Timestamp"
    ],
    "open": ["open", "Open", "OPEN", "<OPEN>", "o", "Open Price"],
    "high": ["high", "High", "HIGH", "<HIGH>", "h", "High Price"],
    "low": ["low", "Low", "LOW", "<LOW>", "l", "Low Price"],
    "close": [
        "close", "Close", "CLOSE", "<CLOSE>", "c", "Close Price",
        "adj close", "Adj Close", "adjusted_close", "last_price"
    ],
    "volume": [
        "volume", "Volume", "VOLUME", "<VOL>", "<VOLUME>", "vol",
        "Total Traded Quantity", "shares_traded", "qty"
    ],
    "open_interest": [
        "open_interest", "open_int", "oi", "OI", "<OI>", "Open Interest"
    ]
}


def _resolve_column_name(available_cols: list[str], target: str) -> Optional[str]:
    aliases = COLUMN_ALIASES.get(target, [])
    lower_map = {col.strip().lower(): col for col in available_cols}
    for alias in aliases:
        if alias.lower() in lower_map:
            return lower_map[alias.lower()]
    return None


def load_candles_from_csv(
    file_path_or_buffer: Union[str, Path, IO[str], IO[bytes]],
    timeframe: Optional[Union[str, Timeframe]] = None,
    tz_name: str = DEFAULT_TIMEZONE,
    validate: bool = True,
    strict_quality: bool = False,
) -> pd.DataFrame:
    """
    Load, normalize, and validate historical OHLCV candles from a CSV file or buffer.
    """
    if isinstance(file_path_or_buffer, (str, Path)):
        path = Path(file_path_or_buffer)
        if not path.exists():
            raise FileNotFoundError(f"Market data file not found: {path}")
        df_raw = pd.read_csv(path)
    else:
        df_raw = pd.read_csv(file_path_or_buffer)

    if df_raw.empty:
        raise ValueError("Provided CSV file is empty.")

    # Check and handle combined Date + Time columns if separate
    cols_lower = {c.strip().lower(): c for c in df_raw.columns}
    if "date" in cols_lower and "time" in cols_lower:
        date_col = cols_lower["date"]
        time_col = cols_lower["time"]
        df_raw["combined_timestamp"] = df_raw[date_col].astype(str) + " " + df_raw[time_col].astype(str)
        ts_col = "combined_timestamp"
    else:
        ts_col = _resolve_column_name(list(df_raw.columns), "timestamp")

    if not ts_col:
        raise ValueError(
            f"Could not identify timestamp/date column. Available columns: {list(df_raw.columns)}"
        )

    open_col = _resolve_column_name(list(df_raw.columns), "open")
    high_col = _resolve_column_name(list(df_raw.columns), "high")
    low_col = _resolve_column_name(list(df_raw.columns), "low")
    close_col = _resolve_column_name(list(df_raw.columns), "close")
    vol_col = _resolve_column_name(list(df_raw.columns), "volume")
    oi_col = _resolve_column_name(list(df_raw.columns), "open_interest")

    missing = []
    if not open_col: missing.append("open")
    if not high_col: missing.append("high")
    if not low_col: missing.append("low")
    if not close_col: missing.append("close")
    if not vol_col: missing.append("volume")

    if missing:
        raise ValueError(
            f"CSV is missing required price columns: {missing}. Available: {list(df_raw.columns)}"
        )

    # Build standardized dataframe
    norm_dict = {
        "timestamp": df_raw[ts_col],
        "open": pd.to_numeric(df_raw[open_col], errors="coerce"),
        "high": pd.to_numeric(df_raw[high_col], errors="coerce"),
        "low": pd.to_numeric(df_raw[low_col], errors="coerce"),
        "close": pd.to_numeric(df_raw[close_col], errors="coerce"),
        "volume": pd.to_numeric(df_raw[vol_col], errors="coerce").fillna(0.0),
    }

    if oi_col:
        norm_dict["open_interest"] = pd.to_numeric(df_raw[oi_col], errors="coerce").fillna(0.0)
    else:
        norm_dict["open_interest"] = 0.0

    df_norm = pd.DataFrame(norm_dict)

    # Clean rows with NaN in essential price columns
    df_norm = df_norm.dropna(subset=["timestamp", "open", "high", "low", "close"]).copy()

    # Normalize timestamps to tz-aware datetime
    df_norm["timestamp"] = pd.to_datetime(df_norm["timestamp"], errors="coerce")
    df_norm = df_norm.dropna(subset=["timestamp"]).copy()

    # Timezone handling: Ensure timezone is tz_name (Asia/Kolkata by default)
    target_tz = pytz.timezone(tz_name)
    if df_norm["timestamp"].dt.tz is None:
        df_norm["timestamp"] = df_norm["timestamp"].dt.tz_localize(target_tz, ambiguous="NaT", nonexistent="shift_forward")
    else:
        df_norm["timestamp"] = df_norm["timestamp"].dt.tz_convert(target_tz)

    # Drop any resulting NaT
    df_norm = df_norm.dropna(subset=["timestamp"]).copy()

    # Remove duplicates, keep latest
    df_norm = df_norm.drop_duplicates(subset=["timestamp"], keep="last")

    # Sort strictly chronologically
    df_norm = df_norm.sort_values(by="timestamp").reset_index(drop=True)

    # Validate market data
    if validate:
        validate_market_data(df_norm, timeframe=timeframe, strict=strict_quality)

    return df_norm
