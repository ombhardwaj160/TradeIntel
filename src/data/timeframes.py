"""
Timeframe Resampling and Exchange Session Alignment Engine.
Aggregates intraday and daily OHLCV candles respecting Indian market sessions (09:15-15:30 IST).
"""

from datetime import datetime, time, timedelta
from typing import Union, Optional
import pandas as pd
import numpy as np

from config.settings import DEFAULT_TIMEZONE
from src.data.schemas import Timeframe


TIMEFRAME_MINUTES = {
    "1m": 1,
    "3m": 3,
    "5m": 5,
    "15m": 15,
    "30m": 30,
    "1h": 60,
    "60m": 60,
    "1d": 1440,
    "1w": 10080,
}


def can_resample(source_tf: Union[str, Timeframe], target_tf: Union[str, Timeframe]) -> bool:
    src_str = source_tf.value if isinstance(source_tf, Timeframe) else str(source_tf)
    tgt_str = target_tf.value if isinstance(target_tf, Timeframe) else str(target_tf)

    src_min = TIMEFRAME_MINUTES.get(src_str)
    tgt_min = TIMEFRAME_MINUTES.get(tgt_str)

    if not src_min or not tgt_min:
        return False
    if src_min > tgt_min:
        return False  # Cannot upsample/invent fine-grained candles
    if tgt_min % src_min != 0 and tgt_str not in ("1d", "1w"):
        return False
    return True


def resample_candles(
    df: pd.DataFrame,
    target_timeframe: Union[str, Timeframe],
    source_timeframe: Optional[Union[str, Timeframe]] = None,
    tz_presentation: str = DEFAULT_TIMEZONE,
) -> pd.DataFrame:
    """
    Resample normalized OHLCV candles to a higher timeframe.
    Strictly aligns intraday bars to NSE regular session start (09:15 IST)
    and prevents cross-session bar contamination.
    """
    if df.empty:
        return df.copy()

    tgt_str = target_timeframe.value if isinstance(target_timeframe, Timeframe) else str(target_timeframe)
    if tgt_str == "60m":
        tgt_str = "1h"

    if source_timeframe:
        src_str = source_timeframe.value if isinstance(source_timeframe, Timeframe) else str(source_timeframe)
        if not can_resample(src_str, tgt_str):
            raise ValueError(
                f"Incompatible timeframe aggregation: cannot resample from {src_str} to {tgt_str}."
            )

    df_work = df.copy()
    # Ensure datetime index in IST for session alignment
    timestamps = pd.to_datetime(df_work["timestamp"])
    if timestamps.dt.tz is None:
        timestamps = timestamps.dt.tz_localize("UTC")
    df_work["ist_time"] = timestamps.dt.tz_convert(tz_presentation)
    df_work["utc_time"] = timestamps.dt.tz_convert("UTC")

    # Sort chronologically
    df_work = df_work.sort_values(by="utc_time").reset_index(drop=True)

    if tgt_str in ("1d", "1w"):
        # For daily/weekly aggregation, group by trading calendar date
        df_work["session_date"] = df_work["ist_time"].dt.date
        if tgt_str == "1d":
            grouped = df_work.groupby("session_date", sort=False)
        else:
            # Weekly: group by year and ISO week
            df_work["iso_year"] = df_work["ist_time"].dt.isocalendar().year
            df_work["iso_week"] = df_work["ist_time"].dt.isocalendar().week
            grouped = df_work.groupby(["iso_year", "iso_week"], sort=False)

        aggregated_rows = []
        for _, group in grouped:
            if group.empty:
                continue
            first_row = group.iloc[0]
            last_row = group.iloc[-1]
            agg = {
                "timestamp": first_row["utc_time"],  # Represented by session start in UTC
                "open": float(first_row["open"]),
                "high": float(group["high"].max()),
                "low": float(group["low"].min()),
                "close": float(last_row["close"]),
                "volume": float(group["volume"].sum()),
            }
            if "open_interest" in group.columns:
                # Observation rule: Last observed open interest, NEVER sum
                agg["open_interest"] = float(last_row["open_interest"])
            aggregated_rows.append(agg)

        df_res = pd.DataFrame(aggregated_rows)
        return df_res

    # Intraday aggregation: align to session start at 09:15 IST
    tgt_mins = TIMEFRAME_MINUTES.get(tgt_str, 5)

    # Calculate offset minutes from 09:15 for each candle on its respective date
    session_start_time = time(9, 15)

    def compute_intraday_bucket(row):
        ist_dt = row["ist_time"]
        session_start_dt = ist_dt.replace(hour=9, minute=15, second=0, microsecond=0)
        # Difference in minutes from 09:15
        diff_minutes = (ist_dt - session_start_dt).total_seconds() / 60.0
        if diff_minutes < 0:
            # Pre-market candle (keep distinct negative bucket)
            bucket_idx = int(np.floor(diff_minutes / tgt_mins))
        else:
            bucket_idx = int(diff_minutes // tgt_mins)
        # Bucket timestamp aligned to bucket start in UTC
        bucket_start_ist = session_start_dt + timedelta(minutes=bucket_idx * tgt_mins)
        return bucket_start_ist.tz_convert("UTC")

    df_work["bucket_utc"] = df_work.apply(compute_intraday_bucket, axis=1)

    grouped = df_work.groupby(["bucket_utc"], sort=False)
    aggregated_rows = []

    for bucket_utc, group in grouped:
        if group.empty:
            continue
        first_row = group.iloc[0]
        last_row = group.iloc[-1]
        agg = {
            "timestamp": bucket_utc,
            "open": float(first_row["open"]),
            "high": float(group["high"].max()),
            "low": float(group["low"].min()),
            "close": float(last_row["close"]),
            "volume": float(group["volume"].sum()),
        }
        if "open_interest" in group.columns:
            agg["open_interest"] = float(last_row["open_interest"])
        aggregated_rows.append(agg)

    df_res = pd.DataFrame(aggregated_rows)
    df_res = df_res.sort_values(by="timestamp").reset_index(drop=True)
    return df_res
