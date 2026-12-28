"""
Market data quality checks and validation engine.
Ensures zero fabricated candles, flags stale data, detects anomalies and gaps,
and distinguishes exact duplicates from conflicting duplicates.
"""

from datetime import datetime, time, timedelta
from typing import List, Dict, Any, Union, Optional
import pandas as pd
import numpy as np

from src.data.schemas import DataQualityReport, Timeframe


def get_expected_interval_seconds(timeframe: Union[str, Timeframe]) -> Optional[int]:
    tf_str = timeframe.value if isinstance(timeframe, Timeframe) else str(timeframe)
    mapping = {
        "1m": 60,
        "3m": 180,
        "5m": 300,
        "15m": 900,
        "30m": 1800,
        "1h": 3600,
        "1d": 86400,
        "1w": 604800,
    }
    return mapping.get(tf_str)


def validate_market_data(
    df: pd.DataFrame,
    timeframe: Optional[Union[str, Timeframe]] = None,
    strict: bool = False,
    is_synthetic: bool = False,
    check_session_hours: bool = False,
) -> DataQualityReport:
    """
    Performs comprehensive data-quality validation on OHLCV DataFrame.
    Identifies exact duplicates, conflicting duplicates, boundary violations,
    non-finite values, and out-of-session anomalies.
    """
    report = DataQualityReport(total_rows=len(df), is_synthetic=is_synthetic)

    if df.empty:
        report.is_valid = False
        report.issues.append("Dataset is completely empty.")
        if strict:
            raise ValueError("Dataset is empty.")
        return report

    # 1. Required column presence
    required_cols = ["timestamp", "open", "high", "low", "close", "volume"]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        report.is_valid = False
        report.issues.append(f"Missing required columns: {missing_cols}")
        if strict:
            raise ValueError(f"Missing columns: {missing_cols}")
        return report

    # 2. Non-finite values (NaN / Inf) in numeric columns
    numeric_cols = ["open", "high", "low", "close", "volume"]
    non_finite_count = 0
    for col in numeric_cols:
        vals = pd.to_numeric(df[col], errors="coerce")
        col_non_finite = vals.isna() | np.isinf(vals)
        non_finite_count += int(col_non_finite.sum())

    if non_finite_count > 0:
        report.non_finite_values = non_finite_count
        report.issues.append(f"Found {non_finite_count} non-finite (NaN/Inf) values across OHLCV fields.")

    # 3. Duplicate timestamp classification: Exact vs Conflicting
    # Group by timestamp to check for duplicates
    ts_dups_mask = df["timestamp"].duplicated(keep=False)
    if ts_dups_mask.any():
        dup_sub = df[ts_dups_mask]
        report.duplicate_timestamps = int(df["timestamp"].duplicated().sum())

        # Check if rows with same timestamp have identical OHLCV
        grouped = dup_sub.groupby("timestamp")
        exact_dup_rows = 0
        conflicting_dup_rows = 0

        for ts, group in grouped:
            # Check price/volume variance within group
            price_vol_cols = [c for c in ["open", "high", "low", "close", "volume"] if c in group.columns]
            all_identical = True
            first_row = group[price_vol_cols].iloc[0]
            for _, r in group[price_vol_cols].iloc[1:].iterrows():
                if not (r == first_row).all():
                    all_identical = False
                    break
            if all_identical:
                exact_dup_rows += len(group) - 1
            else:
                conflicting_dup_rows += len(group) - 1

        report.exact_duplicates = exact_dup_rows
        report.conflicting_duplicates = conflicting_dup_rows
        if exact_dup_rows > 0:
            report.warnings.append(f"Detected {exact_dup_rows} exact duplicate candles.")
        if conflicting_dup_rows > 0:
            report.issues.append(f"CRITICAL: Detected {conflicting_dup_rows} conflicting duplicate candles (same timestamp, differing prices).")

    # 4. Chronological monotonicity
    timestamps = pd.to_datetime(df["timestamp"])
    time_diffs = timestamps.diff()
    chrono_violations = (time_diffs.iloc[1:] <= pd.Timedelta(0)).sum()
    if chrono_violations > 0:
        report.chronological_violations = int(chrono_violations)
        report.issues.append(
            f"Found {chrono_violations} chronological sequence violations (out-of-order timestamps)."
        )

    # Safe numeric conversion for mathematical checks
    o = pd.to_numeric(df["open"], errors="coerce")
    h = pd.to_numeric(df["high"], errors="coerce")
    l = pd.to_numeric(df["low"], errors="coerce")
    c = pd.to_numeric(df["close"], errors="coerce")
    v = pd.to_numeric(df["volume"], errors="coerce")

    # 5. Price positivity
    non_positive = (
        (o <= 0) | (h <= 0) | (l <= 0) | (c <= 0)
    ).fillna(False).sum()
    if non_positive > 0:
        report.negative_or_zero_prices = int(non_positive)
        report.issues.append(f"Found {non_positive} rows with non-positive price values.")

    # 6. High-Low / Range violations
    hl_violations = (
        (h < l)
        | (h < o)
        | (h < c)
        | (l > o)
        | (l > c)
    ).fillna(False).sum()
    if hl_violations > 0:
        report.high_low_violations = int(hl_violations)
        report.issues.append(f"Found {hl_violations} rows with high/low boundary violations.")

    # 7. Volume non-negativity
    neg_vol = (v < 0).fillna(False).sum()
    if neg_vol > 0:
        report.negative_volume = int(neg_vol)
        report.issues.append(f"Found {neg_vol} rows with negative volume.")

    # 8. Out-of-session timestamps (NSE regular hours: 09:15 to 15:30 IST)
    if check_session_hours and len(df) > 0:
        tf_str = timeframe.value if isinstance(timeframe, Timeframe) else str(timeframe or "")
        # Only check intraday
        if tf_str in ("1m", "3m", "5m", "15m", "30m", "1h", "60m"):
            # Ensure timestamps converted to IST
            if timestamps.dt.tz is not None:
                ist_times = timestamps.dt.tz_convert("Asia/Kolkata").dt.time
            else:
                ist_times = timestamps.dt.time

            session_open = time(9, 15)
            session_close = time(15, 30)
            out_of_session = ((ist_times < session_open) | (ist_times > session_close)).sum()
            if out_of_session > 0:
                report.out_of_session_timestamps = int(out_of_session)
                report.warnings.append(
                    f"Found {out_of_session} candles outside regular NSE trading hours (09:15 - 15:30 IST). Note: Approximate session check."
                )

    # 9. Gap detection
    if timeframe and len(df) > 1:
        expected_sec = get_expected_interval_seconds(timeframe)
        if expected_sec:
            expected_delta = pd.Timedelta(seconds=expected_sec)
            gaps = (time_diffs.iloc[1:] > expected_delta * 1.5).sum()
            report.gap_intervals_detected = int(gaps)
            if gaps > 0:
                report.warnings.append(
                    f"Detected {gaps} interval gaps > 1.5x expected interval ({timeframe}). Note: Intraday gaps may represent overnight or weekend closures."
                )

    # Compute overall validity
    has_fatal_errors = (
        report.high_low_violations > 0
        or report.negative_or_zero_prices > 0
        or report.negative_volume > 0
        or report.non_finite_values > 0
        or report.chronological_violations > 0
        or report.conflicting_duplicates > 0
        or (report.duplicate_timestamps > 0 and report.exact_duplicates == 0)
    )
    report.is_valid = not has_fatal_errors
    report.invalid_rows = (
        report.high_low_violations
        + report.negative_or_zero_prices
        + report.negative_volume
        + report.non_finite_values
        + report.conflicting_duplicates
    )
    report.valid_rows = max(0, report.total_rows - report.invalid_rows)

    if strict and not report.is_valid:
        raise ValueError(f"Market data validation failed: {report.issues}")

    return report
