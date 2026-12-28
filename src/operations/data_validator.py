"""
Forward Market Data Ingestion Validator (Phase 12I).
Validates EOD OHLCV data integrity before signal generation and virtual execution.
Checks for missing bars, duplicates, non-finite values, OHLC relationship violations,
volume anomalies, extreme price shocks, and stale timestamps.
Strictly prohibits silent fallback to fabricated or synthetic values.
"""

from typing import Dict, List, Any, Optional, Union
import numpy as np
import pandas as pd
from datetime import datetime


class ForwardDataIngestionValidator:
    """Validates incoming EOD market data against statutory and technical integrity rules."""

    REQUIRED_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]

    @classmethod
    def validate_symbol_candles(
        cls,
        df: Optional[pd.DataFrame],
        symbol: str,
        is_index: bool = False,
        max_price_change_pct: float = 25.0,
    ) -> Dict[str, Any]:
        """Performs rigorous multi-factor data quality checks on a single instrument's candle history."""
        issues: List[str] = []
        warnings: List[str] = []

        if df is None or df.empty:
            return {
                "is_valid": False,
                "status": "DATA_UNAVAILABLE",
                "symbol": symbol,
                "issues": [f"Candle data for {symbol} is completely missing or empty."],
                "warnings": [],
                "inspected_candles": 0,
            }

        # 1. Required Columns
        missing_cols = [c for c in cls.REQUIRED_COLUMNS if c not in df.columns]
        if missing_cols:
            issues.append(f"Missing required columns: {missing_cols}")
            return {
                "is_valid": False,
                "status": "DATA_INVALID",
                "symbol": symbol,
                "issues": issues,
                "warnings": warnings,
                "inspected_candles": len(df),
            }

        # 2. Non-finite values (NaN / Inf)
        numeric_cols = ["open", "high", "low", "close", "volume"]
        nan_counts = df[numeric_cols].isna().sum().to_dict()
        has_nans = not np.isfinite(df[numeric_cols].to_numpy(dtype=float)).all()
        if has_nans:
            issues.append(f"Non-finite or missing values detected in OHLCV: {nan_counts}")

        # 3. Positive price integrity
        for p_col in ["open", "high", "low", "close"]:
            non_pos = (df[p_col] <= 0).sum()
            if non_pos > 0:
                issues.append(f"Non-positive prices detected in column {p_col} ({non_pos} bars).")

        # 4. OHLC Relationship Checks: Low <= Min(Open, Close) and High >= Max(Open, Close)
        ohlc_violations = (
            (df["high"] < df["low"]) |
            (df["high"] < df["open"]) |
            (df["high"] < df["close"]) |
            (df["low"] > df["open"]) |
            (df["low"] > df["close"])
        ).sum()
        if ohlc_violations > 0:
            issues.append(f"Invalid OHLC relationship in {ohlc_violations} bars (e.g. High < Low or Open outside range).")

        # 5. Volume integrity
        neg_vol = (df["volume"] < 0).sum()
        if neg_vol > 0:
            issues.append(f"Negative volume detected in {neg_vol} bars.")

        # Zero volume on ordinary equities is a warning
        if not is_index and len(df) > 0:
            zero_vol = (df["volume"] == 0).sum()
            if zero_vol > 0:
                warnings.append(f"Zero volume recorded in {zero_vol} bars for equity {symbol}.")

        # 6. Duplicates and Monotonicity
        df_sorted = df.copy()
        if "timestamp" in df.columns:
            ts_series = pd.to_datetime(df_sorted["timestamp"])
            dup_timestamps = ts_series.duplicated().sum()
            if dup_timestamps > 0:
                issues.append(f"Duplicate timestamp bars detected ({dup_timestamps} duplicates).")

            if not ts_series.is_monotonic_increasing:
                warnings.append("Candle timestamps are not strictly monotonically increasing.")

        # 7. Extreme Single-Day Price Spikes (> 25% for equities, > 40% for indices)
        threshold_pct = 40.0 if is_index else max_price_change_pct
        if len(df) >= 2:
            pct_changes = (df["close"].pct_change().abs() * 100.0).dropna()
            spike_bars = (pct_changes > threshold_pct).sum()
            if spike_bars > 0:
                max_change = float(pct_changes.max())
                warnings.append(
                    f"Extreme single-session price change detected ({max_change:.1f}% > {threshold_pct}% threshold). "
                    "Verify corporate action adjustment (e.g. split or bonus)."
                )

        is_valid = len(issues) == 0
        status = "VALID" if is_valid else "DATA_INVALID"

        return {
            "is_valid": is_valid,
            "status": status,
            "symbol": symbol,
            "issues": issues,
            "warnings": warnings,
            "inspected_candles": len(df),
            "latest_candle_date": str(df["timestamp"].iloc[-1])[:10] if len(df) > 0 else "N/A",
        }

    @classmethod
    def validate_universe_eod_data(
        cls,
        candle_store: Any,
        symbols: List[str],
        benchmark_symbols: Optional[List[str]] = None,
        target_date_str: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Validates all universe symbols and macro benchmarks for target_date_str."""
        benchmark_symbols = benchmark_symbols or ["NIFTY50", "BANKNIFTY", "INDIAVIX"]
        all_results = {}
        failed_symbols = []
        valid_symbols = []

        # Validate benchmarks
        for b_sym in benchmark_symbols:
            b_df = candle_store.load_candles(f"NSE:{b_sym}", "1d", "NSE")
            res = cls.validate_symbol_candles(b_df, b_sym, is_index=True)
            all_results[b_sym] = res
            if not res["is_valid"]:
                failed_symbols.append(b_sym)
            else:
                # Check date presence if target_date_str provided
                if target_date_str:
                    dates = [str(ts)[:10] for ts in b_df["timestamp"]]
                    if target_date_str not in dates:
                        res["is_valid"] = False
                        res["status"] = "DATA_UNAVAILABLE"
                        res["issues"].append(f"Target date {target_date_str} not ingested into {b_sym} Parquet store.")
                        failed_symbols.append(b_sym)
                    else:
                        valid_symbols.append(b_sym)
                else:
                    valid_symbols.append(b_sym)

        # Validate universe equities
        for sym in symbols:
            s_df = candle_store.load_candles(f"NSE:{sym}", "1d", "NSE")
            res = cls.validate_symbol_candles(s_df, sym, is_index=False)
            all_results[sym] = res
            if not res["is_valid"]:
                failed_symbols.append(sym)
            else:
                if target_date_str:
                    dates = [str(ts)[:10] for ts in s_df["timestamp"]]
                    if target_date_str not in dates:
                        res["is_valid"] = False
                        res["status"] = "DATA_UNAVAILABLE"
                        res["issues"].append(f"Target date {target_date_str} not ingested into {sym} Parquet store.")
                        failed_symbols.append(sym)
                    else:
                        valid_symbols.append(sym)
                else:
                    valid_symbols.append(sym)

        overall_valid = len(failed_symbols) == 0
        overall_status = "VALID" if overall_valid else ("DATA_UNAVAILABLE" if any(r["status"] == "DATA_UNAVAILABLE" for r in all_results.values()) else "DATA_INVALID")

        return {
            "overall_valid": overall_valid,
            "overall_status": overall_status,
            "target_date": target_date_str,
            "total_instruments": len(symbols) + len(benchmark_symbols),
            "valid_count": len(valid_symbols),
            "failed_count": len(failed_symbols),
            "failed_instruments": failed_symbols,
            "results": all_results,
        }
