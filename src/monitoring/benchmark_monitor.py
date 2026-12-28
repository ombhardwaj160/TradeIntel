"""
Benchmark Comparison Engine: ExpD vs NIFTY 50.
Compares strategy performance against NIFTY 50 across matching forward dates:
- Cumulative return comparison (Strategy vs NIFTY 50)
- Exposure adjustment & cash drag attribution (15% pos sizing, max 5 positions = max 75% market exposure)
- Relative alpha, maximum drawdown comparison, and correlation
"""

import os
import sys
import sqlite3
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.data.storage import ParquetCandleStore
from src.analysis.forward_paper_trading import DB_PATH


class BenchmarkMonitor:
    """Monitors relative performance, cash drag, and risk-adjusted metrics against NIFTY 50."""

    def __init__(self, db_path: str = DB_PATH, candle_store: Optional[ParquetCandleStore] = None):
        self.db_path = db_path
        self.candle_store = candle_store or ParquetCandleStore()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def get_benchmark_comparison(self) -> Dict[str, Any]:
        """Compares completed forward paper trades against NIFTY 50 across identical dates."""
        nifty_df = self.candle_store.load_candles("NSE:NIFTY50", "1d", "NSE")
        if nifty_df is None or len(nifty_df) < 5:
            return self._empty_comparison("NIFTY 50 benchmark data unavailable")

        if not os.path.exists(self.db_path):
            return self._empty_comparison("Journal database not found")

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM trades WHERE status = 'CLOSED' ORDER BY entry_date ASC")
            trades = [dict(r) for r in cursor.fetchall()]

            cursor.execute("SELECT * FROM account_state WHERE id = 1")
            acc = dict(cursor.fetchone())

        if not trades:
            # When no forward trades are completed yet, calculate benchmark baseline on recent forward window
            return self._baseline_benchmark_status(nifty_df, acc["virtual_capital"])

        # Determine start and end evaluation dates
        start_date = trades[0]["entry_date"]
        end_date = trades[-1]["exit_date"] or str(nifty_df.iloc[-1]["timestamp"])[:10]

        # NIFTY 50 matching slice
        nifty_dates = [str(ts)[:10] for ts in nifty_df["timestamp"]]
        if start_date in nifty_dates and end_date in nifty_dates:
            s_idx = nifty_dates.index(start_date)
            e_idx = nifty_dates.index(end_date)
            n_start_p = float(nifty_df.iloc[s_idx]["close"])
            n_end_p = float(nifty_df.iloc[e_idx]["close"])
            nifty_ret_pct = round(((n_end_p - n_start_p) / n_start_p) * 100.0, 2)
            n_slice = nifty_df.iloc[s_idx : e_idx + 1]
            n_peak = n_slice["close"].cummax()
            n_dd = ((n_slice["close"] - n_peak) / n_peak) * 100.0
            nifty_max_dd_pct = round(float(n_dd.min()), 2)
        else:
            nifty_ret_pct = 0.0
            nifty_max_dd_pct = 0.0

        # Strategy performance
        v_cap = acc["virtual_capital"]
        tot_net_pnl = sum(t["net_pnl"] for t in trades)
        strat_raw_ret_pct = round((tot_net_pnl / v_cap) * 100.0, 2)

        # Average market exposure attribution
        # Max position is 15%, max 5 positions = 75% max exposure.
        # Calculate actual average capital utilized across trades
        avg_pos_cap = float(np.mean([t["entry_price"] * t["quantity"] for t in trades]))
        avg_exposure_pct = round((avg_pos_cap / v_cap) * 100.0, 1)

        # Capital-utilized return (performance on exposed capital)
        capital_utilized_ret_pct = round((strat_raw_ret_pct / (avg_exposure_pct / 100.0)), 2) if avg_exposure_pct > 0 else 0.0

        # Exposure-adjusted benchmark return: what NIFTY would have yielded at matching exposure
        exposure_adj_nifty_pct = round(nifty_ret_pct * (avg_exposure_pct / 100.0), 2)

        # Relative Alpha (Strategy Net Return - Exposure-Adjusted NIFTY Return)
        alpha_pct = round(strat_raw_ret_pct - exposure_adj_nifty_pct, 2)

        # Strategy max drawdown
        equity_curve = np.cumsum([t["net_pnl"] for t in trades])
        peak = np.maximum.accumulate(equity_curve)
        dd = peak - equity_curve
        strat_max_dd_pct = round((float(np.max(dd)) / v_cap) * 100.0, 2) if len(dd) > 0 else 0.0

        return {
            "status": "EVALUATED",
            "period": f"{start_date} to {end_date}",
            "trades_count": len(trades),
            "strategy": {
                "raw_net_return_pct": strat_raw_ret_pct,
                "capital_utilized_return_pct": capital_utilized_ret_pct,
                "max_drawdown_pct": strat_max_dd_pct,
                "avg_market_exposure_pct": avg_exposure_pct,
            },
            "benchmark_nifty50": {
                "buy_and_hold_return_pct": nifty_ret_pct,
                "exposure_adjusted_return_pct": exposure_adj_nifty_pct,
                "max_drawdown_pct": nifty_max_dd_pct,
            },
            "relative_alpha_pct": alpha_pct,
            "exposure_note": (
                f"Strategy holds an average market exposure of {avg_exposure_pct}% (Max: 75%, Min: 0%). "
                f"Cash reserves dilute raw strategy returns during bull runs but protect against benchmark drawdowns."
            ),
        }

    def _baseline_benchmark_status(self, nifty_df: pd.DataFrame, v_cap: float) -> Dict[str, Any]:
        last_50 = nifty_df.iloc[-50:]
        p_start = float(last_50["close"].iloc[0])
        p_end = float(last_50["close"].iloc[-1])
        ret_50 = round(((p_end - p_start) / p_start) * 100.0, 2)
        peak = last_50["close"].cummax()
        dd = ((last_50["close"] - peak) / peak) * 100.0

        return {
            "status": "WAITING_FOR_COMPLETED_TRADES",
            "period": f"Recent 50 Sessions ({str(last_50.iloc[0]['timestamp'])[:10]} to {str(last_50.iloc[-1]['timestamp'])[:10]})",
            "trades_count": 0,
            "strategy": {
                "raw_net_return_pct": 0.0,
                "capital_utilized_return_pct": 0.0,
                "max_drawdown_pct": 0.0,
                "avg_market_exposure_pct": 0.0,
            },
            "benchmark_nifty50": {
                "buy_and_hold_return_pct": ret_50,
                "exposure_adjusted_return_pct": 0.0,
                "max_drawdown_pct": round(float(dd.min()), 2),
            },
            "relative_alpha_pct": None,
            "relative_alpha_display": "SELECTION ALPHA: N/A — NO STRATEGY EXPOSURE",
            "exposure_note": "No completed forward trades recorded yet. Zero strategy exposure (100% cash). Selection alpha cannot be evaluated.",
        }

    def _empty_comparison(self, reason: str) -> Dict[str, Any]:
        return {
            "status": "UNAVAILABLE", "message": reason, "trades_count": 0,
            "strategy": {"raw_net_return_pct": 0.0, "max_drawdown_pct": 0.0, "avg_market_exposure_pct": 0.0},
            "benchmark_nifty50": {"buy_and_hold_return_pct": 0.0, "max_drawdown_pct": 0.0},
            "relative_alpha_pct": 0.0, "exposure_note": "Data unavailable",
        }
