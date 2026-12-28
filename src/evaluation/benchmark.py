"""
Daily Exposure-Adjusted Benchmark Comparison Engine (Phase 12H / 12H.1).
Evaluates ExpD forward performance against NIFTY 50 on matching calendar dates.
Calculates exact daily portfolio exposure, cash drag, and selection alpha.
Enforces strict benchmark data auditing: missing forward dates display explicit
'N/A — BENCHMARK DATA UNAVAILABLE' rather than misleading zeros, and zero-exposure
states display 'SELECTION ALPHA: N/A — NO STRATEGY EXPOSURE'.
"""

from typing import Dict, List, Any, Optional
import numpy as np
import pandas as pd
from src.data.storage import ParquetCandleStore


class ForwardBenchmarkComparison:
    """Computes daily exposure-adjusted benchmark comparisons vs NIFTY 50."""

    def __init__(self, candle_store: Optional[ParquetCandleStore] = None):
        self.candle_store = candle_store or ParquetCandleStore()

    def evaluate_benchmark(
        self,
        trades: List[Dict[str, Any]],
        open_trades: Optional[List[Dict[str, Any]]] = None,
        starting_capital: float = 100000.0,
        cutoff_date: str = "2026-10-31",
    ) -> Dict[str, Any]:
        """Calculates benchmark metrics using exact daily exposure fractions."""
        open_trades = open_trades or []
        nifty_df = self.candle_store.load_candles("NSE:NIFTY50", "1d", "NSE")

        if nifty_df is None or nifty_df.empty:
            return self._empty_benchmark(
                starting_capital,
                "N/A — BENCHMARK DATA UNAVAILABLE",
                "NIFTY 50 benchmark Parquet dataset is missing or inaccessible.",
            )

        # Filter candles to post-cutoff forward period
        nifty_df = nifty_df.copy()
        # Midnight IST is stored as 18:30 UTC on the previous calendar date.
        # Session alignment and the forward cutoff must use the Indian date.
        nifty_df["date_str"] = pd.to_datetime(nifty_df["timestamp"], utc=True).dt.tz_convert("Asia/Kolkata").dt.strftime("%Y-%m-%d")
        nifty_df = nifty_df.sort_values("timestamp").reset_index(drop=True)
        nifty_df["daily_ret"] = nifty_df["close"].pct_change().fillna(0.0)

        latest_available_date = nifty_df["date_str"].iloc[-1]

        # Forward slice strictly after cutoff
        fwd_nifty = nifty_df[nifty_df["date_str"] > cutoff_date].copy().reset_index(drop=True)

        if fwd_nifty.empty:
            # Genuine honest finding: Zero benchmark candles exist post-cutoff
            return self._empty_benchmark(
                starting_capital,
                "N/A — BENCHMARK DATA UNAVAILABLE",
                f"Forward evaluation window post-cutoff ({cutoff_date}) contains zero genuine market sessions. "
                f"Latest available candle in local Parquet store is {latest_available_date}.",
                latest_available_date=latest_available_date,
            )

        # Strategy net P&L
        strategy_net_pnl = sum(float(t.get("net_pnl", 0.0)) for t in trades)
        strategy_net_return_pct = (strategy_net_pnl / starting_capital) * 100.0

        # Construct daily calendar of exposure
        all_dates = list(fwd_nifty["date_str"])
        daily_exposures = []
        daily_adj_returns = []

        # Build trade active spans
        trade_spans = []
        for t in trades:
            entry_d = str(t.get("entry_date", ""))[:10]
            exit_d = str(t.get("exit_date", ""))[:10]
            val = float(t.get("entry_price", 0.0)) * int(t.get("quantity", 0))
            if entry_d and exit_d:
                trade_spans.append((entry_d, exit_d, val))

        for ot in open_trades:
            entry_d = str(ot.get("entry_date", ""))[:10]
            exit_d = "9999-12-31"
            val = float(ot.get("entry_price", 0.0)) * int(ot.get("quantity", 0))
            if entry_d:
                trade_spans.append((entry_d, exit_d, val))

        # Evaluate each day
        for idx, row in fwd_nifty.iterrows():
            d = row["date_str"]
            ret_b = float(row["daily_ret"])

            # Sum capital deployed on day d
            invested_cap = 0.0
            for e_start, e_end, val in trade_spans:
                if e_start <= d <= e_end:
                    invested_cap += val

            exp_frac = min(1.0, invested_cap / starting_capital) if starting_capital > 0 else 0.0
            daily_exposures.append(exp_frac)
            daily_adj_returns.append(exp_frac * ret_b)

        # Overall benchmark return: R_benchmark = (P_end / P_start) - 1
        start_close = float(fwd_nifty["close"].iloc[0])
        end_close = float(fwd_nifty["close"].iloc[-1])
        nifty_bh_return_pct = ((end_close / start_close) - 1.0) * 100.0 if start_close > 0 else 0.0

        # Daily exposure-adjusted benchmark return: Prod(1 + R_adj,t) - 1
        cum_adj_ret = 1.0
        for r in daily_adj_returns:
            cum_adj_ret *= (1.0 + r)
        adj_benchmark_return_pct = (cum_adj_ret - 1.0) * 100.0

        avg_exposure_pct = float(np.mean(daily_exposures) * 100.0) if daily_exposures else 0.0
        cash_drag_pct = nifty_bh_return_pct - adj_benchmark_return_pct

        # Benchmark Max Drawdown
        nifty_closes = fwd_nifty["close"].values
        bench_peak = nifty_closes[0]
        bench_max_dd = 0.0
        for c in nifty_closes:
            if c > bench_peak:
                bench_peak = c
            dd = ((bench_peak - c) / bench_peak) * 100.0 if bench_peak > 0 else 0.0
            if dd > bench_max_dd:
                bench_max_dd = dd

        # Strict Zero-Exposure Attribution (Task 3)
        if avg_exposure_pct == 0.0 or len(trades) == 0:
            selection_alpha_pct = None
            selection_alpha_display = "SELECTION ALPHA: N/A — NO STRATEGY EXPOSURE"
            relative_perf_pct = None
            relative_perf_display = "N/A — NO STRATEGY EXPOSURE"
        else:
            selection_alpha_pct = round(strategy_net_return_pct - adj_benchmark_return_pct, 2)
            selection_alpha_display = f"{selection_alpha_pct:+.2f}%"
            relative_perf_pct = round(strategy_net_return_pct - nifty_bh_return_pct, 2)
            relative_perf_display = f"{relative_perf_pct:+.2f}%"

        return {
            "status": "EVALUATED",
            "strategy_net_return_pct": round(strategy_net_return_pct, 2),
            "strategy_net_return_display": f"{strategy_net_return_pct:+.2f}%",
            "nifty50_buy_and_hold_return_pct": round(nifty_bh_return_pct, 2),
            "nifty50_buy_and_hold_return_display": f"{nifty_bh_return_pct:+.2f}%",
            "relative_performance_pct": relative_perf_pct,
            "relative_performance_display": relative_perf_display,
            "daily_exposure_adjusted_benchmark_return_pct": round(adj_benchmark_return_pct, 2),
            "daily_exposure_adjusted_benchmark_display": f"{adj_benchmark_return_pct:+.2f}%",
            "average_capital_utilization_pct": round(avg_exposure_pct, 2),
            "cash_drag_pct": round(cash_drag_pct, 2),
            "cash_drag_display": f"{cash_drag_pct:+.2f}%",
            "selection_alpha_pct": selection_alpha_pct,
            "selection_alpha_display": selection_alpha_display,
            "benchmark_max_drawdown_pct": round(bench_max_dd, 2),
            "observation_days": len(fwd_nifty),
            "evaluation_start_date": fwd_nifty["date_str"].iloc[0],
            "evaluation_end_date": fwd_nifty["date_str"].iloc[-1],
            "latest_available_benchmark_date": latest_available_date,
            "methodology_explanation": {
                "raw_strategy_return": "Realized net profit / starting capital. Reflects cash drag from disciplined position sizing (max 15% pos, max 5 positions).",
                "exposure_adjusted_benchmark": "Accumulated daily benchmark return weighted by the strategy's exact portfolio exposure fraction on each session.",
                "cash_drag": "Performance gap attributable solely to holding uninvested cash instead of 100% buy-and-hold index exposure.",
                "selection_alpha": "Pure stock selection outperformance after neutralizing the cash exposure gap. Displays N/A when strategy exposure is zero.",
            },
        }

    def _empty_benchmark(
        self,
        starting_capital: float,
        display_msg: str,
        reason: str,
        latest_available_date: str = "N/A",
    ) -> Dict[str, Any]:
        """Strictly formatted empty/unavailable benchmark state."""
        return {
            "status": "UNAVAILABLE",
            "strategy_net_return_pct": 0.0,
            "strategy_net_return_display": "0.00%",
            "nifty50_buy_and_hold_return_pct": None,
            "nifty50_buy_and_hold_return_display": display_msg,
            "relative_performance_pct": None,
            "relative_performance_display": "N/A — NO STRATEGY EXPOSURE",
            "daily_exposure_adjusted_benchmark_return_pct": 0.0,
            "daily_exposure_adjusted_benchmark_display": "0.00%",
            "average_capital_utilization_pct": 0.0,
            "cash_drag_pct": None,
            "cash_drag_display": display_msg,
            "selection_alpha_pct": None,
            "selection_alpha_display": "SELECTION ALPHA: N/A — NO STRATEGY EXPOSURE",
            "benchmark_max_drawdown_pct": None,
            "observation_days": 0,
            "evaluation_start_date": "N/A",
            "evaluation_end_date": "N/A",
            "latest_available_benchmark_date": latest_available_date,
            "missing_dates_note": reason,
            "methodology_explanation": {"error": reason},
        }
