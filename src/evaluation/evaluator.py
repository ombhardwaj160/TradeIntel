"""
Forward Strategy Performance Evaluator (Phase 12H).
Central orchestrator that verifies frozen manifest integrity, validates post-cutoff dates,
calculates returns, benchmarks, regimes, concentration, statistical confidence intervals,
and renders the formal Phase 12H research verdict.
"""

from typing import Dict, List, Any, Optional
from datetime import datetime
import os
import sqlite3
import pandas as pd

from src.analysis.forward_paper_trading import (
    DB_PATH,
    MANIFEST_PATH,
    DATA_CUTOFF_DATE,
    FrozenStrategyVerifier,
)
from src.data.storage import ParquetCandleStore
from src.data.instrument_registry import InstrumentRegistry
from src.evaluation.metrics import ForwardPerformanceMetrics
from src.evaluation.benchmark import ForwardBenchmarkComparison
from src.evaluation.regime_analysis import ForwardRegimeAnalysis
from src.evaluation.concentration import ForwardConcentrationAnalysis
from src.evaluation.statistics import ForwardStatisticalValidator
from src.evaluation.verdict import ForwardVerdictEngine


class ForwardStrategyEvaluator:
    """Orchestrates comprehensive, mathematically rigorous forward strategy evaluation."""

    def __init__(
        self,
        db_path: str = DB_PATH,
        candle_store: Optional[ParquetCandleStore] = None,
        registry: Optional[InstrumentRegistry] = None,
    ):
        self.db_path = db_path
        self.candle_store = candle_store or ParquetCandleStore()
        self.registry = registry or InstrumentRegistry()
        self.benchmark_comp = ForwardBenchmarkComparison(self.candle_store)
        self.concentration_analyzer = ForwardConcentrationAnalysis(self.registry)

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def run_full_evaluation(self, starting_capital: float = 100000.0) -> Dict[str, Any]:
        """Executes full evaluation sequence with cryptographic and data validation gates."""
        eval_timestamp = datetime.now().isoformat()

        # 1. Manifest verification gate
        manifest_ok, manifest_msg = FrozenStrategyVerifier.verify_manifest()
        if not manifest_ok:
            return {
                "evaluation_timestamp": eval_timestamp,
                "manifest_status": "MANIFEST MISMATCH",
                "manifest_message": manifest_msg,
                "verdict_summary": {
                    "verdict": "MANIFEST MISMATCH",
                    "verdict_badge": "🔴 MANIFEST MISMATCH",
                    "rationale": manifest_msg,
                },
                "status": "HALTED",
            }

        # 2. Latest market data timestamp
        nifty_df = self.candle_store.load_candles("NSE:NIFTY50", "1d", "NSE")
        latest_data_ts = "UNKNOWN"
        if nifty_df is not None and not nifty_df.empty:
            latest_data_ts = str(nifty_df.iloc[-1]["timestamp"])

        # 3. Journal integrity and records loading
        completed_trades = []
        open_trades = []
        signals = []
        account_state = {
            "virtual_capital": starting_capital,
            "cash_balance": starting_capital,
            "realized_pnl": 0.0,
            "total_fees_paid": 0.0,
        }

        if os.path.exists(self.db_path):
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT * FROM trades WHERE status = 'CLOSED' ORDER BY exit_date ASC")
                completed_trades = [dict(r) for r in cursor.fetchall()]

                cursor.execute("SELECT * FROM trades WHERE status = 'OPEN' ORDER BY entry_date ASC")
                open_trades = [dict(r) for r in cursor.fetchall()]

                cursor.execute("SELECT * FROM signals ORDER BY signal_date ASC")
                signals = [dict(r) for r in cursor.fetchall()]

                cursor.execute("SELECT * FROM account_state WHERE id = 1")
                acc_row = cursor.fetchone()
                if acc_row:
                    account_state = dict(acc_row)

        # 4. Strict Forward Data Cutoff Validation
        cutoff_violations = []
        for t in completed_trades:
            e_date = str(t.get("entry_date", ""))[:10]
            if e_date <= DATA_CUTOFF_DATE:
                cutoff_violations.append(f"Trade {t.get('trade_id')} date {e_date} <= cutoff {DATA_CUTOFF_DATE}")

        for s in signals:
            s_date = str(s.get("signal_date", ""))[:10]
            if s_date <= DATA_CUTOFF_DATE:
                cutoff_violations.append(f"Signal {s.get('id')} date {s_date} <= cutoff {DATA_CUTOFF_DATE}")

        data_validation = {
            "cutoff_date": DATA_CUTOFF_DATE,
            "historical_cutoff_enforced": len(cutoff_violations) == 0,
            "cutoff_violations_count": len(cutoff_violations),
            "cutoff_violations": cutoff_violations[:5],
            "latest_market_data_timestamp": latest_data_ts,
            "is_fresh_data_available": latest_data_ts > DATA_CUTOFF_DATE if latest_data_ts != "UNKNOWN" else False,
        }

        # 5. Core Metric Calculations
        metrics = ForwardPerformanceMetrics.compute_all_metrics(completed_trades, starting_capital)

        # 6. Benchmark Comparison
        benchmark = self.benchmark_comp.evaluate_benchmark(
            completed_trades, open_trades, starting_capital, DATA_CUTOFF_DATE
        )

        # 7. Market Regime Analysis
        regimes = ForwardRegimeAnalysis.evaluate_regimes(completed_trades, signals)

        # 8. Sector & Stock Concentration Analysis
        concentration = self.concentration_analyzer.evaluate_concentration(completed_trades, signals)

        # 9. Statistical Validation & Confidence Intervals
        statistics = ForwardStatisticalValidator.compute_statistical_validation(completed_trades)

        # 10. Checkpoint & Final Verdict
        verdict = ForwardVerdictEngine.evaluate_verdict(
            manifest_ok=manifest_ok,
            trade_count=len(completed_trades),
            metrics=metrics,
            regimes=regimes,
            statistics=statistics,
        )

        return {
            "status": "SUCCESS",
            "evaluation_timestamp": eval_timestamp,
            "strategy": {
                "name": "ExpD_RegimeGated_ExpB",
                "version": "1.0.0-FROZEN",
                "manifest_path": MANIFEST_PATH,
                "manifest_status": "VERIFIED MATCH",
                "manifest_message": manifest_msg,
            },
            "data_validation": data_validation,
            "account_state": account_state,
            "trade_counts": {
                "completed": len(completed_trades),
                "open": len(open_trades),
                "signals": len(signals),
                "target_trades": 100,
            },
            "metrics": metrics,
            "benchmark": benchmark,
            "regimes": regimes,
            "concentration": concentration,
            "statistics": statistics,
            "verdict": verdict,
        }

    def export_summary_to_dataframe(self) -> pd.DataFrame:
        """Exports standardized evaluation metrics to DataFrame for UI and CSV consistency."""
        res = self.run_full_evaluation()
        metrics = res.get("metrics", {})
        fmt = metrics.get("formatted_displays", {})
        bench = res.get("benchmark", {})
        stat = res.get("statistics", {})

        records = [
            {"Metric": "Win Rate", "Value": fmt.get("win_rate", "N/A — NO COMPLETED TRADES")},
            {"Metric": "Profit Factor", "Value": fmt.get("profit_factor", "N/A — NO COMPLETED TRADES")},
            {"Metric": "Average Net Return", "Value": fmt.get("avg_net_return", "N/A — NO COMPLETED TRADES")},
            {"Metric": "Median Net Return", "Value": fmt.get("median_net_return", "N/A — NO COMPLETED TRADES")},
            {"Metric": "Mean Return 95% CI", "Value": stat.get("mean_return_ci_display", "N/A — INSUFFICIENT DATA")},
            {"Metric": "Win Rate 95% CI", "Value": stat.get("win_rate_ci_display", "N/A — INSUFFICIENT DATA")},
            {"Metric": "Sharpe Ratio", "Value": stat.get("sharpe_display", "N/A — INSUFFICIENT DATA")},
            {"Metric": "Expectancy", "Value": fmt.get("expectancy", "N/A — INSUFFICIENT DATA")},
            {"Metric": "Realized Net P&L", "Value": fmt.get("realized_net_pnl", "₹0.00")},
            {"Metric": "Total Transaction Costs", "Value": fmt.get("total_costs", "₹0.00")},
            {"Metric": "Maximum Drawdown", "Value": fmt.get("max_drawdown", "0.00%")},
            {"Metric": "NIFTY 50 Buy & Hold Return", "Value": bench.get("nifty50_buy_and_hold_return_display", "N/A — BENCHMARK DATA UNAVAILABLE")},
            {"Metric": "Selection Alpha", "Value": bench.get("selection_alpha_display", "SELECTION ALPHA: N/A — NO STRATEGY EXPOSURE")},
            {"Metric": "Cash Drag", "Value": bench.get("cash_drag_display", "N/A — BENCHMARK DATA UNAVAILABLE")},
        ]
        return pd.DataFrame(records)

    def export_summary_to_csv(self, target_path: str) -> str:
        """Exports evaluation summary directly to a CSV file."""
        df = self.export_summary_to_dataframe()
        os.makedirs(os.path.dirname(target_path), exist_ok=True)
        df.to_csv(target_path, index=False)
        return target_path

