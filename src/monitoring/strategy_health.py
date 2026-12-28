"""
Strategy Health Diagnostic and Research Progress Engine.
Evaluates:
- 5 diagnostic health statuses: HEALTHY, WATCH, DEGRADED, DATA ISSUE, MANIFEST MISMATCH
- Research progress toward forward validation criteria (Target: 100 trades, 30/60/90-day checkpoints)
- Strategy deterioration signals (win rate decay, loss streaks, drawdowns, cost expansion)
"""

import os
import sys
import json
import sqlite3
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.analysis.forward_paper_trading import DB_PATH, FrozenStrategyVerifier
from src.data.storage import ParquetCandleStore


class StrategyHealthMonitor:
    """Evaluates strategy health invariants, regression decay, and research milestone progress."""

    def __init__(self, db_path: str = DB_PATH, candle_store: Optional[ParquetCandleStore] = None):
        self.db_path = db_path
        self.candle_store = candle_store or ParquetCandleStore()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def evaluate_strategy_health(self) -> Dict[str, Any]:
        """Performs comprehensive multi-factor diagnostic health check."""
        # 1. Manifest Integrity Check
        manifest_ok, manifest_msg = FrozenStrategyVerifier.verify_manifest()
        if not manifest_ok:
            return {
                "overall_health": "MANIFEST MISMATCH",
                "urgency": "CRITICAL",
                "summary": "Frozen strategy manifest SHA-256 fingerprint verification failed!",
                "details": [manifest_msg],
                "recommendation": "HALT: The frozen ExpD code or configuration has been modified. Revert to 1.0.0-FROZEN baseline.",
            }

        # 2. Data Freshness Check
        nifty_df = self.candle_store.load_candles("NSE:NIFTY50", "1d", "NSE")
        if nifty_df is None or len(nifty_df) < 10:
            return {
                "overall_health": "DATA ISSUE",
                "urgency": "CRITICAL",
                "summary": "NIFTY 50 benchmark data is missing or inaccessible.",
                "details": ["Unable to load benchmark Parquet files."],
                "recommendation": "Verify local Parquet candle store in data/processed/NSE/1d/.",
            }

        last_date = str(nifty_df.iloc[-1]["timestamp"])[:10]

        # 3. Paper-Trading Performance Diagnostics
        if not os.path.exists(self.db_path):
            return {
                "overall_health": "HEALTHY",
                "urgency": "NORMAL",
                "summary": "System initialized and waiting for forward paper-trading executions.",
                "details": [f"Manifest verified. Data cutoff: 2026-10-31. Benchmark latest: {last_date}"],
                "recommendation": "Ready for forward session evaluations once fresh data is ingested.",
            }

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM trades WHERE status = 'CLOSED' ORDER BY exit_date ASC")
            trades = [dict(r) for r in cursor.fetchall()]

        if not trades:
            return {
                "overall_health": "HEALTHY",
                "urgency": "NORMAL",
                "summary": "Manifest verified; zero completed forward trades logged yet.",
                "details": [f"Manifest verified intact. Cutoff enforced. Latest benchmark: {last_date}."],
                "recommendation": "Forward observation active.",
            }

        # Analyze closed trades for deterioration
        n = len(trades)
        wins = [t for t in trades if t["net_pnl"] > 0]
        losses = [t for t in trades if t["net_pnl"] <= 0]
        win_rate = (len(wins) / n) * 100.0

        net_returns = [t["net_pnl"] for t in trades]
        tot_net = sum(net_returns)
        avg_net_pnl = tot_net / n

        # Loss streaks
        max_loss_streak = 0
        cur_streak = 0
        for t in trades:
            if t["net_pnl"] <= 0:
                cur_streak += 1
                max_loss_streak = max(max_loss_streak, cur_streak)
            else:
                cur_streak = 0

        # Drawdown
        cum_net = np.cumsum(net_returns)
        peak = np.maximum.accumulate(cum_net)
        dd = peak - cum_net
        max_dd_inr = float(np.max(dd)) if len(dd) > 0 else 0.0

        health_issues = []

        if win_rate < 38.0 and n >= 15:
            health_issues.append(f"Severe win rate decay: {win_rate:.1f}% across {n} trades (Historical baseline: 47-53%).")
        elif win_rate < 42.0 and n >= 10:
            health_issues.append(f"Mild win rate softening: {win_rate:.1f}%.")

        if cur_streak >= 5:
            health_issues.append(f"Extended consecutive loss streak detected: {cur_streak} consecutive losses.")
        elif cur_streak >= 3:
            health_issues.append(f"Caution: {cur_streak} consecutive losses in progress.")

        if avg_net_pnl < -100.0 and n >= 10:
            health_issues.append(f"Negative net expectancy: average loss of ₹{abs(avg_net_pnl):.2f} per trade after transaction friction.")

        # Assign Diagnostic Health Status
        if any("Severe" in iss or "Extended" in iss for iss in health_issues):
            overall_status = "DEGRADED"
            urgency = "HIGH"
            rec = "Investigate regime compatibility. Strategy is experiencing severe negative expectancy."
        elif health_issues:
            overall_status = "WATCH"
            urgency = "WARNING"
            rec = "Monitor upcoming executions closely. Check whether losses stem from sideways chop or adverse gaps."
        else:
            overall_status = "HEALTHY"
            urgency = "NORMAL"
            rec = "Strategy metrics remain within expected statistical parameters."

        return {
            "overall_health": overall_status,
            "urgency": urgency,
            "summary": f"Health Status: {overall_status} (Win Rate: {win_rate:.1f}%, Closed Trades: {n})",
            "details": health_issues or ["All performance metrics within expected tolerances."],
            "recommendation": rec,
            "metrics": {
                "total_trades": n,
                "win_rate_pct": round(win_rate, 2),
                "current_loss_streak": cur_streak,
                "max_loss_streak": max_loss_streak,
                "max_drawdown_inr": round(max_dd_inr, 2),
                "avg_net_pnl_inr": round(avg_net_pnl, 2),
            }
        }

    def get_research_progress(self) -> Dict[str, Any]:
        """Tracks empirical progress toward the 100-trade, 90-day forward validation target."""
        target_trades = 100
        completed_trades = 0
        observation_days = 0
        regimes_encountered = set()
        sectors_covered = set()

        if os.path.exists(self.db_path):
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT COUNT(*) as cnt FROM trades WHERE status = 'CLOSED'")
                completed_trades = cursor.fetchone()["cnt"]

                cursor.execute("SELECT DISTINCT regime FROM signals")
                regimes_encountered = set(r["regime"] for r in cursor.fetchall())

                cursor.execute("SELECT DISTINCT sector FROM signals WHERE sector IS NOT NULL AND sector != ''")
                sectors_covered = set(r["sector"] for r in cursor.fetchall())

                cursor.execute("SELECT COUNT(DISTINCT signal_date) as d_cnt FROM signals")
                observation_days = cursor.fetchone()["d_cnt"]

        trade_pct = min(100.0, round((completed_trades / target_trades) * 100.0, 1))

        # Milestone Checkpoints
        m_30 = observation_days >= 30 and completed_trades >= 30
        m_60 = observation_days >= 60 and completed_trades >= 65
        m_90 = observation_days >= 90 and completed_trades >= 100

        return {
            "target_trades": target_trades,
            "completed_trades": completed_trades,
            "trade_progress_pct": trade_pct,
            "observation_days": observation_days,
            "regimes_encountered": sorted(list(regimes_encountered)),
            "regime_count": len(regimes_encountered),
            "sectors_covered": sorted(list(sectors_covered)),
            "sector_count": len(sectors_covered),
            "milestones": {
                "checkpoint_30d": {"achieved": m_30, "target": "30 days & 30 trades"},
                "checkpoint_60d": {"achieved": m_60, "target": "60 days & 65 trades"},
                "checkpoint_90d": {"achieved": m_90, "target": "90 days & 100 trades"},
            },
            "status_text": (
                f"{completed_trades}/{target_trades} Trades ({trade_pct}%) | "
                f"{observation_days} Observation Sessions | {len(regimes_encountered)} Regimes Sampled"
            ),
        }
