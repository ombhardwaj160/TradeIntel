"""
Open Position Risk and Lifecycle Monitoring Engine.
Monitors active virtual paper-trading positions from data/phase12f/paper_trading_journal.db:
- Live price mark-to-market and unrealized P&L
- Exact distance to Stop-Loss and Target (INR and %)
- Risk state classification (NORMAL, APPROACHING STOP, STOP BREACHED, TARGET APPROACHING, HOLDING PERIOD EXPIRING)
- Estimated statutory exit costs (including DP charge)
- Holding duration and horizon boundary alerts
"""

import os
import sys
import sqlite3
from datetime import datetime, date
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.data.storage import ParquetCandleStore
from src.analysis.forward_paper_trading import DB_PATH
from src.risk.costs import calculate_indian_transaction_costs
from src.risk.models import ProductType


class PositionRiskMonitor:
    """Monitors open positions, mark-to-market metrics, and proximity to stop/target."""

    def __init__(self, db_path: str = DB_PATH, candle_store: Optional[ParquetCandleStore] = None):
        self.db_path = db_path
        self.candle_store = candle_store or ParquetCandleStore()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def get_open_position_assessments(self) -> List[Dict[str, Any]]:
        """Retrieves and enriches all active open positions with live market data."""
        if not os.path.exists(self.db_path):
            return []

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM trades WHERE status = 'OPEN'")
            open_rows = [dict(r) for r in cursor.fetchall()]

        assessments = []

        for row in open_rows:
            sym = row["symbol"]
            entry_p = float(row["entry_price"])
            stop_loss = float(row["stop_loss"])
            target = float(row["target"])
            qty = int(row["quantity"])
            entry_date_str = str(row["entry_date"])

            # Load latest candle
            df = self.candle_store.load_candles(f"NSE:{sym}", "1d", "NSE")
            if df is not None and not df.empty:
                latest_candle = df.iloc[-1]
                cur_price = float(latest_candle["close"])
                latest_date_str = str(latest_candle["timestamp"])[:10]

                # Compute holding days
                dates_list = [str(ts)[:10] for ts in df["timestamp"]]
                e_idx = dates_list.index(entry_date_str) if entry_date_str in dates_list else max(0, len(dates_list) - 2)
                cur_idx = len(dates_list) - 1
                holding_days = max(0, cur_idx - e_idx)
            else:
                cur_price = entry_p
                latest_date_str = entry_date_str
                holding_days = 0

            # Financial metrics
            invested_val = entry_p * qty
            current_val = cur_price * qty
            unrealized_gross = (cur_price - entry_p) * qty
            unrealized_gross_pct = ((cur_price - entry_p) / entry_p) * 100.0

            # Estimated exit costs
            costs = calculate_indian_transaction_costs(entry_p, cur_price, qty, ProductType.EQUITY_DELIVERY)
            est_exit_costs = round(costs.total_estimated_costs + 15.93, 2)  # + DP fee
            unrealized_net = round(unrealized_gross - est_exit_costs, 2)
            unrealized_net_pct = round((unrealized_net / invested_val) * 100.0, 2) if invested_val > 0 else 0.0

            # Distances to structural boundaries
            dist_to_stop_inr = round(cur_price - stop_loss, 2)
            dist_to_stop_pct = round(((cur_price - stop_loss) / cur_price) * 100.0, 2) if cur_price > 0 else 0.0

            dist_to_target_inr = round(target - cur_price, 2)
            dist_to_target_pct = round(((target - cur_price) / cur_price) * 100.0, 2) if cur_price > 0 else 0.0

            max_initial_risk_inr = round((entry_p - stop_loss) * qty, 2)

            # Risk indicator classification
            if cur_price <= stop_loss:
                risk_status = "STOP BREACHED"
                urgency = "CRITICAL"
            elif dist_to_stop_pct <= 0.6:
                risk_status = "APPROACHING STOP"
                urgency = "HIGH"
            elif dist_to_target_pct <= 0.6:
                risk_status = "TARGET APPROACHING"
                urgency = "POSITIVE"
            elif holding_days >= 4:
                risk_status = "HOLDING PERIOD EXPIRING"
                urgency = "WARNING"
            else:
                risk_status = "NORMAL"
                urgency = "NORMAL"

            assessments.append({
                "trade_id": row["trade_id"],
                "symbol": sym,
                "direction": row["direction"],
                "entry_date": entry_date_str,
                "latest_date": latest_date_str,
                "entry_price": entry_p,
                "current_price": cur_price,
                "quantity": qty,
                "invested_capital_inr": round(invested_val, 2),
                "current_value_inr": round(current_val, 2),
                "unrealized_gross_inr": round(unrealized_gross, 2),
                "unrealized_gross_pct": round(unrealized_gross_pct, 2),
                "estimated_exit_costs_inr": est_exit_costs,
                "unrealized_net_pnl_inr": unrealized_net,
                "unrealized_net_pnl_pct": unrealized_net_pct,
                "stop_loss": stop_loss,
                "target": target,
                "dist_to_stop_inr": dist_to_stop_inr,
                "dist_to_stop_pct": dist_to_stop_pct,
                "dist_to_target_inr": dist_to_target_inr,
                "dist_to_target_pct": dist_to_target_pct,
                "max_initial_risk_inr": max_initial_risk_inr,
                "holding_days": holding_days,
                "max_horizon_days": 5,
                "risk_status": risk_status,
                "urgency": urgency,
            })

        return assessments

    def get_portfolio_exposure_summary(self) -> Dict[str, Any]:
        """Calculates total invested capital, cash balance, and total unrealized P&L."""
        if not os.path.exists(self.db_path):
            return {"virtual_capital": 100000.0, "cash_balance": 100000.0, "invested_capital": 0.0, "unrealized_pnl": 0.0}

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM account_state WHERE id = 1")
            acc = dict(cursor.fetchone())

        positions = self.get_open_position_assessments()
        tot_invested = sum(p["invested_capital_inr"] for p in positions)
        tot_unrealized_net = sum(p["unrealized_net_pnl_inr"] for p in positions)
        cur_equity = acc["cash_balance"] + sum(p["current_value_inr"] for p in positions)

        return {
            "virtual_capital": acc["virtual_capital"],
            "current_virtual_equity": round(cur_equity, 2),
            "cash_balance": acc["cash_balance"],
            "invested_capital": round(tot_invested, 2),
            "realized_pnl": acc["realized_pnl"],
            "total_unrealized_pnl": round(tot_unrealized_net, 2),
            "total_net_pnl": round(acc["realized_pnl"] + tot_unrealized_net, 2),
            "open_position_count": len(positions),
            "max_positions": 5,
            "capital_utilization_pct": round((tot_invested / acc["virtual_capital"]) * 100.0, 1) if acc["virtual_capital"] > 0 else 0.0,
        }
