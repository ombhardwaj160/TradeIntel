"""
Performance Metrics Engine for Forward Strategy Evaluation (Phase 12H / 12H.1).
Computes return statistics, trade distribution, risk profiles, and itemized Indian statutory friction.
Implements strict zero-sample auditing: undefined statistical metrics display explicit N/A banners
rather than misleading numeric zeros.
"""

from typing import Dict, List, Any, Optional
import math
import numpy as np
import pandas as pd


class ForwardPerformanceMetrics:
    """Computes comprehensive trade performance and cost attribution metrics."""

    @staticmethod
    def compute_all_metrics(
        trades: List[Dict[str, Any]],
        starting_capital: float = 100000.0,
    ) -> Dict[str, Any]:
        """Calculates returns, trade statistics, risk, and cost attribution."""
        n_trades = len(trades)
        if n_trades == 0:
            return ForwardPerformanceMetrics._empty_metrics(starting_capital)

        df = pd.DataFrame(trades)

        # Ensure numeric columns
        for col in [
            "entry_price", "exit_price", "quantity", "gross_pnl", "net_pnl",
            "brokerage", "stt", "exchange_charges", "gst", "sebi_charges",
            "stamp_duty", "dp_charges", "slippage", "total_costs",
            "holding_period_days", "mae_pct", "mfe_pct"
        ]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
            else:
                df[col] = 0.0

        # Trade returns %
        df["trade_gross_return_pct"] = np.where(
            df["entry_price"] * df["quantity"] > 0,
            (df["gross_pnl"] / (df["entry_price"] * df["quantity"])) * 100.0,
            0.0
        )
        df["trade_net_return_pct"] = np.where(
            df["entry_price"] * df["quantity"] > 0,
            (df["net_pnl"] / (df["entry_price"] * df["quantity"])) * 100.0,
            0.0
        )

        # 1. Returns
        total_gross_pnl = float(df["gross_pnl"].sum())
        total_net_pnl = float(df["net_pnl"].sum())
        avg_gross_return_pct = float(df["trade_gross_return_pct"].mean())
        avg_net_return_pct = float(df["trade_net_return_pct"].mean())
        median_net_return_pct = float(df["trade_net_return_pct"].median())
        cumulative_net_return_pct = float((total_net_pnl / starting_capital) * 100.0)

        # Monthly Net Return
        monthly_returns = {}
        if "exit_date" in df.columns:
            df["month"] = df["exit_date"].astype(str).str.slice(0, 7)
            for m, m_group in df.groupby("month"):
                m_net = float(m_group["net_pnl"].sum())
                monthly_returns[m] = {
                    "net_pnl": round(m_net, 2),
                    "return_pct": round((m_net / starting_capital) * 100.0, 2),
                    "trades": int(len(m_group)),
                }

        # 2. Trade Statistics
        winners = df[df["net_pnl"] > 0]
        losers = df[df["net_pnl"] <= 0]
        n_winners = len(winners)
        n_losers = len(losers)
        win_rate_pct = float((n_winners / n_trades) * 100.0)

        avg_winning_trade_inr = float(winners["net_pnl"].mean()) if n_winners > 0 else 0.0
        avg_losing_trade_inr = float(losers["net_pnl"].mean()) if n_losers > 0 else 0.0
        largest_win_inr = float(df["net_pnl"].max()) if n_trades > 0 else 0.0
        largest_loss_inr = float(df["net_pnl"].min()) if n_trades > 0 else 0.0

        sum_win_pnl = float(winners["net_pnl"].sum())
        sum_loss_pnl = float(losers["net_pnl"].sum())
        if abs(sum_loss_pnl) > 1e-9:
            profit_factor = round(abs(sum_win_pnl) / abs(sum_loss_pnl), 2)
            pf_display = f"{profit_factor:.2f}"
        elif sum_win_pnl > 0:
            profit_factor = 999.0
            pf_display = "N/A — NO LOSING TRADES"
        else:
            profit_factor = 0.0
            pf_display = "0.00"

        avg_holding_period = float(df["holding_period_days"].mean())

        # Expectancy = (Win Rate * Avg Win) + (Loss Rate * Avg Loss)
        win_prob = n_winners / n_trades
        loss_prob = n_losers / n_trades
        expectancy_inr = (win_prob * avg_winning_trade_inr) + (loss_prob * avg_losing_trade_inr)

        # 3. Risk Metrics
        equity_curve = [starting_capital]
        current_eq = starting_capital
        for pnl in df["net_pnl"]:
            current_eq += pnl
            equity_curve.append(current_eq)

        peak = equity_curve[0]
        max_dd_pct = 0.0
        for eq in equity_curve:
            if eq > peak:
                peak = eq
            dd = ((peak - eq) / peak) * 100.0 if peak > 0 else 0.0
            if dd > max_dd_pct:
                max_dd_pct = dd

        # Max consecutive losses
        max_cons_losses = 0
        current_loss_streak = 0
        for pnl in df["net_pnl"]:
            if pnl <= 0:
                current_loss_streak += 1
                if current_loss_streak > max_cons_losses:
                    max_cons_losses = current_loss_streak
            else:
                current_loss_streak = 0

        # Return Volatility & Sharpe
        net_returns_arr = df["trade_net_return_pct"].values
        return_volatility_pct = float(np.std(net_returns_arr, ddof=1)) if n_trades > 1 else None
        sharpe_ratio = None
        sharpe_note = "N/A — INSUFFICIENT DATA (Requires n >= 10 trades)"
        sharpe_display = "N/A — INSUFFICIENT DATA"

        if n_trades >= 10 and return_volatility_pct is not None and return_volatility_pct > 1e-6:
            annualization_factor = math.sqrt(252.0 / max(1.0, avg_holding_period))
            sharpe_ratio = float((avg_net_return_pct / return_volatility_pct) * annualization_factor)
            sharpe_note = "Annualized trade-based Sharpe approximation."
            sharpe_display = f"{sharpe_ratio:.2f}"

        # MAE and MFE
        avg_mae_pct = float(df["mae_pct"].mean())
        max_mae_pct = float(df["mae_pct"].max()) if n_trades > 0 else 0.0
        avg_mfe_pct = float(df["mfe_pct"].mean())
        max_mfe_pct = float(df["mfe_pct"].max()) if n_trades > 0 else 0.0

        # 4. Costs Itemization
        cost_brokerage = float(df["brokerage"].sum())
        cost_stt = float(df["stt"].sum())
        cost_exchange = float(df["exchange_charges"].sum())
        cost_gst = float(df["gst"].sum())
        cost_sebi = float(df["sebi_charges"].sum())
        cost_stamp = float(df["stamp_duty"].sum())
        cost_dp = float(df["dp_charges"].sum())
        cost_slippage = float(df["slippage"].sum())
        total_costs = float(df["total_costs"].sum())

        return {
            "returns": {
                "gross_pnl_inr": round(total_gross_pnl, 2),
                "net_pnl_inr": round(total_net_pnl, 2),
                "avg_gross_return_pct": round(avg_gross_return_pct, 2),
                "avg_net_return_pct": round(avg_net_return_pct, 2),
                "median_net_return_pct": round(median_net_return_pct, 2),
                "cumulative_net_return_pct": round(cumulative_net_return_pct, 2),
                "monthly_net_returns": monthly_returns,
            },
            "trade_statistics": {
                "total_completed_trades": n_trades,
                "winning_trades": n_winners,
                "losing_trades": n_losers,
                "win_rate_pct": round(win_rate_pct, 2),
                "avg_winning_trade_inr": round(avg_winning_trade_inr, 2),
                "avg_losing_trade_inr": round(avg_losing_trade_inr, 2),
                "largest_win_inr": round(largest_win_inr, 2),
                "largest_loss_inr": round(largest_loss_inr, 2),
                "profit_factor": profit_factor,
                "avg_holding_period_days": round(avg_holding_period, 1),
                "expectancy_inr": round(expectancy_inr, 2),
            },
            "risk": {
                "max_drawdown_pct": round(max_dd_pct, 2),
                "max_consecutive_losses": max_cons_losses,
                "daily_portfolio_risk_pct": 2.0,
                "avg_mae_pct": round(avg_mae_pct, 2),
                "max_mae_pct": round(max_mae_pct, 2),
                "avg_mfe_pct": round(avg_mfe_pct, 2),
                "max_mfe_pct": round(max_mfe_pct, 2),
                "return_volatility_pct": round(return_volatility_pct, 2) if return_volatility_pct is not None else None,
                "sharpe_ratio": round(sharpe_ratio, 2) if sharpe_ratio is not None else None,
                "sharpe_note": sharpe_note,
            },
            "costs": {
                "brokerage_inr": round(cost_brokerage, 2),
                "stt_inr": round(cost_stt, 2),
                "exchange_charges_inr": round(cost_exchange, 2),
                "gst_inr": round(cost_gst, 2),
                "sebi_charges_inr": round(cost_sebi, 2),
                "stamp_duty_inr": round(cost_stamp, 2),
                "dp_charges_inr": round(cost_dp, 2),
                "slippage_inr": round(cost_slippage, 2),
                "total_costs_inr": round(total_costs, 2),
                "friction_drag_pct": round(avg_gross_return_pct - avg_net_return_pct, 2),
            },
            "formatted_displays": {
                "win_rate": f"{win_rate_pct:.1f}%",
                "profit_factor": pf_display,
                "avg_net_return": f"{avg_net_return_pct:+.2f}%",
                "median_net_return": f"{median_net_return_pct:+.2f}%",
                "sharpe_ratio": sharpe_display,
                "expectancy": f"₹{expectancy_inr:+,.2f}",
                "realized_net_pnl": f"₹{total_net_pnl:+,.2f}",
                "realized_gross_pnl": f"₹{total_gross_pnl:+,.2f}",
                "total_costs": f"₹{total_costs:,.2f}",
                "max_drawdown": f"{max_dd_pct:.2f}%",
            },
        }

    @staticmethod
    def _empty_metrics(starting_capital: float = 100000.0) -> Dict[str, Any]:
        """Strictly formatted metrics when completed trades sample size n = 0."""
        return {
            "returns": {
                "gross_pnl_inr": 0.0,
                "net_pnl_inr": 0.0,
                "avg_gross_return_pct": None,
                "avg_net_return_pct": None,
                "median_net_return_pct": None,
                "cumulative_net_return_pct": 0.0,
                "monthly_net_returns": {},
            },
            "trade_statistics": {
                "total_completed_trades": 0,
                "winning_trades": 0,
                "losing_trades": 0,
                "win_rate_pct": None,
                "avg_winning_trade_inr": None,
                "avg_losing_trade_inr": None,
                "largest_win_inr": None,
                "largest_loss_inr": None,
                "profit_factor": None,
                "avg_holding_period_days": None,
                "expectancy_inr": None,
            },
            "risk": {
                "max_drawdown_pct": 0.0,
                "max_consecutive_losses": 0,
                "daily_portfolio_risk_pct": 2.0,
                "avg_mae_pct": None,
                "max_mae_pct": None,
                "avg_mfe_pct": None,
                "max_mfe_pct": None,
                "return_volatility_pct": None,
                "sharpe_ratio": None,
                "sharpe_note": "N/A — INSUFFICIENT DATA (Requires completed trades)",
            },
            "costs": {
                "brokerage_inr": 0.0,
                "stt_inr": 0.0,
                "exchange_charges_inr": 0.0,
                "gst_inr": 0.0,
                "sebi_charges_inr": 0.0,
                "stamp_duty_inr": 0.0,
                "dp_charges_inr": 0.0,
                "slippage_inr": 0.0,
                "total_costs_inr": 0.0,
                "friction_drag_pct": None,
            },
            "formatted_displays": {
                "win_rate": "N/A — NO COMPLETED TRADES",
                "profit_factor": "N/A — NO COMPLETED TRADES",
                "avg_net_return": "N/A — NO COMPLETED TRADES",
                "median_net_return": "N/A — NO COMPLETED TRADES",
                "mean_return_ci": "N/A — INSUFFICIENT DATA",
                "win_rate_ci": "N/A — INSUFFICIENT DATA",
                "sharpe_ratio": "N/A — INSUFFICIENT DATA",
                "expectancy": "N/A — INSUFFICIENT DATA",
                "realized_net_pnl": "₹0.00",
                "realized_gross_pnl": "₹0.00",
                "total_costs": "₹0.00",
                "max_drawdown": "0.00%",
            },
        }
