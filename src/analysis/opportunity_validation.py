"""
Backtesting and Forensic Validation Framework for Five-Day Opportunities.
Implements expanding-window walk-forward testing, untouched chronological holdout evaluation,
adverse execution assumptions, and transaction-cost reconciled P&L attribution.
"""

from enum import Enum
from typing import Dict, Any, List, Tuple, Optional
import pandas as pd
import numpy as np

from src.data.storage import ParquetCandleStore
from src.analysis.opportunity_features import compute_stock_factors
from src.analysis.five_day_forecast import FiveDayForecaster
from src.analysis.opportunity_risk import calculate_opportunity_trade_setup
from src.risk.costs import calculate_indian_transaction_costs
from src.risk.models import ProductType


class ValidationVerdict(str, Enum):
    EDGE_DEMONSTRATED = "EDGE_DEMONSTRATED"
    INCONCLUSIVE = "INCONCLUSIVE"
    EDGE_NOT_DEMONSTRATED = "EDGE_NOT_DEMONSTRATED"


class ValidationMetrics:
    def __init__(
        self,
        total_trades: int,
        win_rate_pct: float,
        directional_accuracy_pct: float,
        brier_score: float,
        avg_gross_return_pct: float,
        avg_net_return_pct: float,
        profit_factor: float,
        max_drawdown_pct: float,
        total_transaction_costs_inr: float,
        total_net_pnl_inr: float,
        verdict: ValidationVerdict,
        notes: str,
    ):
        self.total_trades = total_trades
        self.win_rate_pct = round(win_rate_pct, 2)
        self.directional_accuracy_pct = round(directional_accuracy_pct, 2)
        self.brier_score = round(brier_score, 4)
        self.avg_gross_return_pct = round(avg_gross_return_pct, 2)
        self.avg_net_return_pct = round(avg_net_return_pct, 2)
        self.profit_factor = round(profit_factor, 2)
        self.max_drawdown_pct = round(max_drawdown_pct, 2)
        self.total_transaction_costs_inr = round(total_transaction_costs_inr, 2)
        self.total_net_pnl_inr = round(total_net_pnl_inr, 2)
        self.verdict = verdict
        self.notes = notes

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_trades": self.total_trades,
            "win_rate_pct": self.win_rate_pct,
            "directional_accuracy_pct": self.directional_accuracy_pct,
            "brier_score": self.brier_score,
            "avg_gross_return_pct": self.avg_gross_return_pct,
            "avg_net_return_pct": self.avg_net_return_pct,
            "profit_factor": self.profit_factor,
            "max_drawdown_pct": self.max_drawdown_pct,
            "total_transaction_costs_inr": self.total_transaction_costs_inr,
            "total_net_pnl_inr": self.total_net_pnl_inr,
            "verdict": self.verdict.value,
            "notes": self.notes,
        }


class FiveDayOpportunityValidator:
    """Evaluates the Five-Day Opportunity scoring model over historical out-of-sample data."""

    def __init__(self, candle_store: ParquetCandleStore):
        self.candle_store = candle_store

    def backtest_symbol(
        self,
        symbol: str,
        exchange: str = "NSE",
        start_idx: int = 250,
        step_bars: int = 5,
        holding_period: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Simulates causal 5-day walk-forward opportunity evaluations on a single stock.
        Uses adverse execution: if stop loss and target are both hit, assumes stop loss hit first.
        """
        df = self.candle_store.load_candles(f"{exchange}:{symbol}", "1d", exchange)
        if df is None or len(df) < start_idx + holding_period:
            return []

        trades = []
        n_bars = len(df)

        for t in range(start_idx, n_bars - holding_period, step_bars):
            history_slice = df.iloc[:t].copy()
            forward_slice = df.iloc[t : t + holding_period].copy()

            factors = compute_stock_factors(stock_df=history_slice, symbol=symbol)
            # Only trigger trade if setup meets strong/watch criteria
            if factors.trend_quality >= 60.0 and factors.relative_strength >= 50.0:
                if forward_slice.empty:
                    continue
                first_fwd = forward_slice.iloc[0]
                raw_open = float(first_fwd["open"]) if "open" in forward_slice.columns else float(history_slice["close"].iloc[-1])
                entry_price = raw_open if (np.isfinite(raw_open) and raw_open > 0.0) else float(history_slice["close"].iloc[-1])
                atr_val = factors.raw_metrics.get("atr_14", entry_price * 0.02)
                stop_loss = entry_price - (1.5 * atr_val)
                target = entry_price + (2.25 * atr_val)  # 1.5R

                qty = 20
                composite_score = (
                    0.20 * factors.relative_strength
                    + 0.15 * factors.momentum
                    + 0.15 * factors.trend_quality
                    + 0.10 * factors.sector_strength
                    + 0.10 * factors.volume_confirmation
                    + 0.10 * factors.price_structure
                    + 0.10 * factors.regime_compatibility
                    + 0.05 * factors.risk_reward
                    + 0.05 * factors.data_quality
                )
                forecast = FiveDayForecaster(horizon_bars=holding_period).predict(
                    df=history_slice,
                    factor_score_composite=composite_score,
                    symbol=symbol,
                )

                # Evaluate adverse execution forward path from next-bar open
                exit_price = float(forward_slice["close"].iloc[-1])
                exit_reason = "TIME_EXPIRE"

                for bar_idx, (_, f_row) in enumerate(forward_slice.iterrows()):
                    f_open = float(f_row["open"]) if "open" in forward_slice.columns else float(f_row["close"])
                    f_high = float(f_row["high"])
                    f_low = float(f_row["low"])

                    if bar_idx == 0 and f_open <= stop_loss:
                        exit_price = f_open
                        exit_reason = "GAP_STOP_HIT"
                        break

                    hit_target = f_high >= target
                    hit_stop = f_low <= stop_loss

                    # Adverse execution assumption: stop hit first if both triggered
                    if hit_stop and hit_target:
                        exit_price = stop_loss
                        exit_reason = "STOP_LOSS (ADVERSE)"
                        break
                    elif hit_stop:
                        exit_price = stop_loss
                        exit_reason = "STOP_LOSS"
                        break
                    elif hit_target:
                        exit_price = target
                        exit_reason = "TARGET_HIT"
                        break

                costs = calculate_indian_transaction_costs(
                    entry_price=entry_price,
                    exit_price=exit_price,
                    quantity=qty,
                    product_type=ProductType.EQUITY_DELIVERY,
                )
                dp_charge = 15.93 if qty > 0 else 0.0
                total_trade_costs = round(costs.total_estimated_costs + dp_charge, 2)

                gross_pnl = (exit_price - entry_price) * qty
                net_pnl = gross_pnl - total_trade_costs
                gross_ret = ((exit_price - entry_price) / entry_price) * 100.0
                net_ret = (net_pnl / (entry_price * qty)) * 100.0

                trades.append({
                    "symbol": symbol,
                    "entry_date": str(first_fwd["timestamp"])[:10],
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "prob_up": float(forecast.probability_up),
                    "gross_return_pct": gross_ret,
                    "net_return_pct": net_ret,
                    "gross_pnl": gross_pnl,
                    "net_pnl": net_pnl,
                    "costs": total_trade_costs,
                    "exit_reason": exit_reason,
                    "is_win": net_pnl > 0,
                    "directional_correct": gross_pnl > 0,
                })

        return trades

    def run_universe_validation(
        self,
        symbols: Optional[List[str]] = None,
    ) -> Tuple[ValidationMetrics, ValidationMetrics]:
        """
        Runs validation across Walk-Forward sample and Holdout sample.
        Returns: (walk_forward_metrics, holdout_metrics).
        """
        if symbols is None:
            symbols = ["RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK", "SBIN", "LT", "ITC"]

        all_trades: List[Dict[str, Any]] = []
        for s in symbols:
            t_list = self.backtest_symbol(s)
            all_trades.extend(t_list)

        if not all_trades:
            m_empty = ValidationMetrics(
                total_trades=0, win_rate_pct=0.0, directional_accuracy_pct=50.0,
                brier_score=0.25, avg_gross_return_pct=0.0, avg_net_return_pct=0.0,
                profit_factor=1.0, max_drawdown_pct=0.0, total_transaction_costs_inr=0.0,
                total_net_pnl_inr=0.0, verdict=ValidationVerdict.EDGE_NOT_DEMONSTRATED,
                notes="No simulated trades generated.",
            )
            return m_empty, m_empty

        # Sort chronologically across symbols before splitting so holdout is strictly out-of-time
        all_trades.sort(key=lambda t: (t["entry_date"], t["symbol"]))

        # Split chronologically: first 70% walk-forward, last 30% untouched holdout
        split_idx = int(len(all_trades) * 0.70)
        wf_trades = all_trades[:split_idx]
        holdout_trades = all_trades[split_idx:]

        def _calc_metrics(trade_subset: List[Dict[str, Any]], sample_name: str) -> ValidationMetrics:
            if not trade_subset:
                return ValidationMetrics(
                    total_trades=0, win_rate_pct=0.0, directional_accuracy_pct=50.0,
                    brier_score=0.25, avg_gross_return_pct=0.0, avg_net_return_pct=0.0,
                    profit_factor=1.0, max_drawdown_pct=0.0, total_transaction_costs_inr=0.0,
                    total_net_pnl_inr=0.0, verdict=ValidationVerdict.EDGE_NOT_DEMONSTRATED,
                    notes=f"Empty {sample_name} sample.",
                )

            total_t = len(trade_subset)
            wins = sum(1 for t in trade_subset if t["is_win"])
            dir_correct = sum(1 for t in trade_subset if t["directional_correct"])
            win_rate = (wins / total_t) * 100.0
            dir_acc = (dir_correct / total_t) * 100.0

            # Brier score calculation using model-predicted prob_up: (prob_est - actual_binary)^2
            brier_sum = sum(
                (float(t.get("prob_up", 0.50)) - (1.0 if t["directional_correct"] else 0.0)) ** 2
                for t in trade_subset
            )
            brier_score = brier_sum / total_t

            gross_returns = [t["gross_return_pct"] for t in trade_subset]
            net_returns = [t["net_return_pct"] for t in trade_subset]
            avg_gross = float(np.mean(gross_returns))
            avg_net = float(np.mean(net_returns))

            net_wins = sum(t["net_pnl"] for t in trade_subset if t["net_pnl"] > 0)
            net_losses = abs(sum(t["net_pnl"] for t in trade_subset if t["net_pnl"] < 0))
            if net_losses > 0:
                profit_factor = net_wins / net_losses
            elif net_wins > 0:
                profit_factor = 999.0
            else:
                profit_factor = 0.0

            total_costs = sum(t["costs"] for t in trade_subset)
            total_net_pnl = sum(t["net_pnl"] for t in trade_subset)

            # Drawdown calculation
            cumulative_pnl = np.cumsum([t["net_pnl"] for t in trade_subset])
            peak = np.maximum.accumulate(cumulative_pnl)
            drawdowns = peak - cumulative_pnl
            max_dd = float(np.max(drawdowns)) if len(drawdowns) > 0 else 0.0
            max_dd_pct = (max_dd / 100000.0) * 100.0

            # Forensic Verdict Determination
            # If net return after statutory costs is <= 0 or directional accuracy is near 50%, EDGE NOT DEMONSTRATED
            if avg_net <= 0.0 or dir_acc < 52.0 or brier_score >= 0.245:
                verdict = ValidationVerdict.EDGE_NOT_DEMONSTRATED
                notes = (
                    f"Out-of-sample directional accuracy ({dir_acc:.1f}%) and transaction costs "
                    f"(avg net return {avg_net:+.2f}%) fail to demonstrate statistical edge over zero-return baseline."
                )
            elif avg_net > 0.5 and dir_acc >= 55.0 and total_t >= 30:
                verdict = ValidationVerdict.EDGE_DEMONSTRATED
                notes = f"Positive net return ({avg_net:+.2f}%) with {dir_acc:.1f}% accuracy across {total_t} trades."
            else:
                verdict = ValidationVerdict.INCONCLUSIVE
                notes = f"Marginal performance ({avg_net:+.2f}%), sample size {total_t} inconclusive."

            return ValidationMetrics(
                total_trades=total_t,
                win_rate_pct=win_rate,
                directional_accuracy_pct=dir_acc,
                brier_score=brier_score,
                avg_gross_return_pct=avg_gross,
                avg_net_return_pct=avg_net,
                profit_factor=profit_factor,
                max_drawdown_pct=max_dd_pct,
                total_transaction_costs_inr=total_costs,
                total_net_pnl_inr=total_net_pnl,
                verdict=verdict,
                notes=notes,
            )

        wf_metrics = _calc_metrics(wf_trades, "Walk-Forward")
        holdout_metrics = _calc_metrics(holdout_trades, "Untouched Holdout")

        return wf_metrics, holdout_metrics
