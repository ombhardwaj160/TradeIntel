"""
Statistical Analysis and Confidence Interval Engine (Phase 12H / 12H.1).
Computes Wilson score intervals for win rates, Student's t intervals with overlapping-period
autocorrelation adjustments for net returns, and enforces strict zero-sample/small-sample displays.
"""

from typing import Dict, List, Any, Tuple, Optional
import math
import numpy as np
import pandas as pd


class ForwardStatisticalValidator:
    """Computes statistical confidence intervals and analyzes dependency in trade series."""

    @staticmethod
    def compute_statistical_validation(
        trades: List[Dict[str, Any]],
        confidence_level: float = 0.95,
    ) -> Dict[str, Any]:
        """Calculates confidence intervals, autocorrelation adjustments, and sample warnings."""
        n_trades = len(trades)
        if n_trades == 0:
            return ForwardStatisticalValidator._empty_validation()

        # Net returns
        net_returns = []
        for t in trades:
            entry_p = float(t.get("entry_price", 0.0))
            qty = int(t.get("quantity", 1))
            net_pnl = float(t.get("net_pnl", 0.0))
            base = entry_p * qty
            ret = (net_pnl / base * 100.0) if base > 0 else 0.0
            net_returns.append(ret)

        net_returns_arr = np.array(net_returns)
        winners_count = sum(1 for r in net_returns if r > 0)
        win_rate = winners_count / n_trades

        # 1. Wilson Score Interval for Win Rate
        z = 1.95996  # 95% two-tailed normal critical value
        wilson_lower, wilson_upper = ForwardStatisticalValidator._wilson_score_interval(win_rate, n_trades, z)
        win_rate_ci = [round(wilson_lower * 100.0, 2), round(wilson_upper * 100.0, 2)]
        win_rate_ci_display = f"[{win_rate_ci[0]:.1f}%, {win_rate_ci[1]:.1f}%]"

        # 2. Average Net Return Confidence Interval with Overlapping Period Adjustment
        mean_ret = float(np.mean(net_returns_arr))
        if n_trades >= 2:
            std_ret = float(np.std(net_returns_arr, ddof=1))
            raw_se = std_ret / math.sqrt(n_trades)

            # Check autocorrelation & holding period overlap
            holding_periods = [int(t.get("holding_period_days", 1)) for t in trades]
            avg_holding = float(np.mean(holding_periods)) if holding_periods else 1.0

            # 1-lag autocorrelation
            if n_trades >= 4:
                autocorr = float(np.corrcoef(net_returns_arr[:-1], net_returns_arr[1:])[0, 1])
                if np.isnan(autocorr):
                    autocorr = 0.0
            else:
                autocorr = 0.0

            # Newey-West / Bartlett adjustment for overlapping holding windows
            lag_weight = max(0.0, 1.0 - (1.0 / max(1.0, avg_holding)))
            adjustment_multiplier = math.sqrt(max(1.0, 1.0 + (2.0 * max(0.0, autocorr) * lag_weight)))
            adj_se = raw_se * adjustment_multiplier

            # Student-t critical approximation
            df_deg = max(1, n_trades - 1)
            t_crit = ForwardStatisticalValidator._get_t_critical(df_deg)
            margin = t_crit * adj_se
            ret_ci_lower = mean_ret - margin
            ret_ci_upper = mean_ret + margin
            mean_net_return_ci = [round(ret_ci_lower, 2), round(ret_ci_upper, 2)]
            mean_return_ci_display = f"[{mean_net_return_ci[0]:.2f}%, {mean_net_return_ci[1]:.2f}%]"
            ci_spans_zero = (ret_ci_lower <= 0.0 <= ret_ci_upper)
        else:
            std_ret = 0.0
            raw_se = 0.0
            adj_se = 0.0
            mean_net_return_ci = None
            mean_return_ci_display = "N/A — INSUFFICIENT DATA"
            ci_spans_zero = True
            avg_holding = 1.0
            autocorr = 0.0

        # Expectancy & Sharpe displays
        sharpe_display = f"{float((mean_ret / std_ret) * math.sqrt(252 / max(1, avg_holding))):.2f}" if (n_trades >= 10 and std_ret > 0) else "N/A — INSUFFICIENT DATA"

        # 3. Sample Size Warnings and Statistical Limitations
        warnings = []
        is_statistically_sound = True

        if n_trades < 30:
            is_statistically_sound = False
            warnings.append(
                f"CRITICAL SAMPLE LIMITATION (n = {n_trades} < 30): Under-powered sample. "
                "Estimates carry high estimation error; results cannot be generalized."
            )
        elif n_trades < 100:
            warnings.append(
                f"PRELIMINARY SAMPLE (n = {n_trades} < 100): Minimum research milestone of 100 trades "
                "has not yet been reached. Checkpoint B/C in progress."
            )

        if wilson_lower < 0.40 and n_trades >= 10:
            warnings.append(f"Win rate 95% CI lower bound ({wilson_lower * 100:.1f}%) extends below 40%.")

        if mean_net_return_ci is not None and mean_net_return_ci[0] < 0.0 and mean_ret > 0:
            warnings.append(
                f"Return 95% CI [{mean_net_return_ci[0]:.2f}%, {mean_net_return_ci[1]:.2f}%] spans zero; "
                "positive net expectancy cannot be claimed with 95% statistical confidence."
            )

        dependency_note = (
            f"Overlapping window adjustment applied (avg holding: {avg_holding:.1f} sessions, "
            f"lag-1 autocorr: {autocorr:.2f})."
        ) if n_trades >= 2 else "Single-trade observation; degrees of freedom df = 0."

        return {
            "sample_size": n_trades,
            "win_rate_pct": round(win_rate * 100.0, 2),
            "win_rate_95_ci": win_rate_ci,
            "win_rate_ci_display": win_rate_ci_display,
            "mean_net_return_pct": round(mean_ret, 2),
            "std_net_return_pct": round(std_ret, 2) if n_trades >= 2 else None,
            "raw_standard_error_pct": round(raw_se, 2) if n_trades >= 2 else None,
            "adjusted_standard_error_pct": round(adj_se, 2) if n_trades >= 2 else None,
            "mean_net_return_95_ci": mean_net_return_ci,
            "mean_return_ci_display": mean_return_ci_display,
            "sharpe_display": sharpe_display,
            "ci_spans_zero": ci_spans_zero,
            "dependency_adjustment_note": dependency_note,
            "is_statistically_sound": is_statistically_sound,
            "sample_size_warnings": warnings,
        }

    @staticmethod
    def _wilson_score_interval(p: float, n: int, z: float) -> Tuple[float, float]:
        """Calculates Wilson score interval for a binomial proportion."""
        if n == 0:
            return 0.0, 0.0
        denom = 1.0 + (z**2 / n)
        center = (p + (z**2 / (2 * n))) / denom
        radicand = ((p * (1.0 - p)) / n) + (z**2 / (4 * (n**2)))
        margin = (z / denom) * math.sqrt(max(0.0, radicand))
        return max(0.0, center - margin), min(1.0, center + margin)

    @staticmethod
    def _get_t_critical(df: int) -> float:
        """Returns 95% two-tailed Student-t critical value table approximation."""
        t_table = {
            1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
            6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
            15: 2.131, 20: 2.086, 25: 2.060, 30: 2.042, 40: 2.021,
            60: 2.000, 120: 1.980
        }
        for k in sorted(t_table.keys()):
            if df <= k:
                return t_table[k]
        return 1.960

    @staticmethod
    def _empty_validation() -> Dict[str, Any]:
        """Strictly formatted statistical validation when sample size n = 0."""
        return {
            "sample_size": 0,
            "win_rate_pct": None,
            "win_rate_95_ci": None,
            "win_rate_ci_display": "N/A — INSUFFICIENT DATA",
            "mean_net_return_pct": None,
            "std_net_return_pct": None,
            "raw_standard_error_pct": None,
            "adjusted_standard_error_pct": None,
            "mean_net_return_95_ci": None,
            "mean_return_ci_display": "N/A — INSUFFICIENT DATA",
            "sharpe_display": "N/A — INSUFFICIENT DATA",
            "ci_spans_zero": True,
            "dependency_adjustment_note": "No completed forward trades recorded.",
            "is_statistically_sound": False,
            "sample_size_warnings": [
                "CRITICAL SAMPLE LIMITATION (n = 0): Zero completed forward trades recorded. Performance not yet evaluable."
            ],
        }
