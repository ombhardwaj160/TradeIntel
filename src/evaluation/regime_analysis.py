"""
Market Regime Forward Analysis Engine (Phase 12H).
Analyzes forward signals and completed trades across 6 macro market regimes:
STRONG_BULLISH, BULLISH, SIDEWAYS, BEARISH, STRONG_BEARISH, and HIGH_VOLATILITY_UNCERTAIN.
Tracks unobserved regimes and strictly enforces non-extrapolation rules.
"""

from typing import Dict, List, Any, Optional
import numpy as np
import pandas as pd


CANONICAL_REGIMES = [
    "STRONG_BULLISH",
    "BULLISH",
    "SIDEWAYS",
    "BEARISH",
    "STRONG_BEARISH",
    "HIGH_VOLATILITY_UNCERTAIN",
]


def normalize_regime_name(regime_str: str) -> str:
    """Normalizes various phase regime naming conventions into canonical 6 regimes."""
    r = str(regime_str).upper().strip()
    if "STRONG_BULLISH" in r:
        return "STRONG_BULLISH"
    elif "BULLISH" in r:
        return "BULLISH"
    elif "STRONG_BEARISH" in r:
        return "STRONG_BEARISH"
    elif "BEARISH" in r:
        return "BEARISH"
    elif "SIDEWAYS" in r:
        return "SIDEWAYS"
    elif "VOLATILITY" in r or "CRISIS" in r or "UNCERTAIN" in r:
        return "HIGH_VOLATILITY_UNCERTAIN"
    return "SIDEWAYS"


class ForwardRegimeAnalysis:
    """Analyzes forward trade distribution and performance across market regimes."""

    @staticmethod
    def evaluate_regimes(
        trades: List[Dict[str, Any]],
        signals: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Computes per-regime signals, completed trades, returns, win rates, and coverage."""
        signals_df = pd.DataFrame(signals) if signals else pd.DataFrame()
        trades_df = pd.DataFrame(trades) if trades else pd.DataFrame()

        # Signal counts per regime
        signals_by_regime = {r: 0 for r in CANONICAL_REGIMES}
        if not signals_df.empty and "regime" in signals_df.columns:
            for _, sig in signals_df.iterrows():
                norm_r = normalize_regime_name(sig.get("regime", "SIDEWAYS"))
                if norm_r in signals_by_regime:
                    signals_by_regime[norm_r] += 1

        regime_breakdown = {}
        observed_regimes = []
        unobserved_regimes = []

        for reg in CANONICAL_REGIMES:
            # Filter trades
            reg_trades = []
            if not trades_df.empty:
                for t in trades:
                    t_reg = normalize_regime_name(t.get("regime", t.get("market_regime", "BULLISH")))
                    if t_reg == reg:
                        reg_trades.append(t)

            n_trades = len(reg_trades)
            sig_count = signals_by_regime.get(reg, 0)

            if n_trades > 0:
                observed_regimes.append(reg)
                df_t = pd.DataFrame(reg_trades)
                winners = [t for t in reg_trades if float(t.get("net_pnl", 0.0)) > 0]
                losers = [t for t in reg_trades if float(t.get("net_pnl", 0.0)) <= 0]
                win_rate = (len(winners) / n_trades) * 100.0

                net_pnls = [float(t.get("net_pnl", 0.0)) for t in reg_trades]
                cost_bases = [float(t.get("entry_price", 0.0)) * int(t.get("quantity", 1)) for t in reg_trades]
                returns_pct = [
                    (pnl / base * 100.0) if base > 0 else 0.0
                    for pnl, base in zip(net_pnls, cost_bases)
                ]
                avg_net_ret = float(np.mean(returns_pct)) if returns_pct else 0.0

                win_sum = sum(float(t.get("net_pnl", 0.0)) for t in winners)
                loss_sum = sum(float(t.get("net_pnl", 0.0)) for t in losers)
                if abs(loss_sum) > 1e-9:
                    pf = round(abs(win_sum) / abs(loss_sum), 2)
                elif win_sum > 0:
                    pf = 999.0
                else:
                    pf = 0.0

                # Max DD within regime
                eq = 100000.0
                curve = [eq]
                for p in net_pnls:
                    eq += p
                    curve.append(eq)
                peak = curve[0]
                max_dd = 0.0
                for c in curve:
                    if c > peak:
                        peak = c
                    dd = ((peak - c) / peak) * 100.0 if peak > 0 else 0.0
                    if dd > max_dd:
                        max_dd = dd

                regime_breakdown[reg] = {
                    "eligible_signals": sig_count,
                    "completed_trades": n_trades,
                    "win_rate_pct": round(win_rate, 2),
                    "avg_net_return_pct": round(avg_net_ret, 2),
                    "profit_factor": pf,
                    "max_drawdown_pct": round(max_dd, 2),
                    "status": "OBSERVED",
                }
            else:
                unobserved_regimes.append(reg)
                regime_breakdown[reg] = {
                    "eligible_signals": sig_count,
                    "completed_trades": 0,
                    "win_rate_pct": 0.0,
                    "avg_net_return_pct": 0.0,
                    "profit_factor": 0.0,
                    "max_drawdown_pct": 0.0,
                    "status": "UNOBSERVED",
                }

        # Multi-regime robustness check
        if len(observed_regimes) <= 1:
            robustness_verdict = "INSUFFICIENT REGIME COVERAGE"
            robustness_note = (
                f"Strategy has only been forward tested under {observed_regimes or ['NO REGIMES YET']}. "
                "Per Phase 12H guidelines, robustness across diverse market conditions CANNOT be claimed."
            )
        else:
            robustness_verdict = "MULTI-REGIME OBSERVED"
            robustness_note = f"Observed under {len(observed_regimes)} regimes: {', '.join(observed_regimes)}."

        return {
            "canonical_regimes": CANONICAL_REGIMES,
            "regime_breakdown": regime_breakdown,
            "observed_regimes": observed_regimes,
            "unobserved_regimes": unobserved_regimes,
            "observed_regime_count": len(observed_regimes),
            "unobserved_regime_count": len(unobserved_regimes),
            "robustness_verdict": robustness_verdict,
            "robustness_note": robustness_note,
        }
