"""
Phase 12E Central Experiment Runner & Registry.
Runs systematic, reproducible backtests across Walk-Forward Validation and Untouched Holdout
for all candidate strategies, frequency variants, and baselines under realistic Indian transaction friction.
"""

import os
import sys
import json
import math
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Tuple, Optional

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.data.storage import ParquetCandleStore
from src.analysis.market_regime import MarketRegime
from src.analysis.indicators import calculate_sma, calculate_atr
from src.risk.costs import calculate_indian_transaction_costs
from src.risk.models import ProductType
from experiments.phase12e.strategies import (
    ExperimentalStrategyBase,
    StrategyA_RelativeStrength,
    StrategyB_MomentumConfirmation,
    StrategyC_BreakoutResearch,
    StrategyD_RegimeFiltered,
    StrategyE_LowTurnoverSwing,
    Baseline_SimpleMomentum,
    Baseline_Random,
)


def detect_regime_fast(nifty_df, bank_df, vix_df) -> str:
    if nifty_df is None or len(nifty_df) < 50:
        return "HIGH_VOLATILITY_UNCERTAIN"
    last_c = float(nifty_df["close"].iloc[-1])
    sma20 = float(calculate_sma(nifty_df["close"], 20).iloc[-1])
    sma50 = float(calculate_sma(nifty_df["close"], 50).iloc[-1])
    sma200 = float(calculate_sma(nifty_df["close"], 200).iloc[-1]) if len(nifty_df) >= 200 else sma50
    p_close = float(nifty_df["close"].iloc[-21]) if len(nifty_df) > 20 else last_c
    ret20 = ((last_c - p_close) / p_close) * 100.0

    vix_val = float(vix_df["close"].iloc[-1]) if vix_df is not None and not vix_df.empty else 15.0

    bank_bull = False
    if bank_df is not None and len(bank_df) >= 50:
        b_c = float(bank_df["close"].iloc[-1])
        b_sma = float(calculate_sma(bank_df["close"], 50).iloc[-1])
        bank_bull = b_c > b_sma

    atr14_s = calculate_atr(nifty_df["high"], nifty_df["low"], nifty_df["close"], 14)
    atr14 = float(atr14_s.iloc[-1]) if not atr14_s.empty else (last_c * 0.01)
    atr_pct = (atr14 / last_c) * 100.0

    if vix_val >= 22.0 or atr_pct >= 2.2:
        return "HIGH_VOLATILITY_UNCERTAIN"
    elif last_c > sma20 > sma50 > sma200 and ret20 >= 2.0 and bank_bull:
        return "STRONG_BULLISH"
    elif last_c > sma50 and last_c > sma200 and ret20 > 0:
        return "BULLISH"
    elif last_c < sma20 < sma50 < sma200 and ret20 <= -2.5:
        return "STRONG_BEARISH"
    elif last_c < sma50 and last_c < sma200:
        return "BEARISH"
    else:
        return "SIDEWAYS"


def backtest_strategy(
    strategy: ExperimentalStrategyBase,
    universe_dfs: Dict[str, pd.DataFrame],
    nifty_df: pd.DataFrame,
    bank_df: Optional[pd.DataFrame],
    vix_df: Optional[pd.DataFrame],
    start_idx: int = 250,
    step_bars: int = 5,
    account_capital: float = 100000.0,
    position_pct: float = 15.0,
    include_dp: bool = True,
) -> Dict[str, Any]:
    min_len = min(len(df) for df in universe_dfs.values())
    horizon = strategy.horizon_bars
    pos_capital = account_capital * (position_pct / 100.0)

    trades = []

    for t in range(start_idx, min_len - horizon, step_bars):
        win_start = max(0, t - 250)
        n_slice = nifty_df.iloc[win_start:t].copy() if nifty_df is not None and len(nifty_df) >= t else None
        b_slice = bank_df.iloc[win_start:t].copy() if bank_df is not None and len(bank_df) >= t else None
        v_slice = vix_df.iloc[win_start:t].copy() if vix_df is not None and len(vix_df) >= t else None

        regime = detect_regime_fast(n_slice, b_slice, v_slice)
        date_str = str(n_slice["timestamp"].iloc[-1])[:10] if n_slice is not None else f"Bar_{t}"

        for sym, s_df in universe_dfs.items():
            h_slice = s_df.iloc[win_start:t].copy()
            f_slice = s_df.iloc[t : t + horizon].copy()

            should_enter, score, meta = strategy.generate_signal(h_slice, n_slice, regime)
            if not should_enter:
                continue

            entry_p = float(h_slice["close"].iloc[-1])
            qty = max(1, int(pos_capital / entry_p))

            atr_s = calculate_atr(h_slice["high"], h_slice["low"], h_slice["close"], 14)
            atr_val = float(atr_s.iloc[-1]) if not atr_s.empty else (entry_p * 0.02)

            stop_loss = entry_p - (1.5 * atr_val)
            target = entry_p + (2.25 * atr_val)  # 1.5R

            # Adverse execution evaluation
            exit_p = float(f_slice["close"].iloc[-1])
            exit_reason = "HORIZON_CLOSE"

            for _, f_row in f_slice.iterrows():
                f_high = float(f_row["high"])
                f_low = float(f_row["low"])
                hit_target = f_high >= target
                hit_stop = f_low <= stop_loss

                if hit_stop and hit_target:
                    exit_p = stop_loss
                    exit_reason = "STOP_LOSS (ADVERSE)"
                    break
                elif hit_stop:
                    exit_p = stop_loss
                    exit_reason = "STOP_LOSS"
                    break
                elif hit_target:
                    exit_p = target
                    exit_reason = "TARGET_HIT"
                    break

            gross_pnl = (exit_p - entry_p) * qty
            gross_ret = ((exit_p - entry_p) / entry_p) * 100.0

            # Statutory costs calculated on actual exit price
            costs = calculate_indian_transaction_costs(entry_p, exit_p, qty, ProductType.EQUITY_DELIVERY)
            total_cost = costs.total_estimated_costs
            if include_dp:
                total_cost += 15.93  # DP charge on delivery sell

            net_pnl = gross_pnl - total_cost
            net_ret = (net_pnl / (entry_p * qty)) * 100.0

            trades.append({
                "date": date_str,
                "symbol": sym,
                "entry_price": entry_p,
                "exit_price": exit_p,
                "qty": qty,
                "gross_pnl": gross_pnl,
                "costs": total_cost,
                "net_pnl": net_pnl,
                "gross_return_pct": gross_ret,
                "net_return_pct": net_ret,
                "is_win": net_pnl > 0,
                "directional_correct": gross_pnl > 0,
                "score": score,
                "regime": regime,
                "exit_reason": exit_reason,
            })

    if not trades:
        return {
            "strategy": strategy.name,
            "version": strategy.version,
            "horizon": strategy.horizon_bars,
            "total_trades": 0,
            "win_rate_pct": 0.0,
            "directional_acc_pct": 50.0,
            "avg_gross_return_pct": 0.0,
            "avg_net_return_pct": 0.0,
            "gross_pnl": 0.0,
            "total_costs": 0.0,
            "net_pnl": 0.0,
            "profit_factor": 0.0,
            "max_drawdown_pct": 0.0,
            "brier_score": 0.25,
            "verdict": "NO_TRADES",
        }

    # Chronological Split: 70% Walk-Forward Validation, 30% Untouched Holdout
    split_idx = int(len(trades) * 0.70)
    wf_trades = trades[:split_idx]
    ho_trades = trades[split_idx:]

    def _summarize_sample(sub_trades: List[Dict[str, Any]], sample_name: str) -> Dict[str, Any]:
        if not sub_trades:
            return {"trades": 0, "win_rate": 0.0, "net_pnl": 0.0, "avg_net": 0.0, "pf": 0.0}

        n = len(sub_trades)
        wins = sum(1 for t in sub_trades if t["is_win"])
        dir_ok = sum(1 for t in sub_trades if t["directional_correct"])
        win_rate = (wins / n) * 100.0
        dir_acc = (dir_ok / n) * 100.0

        gross_returns = [t["gross_return_pct"] for t in sub_trades]
        net_returns = [t["net_return_pct"] for t in sub_trades]
        avg_gross = float(np.mean(gross_returns))
        avg_net = float(np.mean(net_returns))

        total_gross_pnl = sum(t["gross_pnl"] for t in sub_trades)
        total_costs = sum(t["costs"] for t in sub_trades)
        total_net_pnl = sum(t["net_pnl"] for t in sub_trades)

        gross_wins = sum(t["gross_pnl"] for t in sub_trades if t["gross_pnl"] > 0)
        gross_losses = abs(sum(t["gross_pnl"] for t in sub_trades if t["gross_pnl"] < 0))
        pf = round(gross_wins / gross_losses, 2) if gross_losses > 0 else 1.0

        # Max Drawdown of cumulative net P&L
        equity_curve = np.cumsum([t["net_pnl"] for t in sub_trades])
        peak = np.maximum.accumulate(equity_curve)
        dd = peak - equity_curve
        max_dd_inr = float(np.max(dd)) if len(dd) > 0 else 0.0
        max_dd_pct = round((max_dd_inr / account_capital) * 100.0, 2)

        # Brier score using predicted probability based on score
        probs = [np.clip(t["score"] / 100.0, 0.35, 0.65) for t in sub_trades]
        actuals = [1.0 if t["directional_correct"] else 0.0 for t in sub_trades]
        brier = float(np.mean([(p - a) ** 2 for p, a in zip(probs, actuals)]))

        return {
            "sample": sample_name,
            "trades": n,
            "win_rate_pct": round(win_rate, 2),
            "dir_acc_pct": round(dir_acc, 2),
            "avg_gross_return_pct": round(avg_gross, 2),
            "avg_net_return_pct": round(avg_net, 2),
            "total_gross_pnl_inr": round(total_gross_pnl, 2),
            "total_costs_inr": round(total_costs, 2),
            "total_net_pnl_inr": round(total_net_pnl, 2),
            "profit_factor": pf,
            "max_drawdown_pct": max_dd_pct,
            "brier_score": round(brier, 4),
        }

    wf_metrics = _summarize_sample(wf_trades, "Walk-Forward (70%)")
    ho_metrics = _summarize_sample(ho_trades, "Untouched Holdout (30%)")

    # Forensic Edge Verdict
    if ho_metrics["avg_net_return_pct"] > 0.15 and ho_metrics["profit_factor"] >= 1.25 and ho_metrics["trades"] >= 50:
        verdict = "EDGE_DEMONSTRATED"
    elif ho_metrics["avg_net_return_pct"] > 0.0 and ho_metrics["trades"] >= 30:
        verdict = "INCONCLUSIVE"
    else:
        verdict = "EDGE_NOT_DEMONSTRATED"

    return {
        "strategy_id": strategy.name,
        "version": strategy.version,
        "horizon_bars": strategy.horizon_bars,
        "total_trades": len(trades),
        "walk_forward": wf_metrics,
        "holdout": ho_metrics,
        "verdict": verdict,
    }


def run_all_experiments():
    print("=" * 80)
    print("PHASE 12E: RUNNING CONTROLLED EXPERIMENTAL STRATEGY SUITE")
    print("=" * 80)

    store = ParquetCandleStore()
    nifty_df = store.load_candles("NSE:NIFTY50", "1d", "NSE")
    bank_df = store.load_candles("NSE:BANKNIFTY", "1d", "NSE")
    vix_df = store.load_candles("NSE:INDIAVIX", "1d", "NSE")

    universe_symbols = [
        "RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK", "SBIN", "BHARTIARTL",
        "ITC", "LT", "HINDUNILVR", "AXISBANK", "KOTAKBANK", "MARUTI", "BAJFINANCE",
        "M&M", "SUNPHARMA", "TATASTEEL", "NTPC", "POWERGRID", "ASIANPAINT"
    ]

    stock_dfs = {}
    for sym in universe_symbols:
        df = store.load_candles(f"NSE:{sym}", "1d", "NSE")
        if df is not None and len(df) >= 300:
            stock_dfs[sym] = df

    candidates: List[ExperimentalStrategyBase] = [
        # Baselines
        Baseline_Random(horizon_bars=5),
        Baseline_SimpleMomentum(horizon_bars=5),
        # Primary Candidates
        StrategyA_RelativeStrength(horizon_bars=5, min_rs_20=2.0, min_rs_50=3.0),
        StrategyB_MomentumConfirmation(horizon_bars=5),
        StrategyC_BreakoutResearch(horizon_bars=5),
        # Regime Gated Variants
        StrategyD_RegimeFiltered(StrategyA_RelativeStrength(horizon_bars=5, min_rs_20=2.0, min_rs_50=3.0)),
        StrategyD_RegimeFiltered(StrategyB_MomentumConfirmation(horizon_bars=5)),
        # Low Turnover Swing (15-Day Holding)
        StrategyE_LowTurnoverSwing(horizon_bars=15),
    ]

    results = []
    for strat in candidates:
        print(f"\nEvaluating: {strat.name} (Horizon: {strat.horizon_bars} bars)...")
        res = backtest_strategy(strat, stock_dfs, nifty_df, bank_df, vix_df)
        results.append(res)
        wf = res["walk_forward"]
        ho = res["holdout"]
        print(f"  Walk-Forward ({wf['trades']} trades): WinRate={wf['win_rate_pct']}%, NetRet={wf['avg_net_return_pct']:+.2f}%, PF={wf['profit_factor']}, NetPnL=Rs {wf['total_net_pnl_inr']:,.0f}")
        print(f"  Holdout      ({ho['trades']} trades): WinRate={ho['win_rate_pct']}%, NetRet={ho['avg_net_return_pct']:+.2f}%, PF={ho['profit_factor']}, NetPnL=Rs {ho['total_net_pnl_inr']:,.0f}")
        print(f"  Verdict: {res['verdict']}")

    # Save to central registry
    reg_path = "experiments/phase12e/results/registry.json"
    with open(reg_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nAll experiments recorded to {reg_path}")
    return results


if __name__ == "__main__":
    run_all_experiments()
