"""
Section 7: Trading Frequency and Filter Selectivity Analysis.
Compares:
Variant A: Existing Trading Frequency (Score >= 50)
Variant B: Strict High-Confidence Filtering (Score >= 70, Prob >= 0.58)
Variant C: Minimum Risk/Reward Filtering (R/R >= 2.0)
Variant D: Relative-Strength Filtering (RS Spread >= +3.0%)
Variant E: Sector-Confirmation Filtering (Sector Spread >= +2.0%)
Variant F: Market-Regime Filtering (Bullish / Strong Bullish Regimes Only)
Variant G: Combined Filtering (Strict Confidence + Min RR + RS + Regime)
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from typing import Dict, List, Any

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.data.storage import ParquetCandleStore
from src.analysis.opportunity_features import compute_stock_factors
from src.analysis.opportunity_ranker import DEFAULT_FACTOR_WEIGHTS
from src.analysis.five_day_forecast import FiveDayForecaster
from src.analysis.indicators import calculate_sma, calculate_atr
from src.risk.costs import calculate_indian_transaction_costs
from src.risk.models import ProductType


def calculate_comp_score(factors) -> float:
    w = DEFAULT_FACTOR_WEIGHTS
    tot = (
        factors.relative_strength * w.get("relative_strength", 0.20)
        + factors.momentum * w.get("momentum", 0.15)
        + factors.trend_quality * w.get("trend_quality", 0.15)
        + factors.sector_strength * w.get("sector_strength", 0.10)
        + factors.volume_confirmation * w.get("volume_confirmation", 0.10)
        + factors.price_structure * w.get("price_structure", 0.10)
        + factors.regime_compatibility * w.get("regime_compatibility", 0.10)
        + factors.risk_reward * w.get("risk_reward", 0.05)
        + factors.data_quality * w.get("data_quality", 0.05)
    )
    return float(np.clip(tot, 0.0, 100.0))


def run_frequency_analysis():
    print("=" * 80)
    print("PHASE 12E: TRADING FREQUENCY AND SELECTIVITY FILTER AUDIT")
    print("=" * 80)

    store = ParquetCandleStore()
    forecaster = FiveDayForecaster(horizon_bars=5)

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

    min_len = min(len(df) for df in stock_dfs.values())
    start_idx = 250
    step_bars = 5
    horizon = 5
    pos_capital = 15000.0

    # Collect all candidate opportunities
    candidates = []

    for t in range(start_idx, min_len - horizon, step_bars):
        win_start = max(0, t - 250)
        n_slice = nifty_df.iloc[win_start:t].copy() if nifty_df is not None and len(nifty_df) >= t else None
        b_slice = bank_df.iloc[win_start:t].copy() if bank_df is not None and len(bank_df) >= t else None
        v_slice = vix_df.iloc[win_start:t].copy() if vix_df is not None and len(vix_df) >= t else None

        # Regime detection
        n_close = float(n_slice["close"].iloc[-1])
        s20 = float(calculate_sma(n_slice["close"], 20).iloc[-1])
        s50 = float(calculate_sma(n_slice["close"], 50).iloc[-1])
        s200 = float(calculate_sma(n_slice["close"], 200).iloc[-1]) if len(n_slice) >= 200 else s50
        ret20 = ((n_close - float(n_slice["close"].iloc[-21])) / float(n_slice["close"].iloc[-21])) * 100.0 if len(n_slice) > 20 else 0.0

        is_bullish = (n_close > s50 and n_close > s200 and ret20 > 0)
        is_strong_bull = (n_close > s20 > s50 > s200 and ret20 >= 2.0)

        regime_label = "STRONG_BULLISH" if is_strong_bull else ("BULLISH" if is_bullish else "NON_BULLISH")

        for sym, s_df in stock_dfs.items():
            h_slice = s_df.iloc[win_start:t].copy()
            f_slice = s_df.iloc[t : t + horizon].copy()

            factors = compute_stock_factors(h_slice, sym, n_slice)
            score = calculate_comp_score(factors)
            fc = forecaster.predict(h_slice, score, sym)

            entry_p = float(h_slice["close"].iloc[-1])
            exit_p = float(f_slice["close"].iloc[-1])

            qty = max(1, int(pos_capital / entry_p))
            costs = calculate_indian_transaction_costs(entry_p, exit_p, qty, ProductType.EQUITY_DELIVERY)
            total_fee = costs.total_estimated_costs + 15.93  # include DP fee

            gross_pnl = (exit_p - entry_p) * qty
            net_pnl = gross_pnl - total_fee
            gross_ret = ((exit_p - entry_p) / entry_p) * 100.0
            net_ret = (net_pnl / (entry_p * qty)) * 100.0

            raw_metrics = factors.raw_metrics or {}
            rr_val = raw_metrics.get("raw_rr_ratio", 1.0)
            rs_spread = raw_metrics.get("rs_spread_20d", 0.0)
            sec_spread = raw_metrics.get("sector_spread_20d", 0.0)

            candidates.append({
                "symbol": sym,
                "score": score,
                "prob_up": fc.probability_up,
                "rr_ratio": rr_val,
                "rs_spread": rs_spread,
                "sec_spread": sec_spread,
                "regime": regime_label,
                "gross_pnl": gross_pnl,
                "net_pnl": net_pnl,
                "gross_ret": gross_ret,
                "net_ret": net_ret,
                "costs": total_fee,
                "is_win": net_pnl > 0,
                "directional_correct": gross_pnl > 0,
            })

    df_c = pd.DataFrame(candidates)
    total_universe_instances = len(df_c)
    print(f"Total candidate instances evaluated: {total_universe_instances}")

    # Define the 7 filter variants
    variants = [
        ("Variant A: Existing Baseline (Score >= 50)", df_c[df_c["score"] >= 50.0]),
        ("Variant B: Strict High-Confidence (Score >= 60, Prob >= 0.54)", df_c[(df_c["score"] >= 60.0) & (df_c["prob_up"] >= 0.54)]),
        ("Variant C: Minimum Risk/Reward (R/R >= 1.8)", df_c[df_c["rr_ratio"] >= 1.8]),
        ("Variant D: Relative-Strength Confirmation (RS Spread >= +2.0%)", df_c[df_c["rs_spread"] >= 2.0]),
        ("Variant E: Sector Confirmation (Sector Spread >= +1.5%)", df_c[df_c["sec_spread"] >= 1.5]),
        ("Variant F: Market Regime Gated (Bullish / Strong Bullish Only)", df_c[df_c["regime"].isin(["BULLISH", "STRONG_BULLISH"])]),
        ("Variant G: Combined Selective Filter (B + C + D + F)", df_c[
            (df_c["score"] >= 58.0) &
            (df_c["rr_ratio"] >= 1.5) &
            (df_c["rs_spread"] >= 1.5) &
            (df_c["regime"].isin(["BULLISH", "STRONG_BULLISH"]))
        ]),
    ]

    var_summaries = []
    for label, sub in variants:
        n = len(sub)
        if n == 0:
            var_summaries.append({"Variant": label, "Trades": 0, "WinRate%": 0, "AvgGross%": 0, "AvgNet%": 0, "TotalCost": 0, "PF": 0, "MissedOpp": 0})
            continue

        win_rate = (sub["is_win"].sum() / n) * 100.0
        avg_gross = sub["gross_ret"].mean()
        avg_net = sub["net_ret"].mean()
        tot_cost = sub["costs"].sum()
        gwins = sub[sub["gross_pnl"] > 0]["gross_pnl"].sum()
        gloss = abs(sub[sub["gross_pnl"] < 0]["gross_pnl"].sum())
        pf = round(gwins / gloss, 2) if gloss > 0 else 1.0

        # Max drawdown
        cum_net = np.cumsum(sub["net_pnl"].values)
        peak = np.maximum.accumulate(cum_net)
        dd = peak - cum_net
        mdd_pct = round((np.max(dd) / 100000.0) * 100.0, 2) if len(dd) > 0 else 0.0

        # Missed winners: profitable instances in universe that were filtered out
        filtered_out = df_c.loc[~df_c.index.isin(sub.index)]
        missed_winners = int((filtered_out["net_pnl"] > 0).sum())

        var_summaries.append({
            "Variant": label,
            "Trades": n,
            "WinRate%": round(win_rate, 2),
            "AvgGross%": round(avg_gross, 2),
            "AvgNet%": round(avg_net, 2),
            "TotalCost": round(tot_cost, 0),
            "PF": pf,
            "MaxDD%": mdd_pct,
            "MissedWinners": missed_winners,
        })

    df_var = pd.DataFrame(var_summaries)
    print("\n" + df_var.to_string(index=False))

    with open("experiments/phase12e/results/frequency_audit.json", "w") as f:
        json.dump(var_summaries, f, indent=2)

    return var_summaries


if __name__ == "__main__":
    run_frequency_analysis()
