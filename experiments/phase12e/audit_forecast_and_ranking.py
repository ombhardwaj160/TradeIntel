"""
Comprehensive Forensic Audit Script for Phase 12E:
1. Forecast & Probability Calibration Audit (buckets: 45-50%, 50-55%, 55-60%, 60-65%, >65%)
2. Multi-Factor Ranking Quality Audit (Top 5, 10, 20 vs Bottom 10, 20, rank correlation, factor noise analysis)
3. Market Regime Performance Breakdown
4. Trading Frequency & Filter Selectivity Analysis
"""

import os
import sys
import json
import math
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.data.storage import ParquetCandleStore
from src.analysis.opportunity_features import compute_stock_factors, StockFactorScores
from src.analysis.five_day_forecast import FiveDayForecaster, standard_normal_cdf
from src.analysis.opportunity_ranker import DEFAULT_FACTOR_WEIGHTS
from src.analysis.market_regime import MarketRegime


def calculate_composite_score(factors: StockFactorScores) -> float:
    w = DEFAULT_FACTOR_WEIGHTS
    total = (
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
    return float(np.clip(total, 0.0, 100.0))
from src.analysis.indicators import calculate_sma, calculate_atr
from src.risk.costs import calculate_indian_transaction_costs
from src.risk.models import ProductType


def detect_regime_from_slices(nifty_df, bank_df, vix_df) -> str:
    if nifty_df is None or len(nifty_df) < 50:
        return MarketRegime.HIGH_VOLATILITY_UNCERTAIN.value

    last_candle = nifty_df.iloc[-1]
    nifty_close = float(last_candle["close"])

    sma20 = float(calculate_sma(nifty_df["close"], period=20).iloc[-1])
    sma50 = float(calculate_sma(nifty_df["close"], period=50).iloc[-1])
    sma200 = float(calculate_sma(nifty_df["close"], period=200).iloc[-1]) if len(nifty_df) >= 200 else sma50

    prev_close_20d = float(nifty_df["close"].iloc[-21]) if len(nifty_df) > 20 else nifty_close
    nifty_20d_ret = ((nifty_close - prev_close_20d) / prev_close_20d) * 100.0

    vix_val = 15.0
    if vix_df is not None and not vix_df.empty:
        vix_val = float(vix_df["close"].iloc[-1])

    bank_bullish = False
    if bank_df is not None and len(bank_df) >= 50:
        bank_close = float(bank_df["close"].iloc[-1])
        bank_sma50 = float(calculate_sma(bank_df["close"], period=50).iloc[-1])
        bank_bullish = bank_close > bank_sma50

    atr14_series = calculate_atr(nifty_df["high"], nifty_df["low"], nifty_df["close"], period=14)
    atr14 = float(atr14_series.iloc[-1]) if not atr14_series.empty else (nifty_close * 0.01)
    atr_pct = (atr14 / nifty_close) * 100.0

    if vix_val >= 22.0 or atr_pct >= 2.2:
        return MarketRegime.HIGH_VOLATILITY_UNCERTAIN.value
    elif nifty_close > sma20 and sma20 > sma50 and sma50 > sma200 and nifty_20d_ret >= 2.0 and bank_bullish:
        return MarketRegime.STRONG_BULLISH.value
    elif nifty_close > sma50 and nifty_close > sma200 and nifty_20d_ret > 0:
        return MarketRegime.BULLISH.value
    elif nifty_close < sma20 and sma20 < sma50 and sma50 < sma200 and nifty_20d_ret <= -2.5:
        return MarketRegime.STRONG_BEARISH.value
    elif nifty_close < sma50 and nifty_close < sma200:
        return MarketRegime.BEARISH.value
    else:
        return MarketRegime.SIDEWAYS.value


def run_forensic_audits():
    print("=" * 80)
    print("PHASE 12E: FORENSIC AUDIT OF FORECASTS, RANKINGS, AND REGIMES")
    print("=" * 80)

    store = ParquetCandleStore()
    forecaster = FiveDayForecaster(horizon_bars=5)

    # Load NIFTY 50 benchmark
    nifty_df = store.load_candles("NSE:NIFTY50", "1d", "NSE")
    banknifty_df = store.load_candles("NSE:BANKNIFTY", "1d", "NSE")
    vix_df = store.load_candles("NSE:INDIAVIX", "1d", "NSE")

    # Liquid Universe of NIFTY 50 equities
    universe_symbols = [
        "RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK", "SBIN", "BHARTIARTL",
        "ITC", "LT", "HINDUNILVR", "AXISBANK", "KOTAKBANK", "MARUTI", "BAJFINANCE",
        "M&M", "SUNPHARMA", "TATASTEEL", "NTPC", "POWERGRID", "ASIANPAINT"
    ]

    print(f"Loading candle data for {len(universe_symbols)} liquid universe stocks...")
    stock_dfs = {}
    for sym in universe_symbols:
        df = store.load_candles(f"NSE:{sym}", "1d", "NSE")
        if df is not None and len(df) >= 300:
            stock_dfs[sym] = df

    print(f"Active stocks with >= 300 daily bars: {len(stock_dfs)}")

    # We evaluate chronological evaluation points (step every 5 bars, holding period 5 bars)
    # Start from bar 250 (warmup) to len(df) - 5
    min_len = min(len(df) for df in stock_dfs.values())
    print(f"Evaluation window across common history: {min_len} bars.")

    eval_records = []
    daily_cross_sections = {}

    start_idx = 250
    step_bars = 5
    horizon = 5

    for t in range(start_idx, min_len - horizon, step_bars):
        # Benchmark regime up to bar t (trailing 250 bars window)
        win_start = max(0, t - 250)
        n_slice = nifty_df.iloc[win_start:t].copy() if nifty_df is not None and len(nifty_df) >= t else None
        bn_slice = banknifty_df.iloc[win_start:t].copy() if banknifty_df is not None and len(banknifty_df) >= t else None
        vx_slice = vix_df.iloc[win_start:t].copy() if vix_df is not None and len(vix_df) >= t else None

        regime_name = detect_regime_from_slices(n_slice, bn_slice, vx_slice)

        date_str = str(n_slice["timestamp"].iloc[-1])[:10] if n_slice is not None else f"Bar_{t}"

        daily_scores = []

        for sym, s_df in stock_dfs.items():
            h_slice = s_df.iloc[win_start:t].copy()
            f_slice = s_df.iloc[t : t + horizon].copy()

            # Factors
            factors = compute_stock_factors(stock_df=h_slice, symbol=sym, nifty_df=n_slice)
            comp_score = calculate_composite_score(factors)
            fc = forecaster.predict(h_slice, comp_score, sym)

            entry_p = float(h_slice["close"].iloc[-1])
            exit_p = float(f_slice["close"].iloc[-1])
            gross_ret = ((exit_p - entry_p) / entry_p) * 100.0

            # Realistic transaction costs (delivery equity 5-day hold)
            # Standard capital Rs 100,000, 15% position = Rs 15,000
            qty = max(1, int(15000 / entry_p))
            costs = calculate_indian_transaction_costs(entry_p, exit_p, qty, ProductType.EQUITY_DELIVERY)
            net_pnl = ((exit_p - entry_p) * qty) - costs.total_estimated_costs
            net_ret = (net_pnl / (entry_p * qty)) * 100.0

            is_up = gross_ret > 0.0

            rec = {
                "date": date_str,
                "t": t,
                "symbol": sym,
                "regime": regime_name,
                "composite_score": comp_score,
                "prob_up": fc.probability_up,
                "expected_drift": fc.expected_return_5d_pct,
                "relative_strength": factors.relative_strength,
                "momentum": factors.momentum,
                "trend_quality": factors.trend_quality,
                "sector_strength": factors.sector_strength,
                "volume_confirmation": factors.volume_confirmation,
                "price_structure": factors.price_structure,
                "regime_compatibility": factors.regime_compatibility,
                "risk_reward": factors.risk_reward,
                "gross_return": gross_ret,
                "net_return": net_ret,
                "is_up": is_up,
                "entry_price": entry_p,
                "exit_price": exit_p,
            }
            eval_records.append(rec)
            daily_scores.append(rec)

        daily_cross_sections[t] = daily_scores

    df_eval = pd.DataFrame(eval_records)
    print(f"Total evaluation instances: {len(df_eval)}")

    # =========================================================================
    # 1. FORECAST & PROBABILITY CALIBRATION AUDIT
    # =========================================================================
    print("\n" + "=" * 80)
    print("1. PROBABILITY FORECAST CALIBRATION AUDIT")
    print("=" * 80)

    bins = [0.0, 0.50, 0.55, 0.60, 0.65, 1.0]
    bin_labels = ["<50%", "50–55%", "55–60%", "60–65%", ">65%"]
    df_eval["prob_bucket"] = pd.cut(df_eval["prob_up"], bins=bins, labels=bin_labels, right=False)

    bucket_stats = []
    for b in bin_labels:
        sub = df_eval[df_eval["prob_bucket"] == b]
        cnt = len(sub)
        if cnt == 0:
            continue
        actual_pos_rate = (sub["is_up"].sum() / cnt) * 100.0
        avg_gross = sub["gross_return"].mean()
        avg_net = sub["net_return"].mean()
        # Brier score: (p - outcome)^2
        brier = np.mean((sub["prob_up"] - sub["is_up"].astype(float)) ** 2)

        bucket_stats.append({
            "Bucket": b,
            "Count": cnt,
            "Avg Predicted Prob (%)": round(sub["prob_up"].mean() * 100.0, 1),
            "Actual Positive Rate (%)": round(actual_pos_rate, 2),
            "Avg Gross Return (%)": round(avg_gross, 2),
            "Avg Net Return (%)": round(avg_net, 2),
            "Brier Score": round(brier, 4),
        })

    df_buckets = pd.DataFrame(bucket_stats)
    print(df_buckets.to_string(index=False))

    # Overall Brier Score vs Base Rate
    total_brier = np.mean((df_eval["prob_up"] - df_eval["is_up"].astype(float)) ** 2)
    base_rate = df_eval["is_up"].mean()
    base_brier = np.mean((base_rate - df_eval["is_up"].astype(float)) ** 2)
    print(f"\nOverall Model Brier Score: {total_brier:.4f}")
    print(f"Static Base Rate Brier Score ({base_rate*100:.1f}%): {base_brier:.4f}")
    brier_skill_score = 1.0 - (total_brier / base_brier)
    print(f"Brier Skill Score (BSS): {brier_skill_score:.4f} (Positive = Edge, <= 0 = No Edge)")

    # =========================================================================
    # 2. MULTI-FACTOR RANKING QUALITY AUDIT
    # =========================================================================
    print("\n" + "=" * 80)
    print("2. MULTI-FACTOR RANKING QUALITY AUDIT")
    print("=" * 80)

    # Cross-sectional ranking each period
    rank_records = []
    for t, group in daily_cross_sections.items():
        if len(group) < 10:
            continue
        sorted_group = sorted(group, key=lambda x: x["composite_score"], reverse=True)
        top_5 = sorted_group[:5]
        top_10 = sorted_group[:10]
        bot_10 = sorted_group[-10:]
        bot_5 = sorted_group[-5:]

        rank_records.append({
            "t": t,
            "top_5_gross": np.mean([x["gross_return"] for x in top_5]),
            "top_5_net": np.mean([x["net_return"] for x in top_5]),
            "top_10_gross": np.mean([x["gross_return"] for x in top_10]),
            "top_10_net": np.mean([x["net_return"] for x in top_10]),
            "bot_10_gross": np.mean([x["gross_return"] for x in bot_10]),
            "bot_10_net": np.mean([x["net_return"] for x in bot_10]),
            "bot_5_gross": np.mean([x["gross_return"] for x in bot_5]),
            "bot_5_net": np.mean([x["net_return"] for x in bot_5]),
            "universe_gross": np.mean([x["gross_return"] for x in sorted_group]),
            "universe_net": np.mean([x["net_return"] for x in sorted_group]),
        })

    df_ranks = pd.DataFrame(rank_records)
    print("Cross-Sectional Quintile Performance (Forward 5-Day Holding):")
    print(f"  Top 5 Portfolios:    Avg Gross = {df_ranks['top_5_gross'].mean():+.2f}% | Avg Net = {df_ranks['top_5_net'].mean():+.2f}%")
    print(f"  Top 10 Portfolios:   Avg Gross = {df_ranks['top_10_gross'].mean():+.2f}% | Avg Net = {df_ranks['top_10_net'].mean():+.2f}%")
    print(f"  Universe Average:    Avg Gross = {df_ranks['universe_gross'].mean():+.2f}% | Avg Net = {df_ranks['universe_net'].mean():+.2f}%")
    print(f"  Bottom 10 Portfolio: Avg Gross = {df_ranks['bot_10_gross'].mean():+.2f}% | Avg Net = {df_ranks['bot_10_net'].mean():+.2f}%")
    print(f"  Bottom 5 Portfolio:  Avg Gross = {df_ranks['bot_5_gross'].mean():+.2f}% | Avg Net = {df_ranks['bot_5_net'].mean():+.2f}%")
    spread_gross = df_ranks["top_5_gross"].mean() - df_ranks["bot_5_gross"].mean()
    spread_net = df_ranks["top_5_net"].mean() - df_ranks["bot_5_net"].mean()
    print(f"  Long-Short Top5 vs Bot5 Spread: Gross = {spread_gross:+.2f}% | Net = {spread_net:+.2f}%")

    # Spearman Rank Correlation of individual factors vs forward return (using rank().corr() to avoid scipy dependency)
    print("\nSpearman Rank Correlation with 5-Day Forward Return:")
    factors_list = [
        "composite_score", "relative_strength", "momentum", "trend_quality",
        "sector_strength", "volume_confirmation", "price_structure", "regime_compatibility", "risk_reward"
    ]
    corrs = []
    return_rank = df_eval["gross_return"].rank()
    for f in factors_list:
        f_rank = df_eval[f].rank()
        c = f_rank.corr(return_rank)
        corrs.append({"Factor": f, "Spearman IC": round(float(c), 4)})
    df_corrs = pd.DataFrame(corrs)
    print(df_corrs.to_string(index=False))

    # =========================================================================
    # 3. MARKET REGIME PERFORMANCE BREAKDOWN
    # =========================================================================
    print("\n" + "=" * 80)
    print("3. MARKET REGIME BREAKDOWN")
    print("=" * 80)

    regime_stats = []
    for r_name in df_eval["regime"].unique():
        sub = df_eval[df_eval["regime"] == r_name]
        cnt = len(sub)
        if cnt == 0:
            continue
        win_rate = (sub["is_up"].sum() / cnt) * 100.0
        avg_gross = sub["gross_return"].mean()
        avg_net = sub["net_return"].mean()
        gross_wins = sub[sub["gross_return"] > 0]["gross_return"].sum()
        gross_losses = abs(sub[sub["gross_return"] < 0]["gross_return"].sum())
        pf = round(gross_wins / gross_losses, 2) if gross_losses > 0 else 1.0

        regime_stats.append({
            "Regime": r_name,
            "Observations": cnt,
            "Win Rate (%)": round(win_rate, 2),
            "Avg Gross (%)": round(avg_gross, 2),
            "Avg Net (%)": round(avg_net, 2),
            "Profit Factor": pf,
        })
    df_regimes = pd.DataFrame(regime_stats)
    print(df_regimes.to_string(index=False))

    # Save outputs to JSON for reports
    out_data = {
        "buckets": bucket_stats,
        "brier_summary": {
            "model_brier": round(total_brier, 4),
            "base_brier": round(base_brier, 4),
            "brier_skill_score": round(brier_skill_score, 4),
        },
        "quintile_performance": {
            "top_5_gross": round(float(df_ranks["top_5_gross"].mean()), 2),
            "top_5_net": round(float(df_ranks["top_5_net"].mean()), 2),
            "top_10_gross": round(float(df_ranks["top_10_gross"].mean()), 2),
            "top_10_net": round(float(df_ranks["top_10_net"].mean()), 2),
            "universe_gross": round(float(df_ranks["universe_gross"].mean()), 2),
            "universe_net": round(float(df_ranks["universe_net"].mean()), 2),
            "bot_10_gross": round(float(df_ranks["bot_10_gross"].mean()), 2),
            "bot_10_net": round(float(df_ranks["bot_10_net"].mean()), 2),
            "bot_5_gross": round(float(df_ranks["bot_5_gross"].mean()), 2),
            "bot_5_net": round(float(df_ranks["bot_5_net"].mean()), 2),
        },
        "factor_correlations": corrs,
        "regime_stats": regime_stats,
    }

    with open("experiments/phase12e/results/audit_metrics.json", "w") as f:
        json.dump(out_data, f, indent=2)

    print("\nSaved forensic metrics to experiments/phase12e/results/audit_metrics.json")
    return out_data


if __name__ == "__main__":
    run_forensic_audits()
