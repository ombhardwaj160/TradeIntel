"""
Execution driver for Phase 11C walk-forward evaluation and sensitivity analysis.
Runs expanding walk-forward validation across RELIANCE, TCS, INFY with 4 splits and untouched holdout.
"""

import sys
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from typing import List, Dict, Any

from src.data.storage import ParquetCandleStore
from config.settings import PROCESSED_DATA_DIR
from experiments.research_phase11b.feature_engineering import calculate_causal_features
from experiments.research_phase11b.candidate_models import (
    M1_RidgeBaseline,
    M2_SMACrossover,
    M4_VolatilityGatedClassifier,
    M7_MultiTierRegimeHybrid,
)
from experiments.research_phase11b.simulation_engine import simulate_trade_path


def run_model_walk_forward(
    model_name: str,
    df_bars: pd.DataFrame,
    df_feat: pd.DataFrame,
    target_pct: float = 2.0,
    stop_pct: float = 1.5,
    max_holding_bars: int = 5,
    slippage_rate: float = 0.0005,
    n_splits: int = 4,
    holdout_bars: int = 400,
) -> Dict[str, Any]:
    n_total = len(df_bars)
    eval_end = n_total - holdout_bars
    initial_train_size = int(eval_end * 0.6)
    step = (eval_end - initial_train_size) // n_splits
    embargo = max_holding_bars

    all_cv_trades = []
    
    # 1. Walk-Forward CV Folds
    for fold in range(n_splits):
        train_end = initial_train_size + fold * step
        val_start = train_end + embargo
        val_end = initial_train_size + (fold + 1) * step if fold < n_splits - 1 else eval_end

        if val_start >= val_end:
            continue

        # Prepare Training Data
        train_feat = df_feat.iloc[:train_end]
        train_bars = df_bars.iloc[:train_end]

        # Targets for training models
        # For M1 (Ridge): Forward 5-day return
        fwd_5d = (train_bars["close"].shift(-5) - train_bars["close"]) / train_bars["close"] * 100.0
        
        # For M4 / M7: Target reached before stop
        target_hit = []
        for i in range(len(train_bars)):
            if i + max_holding_bars >= len(train_bars):
                target_hit.append(np.nan)
            else:
                sim = simulate_trade_path(train_bars, i, target_pct, stop_pct, max_holding_bars, slippage_rate)
                target_hit.append(1 if sim.get("exit_reason") == "TARGET_PROFIT" else 0)
        target_hit = pd.Series(target_hit, index=train_bars.index)

        # Filter clean training data
        clean_mask = ~(train_feat.isna().any(axis=1) | target_hit.isna() | fwd_5d.isna())
        X_tr = train_feat[clean_mask].values
        y_ret_tr = fwd_5d[clean_mask].values
        y_tgt_tr = target_hit[clean_mask].values

        # Instantiate & Fit Candidate Model
        if model_name == "M1_Ridge":
            model = M1_RidgeBaseline(l2_reg=1.0, return_threshold_pct=0.5)
            model.fit(X_tr, y_ret_tr)
        elif model_name == "M2_SMACross":
            model = M2_SMACrossover()
            model.fit(X_tr, y_tgt_tr)
        elif model_name == "M4_VolGated":
            model = M4_VolatilityGatedClassifier(prob_threshold=0.52, max_vol_pct_rank=0.85, l2_reg=1.0)
            model.fit(X_tr, y_tgt_tr)
        elif model_name == "M7_RegimeHybrid":
            model = M7_MultiTierRegimeHybrid(
                target_pct=target_pct, stop_pct=stop_pct,
                min_vol_rank=0.15, max_vol_rank=0.85, min_rvol=1.0,
                prob_threshold=0.50, l2_reg=1.0
            )
            model.fit(X_tr, y_tgt_tr)
        else:
            raise ValueError(f"Unknown model: {model_name}")

        # Simulate Over Validation Fold (Prevent overlapping entries)
        in_trade_until = -1
        for t in range(val_start, val_end):
            if t < in_trade_until:
                continue

            row_feat = df_feat.iloc[t]
            if row_feat.isna().any():
                continue

            decision, conf = model.evaluate_bar(row_feat)
            if decision == "LONG":
                sim = simulate_trade_path(df_bars, t, target_pct, stop_pct, max_holding_bars, slippage_rate)
                if sim["executed"]:
                    all_cv_trades.append({
                        "fold": fold + 1,
                        "entry_idx": sim["entry_idx"],
                        "entry_date": df_bars.iloc[sim["entry_idx"]]["timestamp"],
                        "exit_idx": sim["exit_idx"],
                        "exit_date": df_bars.iloc[sim["exit_idx"]]["timestamp"],
                        "exit_reason": sim["exit_reason"],
                        "gross_return_pct": sim["gross_return_pct"],
                        "friction_pct": sim["friction_pct"],
                        "net_return_pct": sim["net_return_pct"],
                        "net_pnl": sim["net_pnl"],
                        "vol_rank": row_feat.get("vol_pct_rank_252", 0.5),
                    })
                    in_trade_until = sim["exit_idx"]

    # 2. Final Holdout Evaluation
    # Train on all pre-holdout data
    train_feat_full = df_feat.iloc[:eval_end]
    train_bars_full = df_bars.iloc[:eval_end]
    fwd_5d_full = (train_bars_full["close"].shift(-5) - train_bars_full["close"]) / train_bars_full["close"] * 100.0
    target_hit_full = []
    for i in range(len(train_bars_full)):
        if i + max_holding_bars >= len(train_bars_full):
            target_hit_full.append(np.nan)
        else:
            sim = simulate_trade_path(train_bars_full, i, target_pct, stop_pct, max_holding_bars, slippage_rate)
            target_hit_full.append(1 if sim.get("exit_reason") == "TARGET_PROFIT" else 0)
    target_hit_full = pd.Series(target_hit_full, index=train_bars_full.index)

    clean_mask_full = ~(train_feat_full.isna().any(axis=1) | target_hit_full.isna() | fwd_5d_full.isna())
    X_tr_f = train_feat_full[clean_mask_full].values
    y_ret_tr_f = fwd_5d_full[clean_mask_full].values
    y_tgt_tr_f = target_hit_full[clean_mask_full].values

    if model_name == "M1_Ridge":
        model_final = M1_RidgeBaseline(l2_reg=1.0, return_threshold_pct=0.5)
        model_final.fit(X_tr_f, y_ret_tr_f)
    elif model_name == "M2_SMACross":
        model_final = M2_SMACrossover()
        model_final.fit(X_tr_f, y_tgt_tr_f)
    elif model_name == "M4_VolGated":
        model_final = M4_VolatilityGatedClassifier(prob_threshold=0.52, max_vol_pct_rank=0.85, l2_reg=1.0)
        model_final.fit(X_tr_f, y_tgt_tr_f)
    elif model_name == "M7_RegimeHybrid":
        model_final = M7_MultiTierRegimeHybrid(
            target_pct=target_pct, stop_pct=stop_pct,
            min_vol_rank=0.15, max_vol_rank=0.85, min_rvol=1.0,
            prob_threshold=0.50, l2_reg=1.0
        )
        model_final.fit(X_tr_f, y_tgt_tr_f)

    all_holdout_trades = []
    in_trade_until = -1
    for t in range(eval_end + embargo, n_total):
        if t < in_trade_until:
            continue
        row_feat = df_feat.iloc[t]
        if row_feat.isna().any():
            continue
        decision, conf = model_final.evaluate_bar(row_feat)
        if decision == "LONG":
            sim = simulate_trade_path(df_bars, t, target_pct, stop_pct, max_holding_bars, slippage_rate)
            if sim["executed"]:
                all_holdout_trades.append({
                    "entry_idx": sim["entry_idx"],
                    "entry_date": df_bars.iloc[sim["entry_idx"]]["timestamp"],
                    "exit_idx": sim["exit_idx"],
                    "exit_date": df_bars.iloc[sim["exit_idx"]]["timestamp"],
                    "exit_reason": sim["exit_reason"],
                    "gross_return_pct": sim["gross_return_pct"],
                    "friction_pct": sim["friction_pct"],
                    "net_return_pct": sim["net_return_pct"],
                    "net_pnl": sim["net_pnl"],
                    "vol_rank": row_feat.get("vol_pct_rank_252", 0.5),
                })
                in_trade_until = sim["exit_idx"]

    return {
        "model_name": model_name,
        "cv_trades": all_cv_trades,
        "holdout_trades": all_holdout_trades,
        "total_cv_eval_bars": eval_end - initial_train_size,
        "total_holdout_bars": n_total - (eval_end + embargo),
    }


def compute_performance_metrics(trades: List[Dict[str, Any]], total_bars: int) -> Dict[str, Any]:
    n_trades = len(trades)
    if n_trades == 0:
        return {
            "total_trades": 0,
            "win_rate_pct": 0.0,
            "mean_net_return_pct": 0.0,
            "total_net_pnl": 0.0,
            "profit_factor": 0.0,
            "sharpe_ratio": 0.0,
            "max_drawdown_pct": 0.0,
            "abstention_rate_pct": 100.0,
        }

    net_returns = np.array([t["net_return_pct"] for t in trades])
    net_pnls = np.array([t["net_pnl"] for t in trades])
    wins = net_returns > 0
    win_rate = (np.sum(wins) / n_trades) * 100.0

    gross_wins = np.sum(net_pnls[net_pnls > 0])
    gross_losses = np.abs(np.sum(net_pnls[net_pnls < 0]))
    profit_factor = (gross_wins / gross_losses) if gross_losses > 0 else (99.0 if gross_wins > 0 else 0.0)

    # Cumulative equity curve for drawdown
    equity = np.cumsum(net_pnls) + 10000.0
    peak = np.maximum.accumulate(equity)
    drawdowns = (peak - equity) / peak * 100.0
    max_dd = np.max(drawdowns) if len(drawdowns) > 0 else 0.0

    mean_ret = np.mean(net_returns)
    std_ret = np.std(net_returns) + 1e-8
    sharpe = (mean_ret / std_ret) * np.sqrt(52.0)  # Approx weekly trades

    holding_bars_sum = sum(t.get("exit_idx", 0) - t.get("entry_idx", 0) + 1 for t in trades)
    abstention_rate = ((total_bars - holding_bars_sum) / total_bars) * 100.0 if total_bars > 0 else 0.0

    return {
        "total_trades": n_trades,
        "win_rate_pct": round(win_rate, 2),
        "mean_net_return_pct": round(mean_ret, 4),
        "total_net_pnl": round(float(np.sum(net_pnls)), 2),
        "profit_factor": round(profit_factor, 2),
        "sharpe_ratio": round(sharpe, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "abstention_rate_pct": round(min(100.0, max(0.0, abstention_rate)), 2),
    }
