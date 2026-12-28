"""
Full experimental execution script for Phase 11C.
Runs M1, M2, M4, M7 across RELIANCE, TCS, INFY with 4 splits and holdout.
Runs cost sensitivity across 3 slippage levels (0.02%, 0.05%, 0.10%).
Outputs structured JSON and Markdown summary tables.
"""

import sys
sys.path.insert(0, ".")
import json
import pandas as pd
import numpy as np

from src.data.storage import ParquetCandleStore
from config.settings import PROCESSED_DATA_DIR
from experiments.research_phase11b.feature_engineering import calculate_causal_features
from experiments.research_phase11b.walk_forward_runner import run_model_walk_forward, compute_performance_metrics

store = ParquetCandleStore(PROCESSED_DATA_DIR)
symbols = [("NSE:RELIANCE", "RELIANCE.NS"), ("NSE:TCS", "TCS.NS"), ("NSE:INFY", "INFY.NS")]
models = ["M1_Ridge", "M2_SMACross", "M4_VolGated", "M7_RegimeHybrid"]
slippage_levels = [0.0002, 0.0005, 0.0010]  # 0.02%, 0.05%, 0.10%

results = {}

print("=" * 80)
print("STARTING PHASE 11C EXPERIMENTAL SUITE")
print("=" * 80)

for inst_id, ticker in symbols:
    print(f"\nProcessing {inst_id} ({ticker})...")
    df_bars = store.load_candles(inst_id, "1d", exchange="NSE")
    df_feat = calculate_causal_features(df_bars)

    results[inst_id] = {}

    for m_name in models:
        # Run baseline slippage (0.05%)
        wf_res = run_model_walk_forward(
            model_name=m_name,
            df_bars=df_bars,
            df_feat=df_feat,
            target_pct=2.0,
            stop_pct=1.5,
            max_holding_bars=5,
            slippage_rate=0.0005,
            n_splits=4,
            holdout_bars=400,
        )

        cv_metrics = compute_performance_metrics(wf_res["cv_trades"], wf_res["total_cv_eval_bars"])
        holdout_metrics = compute_performance_metrics(wf_res["holdout_trades"], wf_res["total_holdout_bars"])

        results[inst_id][m_name] = {
            "cv": cv_metrics,
            "holdout": holdout_metrics,
            "n_cv_trades": len(wf_res["cv_trades"]),
            "n_holdout_trades": len(wf_res["holdout_trades"]),
        }

        print(f"  [{m_name}] CV Net PnL: INR {cv_metrics['total_net_pnl']:+,.2f} (Trades: {cv_metrics['total_trades']}, WinRate: {cv_metrics['win_rate_pct']}%, PF: {cv_metrics['profit_factor']}) | Holdout PnL: INR {holdout_metrics['total_net_pnl']:+,.2f}")

    # Cost Sensitivity Analysis for M7_RegimeHybrid
    print(f"  Running Slippage Sensitivity for M7_RegimeHybrid on {inst_id}...")
    sens_results = {}
    for slip in slippage_levels:
        wf_s = run_model_walk_forward(
            model_name="M7_RegimeHybrid",
            df_bars=df_bars,
            df_feat=df_feat,
            target_pct=2.0,
            stop_pct=1.5,
            max_holding_bars=5,
            slippage_rate=slip,
            n_splits=4,
            holdout_bars=400,
        )
        s_cv = compute_performance_metrics(wf_s["cv_trades"], wf_s["total_cv_eval_bars"])
        s_holdout = compute_performance_metrics(wf_s["holdout_trades"], wf_s["total_holdout_bars"])
        sens_results[f"{slip*100:.2f}%"] = {"cv": s_cv, "holdout": s_holdout}
    results[inst_id]["M7_Sensitivity"] = sens_results

# Save raw experiment data
with open("experiments/research_phase11b/experiment_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

print("\n" + "=" * 80)
print("EXPERIMENT EXECUTION COMPLETE. Saved to experiments/research_phase11b/experiment_results.json")
print("=" * 80)
