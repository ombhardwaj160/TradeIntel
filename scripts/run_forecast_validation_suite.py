"""
Execute comprehensive out-of-sample walk-forward validation for Price Magnitude and Target Probabilities.
Evaluates on real historical data (RELIANCE, TCS, INFY) across horizons 1, 3, 5, 10 days.
"""

import sys
import os
import pandas as pd
import numpy as np

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from config.settings import DATABASE_PATH, PROCESSED_DATA_DIR, MANIFESTS_DIR
from src.data.schemas import Exchange, AssetClass, Timeframe, generate_canonical_id
from src.data.instrument_registry import InstrumentRegistry
from src.data.storage import ParquetCandleStore
from src.data.manifest import ManifestManager
from src.data.repository import MarketDataRepository
from src.ml.features import extract_ml_features
from src.ml.forecast_targets import calculate_forward_returns, create_binary_target_labels
from src.ml.forecast_validation import (
    validate_return_forecaster,
    validate_target_probability_models,
)
from src.ml.forecasting import TargetHittingProbabilityModel


def run_validation():
    print("=" * 70)
    print("QUANTITATIVE PRICE-MAGNITUDE & TARGET PROBABILITY VALIDATION REPORT")
    print("=" * 70)

    registry = InstrumentRegistry(DATABASE_PATH)
    candle_store = ParquetCandleStore(PROCESSED_DATA_DIR)
    manifest_mgr = ManifestManager(MANIFESTS_DIR, DATABASE_PATH)
    repo = MarketDataRepository(registry=registry, candle_store=candle_store, manifest_manager=manifest_mgr)

    symbols = ["RELIANCE", "TCS", "INFY"]
    horizons = [1, 3, 5, 10]
    prob_model = TargetHittingProbabilityModel(min_sample_size=30)

    all_regression_results = []
    all_prob_results = []

    for sym in symbols:
        inst_id = generate_canonical_id(Exchange.NSE, sym, AssetClass.EQUITY)
        candles = repo.get_candles(instrument_id=inst_id, timeframe=Timeframe.D1, exchange=Exchange.NSE)
        if len(candles) < 80:
            print(f"[SKIP] {sym} has only {len(candles)} bars.")
            continue

        print(f"\n=======================================================")
        print(f"INSTRUMENT: {sym} (Bars: {len(candles)}, Coverage: {str(candles.iloc[0]['timestamp'])[:10]} to {str(candles.iloc[-1]['timestamp'])[:10]})")
        print(f"=======================================================")

        # 1. Feature extraction
        feats = extract_ml_features(candles)
        fwd_returns = calculate_forward_returns(candles, horizons=horizons)
        ts_list = [str(t) for t in candles["timestamp"]]

        # 2. Multi-horizon regression validation
        vol_atr = feats["atr_14_pct"].values if "atr_14_pct" in feats.columns else None

        for h in horizons:
            y = fwd_returns[f"fwd_ret_{h}d"].values
            val_rep = validate_return_forecaster(
                X=feats.values,
                y=y,
                timestamps=ts_list,
                vol=vol_atr,
                horizon_bars=h,
                n_splits=4,
                train_ratio=0.60,
                reserve_holdout_ratio=0.15,
                coverage_level=0.80,
                instrument_id=inst_id,
            )

            all_regression_results.append({
                "symbol": sym,
                "horizon": f"{h}d",
                "samples": val_rep.total_samples,
                "model_mae": val_rep.mean_mae,
                "zero_mae": val_rep.zero_baseline_mae,
                "model_rmse": val_rep.mean_rmse,
                "zero_rmse": val_rep.zero_baseline_rmse,
                "dir_acc": val_rep.mean_directional_accuracy_pct,
                "cov_pct": val_rep.mean_interval_coverage_pct,
                "holdout_mae": val_rep.holdout_mae,
                "holdout_cov": val_rep.holdout_coverage_pct,
                "reliability": val_rep.interval_reliability_status,
            })

            print(f"\n[HORIZON: {h} Days] Walk-Forward CV (4 folds, embargo={h} bars):")
            print(f"  - Model MAE         : {val_rep.mean_mae:.3f}% (vs Zero-Return Baseline: {val_rep.zero_baseline_mae:.3f}%)")
            print(f"  - Model RMSE        : {val_rep.mean_rmse:.3f}% (vs Zero-Return Baseline: {val_rep.zero_baseline_rmse:.3f}%)")
            print(f"  - Directional Acc   : {val_rep.mean_directional_accuracy_pct:.1f}%")
            print(f"  - Interval Cov (80%): {val_rep.mean_interval_coverage_pct:.1f}% [{val_rep.interval_reliability_status}]")
            print(f"  - Final Holdout MAE : {val_rep.holdout_mae:.3f}% vs Zero: {val_rep.holdout_baseline_mae:.3f}% (Coverage: {val_rep.holdout_coverage_pct:.1f}%)")

        # 3. Target Hitting Probabilities (Evaluated with explicit holdout boundary)
        ref_p = float(candles.iloc[-1]["close"])
        tgt_p = round(ref_p * 1.02, 2)
        dn_p = round(ref_p * 0.985, 2)
        n_candles = len(candles)
        tr_end_idx = int(n_candles * 0.85)

        prob_res_5d = prob_model.estimate_probabilities(
            candles, target_pct=2.0, downside_pct=-1.5, horizon_bars=5, train_window_end=tr_end_idx
        )
        prob_res_10d = prob_model.estimate_probabilities(
            candles, target_pct=2.0, downside_pct=-1.5, horizon_bars=10, train_window_end=tr_end_idx
        )

        # 4. Out-of-sample Brier score validation
        tgt_labels_5d = create_binary_target_labels(candles, target_pct=2.0, downside_pct=-1.5, horizon_bars=5)
        tgt_val_rep = validate_target_probability_models(
            X=feats.values,
            y_target=tgt_labels_5d["target_hit"].values,
            target_pct=2.0,
            downside_pct=1.5,
            horizon_bars=5,
            n_splits=4,
            train_ratio=0.60,
            reserve_holdout_ratio=0.15,
            instrument_id=inst_id,
        )

        all_prob_results.append({
            "symbol": sym,
            "ref_price": ref_p,
            "target_price": tgt_p,
            "downside_price": dn_p,
            "prob_tgt_5d": prob_res_5d.prob_target_hit,
            "prob_tgt_before_dn_5d": prob_res_5d.prob_target_before_downside,
            "prob_dn_5d": prob_res_5d.prob_downside_hit,
            "prob_neither_5d": prob_res_5d.prob_neither_hit,
            "prob_tgt_10d": prob_res_10d.prob_target_hit,
            "time_to_target": prob_res_10d.time_to_target_probabilities,
            "cv_base_rate_brier": tgt_val_rep.mean_base_rate_brier,
            "cv_conditional_brier": tgt_val_rep.mean_conditional_brier,
            "holdout_base_rate_brier": tgt_val_rep.holdout_base_rate_brier,
            "holdout_conditional_brier": tgt_val_rep.holdout_conditional_brier,
        })

        print(f"\n[TARGET PROBABILITIES: Target=Rs {tgt_p:,.2f} (+2.0%), Downside=Rs {dn_p:,.2f} (-1.5%)]")
        print(f"  - Training Window Base Rate (N={tr_end_idx} bars, Zero Holdout Leakage)")
        print(f"  - P(Target Hit within 5d)              : {prob_res_5d.prob_target_hit * 100:.1f}%")
        print(f"  - P(Target Hit BEFORE Downside 5d)     : {prob_res_5d.prob_target_before_downside * 100:.1f}%")
        print(f"  - P(Downside Hit within 5d)            : {prob_res_5d.prob_downside_hit * 100:.1f}%")
        print(f"  - P(Neither Hit within 5d)             : {prob_res_5d.prob_neither_hit * 100:.1f}%")
        print(f"  - Arrival Probabilities over Time (h)  : 1d: {prob_res_10d.time_to_target_probabilities['1d']*100:.1f}%, 3d: {prob_res_10d.time_to_target_probabilities['3d']*100:.1f}%, 5d: {prob_res_10d.time_to_target_probabilities['5d']*100:.1f}%, 10d: {prob_res_10d.time_to_target_probabilities['10d']*100:.1f}%")
        print(f"  - True Out-of-Sample CV Brier Score    : Base Rate = {tgt_val_rep.mean_base_rate_brier:.4f} vs Conditional Logistic = {tgt_val_rep.mean_conditional_brier:.4f}")
        print(f"  - Final Holdout Brier Score            : Base Rate = {tgt_val_rep.holdout_base_rate_brier:.4f} vs Conditional Logistic = {tgt_val_rep.holdout_conditional_brier:.4f}")

    print("\n" + "=" * 70)
    print("VALIDATION SUITE COMPLETE.")
    return all_regression_results, all_prob_results


if __name__ == "__main__":
    run_validation()
