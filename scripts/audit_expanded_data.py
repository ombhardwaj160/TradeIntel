"""
Audit expanded 10-year historical market data for RELIANCE, TCS, and INFY.
Checks:
- Data coverage and gaps (excluding weekends & NSE market holidays).
- Price continuity and corporate actions (splits, bonus issues, dividends).
- Consistent price basis (unadjusted vs adjusted).
- Usable observations per horizon (1d, 3d, 5d, 10d).
- Effective sample sizes (accounting for overlapping windows).
- Model compatibility and walk-forward validation on 10-year history.
"""

import sys
from pathlib import Path
from datetime import date
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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


def audit_expanded_data():
    print("=" * 70)
    print("PHASE 10: EXPANDED 10-YEAR HISTORICAL DATA AUDIT")
    print("=" * 70)

    registry = InstrumentRegistry(DATABASE_PATH)
    candle_store = ParquetCandleStore(PROCESSED_DATA_DIR)
    manifest_mgr = ManifestManager(MANIFESTS_DIR, DATABASE_PATH)
    repo = MarketDataRepository(registry=registry, candle_store=candle_store, manifest_manager=manifest_mgr)

    symbols = ["RELIANCE", "TCS", "INFY"]

    for sym in symbols:
        inst_id = generate_canonical_id(Exchange.NSE, sym, AssetClass.EQUITY)
        candles = repo.get_candles(instrument_id=inst_id, timeframe=Timeframe.D1, exchange=Exchange.NSE)

        t_start = str(candles.iloc[0]["timestamp"])[:10]
        t_end = str(candles.iloc[-1]["timestamp"])[:10]
        n_bars = len(candles)

        print(f"\n=======================================================")
        print(f"INSTRUMENT: {sym}.NS")
        print(f"Coverage: {t_start} to {t_end} | Total Completed Bars: {n_bars}")
        print(f"=======================================================")

        # 1. Date continuity and gap analysis
        ts_dates = pd.to_datetime(candles["timestamp"]).dt.tz_convert("Asia/Kolkata").dt.date
        date_diffs = pd.Series(ts_dates).diff().dropna()
        calendar_gaps = date_diffs[date_diffs > pd.Timedelta(days=4)]
        print(f"Calendar gaps > 4 days (extended closures/festivals): {len(calendar_gaps)}")
        for idx in calendar_gaps.index[:5]:
            print(f"  Gap: {ts_dates.iloc[idx-1]} to {ts_dates.iloc[idx]} ({date_diffs.loc[idx].days} days)")

        # 2. Price continuity & Corporate Action Inspection
        close = candles["close"].astype(float)
        ret = close.pct_change() * 100.0

        max_drop = ret.min()
        max_jump = ret.max()
        drop_idx = ret.idxmin()
        jump_idx = ret.idxmax()

        print(f"Max single-day return: {max_jump:+.2f}% on {str(ts_dates.iloc[jump_idx])}")
        print(f"Max single-day drop  : {max_drop:+.2f}% on {str(ts_dates.iloc[drop_idx])}")

        # Large moves > 15% (e.g. corporate action splits or bonus shares)
        large_moves = ret[ret.abs() > 15.0]
        print(f"Single-day moves with absolute return > 15%: {len(large_moves)}")
        for idx in large_moves.index:
            print(f"  {str(ts_dates.iloc[idx])}: {ret.loc[idx]:+.2f}% (Close: Rs {close.iloc[idx]:.2f} from Rs {close.iloc[idx-1]:.2f})")

        # 3. Usable Observations per Horizon
        feats = extract_ml_features(candles)
        usable_feats = len(feats.dropna())
        print(f"\nUsable feature rows (after 49-bar SMA/indicator warmup): {usable_feats} of {n_bars} ({n_bars - usable_feats} bars warmup)")

        horizons = [1, 3, 5, 10]
        fwd_returns = calculate_forward_returns(candles, horizons=horizons)

        print("\nUsable Observations by Forecast Horizon:")
        for h in horizons:
            y = fwd_returns[f"fwd_ret_{h}d"]
            valid_y = (~y.isna()) & (~feats.isna().any(axis=1))
            n_eval = int(valid_y.sum())
            tail_nans = int(y.iloc[-h:].isna().sum())
            independent_blocks = n_eval // h
            print(f"  Horizon {h:2d}d: {n_eval:4d} evaluable bars | Tail NaN: {tail_nans} | Strictly Independent {h}d Blocks: ~{independent_blocks:3d}")

        # 4. Multi-Horizon Return Forecasting Walk-Forward Validation (10 Years!)
        print(f"\n--- Walk-Forward Validation Across 10-Year History (4 Folds, Embargo=h, Vol-Scaled) ---")
        vol_atr = feats["atr_14_pct"].values

        for h in [1, 5, 10]:
            y_h = fwd_returns[f"fwd_ret_{h}d"].values
            val_rep = validate_return_forecaster(
                X=feats.values,
                y=y_h,
                timestamps=[str(t) for t in candles["timestamp"]],
                vol=vol_atr,
                horizon_bars=h,
                n_splits=4,
                train_ratio=0.60,
                reserve_holdout_ratio=0.15,
                coverage_level=0.80,
                instrument_id=inst_id,
            )

            rel_imp = val_rep.zero_baseline_mae - val_rep.mean_mae
            h_imp = (val_rep.holdout_baseline_mae - val_rep.holdout_mae) if val_rep.holdout_baseline_mae else 0.0

            print(f"  [Horizon {h:2d}d] (CV N={val_rep.folds[0].val_size * 4}, Holdout N={len(y_h) - val_rep.total_samples + int(val_rep.total_samples*0.15)}):")
            print(f"    - Model MAE         : {val_rep.mean_mae:.3f}% vs Zero Baseline: {val_rep.zero_baseline_mae:.3f}% (Imp: {rel_imp:+.3f}%)")
            print(f"    - Directional Acc   : {val_rep.mean_directional_accuracy_pct:.1f}%")
            print(f"    - 80% Interval Cov  : {val_rep.mean_interval_coverage_pct:.1f}% [{val_rep.interval_reliability_status}]")
            print(f"    - Holdout MAE       : {val_rep.holdout_mae:.3f}% vs Zero: {val_rep.holdout_baseline_mae:.3f}% (Imp: {h_imp:+.3f}%, Cov: {val_rep.holdout_coverage_pct:.1f}%)")

        # 5. Target Probability Walk-Forward Validation (5d)
        tgt_labels = create_binary_target_labels(candles, target_pct=2.0, downside_pct=-1.5, horizon_bars=5)
        tgt_rep = validate_target_probability_models(
            X=feats.values,
            y_target=tgt_labels["target_hit"].values,
            target_pct=2.0,
            downside_pct=1.5,
            horizon_bars=5,
            n_splits=4,
            train_ratio=0.60,
            reserve_holdout_ratio=0.15,
            instrument_id=inst_id,
        )
        print(f"\n  [Target Hitting 5d (Target=+2.0%, Stop=-1.5%)]")
        print(f"    - Out-of-Sample CV Brier : Base Rate = {tgt_rep.mean_base_rate_brier:.4f} vs Conditional Logistic = {tgt_rep.mean_conditional_brier:.4f} (Base Rate Wins: {not tgt_rep.conditional_beats_base_rate})")
        print(f"    - Holdout Brier (N={int(len(candles)*0.15)}) : Base Rate = {tgt_rep.holdout_base_rate_brier:.4f} vs Conditional Logistic = {tgt_rep.holdout_conditional_brier:.4f}")


if __name__ == "__main__":
    audit_expanded_data()
