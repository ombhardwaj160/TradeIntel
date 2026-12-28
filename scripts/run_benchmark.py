"""Reproducible offline benchmark and calibration harness for TradeIntel.

Runs deterministic walk-forward direction classification, return regression,
probability calibration diagnostics, regime-sliced evaluation, and
transaction-cost-aware paper backtesting on synthetic or user-supplied OHLCV data.

Live order execution is strictly disabled (paper-only research benchmark).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.backtesting.engine import BacktestEngine
from src.backtesting.strategies import MovingAverageCrossStrategy
from src.ml.features import FEATURE_COLUMNS, extract_ml_features
from src.ml.forecast_validation import validate_return_forecaster
from src.ml.forecasting import calculate_brier_score
from src.ml.metrics import compute_multiclass_metrics
from src.ml.models import (
    DecisionStumpEnsemble,
    MajorityClassBaseline,
    SoftmaxLogisticRegression,
)
from src.ml.targets import PriceDirection, TargetConfig, create_forward_labels
from src.ml.walk_forward import walk_forward_evaluate
from src.risk.models import ProductType, RiskBudgetConfig
from src.risk.position_sizing import calculate_position_size


def generate_synthetic_nse_series(periods: int = 600, seed: int = 42) -> pd.DataFrame:
    """Create deterministic NSE-like daily OHLCV candles with alternating regimes."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-02", periods=periods, freq="B", tz="UTC")
    # Regime-switching drift + realistic daily volatility (~1.1%)
    drift = np.where((np.arange(periods) // 80) % 2 == 0, 0.0006, -0.0003)
    returns = drift + rng.normal(0.0, 0.011, size=periods)
    closes = 1500.0 * np.cumprod(1.0 + returns)
    opens = np.roll(closes, 1) * (1.0 + rng.normal(0.0, 0.002, size=periods))
    opens[0] = 1500.0
    highs = np.maximum(opens, closes) * (1.0 + np.abs(rng.normal(0.005, 0.003, size=periods)))
    lows = np.minimum(opens, closes) * (1.0 - np.abs(rng.normal(0.005, 0.003, size=periods)))
    volumes = rng.integers(150_000, 900_000, size=periods).astype(float)
    return pd.DataFrame(
        {
            "timestamp": dates,
            "open": np.round(opens, 2),
            "high": np.round(highs, 2),
            "low": np.round(lows, 2),
            "close": np.round(closes, 2),
            "volume": volumes,
            "open_interest": np.zeros(periods, dtype=float),
        }
    )


def compute_ece_and_bins(
    y_true_labels: List[str], y_prob: np.ndarray, classes: List[str], n_bins: int = 5
) -> Dict[str, Any]:
    """Compute top-class Expected Calibration Error (ECE) and reliability bins."""
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([cls_to_idx[y] for y in y_true_labels])
    conf = np.max(y_prob, axis=1)
    pred = np.argmax(y_prob, axis=1)
    correct = (pred == y_idx).astype(float)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    ece = 0.0
    total = max(1, len(y_idx))
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        if mask.any():
            mean_conf = float(conf[mask].mean())
            acc = float(correct[mask].mean())
            count = int(mask.sum())
            ece += (count / total) * abs(mean_conf - acc)
            bins.append({"range": [round(lo, 2), round(hi, 2)], "n": count, "confidence": round(mean_conf, 4), "accuracy": round(acc, 4)})
    return {"ece": round(float(ece), 6), "bins": bins}


def compute_log_loss(y_true_labels: List[str], y_prob: np.ndarray, classes: List[str]) -> float:
    """Compute multiclass log loss with numerical clipping."""
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([cls_to_idx[y] for y in y_true_labels])
    p_true = np.clip(y_prob[np.arange(len(y_idx)), y_idx], 1e-8, 1.0)
    return round(float(-np.mean(np.log(p_true))), 6)


def run_benchmark(csv_path: Path | None = None, horizon: int = 5, seed: int = 42) -> Dict[str, Any]:
    """Execute deterministic end-to-end TradeIntel evaluation benchmark."""
    if csv_path is not None:
        df = pd.read_csv(csv_path)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        source_desc = f"csv:{csv_path.name}"
    else:
        df = generate_synthetic_nse_series(periods=600, seed=seed)
        source_desc = f"synthetic_nse_seed_{seed}"

    df = df.sort_values("timestamp").reset_index(drop=True)
    feat_df = extract_ml_features(df)
    target_cfg = TargetConfig(horizon_bars=horizon, use_volatility_threshold=True, atr_volatility_multiplier=0.5)
    labels, fwd_ret = create_forward_labels(df, target_cfg)

    valid_mask = (~feat_df.isna().any(axis=1)) & labels.notna() & fwd_ret.notna()
    X = feat_df.loc[valid_mask, FEATURE_COLUMNS].to_numpy(dtype=float)
    y_cls = labels.loc[valid_mask].astype(str).tolist()
    y_ret = fwd_ret.loc[valid_mask].to_numpy(dtype=float)
    vol = feat_df.loc[valid_mask, "atr_14_pct"].to_numpy(dtype=float)
    timestamps = [str(ts) for ts in df.loc[valid_mask, "timestamp"]]

    classes = [PriceDirection.UP.value, PriceDirection.DOWN.value, PriceDirection.SIDEWAYS.value]

    # 1. Walk-forward classification across models & baseline
    cls_results: Dict[str, Any] = {}
    for key, model in [
        ("majority_baseline", MajorityClassBaseline()),
        ("logistic_l2", SoftmaxLogisticRegression(l2_reg=0.05, max_iter=300, random_state=seed)),
        ("random_forest_native", DecisionStumpEnsemble(n_estimators=25, max_depth=3, random_state=seed)),
    ]:
        wf = walk_forward_evaluate(
            model=model,
            X=X,
            y=y_cls,
            timestamps=timestamps,
            n_splits=4,
            train_ratio=0.60,
            purge_bars=horizon,
            classes=classes,
            reserve_test_ratio=0.15,
        )
        # Recompute log-loss and ECE on untouched test partition using deterministic refit
        n_cv = int(len(X) * 0.85)
        model.fit(X[: n_cv - horizon], y_cls[: n_cv - horizon], classes=classes)
        holdout_probs = model.predict_proba(X[n_cv:])
        holdout_y = y_cls[n_cv:]
        cls_results[key] = {
            "cv_mean_accuracy": wf.mean_accuracy,
            "cv_mean_balanced_accuracy": wf.mean_balanced_accuracy,
            "cv_mean_macro_f1": wf.mean_macro_f1,
            "cv_mean_brier_score": wf.mean_brier_score,
            "holdout_accuracy": wf.test_set_metrics.accuracy if wf.test_set_metrics else None,
            "holdout_brier_score": wf.test_set_metrics.brier_score if wf.test_set_metrics else None,
            "holdout_log_loss": compute_log_loss(holdout_y, holdout_probs, classes),
            "holdout_calibration": compute_ece_and_bins(holdout_y, holdout_probs, classes),
            "holdout_confusion_matrix": wf.test_set_metrics.confusion_matrix if wf.test_set_metrics else None,
            "holdout_per_class_f1": wf.test_set_metrics.per_class_f1 if wf.test_set_metrics else None,
        }

    # 2. Walk-forward return magnitude & prediction interval validation
    ret_report = validate_return_forecaster(
        X=X,
        y=y_ret,
        timestamps=timestamps,
        vol=vol,
        horizon_bars=horizon,
        n_splits=4,
        train_ratio=0.60,
        reserve_holdout_ratio=0.15,
        coverage_level=0.80,
        instrument_id="NSE:SYNTHETIC",
    )

    # 3. Regime-sliced holdout directional accuracy (high vs low volatility)
    n_cv = int(len(X) * 0.85)
    vol_med = float(np.median(vol[:n_cv]))
    log_model = SoftmaxLogisticRegression(l2_reg=0.05, max_iter=300, random_state=seed)
    log_model.fit(X[: n_cv - horizon], y_cls[: n_cv - horizon], classes=classes)
    holdout_preds = np.array(log_model.predict(X[n_cv:]))
    holdout_truth = np.array(y_cls[n_cv:])
    low_vol_mask = vol[n_cv:] <= vol_med
    high_vol_mask = ~low_vol_mask
    regime_slices = {
        "low_volatility": {
            "samples": int(low_vol_mask.sum()),
            "accuracy": round(float(np.mean(holdout_preds[low_vol_mask] == holdout_truth[low_vol_mask])), 4)
            if low_vol_mask.any()
            else None,
        },
        "high_volatility": {
            "samples": int(high_vol_mask.sum()),
            "accuracy": round(float(np.mean(holdout_preds[high_vol_mask] == holdout_truth[high_vol_mask])), 4)
            if high_vol_mask.any()
            else None,
        },
    }

    # 4. Transaction-cost-aware paper backtest (₹1,00,000 standard & ₹1,000 micro-capital sizing check)
    bt = BacktestEngine(
        strategy=MovingAverageCrossStrategy(),
        risk_config=RiskBudgetConfig(account_equity=100000.0, risk_pct_per_trade=1.0, max_position_pct=20.0),
        product_type=ProductType.EQUITY_DELIVERY,
    ).run(df, instrument_id="NSE:SYNTHETIC", timeframe="1d")

    micro_sizing = calculate_position_size(
        entry_price=250.0,
        stop_loss_price=242.0,
        config=RiskBudgetConfig(account_equity=1000.0, risk_pct_per_trade=1.0, max_position_pct=20.0),
        target_price=266.0,
        product_type=ProductType.EQUITY_DELIVERY,
    )

    return {
        "benchmark_version": "1.0.0",
        "source": source_desc,
        "paper_only": True,
        "live_execution_enabled": False,
        "market": "NSE/BSE (INR, Asia/Kolkata)",
        "horizon_bars": horizon,
        "evaluated_samples": len(X),
        "classification_models": cls_results,
        "return_forecasting": {
            "cv_mean_mae_pct": ret_report.mean_mae,
            "cv_zero_baseline_mae_pct": ret_report.zero_baseline_mae,
            "cv_interval_coverage_pct": ret_report.mean_interval_coverage_pct,
            "holdout_mae_pct": ret_report.holdout_mae,
            "holdout_zero_baseline_mae_pct": ret_report.holdout_baseline_mae,
            "holdout_directional_accuracy_pct": ret_report.holdout_directional_accuracy_pct,
            "holdout_coverage_pct": ret_report.holdout_coverage_pct,
            "holdout_beats_zero_baseline": ret_report.holdout_beats_baseline,
        },
        "regime_slices_logistic": regime_slices,
        "backtest_paper_summary": {
            "strategy": bt.strategy_name,
            "total_trades": bt.metrics.total_trades,
            "win_rate_pct": bt.metrics.win_rate_pct,
            "total_net_pnl_inr": bt.metrics.total_net_pnl,
            "total_costs_paid_inr": bt.metrics.total_costs_paid,
            "max_drawdown_pct": bt.metrics.max_drawdown_pct,
            "profit_factor": bt.metrics.profit_factor,
        },
        "micro_capital_1000_inr_check": {
            "capital_inr": 1000.0,
            "max_nominal_risk_inr": 10.0,
            "entry_price_inr": 250.0,
            "stop_loss_inr": 242.0,
            "sized_quantity": micro_sizing.quantity,
            "total_risk_including_costs_inr": micro_sizing.total_risk_inr,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run reproducible TradeIntel evaluation benchmark.")
    parser.add_argument("--csv", type=Path, default=None, help="Optional OHLCV CSV file path.")
    parser.add_argument("--horizon", type=int, default=5, help="Forecast horizon in trading sessions.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed for synthetic series.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args()

    report = run_benchmark(csv_path=args.csv, horizon=args.horizon, seed=args.seed)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"TradeIntel Reproducible Benchmark ({report['source']}, H={report['horizon_bars']})")
        print(f"Paper-only: {report['paper_only']} | Live execution: {report['live_execution_enabled']}")
        print("-" * 72)
        for name, m in report["classification_models"].items():
            print(
                f"{name:<22} | CV Acc: {m['cv_mean_accuracy']:.4f} | "
                f"CV Brier: {m['cv_mean_brier_score']:.4f} | "
                f"Holdout Brier: {m['holdout_brier_score']:.4f} | "
                f"LogLoss: {m['holdout_log_loss']:.4f} | "
                f"ECE: {m['holdout_calibration']['ece']:.4f}"
            )
        rf = report["return_forecasting"]
        print("-" * 72)
        print(
            f"Ridge Return Forecaster | Holdout MAE: {rf['holdout_mae_pct']}% vs Zero Baseline: "
            f"{rf['holdout_zero_baseline_mae_pct']}% | Coverage: {rf['holdout_coverage_pct']}%"
        )
        bt = report["backtest_paper_summary"]
        print(
            f"Paper Backtest ({bt['strategy']}) | Trades: {bt['total_trades']} | "
            f"Net PnL: INR {bt['total_net_pnl_inr']:.2f} | Costs: INR {bt['total_costs_paid_inr']:.2f} | "
            f"MaxDD: {bt['max_drawdown_pct']:.2f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
