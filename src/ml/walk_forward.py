"""Chronological walk-forward time-series validation with temporal purging and embargo."""

from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.ml.targets import PriceDirection, TargetConfig
from src.ml.models import BaseModel as MLBaseModel
from src.ml.metrics import compute_multiclass_metrics, MulticlassMetrics


class WalkForwardFoldResult(BaseModel):
    """Evaluation result for an individual chronological walk-forward split."""
    model_config = ConfigDict(frozen=True)

    fold_index: int
    train_start_idx: int
    train_end_idx: int
    val_start_idx: int
    val_end_idx: int
    train_size: int
    val_size: int
    train_date_range: Optional[Tuple[str, str]] = None
    val_date_range: Optional[Tuple[str, str]] = None
    metrics: MulticlassMetrics


class WalkForwardResult(BaseModel):
    """Aggregate result across all chronological validation windows."""
    model_config = ConfigDict(frozen=True)

    model_name: str
    total_folds: int
    total_evaluated_samples: int
    mean_accuracy: float
    mean_balanced_accuracy: float
    mean_macro_f1: float
    mean_brier_score: float
    test_isolation_verified: bool = True
    folds: List[WalkForwardFoldResult]
    combined_metrics: MulticlassMetrics
    test_set_metrics: Optional[MulticlassMetrics] = None


def walk_forward_evaluate(
    model: MLBaseModel,
    X: np.ndarray,
    y: List[str],
    timestamps: List[str],
    n_splits: int = 4,
    train_ratio: float = 0.6,
    purge_bars: int = 5,  # Temporal embargo equal to target horizon
    classes: Optional[List[str]] = None,
    reserve_test_ratio: float = 0.0,  # e.g. 0.15 for final untouched test partition
) -> WalkForwardResult:
    """Execute rigorous forward-chaining cross-validation with temporal embargo.
    
    Guarantees:
    - Zero random shuffling.
    - All training precedes validation chronologically.
    - An embargo of `purge_bars` separates training and validation to prevent overlapping horizon leakage.
    - Contiguous non-overlapping validation intervals.
    - Model and all learned scalers/imputers fit strictly on the train window.
    - Optional final untouched test period reserved completely outside the walk-forward validation folds.
    """
    n_samples = len(X)
    if n_samples < 80:
        raise ValueError(f"Insufficient samples for walk-forward evaluation (got {n_samples}, need >= 80).")

    class_list = classes or [PriceDirection.UP.value, PriceDirection.DOWN.value, PriceDirection.SIDEWAYS.value]

    # Reserve final untouched test partition if requested
    if reserve_test_ratio > 0.0:
        n_test = int(n_samples * reserve_test_ratio)
        cv_samples = n_samples - n_test
        X_test = X[cv_samples:]
        y_test = y[cv_samples:]
    else:
        cv_samples = n_samples
        X_test = None
        y_test = None

    initial_train_size = int(cv_samples * train_ratio)
    test_total_size = cv_samples - initial_train_size
    fold_test_size = int(test_total_size / n_splits)

    if fold_test_size < 10:
        raise ValueError("Fold validation window is too small; reduce n_splits or increase dataset size.")

    fold_results: List[WalkForwardFoldResult] = []
    all_y_true: List[str] = []
    all_y_pred: List[str] = []
    all_y_prob: List[np.ndarray] = []

    for fold_i in range(n_splits):
        # Disjoint validation windows:
        # Fold 0: val is [train_end_0 + purge, train_end_0 + purge + fold_size]
        # Next fold training expands up to previous val_start
        curr_val_start = initial_train_size + (fold_i * fold_test_size)
        curr_train_end = max(0, curr_val_start - purge_bars)
        curr_val_end = min(cv_samples, curr_val_start + fold_test_size)

        if curr_train_end < int(initial_train_size * 0.5) or curr_val_start >= cv_samples:
            continue

        X_train = X[:curr_train_end]
        y_train = y[:curr_train_end]

        X_val = X[curr_val_start:curr_val_end]
        y_val = y[curr_val_start:curr_val_end]

        # Skip fold if validation window has fewer than 5 samples
        if len(y_val) < 5 or len(y_train) < 20:
            continue

        # Fit model purely on train partition
        model.fit(X_train, y_train, classes=class_list)

        probs = model.predict_proba(X_val)
        preds = model.predict(X_val)

        fold_metrics = compute_multiclass_metrics(
            y_true=y_val,
            y_pred=preds,
            y_prob=probs,
            classes=class_list,
        )

        tr_d = (timestamps[0], timestamps[curr_train_end - 1]) if timestamps else None
        val_d = (timestamps[curr_val_start], timestamps[curr_val_end - 1]) if timestamps else None

        fold_results.append(
            WalkForwardFoldResult(
                fold_index=fold_i + 1,
                train_start_idx=0,
                train_end_idx=curr_train_end,
                val_start_idx=curr_val_start,
                val_end_idx=curr_val_end,
                train_size=len(y_train),
                val_size=len(y_val),
                train_date_range=tr_d,
                val_date_range=val_d,
                metrics=fold_metrics,
            )
        )

        all_y_true.extend(y_val)
        all_y_pred.extend(preds)
        all_y_prob.append(probs)

    if not fold_results:
        raise ValueError("No valid walk-forward folds could be constructed.")

    y_prob_concat = np.vstack(all_y_prob) if all_y_prob else None
    combined_metrics = compute_multiclass_metrics(
        y_true=all_y_true,
        y_pred=all_y_pred,
        y_prob=y_prob_concat,
        classes=class_list,
    )

    mean_acc = round(float(np.mean([f.metrics.accuracy for f in fold_results])), 4)
    mean_bal_acc = round(float(np.mean([f.metrics.balanced_accuracy for f in fold_results])), 4)
    mean_f1 = round(float(np.mean([f.metrics.macro_f1 for f in fold_results])), 4)
    mean_brier = round(float(np.mean([f.metrics.brier_score for f in fold_results])), 4)

    # Evaluate final untouched test set if reserved
    test_metrics = None
    if X_test is not None and y_test is not None and len(y_test) > 0:
        # Fit on all cv_samples
        model.fit(X[:cv_samples], y[:cv_samples], classes=class_list)
        t_probs = model.predict_proba(X_test)
        t_preds = model.predict(X_test)
        test_metrics = compute_multiclass_metrics(
            y_true=y_test,
            y_pred=t_preds,
            y_prob=t_probs,
            classes=class_list,
        )

    return WalkForwardResult(
        model_name=model.model_name,
        total_folds=len(fold_results),
        total_evaluated_samples=len(all_y_true),
        mean_accuracy=mean_acc,
        mean_balanced_accuracy=mean_bal_acc,
        mean_macro_f1=mean_f1,
        mean_brier_score=mean_brier,
        test_isolation_verified=(reserve_test_ratio > 0.0),
        folds=fold_results,
        combined_metrics=combined_metrics,
        test_set_metrics=test_metrics,
    )
