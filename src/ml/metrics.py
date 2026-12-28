"""Statistical evaluation metrics for multiclass market movement predictions."""

from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict
from src.ml.targets import PriceDirection


class MulticlassMetrics(BaseModel):
    """Rigorous classification metrics handling small samples and missing classes safely."""
    model_config = ConfigDict(frozen=True)

    sample_size: int
    accuracy: float
    balanced_accuracy: float
    macro_f1: float
    brier_score: float
    log_loss_score: Optional[float] = None
    
    # Class-level breakdown
    per_class_precision: Dict[str, float]
    per_class_recall: Dict[str, float]
    per_class_f1: Dict[str, float]
    per_class_support: Dict[str, int]
    
    confusion_matrix: List[List[int]]  # Rows: True [UP, DOWN, SIDEWAYS], Cols: Pred [UP, DOWN, SIDEWAYS]
    classes: List[str]


def compute_multiclass_metrics(
    y_true: List[str],
    y_pred: List[str],
    y_prob: Optional[np.ndarray] = None,
    classes: Optional[List[str]] = None,
) -> MulticlassMetrics:
    """Compute comprehensive multiclass performance metrics purely using numpy/pandas.
    
    Safely handles edge cases: missing classes in test partition, zero divisions, small samples.
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have identical length.")

    n = len(y_true)
    if n == 0:
        return MulticlassMetrics(
            sample_size=0,
            accuracy=0.0,
            balanced_accuracy=0.0,
            macro_f1=0.0,
            brier_score=0.0,
            per_class_precision={},
            per_class_recall={},
            per_class_f1={},
            per_class_support={},
            confusion_matrix=[[]],
            classes=classes or [PriceDirection.UP.value, PriceDirection.DOWN.value, PriceDirection.SIDEWAYS.value],
        )

    class_list = classes or [PriceDirection.UP.value, PriceDirection.DOWN.value, PriceDirection.SIDEWAYS.value]
    cls_idx = {c: i for i, c in enumerate(class_list)}
    num_classes = len(class_list)

    # 1. Confusion Matrix
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for yt, yp in zip(y_true, y_pred):
        if yt in cls_idx and yp in cls_idx:
            cm[cls_idx[yt], cls_idx[yp]] += 1

    # 2. Overall Accuracy
    correct = sum(cm[i, i] for i in range(num_classes))
    total = np.sum(cm)
    accuracy = round(float(correct / total), 4) if total > 0 else 0.0

    # 3. Per-class Precision, Recall, F1
    precision_map: Dict[str, float] = {}
    recall_map: Dict[str, float] = {}
    f1_map: Dict[str, float] = {}
    support_map: Dict[str, int] = {}

    recalls: List[float] = []
    f1s: List[float] = []

    for i, c in enumerate(class_list):
        tp = cm[i, i]
        fp = np.sum(cm[:, i]) - tp
        fn = np.sum(cm[i, :]) - tp
        support = int(np.sum(cm[i, :]))
        support_map[c] = support

        # Precision = TP / (TP + FP)
        prec = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        # Recall = TP / (TP + FN)
        rec = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        # F1 = 2 * (P * R) / (P + R)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        precision_map[c] = round(float(prec), 4)
        recall_map[c] = round(float(rec), 4)
        f1_map[c] = round(float(f1), 4)

        if support > 0:
            recalls.append(rec)
            f1s.append(f1)
        else:
            recalls.append(0.0)
            f1s.append(0.0)

    balanced_acc = round(float(np.mean(recalls)), 4) if recalls else 0.0
    macro_f1 = round(float(np.mean(f1s)), 4) if f1s else 0.0

    # 4. Multi-class Brier Score and Log Loss
    brier_score = 0.0
    log_loss_score: Optional[float] = None

    if y_prob is not None and len(y_prob) == n:
        # Convert y_true to one-hot matrix
        one_hot = np.zeros((n, num_classes))
        for row_i, yt in enumerate(y_true):
            if yt in cls_idx:
                one_hot[row_i, cls_idx[yt]] = 1.0

        # Multi-class Brier score = 1/N * sum( (p_ik - y_ik)^2 )
        brier_score = round(float(np.mean(np.sum((y_prob - one_hot) ** 2, axis=1))), 4)

        # Multi-class log-loss with clipping
        eps = 1e-15
        clipped_prob = np.clip(y_prob, eps, 1.0 - eps)
        log_loss_score = round(float(-np.mean(np.sum(one_hot * np.log(clipped_prob), axis=1))), 4)

    return MulticlassMetrics(
        sample_size=n,
        accuracy=accuracy,
        balanced_accuracy=balanced_acc,
        macro_f1=macro_f1,
        brier_score=brier_score,
        log_loss_score=log_loss_score,
        per_class_precision=precision_map,
        per_class_recall=recall_map,
        per_class_f1=f1_map,
        per_class_support=support_map,
        confusion_matrix=cm.tolist(),
        classes=class_list,
    )
