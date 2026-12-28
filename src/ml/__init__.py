"""Machine Learning Intelligence Package Exports."""

from src.ml.dataset import DatasetEligibilityReport, check_dataset_eligibility
from src.ml.targets import PriceDirection, TargetConfig, create_forward_labels
from src.ml.features import FEATURE_COLUMNS, extract_ml_features
from src.ml.metrics import MulticlassMetrics, compute_multiclass_metrics
from src.ml.models import (
    BaseModel,
    MajorityClassBaseline,
    SoftmaxLogisticRegression,
    DecisionStumpEnsemble,
)
from src.ml.walk_forward import (
    WalkForwardFoldResult,
    WalkForwardResult,
    walk_forward_evaluate,
)
from src.ml.prediction import (
    PredictionStatus,
    PredictionReport,
    AbstentionPolicyConfig,
    evaluate_abstention_policy,
)
from src.ml.strategy_adapter import MLProbabilityStrategy

__all__ = [
    "DatasetEligibilityReport",
    "check_dataset_eligibility",
    "PriceDirection",
    "TargetConfig",
    "create_forward_labels",
    "FEATURE_COLUMNS",
    "extract_ml_features",
    "MulticlassMetrics",
    "compute_multiclass_metrics",
    "BaseModel",
    "MajorityClassBaseline",
    "SoftmaxLogisticRegression",
    "DecisionStumpEnsemble",
    "WalkForwardFoldResult",
    "WalkForwardResult",
    "walk_forward_evaluate",
    "PredictionStatus",
    "PredictionReport",
    "AbstentionPolicyConfig",
    "evaluate_abstention_policy",
    "MLProbabilityStrategy",
]
