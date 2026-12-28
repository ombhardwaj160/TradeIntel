"""Native, lightweight, reproducible machine learning models for market direction classification."""

from abc import ABC, abstractmethod
from typing import List, Optional, Tuple, Dict, Any
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict
from src.ml.targets import PriceDirection


class BaseModel(ABC):
    """Abstract model interface with deterministic random state."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        pass

    @abstractmethod
    def fit(self, X: np.ndarray, y: List[str], classes: List[str]) -> "BaseModel":
        """Fit model strictly on training partition."""
        pass

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return probability matrix of shape (n_samples, n_classes)."""
        pass

    def predict(self, X: np.ndarray) -> List[str]:
        """Predict class with highest probability."""
        probs = self.predict_proba(X)
        pred_indices = np.argmax(probs, axis=1)
        return [self.classes_[idx] for idx in pred_indices]


class MajorityClassBaseline(BaseModel):
    """Always predicts the empirical class distribution of the training window."""

    def __init__(self):
        self.classes_: List[str] = []
        self.priors_: np.ndarray = np.array([])

    @property
    def model_name(self) -> str:
        return "Majority Class Baseline"

    def fit(self, X: np.ndarray, y: List[str], classes: List[str]) -> "MajorityClassBaseline":
        self.classes_ = list(classes)
        counts = {c: 0 for c in self.classes_}
        for item in y:
            if item in counts:
                counts[item] += 1
        total = max(1, len(y))
        self.priors_ = np.array([counts[c] / total for c in self.classes_])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        n = len(X)
        return np.tile(self.priors_, (n, 1))


class SoftmaxLogisticRegression(BaseModel):
    """Native multinomial logistic regression with L2 regularization and standard scaling."""

    def __init__(self, learning_rate: float = 0.05, max_iter: int = 400, l2_reg: float = 0.01, random_state: int = 42):
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.l2_reg = l2_reg
        self.random_state = random_state
        self.classes_: List[str] = []
        self.weights_: Optional[np.ndarray] = None
        self.bias_: Optional[np.ndarray] = None
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None

    @property
    def model_name(self) -> str:
        return "Multinomial Logistic Regression (L2)"

    def _standardize(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        if fit:
            self.mean_ = np.nanmean(X, axis=0)
            self.std_ = np.nanstd(X, axis=0)
            self.std_[self.std_ == 0.0] = 1.0  # prevent div by zero
        # Impute remaining nans with mean
        X_clean = np.where(np.isnan(X), self.mean_, X)
        return (X_clean - self.mean_) / self.std_

    def _softmax(self, z: np.ndarray) -> np.ndarray:
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def fit(self, X: np.ndarray, y: List[str], classes: List[str]) -> "SoftmaxLogisticRegression":
        rng = np.random.default_rng(self.random_state)
        self.classes_ = list(classes)
        k = len(self.classes_)
        n_samples, n_features = X.shape

        X_norm = self._standardize(X, fit=True)

        # One-hot encoding
        y_enc = np.zeros((n_samples, k))
        cls_idx = {c: i for i, c in enumerate(self.classes_)}
        for i, val in enumerate(y):
            if val in cls_idx:
                y_enc[i, cls_idx[val]] = 1.0

        # Gradient Descent initialization
        self.weights_ = rng.normal(0, 0.01, (n_features, k))
        self.bias_ = np.zeros((1, k))

        # Training loop
        for _ in range(self.max_iter):
            logits = np.dot(X_norm, self.weights_) + self.bias_
            probs = self._softmax(logits)

            # Gradient with L2 penalty
            error = probs - y_enc
            grad_w = (np.dot(X_norm.T, error) / n_samples) + (self.l2_reg * self.weights_)
            grad_b = np.sum(error, axis=0, keepdims=True) / n_samples

            self.weights_ -= self.learning_rate * grad_w
            self.bias_ -= self.learning_rate * grad_b

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.weights_ is None:
            raise ValueError("Model is not fitted.")
        X_norm = self._standardize(X, fit=False)
        logits = np.dot(X_norm, self.weights_) + self.bias_
        return self._softmax(logits)


class DecisionStumpEnsemble(BaseModel):
    """Native Bagged Decision Stump & Tree ensemble (Random Forest equivalent)."""

    def __init__(self, n_estimators: int = 50, max_depth: int = 3, random_state: int = 42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.classes_: List[str] = []
        self.trees_: List[Dict[str, Any]] = []

    @property
    def model_name(self) -> str:
        return f"Random Forest Ensemble ({self.n_estimators} trees)"

    def _build_tree(self, X: np.ndarray, y_indices: np.ndarray, depth: int, k: int, rng: np.random.RandomState) -> Dict[str, Any]:
        n_samples, n_features = X.shape
        counts = np.bincount(y_indices, minlength=k)
        probs = counts / max(1, len(y_indices))

        # Leaf condition
        if depth >= self.max_depth or n_samples < 10 or np.max(probs) >= 0.95:
            return {"is_leaf": True, "probs": probs}

        # Subsample features (sqrt(n_features))
        n_sub = max(1, int(np.sqrt(n_features)))
        feat_subset = rng.choice(n_features, n_sub, replace=False)

        best_gini = 1.0
        best_feat = None
        best_thresh = None
        best_left_idx = None
        best_right_idx = None

        curr_gini = 1.0 - np.sum(probs ** 2)

        for f in feat_subset:
            vals = X[:, f]
            finite_vals = vals[~np.isnan(vals)]
            if len(finite_vals) < 5:
                continue
            thresholds = np.percentile(finite_vals, [25, 50, 75])

            for th in thresholds:
                left_mask = vals <= th
                right_mask = vals > th
                if np.sum(left_mask) < 4 or np.sum(right_mask) < 4:
                    continue

                left_counts = np.bincount(y_indices[left_mask], minlength=k)
                right_counts = np.bincount(y_indices[right_mask], minlength=k)

                gini_left = 1.0 - np.sum((left_counts / len(y_indices[left_mask])) ** 2)
                gini_right = 1.0 - np.sum((right_counts / len(y_indices[right_mask])) ** 2)

                weighted_gini = (np.sum(left_mask) * gini_left + np.sum(right_mask) * gini_right) / n_samples
                if weighted_gini < best_gini:
                    best_gini = weighted_gini
                    best_feat = f
                    best_thresh = th
                    best_left_idx = left_mask
                    best_right_idx = right_mask

        if best_feat is None or best_gini >= curr_gini:
            return {"is_leaf": True, "probs": probs}

        return {
            "is_leaf": False,
            "feature": best_feat,
            "threshold": best_thresh,
            "left": self._build_tree(X[best_left_idx], y_indices[best_left_idx], depth + 1, k, rng),
            "right": self._build_tree(X[best_right_idx], y_indices[best_right_idx], depth + 1, k, rng),
            "probs": probs,
        }

    def fit(self, X: np.ndarray, y: List[str], classes: List[str]) -> "DecisionStumpEnsemble":
        rng = np.random.RandomState(self.random_state)
        self.classes_ = list(classes)
        k = len(self.classes_)
        cls_idx = {c: i for i, c in enumerate(self.classes_)}
        y_indices = np.array([cls_idx.get(val, 0) for val in y])

        n_samples = len(X)
        self.trees_ = []

        for _ in range(self.n_estimators):
            # Bootstrap sample
            boot_idx = rng.choice(n_samples, n_samples, replace=True)
            tree = self._build_tree(X[boot_idx], y_indices[boot_idx], depth=0, k=k, rng=rng)
            self.trees_.append(tree)

        return self

    def _predict_row(self, tree: Dict[str, Any], row: np.ndarray) -> np.ndarray:
        if tree["is_leaf"]:
            return tree["probs"]
        val = row[tree["feature"]]
        if np.isnan(val) or val <= tree["threshold"]:
            return self._predict_row(tree["left"], row)
        else:
            return self._predict_row(tree["right"], row)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.trees_:
            raise ValueError("Model is not fitted.")
        all_probs = []
        for row in X:
            tree_probs = [self._predict_row(t, row) for t in self.trees_]
            avg_prob = np.mean(tree_probs, axis=0)
            all_probs.append(avg_prob)
        return np.array(all_probs)
