"""Backtesting strategy adapter for ML probability signals."""

from typing import Optional
import numpy as np
import pandas as pd
from src.risk.models import TradeDirection
from src.analysis.indicators import calculate_atr
from src.backtesting.strategies import BaseStrategy, StrategySignal
from src.ml.models import BaseModel
from src.ml.features import extract_ml_features
from src.ml.targets import PriceDirection
from src.ml.prediction import evaluate_abstention_policy, AbstentionPolicyConfig, PredictionStatus


class MLProbabilityStrategy(BaseStrategy):
    """Backtesting strategy driven by walk-forward validated ML probabilities."""

    def __init__(
        self,
        fitted_model: BaseModel,
        walk_forward_f1: float,
        policy: Optional[AbstentionPolicyConfig] = None,
        atr_multiplier: float = 2.0,
        rr_multiple: float = 2.0,
    ):
        self.model = fitted_model
        self.walk_forward_f1 = walk_forward_f1
        self.policy = policy or AbstentionPolicyConfig()
        self.atr_multiplier = atr_multiplier
        self.rr_multiple = rr_multiple

    @property
    def name(self) -> str:
        return f"ML Probabilistic Strategy ({self.model.model_name})"

    def generate_signal(self, df: pd.DataFrame, current_idx: int) -> Optional[StrategySignal]:
        # Work on data up to current_idx only (Zero lookahead)
        if current_idx < 60:
            return None

        sub_df = df.iloc[: current_idx + 1]
        try:
            feats = extract_ml_features(sub_df)
        except Exception:
            return None

        last_feat_row = feats.iloc[-1].values.reshape(1, -1)
        if np.isnan(last_feat_row).any():
            return None

        probs = self.model.predict_proba(last_feat_row)[0]
        cls_list = self.model.classes_
        prob_dict = {c: probs[i] for i, c in enumerate(cls_list)}

        p_up = prob_dict.get(PriceDirection.UP.value, 0.0)
        p_down = prob_dict.get(PriceDirection.DOWN.value, 0.0)
        p_side = prob_dict.get(PriceDirection.SIDEWAYS.value, 0.0)

        report = evaluate_abstention_policy(
            prob_up=p_up,
            prob_down=p_down,
            prob_sideways=p_side,
            walk_forward_f1=self.walk_forward_f1,
            policy=self.policy,
            instrument_id=str(df.get("instrument_id", ["UNKNOWN"])[0]),
            timeframe=str(df.get("timeframe", ["1D"])[0]),
            model_id=self.model.model_name,
        )

        if report.status != PredictionStatus.ACTIONABLE:
            return None

        curr_close = float(sub_df["close"].iloc[-1])
        atr_series = calculate_atr(sub_df["high"], sub_df["low"], sub_df["close"], 14)
        curr_atr = float(atr_series.iloc[-1]) if not pd.isna(atr_series.iloc[-1]) else curr_close * 0.02

        if report.predicted_direction == PriceDirection.UP:
            stop = round(curr_close - (curr_atr * self.atr_multiplier), 2)
            risk = max(curr_close - stop, 0.1)
            target = round(curr_close + (risk * self.rr_multiple), 2)
            return StrategySignal(
                direction=TradeDirection.LONG,
                stop_loss=stop,
                target=target,
                reason=f"ML Confident UP (P={p_up:.2f}, Margin={report.confidence_margin:.2f})",
            )
        elif report.predicted_direction == PriceDirection.DOWN:
            stop = round(curr_close + (curr_atr * self.atr_multiplier), 2)
            risk = max(stop - curr_close, 0.1)
            target = round(curr_close - (risk * self.rr_multiple), 2)
            return StrategySignal(
                direction=TradeDirection.SHORT,
                stop_loss=stop,
                target=target,
                reason=f"ML Confident DOWN (P={p_down:.2f}, Margin={report.confidence_margin:.2f})",
            )

        return None
