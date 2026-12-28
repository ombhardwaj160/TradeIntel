"""Prediction report schemas and abstention / NO-TRADE policy engine."""

from enum import Enum
from typing import List, Dict, Optional
from datetime import datetime, timezone
from pydantic import BaseModel, Field, ConfigDict
from src.ml.targets import PriceDirection


class PredictionStatus(str, Enum):
    ACTIONABLE = "ACTIONABLE"
    EXPERIMENTAL = "EXPERIMENTAL"
    NO_TRADE = "NO_TRADE"


class PredictionReport(BaseModel):
    """Institutional ML forecast audit report with abstention and risk disclosures."""
    model_config = ConfigDict(frozen=True)

    prediction_timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    instrument_id: str
    timeframe: str
    model_id: str
    model_version: str = "1.0.0"
    
    # Probabilities
    prob_up: float = Field(..., ge=0.0, le=1.0)
    prob_down: float = Field(..., ge=0.0, le=1.0)
    prob_sideways: float = Field(..., ge=0.0, le=1.0)
    predicted_direction: PriceDirection
    
    # Governance & Abstention
    status: PredictionStatus
    confidence_margin: float = Field(..., description="Top probability minus second highest probability")
    abstention_reasons: List[str] = Field(default_factory=list)
    calibration_warning: Optional[str] = None
    expected_edge_justified: bool = False


class AbstentionPolicyConfig(BaseModel):
    """Configurable conditions under which the model MUST abstain from trading."""
    model_config = ConfigDict(frozen=True)

    min_confidence_prob: float = Field(0.50, ge=0.34, le=0.90, description="Minimum top probability required to enter")
    min_confidence_margin: float = Field(0.15, ge=0.0, le=0.50, description="Minimum separation from second highest class")
    min_walk_forward_macro_f1: float = Field(0.38, description="Minimum walk-forward F1 score required to be non-experimental")
    min_expected_return_pct: float = Field(1.20, description="Estimated move must exceed transaction costs + slippage")


def evaluate_abstention_policy(
    prob_up: float,
    prob_down: float,
    prob_sideways: float,
    walk_forward_f1: float,
    policy: AbstentionPolicyConfig,
    instrument_id: str,
    timeframe: str,
    model_id: str,
) -> PredictionReport:
    """Evaluate abstention gates. If confidence or calibration is weak, set NO_TRADE."""
    probs = [prob_up, prob_down, prob_sideways]
    sorted_probs = sorted(probs, reverse=True)
    top_p = sorted_probs[0]
    second_p = sorted_probs[1]
    margin = round(top_p - second_p, 4)

    # Determine predicted class
    if prob_up == top_p:
        pred_dir = PriceDirection.UP
    elif prob_down == top_p:
        pred_dir = PriceDirection.DOWN
    else:
        pred_dir = PriceDirection.SIDEWAYS

    reasons: List[str] = []
    cal_warning: Optional[str] = None
    status = PredictionStatus.ACTIONABLE

    # 1. Check historical out-of-sample validation quality
    if walk_forward_f1 < policy.min_walk_forward_macro_f1:
        reasons.append(
            f"Model walk-forward F1 ({walk_forward_f1:.2f}) is below acceptable threshold ({policy.min_walk_forward_macro_f1:.2f}). Forecast is EXPERIMENTAL."
        )
        status = PredictionStatus.EXPERIMENTAL

    # 2. Check SIDEWAYS forecast
    if pred_dir == PriceDirection.SIDEWAYS:
        reasons.append("Predicted outcome is SIDEWAYS (no clear directional expansion expected).")
        status = PredictionStatus.NO_TRADE

    # 3. Check probability threshold
    if top_p < policy.min_confidence_prob:
        reasons.append(
            f"Forecast confidence ({top_p:.2f}) is below minimum actionable threshold ({policy.min_confidence_prob:.2f})."
        )
        status = PredictionStatus.NO_TRADE

    # 4. Check confidence margin
    if margin < policy.min_confidence_margin:
        reasons.append(
            f"Confidence separation margin ({margin:.2f}) is too narrow (ambiguous multi-class probability)."
        )
        status = PredictionStatus.NO_TRADE

    if top_p < 0.60:
        cal_warning = "Probabilities are empirical uncalibrated model outputs; treat as decision ranking, not objective real-world odds."

    return PredictionReport(
        instrument_id=instrument_id,
        timeframe=timeframe,
        model_id=model_id,
        prob_up=round(prob_up, 4),
        prob_down=round(prob_down, 4),
        prob_sideways=round(prob_sideways, 4),
        predicted_direction=pred_dir,
        status=status,
        confidence_margin=margin,
        abstention_reasons=reasons,
        calibration_warning=cal_warning,
        expected_edge_justified=(status == PredictionStatus.ACTIONABLE),
    )
