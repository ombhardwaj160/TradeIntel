"""Explainable Signal Generation Pipeline with provenance tracking and abstention governance."""

import uuid
from typing import Optional, List, Dict, Any, Tuple
from datetime import datetime, timezone
import pandas as pd
import numpy as np

from src.data.schemas import Timeframe, Exchange
from src.data.manifest import DatasetManifest
from src.data.quality import validate_market_data
from src.analysis.indicators import calculate_all_indicators
from src.analysis.trend import analyze_trend
from src.analysis.support_resistance import calculate_support_resistance_zones
from src.risk.models import TradeDirection, ProductType, RiskBudgetConfig
from src.risk.stops import calculate_atr_stop
from src.risk.targets import calculate_rr_target
from src.risk.position_sizing import calculate_position_size
from src.risk.costs import calculate_indian_transaction_costs
from src.ml.models import BaseModel as MLBaseModel, SoftmaxLogisticRegression
from src.ml.features import extract_ml_features
from src.ml.targets import PriceDirection
from src.ml.prediction import (
    evaluate_abstention_policy,
    AbstentionPolicyConfig,
    PredictionStatus,
    PredictionReport,
)
from src.paper_trading.market_session import (
    evaluate_market_freshness,
    can_safely_generate_prediction,
    FreshnessStatus,
    MarketSessionState,
)
from src.paper_trading.models import SignalRecord, SignalAction
from src.paper_trading.journal import PaperJournal


class SignalGenerator:
    """Generates explainable, causal signals from verified historical/current market data."""

    def __init__(
        self,
        journal: PaperJournal,
        policy_config: Optional[AbstentionPolicyConfig] = None,
        risk_config: Optional[RiskBudgetConfig] = None,
        min_risk_reward: float = 1.5,
    ):
        self.journal = journal
        self.policy_config = policy_config or AbstentionPolicyConfig()
        self.risk_config = risk_config or RiskBudgetConfig(account_equity=100000.0)
        self.min_risk_reward = min_risk_reward

    def generate_signal(
        self,
        candles_df: pd.DataFrame,
        manifest: DatasetManifest,
        model: MLBaseModel,
        model_version: str = "1.0.0",
        walk_forward_f1: float = 0.45,
        horizon_bars: int = 3,
        evaluation_time: Optional[datetime] = None,
    ) -> SignalRecord:
        """Run the complete 11-step signal generation and governance pipeline."""
        rejection_reasons: List[str] = []
        action = SignalAction.NO_TRADE

        # 1. Market session and data freshness check
        tf = Timeframe(manifest.timeframe) if isinstance(manifest.timeframe, str) else manifest.timeframe
        exch = Exchange(manifest.exchange) if isinstance(manifest.exchange, str) else manifest.exchange
        last_retrieval = pd.to_datetime(manifest.import_timestamp).to_pydatetime() if hasattr(manifest, "import_timestamp") else None

        session_state = evaluate_market_freshness(
            candles_df=candles_df,
            timeframe=tf,
            is_synthetic=manifest.is_synthetic,
            provider_id=manifest.source_provider,
            last_retrieval_time=last_retrieval,
            evaluation_time=evaluation_time,
        )

        can_predict, freshness_reasons = can_safely_generate_prediction(session_state)
        if not can_predict:
            rejection_reasons.extend(freshness_reasons)

        # 2. Data quality audit
        if not candles_df.empty:
            q_report = validate_market_data(
                candles_df,
                timeframe=tf,
                strict=False,
                is_synthetic=manifest.is_synthetic,
            )
            if not q_report.is_valid:
                rejection_reasons.append(f"Data quality issues detected: {len(q_report.issues)} errors.")

        # Minimum bar count check (need history for 200 EMA + 14 ATR + ML features)
        if len(candles_df) < 60:
            rejection_reasons.append(f"Insufficient history: {len(candles_df)} bars (need >= 60).")

        latest_candle_ts = str(candles_df["timestamp"].iloc[-1]) if not candles_df.empty else datetime.now(timezone.utc).isoformat()
        ref_price = float(candles_df["close"].iloc[-1]) if not candles_df.empty else 0.0

        # Technical context variables
        trend_name = "NEUTRAL"
        rsi_val: Optional[float] = None
        atr_val: Optional[float] = None
        sup_zone: Optional[float] = None
        res_zone: Optional[float] = None
        prop_stop: Optional[float] = None
        prop_target: Optional[float] = None
        sugg_qty: int = 0
        risk_inr: float = 0.0
        est_costs: float = 0.0
        rr_ratio: float = 0.0

        prob_up: float = 0.333
        prob_down: float = 0.333
        prob_sideways: float = 0.334
        pred_dir = PriceDirection.SIDEWAYS
        pred_status = PredictionStatus.NO_TRADE

        # If data is eligible, compute indicators & ML features
        if len(rejection_reasons) == 0:
            # 3. Technical analysis indicators
            ind_df = calculate_all_indicators(candles_df)
            trend_res = analyze_trend(candles_df)
            trend_name = trend_res.trend_state

            rsi_series = ind_df.get("rsi_14")
            if rsi_series is not None and not rsi_series.empty and not pd.isna(rsi_series.iloc[-1]):
                rsi_val = round(float(rsi_series.iloc[-1]), 2)

            atr_series = ind_df.get("atr_14")
            if atr_series is not None and not atr_series.empty and not pd.isna(atr_series.iloc[-1]):
                atr_val = round(float(atr_series.iloc[-1]), 2)

            sr_zones = calculate_support_resistance_zones(candles_df)
            for z in sr_zones:
                z_type = z.zone_type.value if hasattr(z.zone_type, "value") else str(z.zone_type)
                if z_type == "SUPPORT" and z.upper_price < ref_price:
                    sup_zone = z.mid_price
                elif z_type == "RESISTANCE" and z.lower_price > ref_price and res_zone is None:
                    res_zone = z.mid_price

            # 4. Feature extraction
            feats = extract_ml_features(candles_df)
            latest_feat_row = feats.iloc[-1].values.reshape(1, -1)

            if np.isnan(latest_feat_row).any():
                rejection_reasons.append("Latest feature observation contains uncomputed warm-up NaNs.")
            else:
                # 5. Probabilities & Model Prediction
                probs = model.predict_proba(latest_feat_row)[0]
                classes = [PriceDirection.UP.value, PriceDirection.DOWN.value, PriceDirection.SIDEWAYS.value]
                prob_map = {c: probs[i] for i, c in enumerate(classes)}

                prob_up = round(float(prob_map.get(PriceDirection.UP.value, 0.0)), 4)
                prob_down = round(float(prob_map.get(PriceDirection.DOWN.value, 0.0)), 4)
                prob_sideways = round(float(prob_map.get(PriceDirection.SIDEWAYS.value, 0.0)), 4)

                # 6. Abstention Policy Governance
                pred_report: PredictionReport = evaluate_abstention_policy(
                    prob_up=prob_up,
                    prob_down=prob_down,
                    prob_sideways=prob_sideways,
                    walk_forward_f1=walk_forward_f1,
                    policy=self.policy_config,
                    instrument_id=manifest.instrument_id,
                    timeframe=tf.value if hasattr(tf, "value") else str(tf),
                    model_id=model.model_name,
                )
                pred_dir = pred_report.predicted_direction
                pred_status = pred_report.status

                if pred_status == PredictionStatus.NO_TRADE:
                    rejection_reasons.extend(pred_report.abstention_reasons)
                elif pred_status == PredictionStatus.EXPERIMENTAL:
                    rejection_reasons.append("Model is experimental (low walk-forward Macro F1).")

                # 7. Risk, Reward, and Stops
                atr_current = atr_val if (atr_val and atr_val > 0) else (ref_price * 0.015)
                prop_stop = calculate_atr_stop(
                    entry_price=ref_price,
                    atr_value=atr_current,
                    direction=TradeDirection.LONG,
                    multiplier=2.0,
                )

                prop_target = calculate_rr_target(
                    entry_price=ref_price,
                    stop_loss_price=prop_stop,
                    direction=TradeDirection.LONG,
                    rr_multiple=2.0,
                )
                rr_ratio = 2.0

                # 8. Sizing & Costs
                try:
                    size_res = calculate_position_size(
                        entry_price=ref_price,
                        stop_loss_price=prop_stop,
                        config=self.risk_config,
                        direction=TradeDirection.LONG,
                        target_price=prop_target,
                        product_type=ProductType.EQUITY_DELIVERY,
                    )
                    sugg_qty = size_res.quantity
                    risk_inr = size_res.planned_risk_inr
                    est_costs = size_res.cost_breakdown.total_estimated_costs
                except Exception as e:
                    rejection_reasons.append(f"Position sizing invalid: {e}")

                # 9. Evaluate Action Decision
                if pred_dir == PriceDirection.UP and pred_status == PredictionStatus.ACTIONABLE:
                    if trend_res.trend_state == "BEARISH":
                        rejection_reasons.append("Directional conflict: UP model prediction conflicts with BEARISH macro trend.")
                    elif rr_ratio < self.min_risk_reward:
                        rejection_reasons.append(f"Risk/Reward ratio ({rr_ratio:.2f}) below required {self.min_risk_reward:.2f}.")
                    elif sugg_qty <= 0:
                        rejection_reasons.append("Suggested position size is zero due to risk budget constraints.")
                    elif len(rejection_reasons) == 0:
                        action = SignalAction.BUY_CANDIDATE

                elif pred_dir == PriceDirection.DOWN:
                    # Explicit disclosure: DOWN signals are for exiting longs or defensive abstention
                    action = SignalAction.SELL_CANDIDATE
                    rejection_reasons.append("Model predicts DOWN. Marked as SELL CANDIDATE (for existing long exit; no naked short selling).")

                else:
                    action = SignalAction.NO_TRADE

        # Construct final explainable SignalRecord
        signal = SignalRecord(
            signal_id=f"SIG-{uuid.uuid4().hex[:8]}",
            decision_timestamp=datetime.now(timezone.utc),
            latest_candle_timestamp=latest_candle_ts,
            instrument_id=manifest.instrument_id,
            symbol=manifest.symbol,
            exchange=exch,
            timeframe=tf,
            horizon_bars=horizon_bars,
            model_name=model.model_name,
            model_version=model_version,
            dataset_manifest_id=manifest.dataset_id,
            is_experimental=(pred_status == PredictionStatus.EXPERIMENTAL),
            prob_up=prob_up,
            prob_down=prob_down,
            prob_sideways=prob_sideways,
            predicted_direction=pred_dir,
            prediction_status=pred_status,
            data_freshness=session_state.freshness_status,
            is_synthetic=manifest.is_synthetic,
            action=action,
            rejection_reasons=rejection_reasons,
            entry_reference_price=ref_price,
            proposed_stop_loss=prop_stop,
            proposed_target=prop_target,
            suggested_quantity=sugg_qty,
            risk_per_trade_inr=risk_inr,
            estimated_costs=est_costs,
            risk_reward_ratio=rr_ratio,
            trend_regime=trend_name,
            rsi_14=rsi_val,
            atr_14=atr_val,
            support_zone=sup_zone,
            resistance_zone=res_zone,
        )

        # Idempotently persist signal to journal
        self.journal.record_signal(signal)
        return signal
