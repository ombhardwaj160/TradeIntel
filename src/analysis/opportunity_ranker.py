"""
Opportunity Ranking and Multi-Factor Scoring Engine.
Computes weighted composite opportunity scores (0-100), classifies candidate status
(STRONG CANDIDATE, WATCH, WEAK, AVOID, INSUFFICIENT DATA), and enforces NO TRADE gates.
"""

from enum import Enum
from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
import numpy as np

from src.data.storage import ParquetCandleStore
from src.analysis.market_regime import MarketRegimeClassifier, MarketRegimeResult, MarketRegime
from src.analysis.opportunity_features import compute_stock_factors, StockFactorScores
from src.analysis.five_day_forecast import FiveDayForecaster, FiveDayForecastResult
from src.analysis.opportunity_risk import calculate_opportunity_trade_setup, OpportunityTradeSetup


class OpportunityStatus(str, Enum):
    STRONG_CANDIDATE = "STRONG_CANDIDATE"
    WATCH = "WATCH"
    WEAK = "WEAK"
    AVOID = "AVOID"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


DEFAULT_FACTOR_WEIGHTS: Dict[str, float] = {
    "relative_strength": 0.20,
    "momentum": 0.15,
    "trend_quality": 0.15,
    "sector_strength": 0.10,
    "volume_confirmation": 0.10,
    "price_structure": 0.10,
    "regime_compatibility": 0.10,
    "risk_reward": 0.05,
    "data_quality": 0.05,
}


class OpportunityScorecard:
    """Consolidated assessment for a single stock candidate."""

    def __init__(
        self,
        symbol: str,
        company_name: str,
        sector: str,
        exchange: str,
        composite_score: float,
        status: OpportunityStatus,
        factor_scores: StockFactorScores,
        forecast: FiveDayForecastResult,
        trade_setup: OpportunityTradeSetup,
        regime: MarketRegimeResult,
        as_of_date: str,
        rank: int = 1,
    ):
        self.symbol = symbol.upper()
        self.company_name = company_name
        self.sector = sector
        self.exchange = exchange.upper()
        self.composite_score = round(composite_score, 1)
        self.status = status
        self.factor_scores = factor_scores
        self.forecast = forecast
        self.trade_setup = trade_setup
        self.regime = regime
        self.as_of_date = as_of_date
        self.rank = rank

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rank": self.rank,
            "symbol": self.symbol,
            "company_name": self.company_name,
            "sector": self.sector,
            "exchange": self.exchange,
            "composite_score": self.composite_score,
            "status": self.status.value,
            "latest_price": self.trade_setup.current_price,
            "expected_return_5d_pct": self.forecast.expected_return_5d_pct,
            "probability_up": self.forecast.probability_up,
            "risk_reward_ratio": self.trade_setup.risk_reward_ratio,
            "net_return_tgt1_pct": self.trade_setup.net_return_tgt1_pct,
            "entry_zone": f"₹{self.trade_setup.entry_low:,.2f} – ₹{self.trade_setup.entry_high:,.2f}",
            "stop_loss": self.trade_setup.stop_loss,
            "target_1": self.trade_setup.target_1,
            "confidence": self.forecast.model_confidence,
            "as_of_date": self.as_of_date,
            "factors": self.factor_scores.to_dict(),
        }


class FiveDayOpportunityRanker:
    """Orchestrates multi-factor ranking, risk calculations, and NO TRADE gating."""

    def __init__(
        self,
        candle_store: ParquetCandleStore,
        weights: Optional[Dict[str, float]] = None,
    ):
        self.candle_store = candle_store
        self.weights = weights or DEFAULT_FACTOR_WEIGHTS
        self.regime_classifier = MarketRegimeClassifier(candle_store)
        self.forecaster = FiveDayForecaster(horizon_bars=5)

    def compute_composite_score(self, factors: StockFactorScores) -> float:
        """Calculates normalized 0-100 weighted score based on factor inputs."""
        w = self.weights
        total = (
            factors.relative_strength * w.get("relative_strength", 0.20)
            + factors.momentum * w.get("momentum", 0.15)
            + factors.trend_quality * w.get("trend_quality", 0.15)
            + factors.sector_strength * w.get("sector_strength", 0.10)
            + factors.volume_confirmation * w.get("volume_confirmation", 0.10)
            + factors.price_structure * w.get("price_structure", 0.10)
            + factors.regime_compatibility * w.get("regime_compatibility", 0.10)
            + factors.risk_reward * w.get("risk_reward", 0.05)
            + factors.data_quality * w.get("data_quality", 0.05)
        )
        return float(np.clip(total, 0.0, 100.0))

    def evaluate_stock(
        self,
        symbol: str,
        company_name: Optional[str] = None,
        sector: Optional[str] = None,
        exchange: str = "NSE",
        macro_regime: Optional[MarketRegimeResult] = None,
        stock_candles: Optional[pd.DataFrame] = None,
    ) -> OpportunityScorecard:
        """Evaluates an individual stock and returns a comprehensive scorecard."""
        inst_id = f"{exchange}:{symbol.upper()}"
        df = stock_candles
        if df is None:
            df = self.candle_store.load_candles(inst_id, "1d", exchange)
        
        regime = macro_regime or self.regime_classifier.classify_regime()
        nifty_df = self.candle_store.load_candles("NSE:NIFTY50", "1d", "NSE")
        if stock_candles is not None and not df.empty and nifty_df is not None and not nifty_df.empty:
            nifty_df = nifty_df.loc[nifty_df["timestamp"].dt.date <= df.iloc[-1]["timestamp"].date()]

        if df is None or len(df) < 30:
            factors = compute_stock_factors(stock_df=None, symbol=symbol)
            forecast = self.forecaster.predict(df=None, factor_score_composite=0.0, symbol=symbol)
            trade_setup = OpportunityTradeSetup(
                symbol=symbol, current_price=0.0, entry_low=0.0, entry_high=0.0,
                stop_loss=0.0, target_1=0.0, target_2=0.0, risk_per_share=0.0,
                reward_per_share=0.0, risk_reward_ratio=0.0, suggested_quantity=0,
                position_value_inr=0.0, max_loss_inr=0.0, estimated_costs_inr=0.0,
                gross_return_tgt1_pct=0.0, net_return_tgt1_pct=0.0,
            )
            return OpportunityScorecard(
                symbol=symbol,
                company_name=company_name or symbol,
                sector=sector or "General",
                exchange=exchange,
                composite_score=0.0,
                status=OpportunityStatus.INSUFFICIENT_DATA,
                factor_scores=factors,
                forecast=forecast,
                trade_setup=trade_setup,
                regime=regime,
                as_of_date=str(pd.Timestamp.now().date()),
            )

        as_of_date = str(df.iloc[-1]["timestamp"])[:10]

        # Calculate factors
        factors = compute_stock_factors(
            stock_df=df,
            symbol=symbol,
            nifty_df=nifty_df,
            macro_regime=regime,
        )

        composite_score = self.compute_composite_score(factors)

        # 5-Day Forecast
        forecast = self.forecaster.predict(
            df=df,
            factor_score_composite=composite_score,
            symbol=symbol,
        )

        # Actionable Trade Boundaries & Cost
        trade_setup = calculate_opportunity_trade_setup(df=df, symbol=symbol)

        # Classify Status
        if factors.data_quality < 40.0 or len(df) < 60:
            status = OpportunityStatus.INSUFFICIENT_DATA
        elif (
            composite_score >= 72.0
            and trade_setup.risk_reward_ratio >= 1.4
            and trade_setup.net_return_tgt1_pct > 0.0
            and forecast.expected_return_5d_pct > 0.5
            and regime.regime != MarketRegime.STRONG_BEARISH
        ):
            status = OpportunityStatus.STRONG_CANDIDATE
        elif composite_score >= 58.0:
            status = OpportunityStatus.WATCH
        elif composite_score >= 42.0:
            status = OpportunityStatus.WEAK
        else:
            status = OpportunityStatus.AVOID

        return OpportunityScorecard(
            symbol=symbol,
            company_name=company_name or symbol,
            sector=sector or "General",
            exchange=exchange,
            composite_score=composite_score,
            status=status,
            factor_scores=factors,
            forecast=forecast,
            trade_setup=trade_setup,
            regime=regime,
            as_of_date=as_of_date,
        )

    def rank_universe(
        self,
        candidate_symbols: List[Dict[str, str]],
        min_score: float = 0.0,
    ) -> Tuple[List[OpportunityScorecard], MarketRegimeResult, bool]:
        """
        Ranks an entire collection of candidate symbols.
        Returns: (ranked_scorecards, macro_regime, is_no_trade_overall).
        """
        macro_regime = self.regime_classifier.classify_regime()
        
        scorecards: List[OpportunityScorecard] = []
        for item in candidate_symbols:
            sym = item.get("symbol", "")
            name = item.get("name", sym)
            sec = item.get("sector", "General")
            exch = item.get("exchange", "NSE")
            
            try:
                card = self.evaluate_stock(
                    symbol=sym,
                    company_name=name,
                    sector=sec,
                    exchange=exch,
                    macro_regime=macro_regime,
                )
                if card.composite_score >= min_score:
                    scorecards.append(card)
            except Exception:
                pass

        # Sort descending by composite score, then by risk/reward
        scorecards.sort(
            key=lambda x: (x.composite_score, x.trade_setup.risk_reward_ratio),
            reverse=True,
        )

        # Assign ordinal ranks
        for idx, card in enumerate(scorecards, 1):
            card.rank = idx

        # Determine NO TRADE overall condition
        strong_candidates = [c for c in scorecards if c.status == OpportunityStatus.STRONG_CANDIDATE]
        is_no_trade = (
            len(strong_candidates) == 0
            or macro_regime.regime in (MarketRegime.STRONG_BEARISH, MarketRegime.HIGH_VOLATILITY_UNCERTAIN)
        )

        return scorecards, macro_regime, is_no_trade
