"""
Unit and Integration Tests for Five-Day Opportunity Intelligence Engine.
Verifies Market Regime Classifier, Multi-Factor Scoring, 5-Day Forecasting,
Trade Boundary Sizing, Walk-Forward Validation, and NO TRADE Gating
using isolated synthetic fixtures (CI-safe, deterministic, offline).
"""

import pytest
import pandas as pd
import numpy as np

from src.data.storage import ParquetCandleStore
from src.analysis.market_regime import MarketRegimeClassifier, MarketRegime
from src.analysis.opportunity_features import compute_stock_factors
from src.analysis.five_day_forecast import FiveDayForecaster, standard_normal_cdf
from src.analysis.opportunity_risk import calculate_opportunity_trade_setup
from src.analysis.opportunity_ranker import (
    FiveDayOpportunityRanker,
    OpportunityStatus,
)
from src.analysis.opportunity_validation import (
    FiveDayOpportunityValidator,
    ValidationVerdict,
)


def _make_ohlcv(start: str, periods: int, base: float, drift: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=periods, freq="B", tz="UTC")
    steps = drift + rng.normal(0.0, 0.012, size=periods)
    closes = base * np.cumprod(1.0 + steps)
    opens = np.roll(closes, 1) * (1.0 + rng.normal(0.0, 0.002, size=periods))
    opens[0] = base
    highs = np.maximum(opens, closes) * (1.0 + np.abs(rng.normal(0.004, 0.003, size=periods)))
    lows = np.minimum(opens, closes) * (1.0 - np.abs(rng.normal(0.004, 0.003, size=periods)))
    volumes = rng.integers(80_000, 400_000, size=periods).astype(float)
    return pd.DataFrame({
        "timestamp": dates,
        "open": np.round(opens, 2),
        "high": np.round(highs, 2),
        "low": np.round(lows, 2),
        "close": np.round(closes, 2),
        "volume": volumes,
        "open_interest": np.zeros(periods, dtype=float),
    })


@pytest.fixture
def candle_store(tmp_path):
    store = ParquetCandleStore(tmp_path / "processed")
    store.write_candles_atomic(_make_ohlcv("2024-01-01", 320, 22000.0, 0.0005, seed=101), "NSE:NIFTY50", "NSE", "1d")
    store.write_candles_atomic(_make_ohlcv("2024-01-01", 320, 1400.0, 0.0012, seed=202), "NSE:RELIANCE", "NSE", "1d")
    store.write_candles_atomic(_make_ohlcv("2024-01-01", 320, 3500.0, 0.0009, seed=303), "NSE:TCS", "NSE", "1d")
    store.write_candles_atomic(_make_ohlcv("2024-01-01", 320, 1500.0, 0.0010, seed=404), "NSE:INFY", "NSE", "1d")
    return store


@pytest.fixture
def ranker(candle_store):
    return FiveDayOpportunityRanker(candle_store=candle_store)


@pytest.fixture
def synthetic_stock_df():
    dates = pd.date_range("2024-01-01", periods=120, freq="B")
    return pd.DataFrame({
        "timestamp": dates,
        "open": np.linspace(100, 150, 120),
        "high": np.linspace(102, 153, 120),
        "low": np.linspace(99, 148, 120),
        "close": np.linspace(101, 152, 120),
        "volume": np.full(120, 50000),
    })


def test_market_regime_classification(candle_store):
    classifier = MarketRegimeClassifier(candle_store)
    res = classifier.classify_regime()
    assert res.regime in [
        MarketRegime.STRONG_BULLISH,
        MarketRegime.BULLISH,
        MarketRegime.SIDEWAYS,
        MarketRegime.BEARISH,
        MarketRegime.STRONG_BEARISH,
        MarketRegime.HIGH_VOLATILITY_UNCERTAIN,
    ]
    assert 0.0 <= res.confidence <= 1.0
    assert res.nifty_price > 10000.0
    assert isinstance(res.rationale, str) and len(res.rationale) > 10


def test_factor_scoring_calculation(synthetic_stock_df):
    factors = compute_stock_factors(stock_df=synthetic_stock_df, symbol="TESTSTOCK")
    assert 0.0 <= factors.trend_quality <= 100.0
    assert 0.0 <= factors.momentum <= 100.0
    assert 0.0 <= factors.volatility <= 100.0
    assert 0.0 <= factors.price_structure <= 100.0
    assert factors.data_quality >= 40.0


def test_factor_scoring_empty_data():
    factors = compute_stock_factors(stock_df=None, symbol="EMPTY")
    assert factors.trend_quality == 0.0
    assert factors.momentum == 0.0
    assert factors.data_quality == 10.0


def test_five_day_forecasting(synthetic_stock_df):
    forecaster = FiveDayForecaster(horizon_bars=5)
    res = forecaster.predict(df=synthetic_stock_df, factor_score_composite=75.0, symbol="TEST")
    assert res.expected_return_5d_pct > 0.0
    assert 0.35 <= res.probability_up <= 0.68
    assert res.lower_interval_90_pct < res.upper_interval_90_pct
    assert res.expected_downside_pct > 0.0


def test_standard_normal_cdf():
    assert abs(standard_normal_cdf(0.0) - 0.50) < 1e-4
    assert standard_normal_cdf(1.96) > 0.97
    assert standard_normal_cdf(-1.96) < 0.03


def test_trade_setup_calculation(synthetic_stock_df):
    setup = calculate_opportunity_trade_setup(df=synthetic_stock_df, symbol="TEST")
    assert setup.current_price > 0.0
    assert setup.stop_loss < setup.current_price
    assert setup.target_1 > setup.current_price
    assert setup.target_2 > setup.target_1
    assert setup.risk_reward_ratio >= 1.0
    assert setup.suggested_quantity >= 1
    assert setup.estimated_costs_inr > 0.0


def test_opportunity_ranker_evaluate_stock(ranker):
    card = ranker.evaluate_stock("RELIANCE", company_name="Reliance Industries", exchange="NSE")
    assert card.symbol == "RELIANCE"
    assert 0.0 <= card.composite_score <= 100.0
    assert card.status in [
        OpportunityStatus.STRONG_CANDIDATE,
        OpportunityStatus.WATCH,
        OpportunityStatus.WEAK,
        OpportunityStatus.AVOID,
        OpportunityStatus.INSUFFICIENT_DATA,
    ]
    assert card.trade_setup.current_price > 1000.0


def test_no_trade_gating(ranker):
    dummy_catalog = [
        {"symbol": "RELIANCE", "name": "Reliance Industries", "sector": "Energy", "exchange": "NSE"},
        {"symbol": "TCS", "name": "Tata Consultancy Services", "sector": "IT", "exchange": "NSE"},
    ]
    scorecards, regime, is_no_trade = ranker.rank_universe(dummy_catalog)
    assert len(scorecards) == 2
    assert isinstance(is_no_trade, bool)
    assert scorecards[0].rank == 1
    assert scorecards[1].rank == 2


def test_opportunity_validation_engine_next_bar_and_chronology(candle_store):
    val = FiveDayOpportunityValidator(candle_store)
    trades_infy = val.backtest_symbol("INFY")
    df_infy = candle_store.load_candles("NSE:INFY", "1d", "NSE")
    # Every recorded trade must enter on an actual forward open date with non-zero prob_up and DP costs
    for t in trades_infy:
        assert 0.35 <= t["prob_up"] <= 0.68
        assert t["costs"] >= 15.93
        matching = df_infy[df_infy["timestamp"].astype(str).str.slice(0, 10) == t["entry_date"]]
        assert not matching.empty
        assert t["entry_price"] == pytest.approx(float(matching.iloc[0]["open"]), rel=1e-6)

    wf, holdout = val.run_universe_validation(symbols=["INFY", "TCS"])
    assert wf.verdict in [
        ValidationVerdict.EDGE_NOT_DEMONSTRATED,
        ValidationVerdict.INCONCLUSIVE,
        ValidationVerdict.EDGE_DEMONSTRATED,
    ]
    if wf.total_trades > 0:
        assert 0.0 <= wf.brier_score <= 1.0
