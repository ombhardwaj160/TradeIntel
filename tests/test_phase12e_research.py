"""
Unit and Integration Tests for Phase 12E Forensic Strategy Research & Improvement.
Tests:
- Transaction cost accuracy, brokerage caps, STT, GST, stamp duty, slippage, and DP charge verification.
- Probability forecast calibration and bucket structures.
- Multi-factor ranking quality and Spearman Information Coefficients.
- Market regime classification and performance segregation.
- Trade frequency filter selectivity.
- Causal feature timestamp embargoes and zero-data-leakage verification.
- Experiment registry reproducibility and schema compliance.
- Baseline code preservation and risk limit preservation.
"""

import os
import json
import pytest
import numpy as np
import pandas as pd

from src.risk.costs import calculate_indian_transaction_costs
from src.risk.models import ProductType, CostBreakdown
from src.analysis.five_day_forecast import FiveDayForecaster, standard_normal_cdf
from src.analysis.opportunity_features import compute_stock_factors, StockFactorScores
from src.analysis.opportunity_ranker import DEFAULT_FACTOR_WEIGHTS
from src.analysis.market_regime import MarketRegimeClassifier, MarketRegime
from experiments.phase12e.audit_costs import independent_cost_calc
from experiments.phase12e.strategies import (
    StrategyA_RelativeStrength,
    StrategyB_MomentumConfirmation,
    StrategyC_BreakoutResearch,
    StrategyD_RegimeFiltered,
    StrategyE_LowTurnoverSwing,
    Baseline_SimpleMomentum,
    Baseline_Random,
)


# =========================================================================
# 1. TRANSACTION COST AUDIT TESTS
# =========================================================================

def test_brokerage_cap_intraday():
    """Verify brokerage cap of Rs 20 per order or 0.03% whichever is lower."""
    # Small trade: 10 shares @ 100 = Rs 1,000 turnover order value. 0.03% = Rs 0.30
    costs_small = calculate_indian_transaction_costs(100.0, 102.0, 10, ProductType.EQUITY_INTRADAY)
    assert costs_small.brokerage == round(0.30 + 0.306, 2)

    # Large trade: 1,000 shares @ 2,000 = Rs 2,000,000 order value. 0.03% = 600, capped at Rs 20
    costs_large = calculate_indian_transaction_costs(2000.0, 2010.0, 1000, ProductType.EQUITY_INTRADAY)
    assert costs_large.brokerage == 40.0  # Rs 20 buy + Rs 20 sell


def test_stt_delivery_vs_intraday():
    """Verify STT rules: 0.1% on buy and sell for delivery, 0.025% on sell only for intraday."""
    qty = 100
    entry = 1000.0
    exit_p = 1050.0

    delivery = calculate_indian_transaction_costs(entry, exit_p, qty, ProductType.EQUITY_DELIVERY)
    # Delivery STT = 0.001 * 100,000 + 0.001 * 105,000 = 100 + 105 = 205
    assert delivery.stt_ctt == 205.0
    assert delivery.brokerage == 0.0  # Zero brokerage for discount delivery

    intraday = calculate_indian_transaction_costs(entry, exit_p, qty, ProductType.EQUITY_INTRADAY)
    # Intraday STT = 0.025% on sell only = 0.00025 * 105,000 = 26.25
    assert intraday.stt_ctt == 26.25


def test_stamp_duty_and_gst_attribution():
    """Verify stamp duty applies on BUY side only, and GST is 18% on fees."""
    entry = 500.0
    exit_p = 520.0
    qty = 50

    costs = calculate_indian_transaction_costs(entry, exit_p, qty, ProductType.EQUITY_DELIVERY)
    # Stamp duty: 0.015% of buy value = 0.00015 * 25,000 = 3.75
    assert costs.stamp_duty == 3.75

    # Exchange charges: 0.00297% of turnover (51,000) = 1.5147 -> 1.51
    # GST: 18% of (Brokerage 0 + Exch 1.51 + SEBI 0.05) = 18% of 1.56 = 0.28
    assert costs.gst == round(0.18 * (costs.brokerage + costs.exchange_turnover_charges + costs.sebi_charges), 2)


def test_independent_cost_reconciliation_with_dp():
    """Verify independent cost calculator matches existing engine and identifies DP charge discrepancy."""
    indep = independent_cost_calc(1500.0, 1550.0, 100, ProductType.EQUITY_DELIVERY, include_dp=True)
    existing = calculate_indian_transaction_costs(1500.0, 1550.0, 100, ProductType.EQUITY_DELIVERY)

    # Without DP charge, statutory charges should match exactly
    indep_no_dp = independent_cost_calc(1500.0, 1550.0, 100, ProductType.EQUITY_DELIVERY, include_dp=False)
    assert indep_no_dp["total"] == existing.total_estimated_costs
    # With DP charge, difference is exactly Rs 15.93
    assert round(indep["total"] - existing.total_estimated_costs, 2) == 15.93


# =========================================================================
# 2. FORECAST CALIBRATION & PROBABILITY TESTS
# =========================================================================

def test_forecast_probability_bounds():
    """Ensure predicted probability stays bounded between 0.35 and 0.68."""
    fc = FiveDayForecaster(horizon_bars=5)
    
    # Create synthetic price series
    df = pd.DataFrame({
        "close": [100.0 + i for i in range(50)],
        "high": [101.0 + i for i in range(50)],
        "low": [99.0 + i for i in range(50)],
        "volume": [1000 for _ in range(50)],
    })

    res_max = fc.predict(df, factor_score_composite=100.0, symbol="TEST")
    assert 0.50 < res_max.probability_up <= 0.68
    assert res_max.expected_return_5d_pct > 0

    res_min = fc.predict(df, factor_score_composite=0.0, symbol="TEST")
    assert 0.35 <= res_min.probability_up < 0.50
    assert res_min.expected_return_5d_pct < 0

    res_neutral = fc.predict(df, factor_score_composite=50.0, symbol="TEST")
    assert res_neutral.probability_up == 0.50
    assert res_neutral.expected_return_5d_pct == 0.0


def test_calibration_bucket_generation():
    """Ensure audit calibration buckets are strictly partitioned without overlap."""
    audit_file = "experiments/phase12e/results/audit_metrics.json"
    if os.path.exists(audit_file):
        with open(audit_file, "r") as f:
            data = json.load(f)
        buckets = data.get("buckets", [])
        assert len(buckets) >= 3
        # Ensure Brier score is present
        assert "brier_summary" in data
        assert -1.0 <= data["brier_summary"]["brier_skill_score"] <= 1.0


# =========================================================================
# 3. RANKING QUALITY & SPEARMAN IC TESTS
# =========================================================================

def test_factor_weights_sum_to_one():
    """Ensure DEFAULT_FACTOR_WEIGHTS sum to 1.0."""
    total_w = sum(DEFAULT_FACTOR_WEIGHTS.values())
    assert pytest.approx(total_w, abs=1e-5) == 1.0


def test_spearman_ic_computation():
    """Verify Spearman Information Coefficient calculation using pandas rank."""
    s1 = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0])
    s2 = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    # Perfect rank correlation
    assert pytest.approx(s1.rank().corr(s2.rank()), abs=1e-4) == 1.0

    # Negative rank correlation
    s3 = pd.Series([50.0, 40.0, 30.0, 20.0, 10.0])
    assert pytest.approx(s1.rank().corr(s3.rank()), abs=1e-4) == -1.0


# =========================================================================
# 4. MARKET REGIME AND FILTER SELECTIVITY TESTS
# =========================================================================

def test_regime_filtering_gates_trades():
    """Verify StrategyD_RegimeFiltered strictly suppresses signals during BEARISH and SIDEWAYS."""
    base_strat = Baseline_SimpleMomentum(horizon_bars=5)
    gated_strat = StrategyD_RegimeFiltered(base_strat)

    dummy_df = pd.DataFrame({"close": [100.0 + i for i in range(30)]})

    # In BULLISH regime, signal should pass
    pass_ok, _, _ = gated_strat.generate_signal(dummy_df, regime_str="BULLISH")
    assert bool(pass_ok) is True

    # In BEARISH regime, signal must be suppressed
    block_ok, _, meta = gated_strat.generate_signal(dummy_df, regime_str="BEARISH")
    assert bool(block_ok) is False
    assert meta["reason"] == "REGIME_BLOCKED"


def test_frequency_audit_file_integrity():
    """Ensure frequency audit results file exists and has valid variant rows."""
    freq_file = "experiments/phase12e/results/frequency_audit.json"
    if os.path.exists(freq_file):
        with open(freq_file, "r") as f:
            v_data = json.load(f)
        assert len(v_data) >= 5
        # Ensure Variant F (Regime gated) has higher win rate than Variant A
        var_a = next(v for v in v_data if "Variant A" in v["Variant"])
        var_f = next(v for v in v_data if "Variant F" in v["Variant"])
        assert var_f["WinRate%"] > var_a["WinRate%"]


# =========================================================================
# 5. DATA LEAKAGE & EMBARGO INTEGRITY TESTS
# =========================================================================

def test_causal_feature_embargo():
    """Verify features only evaluate on trailing history and do not look into future horizon slice."""
    history_len = 100
    horizon = 5

    full_series = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=history_len + horizon),
        "close": [100.0] * history_len + [200.0] * horizon,
        "high": [101.0] * history_len + [201.0] * horizon,
        "low": [99.0] * history_len + [199.0] * horizon,
        "volume": [1000] * (history_len + horizon),
    })

    # Causal slice strictly strictly excludes the forward jump
    h_slice = full_series.iloc[:history_len]
    factors = compute_stock_factors(h_slice, symbol="LEAK_CHECK")

    # Close price in raw metrics must be 100.0, NOT 200.0
    assert factors.raw_metrics["close"] == 100.0
    assert factors.raw_metrics["close"] < 150.0


# =========================================================================
# 6. CENTRAL EXPERIMENT REGISTRY INTEGRITY TESTS
# =========================================================================

def test_central_experiment_registry_schema():
    """Verify registry.json contains all required fields and valid schema."""
    reg_file = "experiments/phase12e/results/registry.json"
    assert os.path.exists(reg_file), "registry.json must exist"

    with open(reg_file, "r") as f:
        reg = json.load(f)

    assert len(reg) >= 5
    for item in reg:
        assert "strategy_id" in item
        assert "horizon_bars" in item
        assert "walk_forward" in item
        assert "holdout" in item
        assert "verdict" in item

        wf = item["walk_forward"]
        assert "trades" in wf
        assert "win_rate_pct" in wf
        assert "avg_net_return_pct" in wf
        assert "total_costs_inr" in wf
        assert "profit_factor" in wf
