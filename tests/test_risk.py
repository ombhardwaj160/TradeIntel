"""Unit tests for Phase 4 Risk Management, Position Sizing, and Cost Calculations."""

import pytest
from datetime import datetime, timezone
from src.risk.models import (
    RiskBudgetConfig,
    TradeDirection,
    ProductType,
    CostBreakdown,
)
from src.risk.costs import calculate_indian_transaction_costs
from src.risk.position_sizing import calculate_position_size
from src.risk.stops import calculate_atr_stop, calculate_structure_stop
from src.risk.targets import calculate_rr_target, calculate_structure_target
from src.risk.limits import PortfolioRiskState, check_portfolio_risk_allowance
from src.analysis.support_resistance import PriceZone


def test_position_sizing_long_standard():
    config = RiskBudgetConfig(
        account_equity=100000.0,
        risk_pct_per_trade=1.0,  # 1% = ₹1,000
        max_position_pct=25.0,  # ₹25,000 max capital
        lot_size=1,
    )

    # Entry = 100, Stop = 90 -> Risk per share = 10
    # Raw Qty = 1,000 / 10 = 100 shares
    # Value = 100 * 100 = ₹10,000 (<= ₹25,000 cap)
    result = calculate_position_size(
        entry_price=100.0,
        stop_loss_price=90.0,
        config=config,
        direction=TradeDirection.LONG,
        target_price=120.0,
        product_type=ProductType.EQUITY_INTRADAY,
    )

    assert result.quantity == 100
    assert result.price_risk_per_unit == 10.0
    assert result.planned_risk_inr == 1000.0
    assert result.position_value == 10000.0
    assert result.risk_reward_ratio == 2.0  # (120 - 100) / 10 = 2.0R
    assert not result.is_constrained_by_capital
    assert result.cost_breakdown.total_estimated_costs > 0


def test_position_sizing_capital_constraint():
    config = RiskBudgetConfig(
        account_equity=100000.0,
        risk_pct_per_trade=2.0,  # 2% = ₹2,000
        max_position_pct=10.0,  # ₹10,000 max capital
        lot_size=1,
    )

    # Entry = 500, Stop = 495 -> Risk per share = 5
    # Raw Qty = 2,000 / 5 = 400 shares -> Value = 400 * 500 = ₹200,000 (> ₹10,000 cap)
    # Capped Qty = 10,000 / 500 = 20 shares
    result = calculate_position_size(
        entry_price=500.0,
        stop_loss_price=495.0,
        config=config,
        direction=TradeDirection.LONG,
    )

    assert result.is_constrained_by_capital is True
    assert result.quantity == 20
    assert result.position_value == 10000.0
    assert any("capped by max concentration limit" in w for w in result.warnings)


def test_position_sizing_short_and_invalidation():
    config = RiskBudgetConfig(account_equity=50000.0, risk_pct_per_trade=1.0)

    # Valid Short: Stop > Entry
    result = calculate_position_size(
        entry_price=200.0,
        stop_loss_price=210.0,
        config=config,
        direction=TradeDirection.SHORT,
        target_price=180.0,
    )
    assert result.quantity == 50  # 500 / 10 = 50
    assert result.risk_reward_ratio == 2.0

    # Invalid Long: Stop >= Entry must raise ValueError
    with pytest.raises(ValueError, match="must be strictly below"):
        calculate_position_size(
            entry_price=100.0,
            stop_loss_price=105.0,
            config=config,
            direction=TradeDirection.LONG,
        )

    # Invalid Short: Stop <= Entry must raise ValueError
    with pytest.raises(ValueError, match="must be strictly above"):
        calculate_position_size(
            entry_price=100.0,
            stop_loss_price=95.0,
            config=config,
            direction=TradeDirection.SHORT,
        )


def test_position_sizing_lot_size():
    config = RiskBudgetConfig(
        account_equity=1000000.0,
        risk_pct_per_trade=1.0,  # ₹10,000 risk
        max_position_pct=100.0,  # ₹1,000,000 capital cap
        lot_size=25,  # e.g. NIFTY lot
    )

    # Entry = 20000, Stop = 19800 -> Risk per share = 200
    # Raw Qty = 10000 / 200 = 50 -> 2 lots of 25 = 50
    # Pos value = 50 * 20000 = ₹1,000,000 (fits exactly in 100% cap)
    res1 = calculate_position_size(20000.0, 19800.0, config)
    assert res1.quantity == 50

    # Risk = 300 -> Raw Qty = 10000 / 300 = 33.33 -> Floor to 25
    res2 = calculate_position_size(20000.0, 19700.0, config)
    assert res2.quantity == 25


def test_cost_breakdown_delivery_vs_intraday():
    costs_del = calculate_indian_transaction_costs(
        entry_price=1000.0,
        exit_price=1100.0,
        quantity=10,
        product_type=ProductType.EQUITY_DELIVERY,
        slippage_pct=0.05,
    )
    # Delivery has zero brokerage at discount broker, but STT on both buy and sell (0.1% * 10k + 0.1% * 11k = 21)
    assert costs_del.brokerage == 0.0
    assert costs_del.stt_ctt == 21.0
    assert costs_del.total_estimated_costs > 0

    costs_intra = calculate_indian_transaction_costs(
        entry_price=1000.0,
        exit_price=1100.0,
        quantity=10,
        product_type=ProductType.EQUITY_INTRADAY,
        slippage_pct=0.05,
    )
    # Intraday has brokerage (capped ₹20 or 0.03%), STT on sell side only (0.025% * 11000 = 2.75)
    assert costs_intra.brokerage > 0.0
    assert costs_intra.stt_ctt == 2.75


def test_atr_stop_and_structure_stop():
    # ATR Stop
    stop_long = calculate_atr_stop(entry_price=100.0, atr_value=2.0, direction=TradeDirection.LONG, multiplier=1.5)
    assert stop_long == 97.0  # 100 - (2 * 1.5) = 97.0

    stop_short = calculate_atr_stop(entry_price=100.0, atr_value=2.0, direction=TradeDirection.SHORT, multiplier=1.5)
    assert stop_short == 103.0

    # Structure Stop
    swings = [90.0, 95.0, 105.0]
    dummy_zones = [
        PriceZone(
            zone_id="Z1",
            zone_type="SUPPORT",
            lower_price=92.0,
            upper_price=94.0,
            mid_price=93.0,
            creation_timestamp=datetime.now(timezone.utc),
            confirmation_timestamp=datetime.now(timezone.utc),
            interaction_count=3,
        )
    ]
    # For long at 100, candidate supports below 100 are: 90, 95, and zone lower_price 92 -> max is 95
    st_stop = calculate_structure_stop(entry_price=100.0, confirmed_swings=swings, zones=dummy_zones, direction=TradeDirection.LONG)
    assert st_stop == 95.0


def test_rr_target_and_structure_target():
    target = calculate_rr_target(entry_price=100.0, stop_loss_price=95.0, direction=TradeDirection.LONG, rr_multiple=2.5)
    assert target == 112.5  # 100 + (5 * 2.5)

    dummy_zones = [
        PriceZone(
            zone_id="Z2",
            zone_type="RESISTANCE",
            lower_price=110.0,
            upper_price=115.0,
            mid_price=112.5,
            creation_timestamp=datetime.now(timezone.utc),
            confirmation_timestamp=datetime.now(timezone.utc),
            interaction_count=2,
        ),
        PriceZone(
            zone_id="Z3",
            zone_type="RESISTANCE",
            lower_price=125.0,
            upper_price=130.0,
            mid_price=127.5,
            creation_timestamp=datetime.now(timezone.utc),
            confirmation_timestamp=datetime.now(timezone.utc),
            interaction_count=1,
        ),
    ]
    st_target = calculate_structure_target(entry_price=100.0, zones=dummy_zones, direction=TradeDirection.LONG)
    assert st_target == 110.0  # Nearest resistance lower_price above 100


def test_portfolio_risk_allowance():
    config = RiskBudgetConfig(account_equity=100000.0, max_daily_risk_pct=3.0)  # max ₹3,000 daily risk
    state_ok = PortfolioRiskState(
        current_capital=100000.0,
        starting_day_capital=100000.0,
        open_positions_count=2,
        total_open_position_value=30000.0,
        total_planned_risk_inr=1500.0,
        realized_daily_pnl=-500.0,
    )
    allowed, reasons = check_portfolio_risk_allowance(
        state=state_ok,
        config=config,
        additional_risk_inr=1000.0,
        additional_position_value=20000.0,
    )
    assert allowed is True
    assert len(reasons) == 0

    # Daily loss breach
    state_breached = PortfolioRiskState(
        current_capital=96000.0,
        starting_day_capital=100000.0,
        open_positions_count=0,
        total_open_position_value=0.0,
        total_planned_risk_inr=0.0,
        realized_daily_pnl=-3500.0,  # 3.5% loss >= 3.0%
    )
    allowed2, reasons2 = check_portfolio_risk_allowance(
        state=state_breached,
        config=config,
        additional_risk_inr=500.0,
        additional_position_value=10000.0,
    )
    assert allowed2 is False
    assert any("Daily loss limit breached" in r for r in reasons2)
