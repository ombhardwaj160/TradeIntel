from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from op_data import allowed_days, origin_context
from op_replay import Calendar, OpportunityReplay, leg_cost
from src.intelligence.p7_reward import _cost
from src.intelligence.p8_portfolio import Bar


def test_origin_feature_clock_excludes_forward_prices():
    close = np.full((35, 1), 100.)
    hi, lo = close+2, close-2
    df = pd.DataFrame(dict(relative_volume=[1.2], momentum5=[.02], market_ret5=[.005]))
    same = origin_context(SimpleNamespace(c=close.copy()), hi.copy(), lo.copy(), 30, [0], df.copy())
    close[31:], hi[31:], lo[31:] = 1000., 1100., 900.
    updated = origin_context(SimpleNamespace(c=close), hi, lo, 30, [0], df.copy())
    pd.testing.assert_frame_equal(same, updated)
    assert updated.atr14.iloc[0] == pytest.approx(.04)
    assert updated.support.iloc[0] == 98.0


def test_exit_window_has_full_ten_date_embargo_from_next_split():
    calendar = pd.bdate_range("2022-01-03", periods=50).strftime("%Y-%m-%d").tolist()
    permitted = allowed_days(calendar, (calendar[0],calendar[35]), 10, 10)
    assert permitted[-1] == calendar[14]
    assert calendar.index(calendar[35]) - (calendar.index(permitted[-1]) + 10) == 11


@pytest.mark.parametrize("price",[20., 99.99, 100., 150.])
@pytest.mark.parametrize("side",["buy","sell"])
def test_research_vectorized_fees_match_native_schedule(price, side):
    want = _cost(price, side, True, 1, 50000., .022)
    assert leg_cost(price, 1, side, 50000., .022) == pytest.approx(want)


def fixture_order():
    return SimpleNamespace(isin="INE00TEST001", symbol="TEST", session="2021-12-31", origin_close=20.,
                           negative_volatility20=-.03, stop_pct=.02, target_pct=.04,
                           adv20=100000., horizon=3)


def bar(prev, op, high, low, close):
    return Bar(prev, op, high, low, close, 100000., True, True, True)


def test_replay_gap_uses_open_and_cash_reconciles_after_settlement():
    days = [date(2022,1,d) for d in range(3,7)]
    sim = OpportunityReplay(1000., Calendar(days))
    order = fixture_order()
    key = "NSE:"+order.isin
    sim.step(days[0], {key:bar(20.,20.,20.3,19.8,20.1)}, [order])
    buy = sim.log[0]
    assert buy["status"] == "BUY"
    assert buy["q"] <= buy["origin_qty_cap"]
    assert buy["planned_risk"] <= 10.
    assert sim.cash == pytest.approx(1000.-buy["q"]*20.-buy["buy_cost_inr"])
    sim.step(days[1], {key:bar(20.1,18.5,22.,18.4,21.5)})
    sale = sim.log[-1]
    assert sale["reason"] == "stop_gap"
    assert sale["price"] == 18.5
    assert sale["net_pnl_inr"] == pytest.approx(sale["gross_inr"]-buy["buy_cost_inr"]-sale["sell_cost_inr"])
    unsettled_cash = sim.cash
    sim.step(days[2], {})
    assert sim.cash == unsettled_cash
    sim.step(days[3], {})
    assert sim.cash == pytest.approx(1000.+sale["net_pnl_inr"])


@pytest.mark.parametrize("optimistic,reason,price",[(False,"ambiguous_stop",19.6),(True,"ambiguous_target",20.8)])
def test_replay_orders_same_bar_dual_touch_explicitly(optimistic, reason, price):
    day = date(2022,1,3)
    sim = OpportunityReplay(1000., Calendar([day]), optimistic=optimistic)
    item = fixture_order()
    sim.step(day, {"NSE:"+item.isin:bar(20.,20.,21.,19.,20.)}, [item])
    sale = sim.log[-1]
    assert sale["reason"] == reason
    assert sale["price"] == pytest.approx(price)


@pytest.mark.parametrize("opening,high", [(20.05, 20.90), (19.30, 20.10)])
def test_replay_accepts_boundary_open_and_exact_target(opening, high):
    day = date(2022, 1, 3)
    sim = OpportunityReplay(1000., Calendar([day]))
    item = fixture_order()
    sim.step(day, {"NSE:"+item.isin: bar(20., opening, high, opening, high)}, [item])
    assert sim.log[0]["status"] == "BUY"
    assert sim.log[-1]["reason"] == "target"
    assert sim.log[-1]["price"] == high


def test_missing_held_bar_does_not_invent_a_sale_or_release_cash():
    days = [date(2022,1,3),date(2022,1,4)]
    sim = OpportunityReplay(1000., Calendar(days))
    item = fixture_order()
    sim.step(days[0], {"NSE:"+item.isin:bar(20.,20.,20.3,19.8,20.1)}, [item])
    sim.step(days[1], {})
    assert sim.snapshot()["equity_inr"] is None
    assert len(sim.positions) == 1
    assert all(row["status"]!="EXIT" for row in sim.log)

