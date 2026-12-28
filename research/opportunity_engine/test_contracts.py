import importlib.util
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def barriers():
    assert importlib.util.find_spec("barriers"), "The research barrier API is missing"
    import barriers
    return barriers


def paths(api, records, horizon=3, **kwargs):
    # Columns are open, high, low, close and consecutive price-basis verification.
    data = np.array(records, dtype=float)[None, :, :]
    return api.label_paths(data, [98.], [.04], [.06], horizon,
                           gap=.08, tick=.05, **kwargs)


@pytest.mark.parametrize("records,event,exit_price,day", [
    ([[100,104,98,103,1],[104,107,102,105,1],[105,107,102,107,1]], "target",106.,2),
    ([[100,105,97,103,1],[89,91,85,86,1],[89,90,86,89,1]], "stop",89.,2),
    ([[100,105,97,103,1],[110,113,94,110,1],[99,100,98,99,1]], "target",106.,2),
    ([[100,108,95,103,1],[102,104,101,103,1],[104,105,102,104,1]], "ambiguous",96.,1),
    ([[100,103,97,101,1],[102,103,100,102,1],[102,104,100,101,1]], "expiry",101.,3),
    ([[100,103,97,101,1],[102,107,100,102,0],[102,104,100,101,1]], "missing",None,2),
    ([[100,108,97,101,1],[102,107,100,102,0],[102,104,100,101,1]], "target",106.,1),
    ([[115,117,113,115,1],[116,120,115,118,1],[120,121,115,119,1]], "cancel",None,1),
])
def test_first_observable_event(barriers, records, event, exit_price, day):
    label = paths(barriers, records).iloc[0]
    assert label.event == event
    assert label.event_day == day
    if exit_price is None:
        assert np.isnan(label.exit)
    else:
        assert label.exit == pytest.approx(exit_price)
    if event == "ambiguous":
        assert label.optimistic_exit == pytest.approx(106.)


def test_entry_counts_as_first_session_and_rounds_outward(barriers):
    assert barriers.levels(np.array([101.03]), [.02], [.03], .05)[0][0] == pytest.approx(99.)
    assert barriers.levels(np.array([101.03]), [.02], [.03], .05)[1][0] == pytest.approx(104.10)
    data = [[100,103,97,101,1],[102,111,100,102,1],[102,104,100,101,1]]
    assert paths(barriers, data, horizon=1).iloc[0].event == "expiry"
    assert paths(barriers, data, horizon=3, blocked=[False,True,False]).iloc[0].event == "missing"


def test_exact_tick_hits_and_opening_priority(barriers):
    # 1033 * 0.05 can be one float above the quoted high of 51.65.
    first = [50.10, 51.60, 50., 51., 1]
    data = [[first, second, first] for second in [
        [51., 51.65, 50., 51., 1],
        [51., 51.65, 49., 51., 1],
        [51.65, 52., 49., 51., 1],
        first,
    ]]
    labels = barriers.label_paths(data, 50.10, .02, .03, 3, gap=.035, tick=.05)
    assert labels.event.tolist() == ["target", "ambiguous", "target", "expiry"]
    assert labels.exit.tolist() == [51.65, 49.05, 51.65, 51.]


def test_gap_limit_is_inclusive_on_both_sides(barriers):
    data = [[[x, x, x, x, 1]] for x in (96.45, 96.50, 103.50, 103.55)]
    labels = barriers.label_paths(data, 100., .02, .03, 1, gap=.035, tick=.05)
    assert labels.event.tolist() == ["cancel", "expiry", "expiry", "cancel"]


def test_conditional_math_is_coherent_and_expected_net_uses_all_cases():
    assert importlib.util.find_spec("op_models"), "The research scoring API is missing"
    from op_models import coherent, weighted_payoff
    p = coherent(np.array([[.5,.2,.3],[.6,.1,.3]]), [[0,1]])
    np.testing.assert_allclose(p.sum(axis=1), 1.)
    assert p[1,0] <= p[0,0]
    assert weighted_payoff(p[[0]], np.array([[4.,-8.,-2.]])).item() == pytest.approx(-.2)


def test_replay_does_not_reuse_sale_proceeds_until_settlement():
    assert importlib.util.find_spec("op_replay"), "The shared-cash replay API is missing"
    from op_replay import OpportunityReplay, Calendar
    days = [date(2022,1,i) for i in range(3,7)]
    sim = OpportunityReplay(1000., Calendar(days))
    sim.cash -= 100.
    sim.settling.append((days[0], 110.))
    sim.settle(days[1])
    assert sim.cash == 900.
    sim.settle(days[2])
    assert sim.cash == 1010.


def test_cost_boundary_and_no_upsize_on_favorable_open():
    assert importlib.util.find_spec("op_replay"), "The shared-cash replay API is missing"
    from op_replay import OpportunityReplay, Calendar, planned_size
    sim = OpportunityReplay(1000., Calendar([]))
    qty, risk = planned_size(90., 88., 1e6, .02)
    assert qty == 0
    assert risk == 0.
    qty, risk = planned_size(19., 18.5, 1e6, .02)
    assert qty >= 1
    assert risk <= 10.
    assert sim.cost(100, 1, "sell", 1e6, .02) > sim.cost(99.99, 1, "sell", 1e6, .02) + 10.


def test_h5_sample_preserves_budget_and_ignores_outcomes():
    from op_models import h5_sample
    days = pd.bdate_range("2021-01-01", periods=40).strftime("%Y-%m-%d").tolist()
    plan = dict(windows={"train": [days[0], days[30]]}, embargo_regular_sessions=10,
                policies=[{"horizon": 5}, {"horizon": 10}],
                sample_stock_origins_per_date=1, training_variants_cap=4)
    data = pd.DataFrame([
        dict(session=days[i], exchange="NSE", isin=name, symbol=name, series="EQ",
             policy="h5_3_2", horizon=5, stop_pct=.02, target_pct=.03,
             entry_session=days[i+1], planned_end=days[i+5], event="stop")
        for i in (0, 9, 10) for name in "ABCD"
    ])
    picked = h5_sample(data, days, plan)
    assert picked.groupby("session").size().to_dict() == {days[0]: 2, days[9]: 2}
    data.loc[picked.index, "event"] = "ambiguous"
    again = h5_sample(data.iloc[::-1], days, plan)
    assert set(again.index) == set(picked.index)
    assert again.event.eq("ambiguous").all()
    with pytest.raises(ValueError, match="Duplicate"):
        h5_sample(pd.concat([data, data]), days, plan)
    with pytest.raises(ValueError, match="horizon"):
        h5_sample(data.assign(planned_end=days[20]), days, plan)
    with pytest.raises(ValueError, match="policy"):
        h5_sample(data.assign(target_pct=.08), days, plan)


def test_h5_calibration_contract():
    from op_models import H5Calibration
    c = H5Calibration()
    c.params = np.array([.6, 1.1, -.36, .3])
    p = c.predict([[.2,.1,.7],[.21,.78,.01],[.9,.08,.02]])
    assert (np.diff(p[:,0]) > 0).all() and ((p>=0)&(p<=1)).all()
    np.testing.assert_allclose(p.sum(1),1.)
    with pytest.raises(ValueError):
        c.predict([[.2,.2,.2]])
    days = pd.bdate_range("2022-01-03",periods=60).strftime("%Y-%m-%d").tolist()
    with pytest.raises(ValueError,match="cohort"):
        c.fit(pd.DataFrame(dict(session=[days[28]])), p, days,
              dict(windows={"calibration":[days[0],days[40]]},policies=[dict(horizon=5)],embargo_regular_sessions=10))


def test_capital_tick_and_expectancy():
    from op_replay import capital_screen
    f = pd.DataFrame(dict(origin_close=[.30,100.,100.],negative_volatility20=-.03,
                          adv20=1e7,stop_pct=.02,target_pct=.03,admitted=True,crosses_special=False))
    probs = np.array([[.465,.535,0],[.96,.03,.01],[.3,.6,.1]])
    gross = np.tile([.03,-.02,.001],(3,1))
    t = capital_screen(f,probs,gross,10000)
    assert t.entry_tick[0] == .30 and t.eligible_qty[0] == 0
    assert (t.net_loss<=100).all() and (t.risk_qty<=t.cash_qty).all()
    assert 0 < t.minimum_viable_qty[1] <= t.eligible_qty[1] and t.eligible_qty[2]==0
    assert t.eligible_qty.dtype.kind=="i"
    probs[1,:2] = [t.break_even[1],.99-t.break_even[1]]
    assert capital_screen(f,probs,gross,10000).expected_net[1] == pytest.approx(0.,abs=1e-8)
    assert not capital_screen(f,probs,gross,1000).eligible_qty.any()


def test_independent_fees_and_notional_return():
    from op_replay import leg_cost
    from op_models import scenario_net
    # INR 500 sale, one brokerage and one DP regardless of quantity.
    expected = (5+20+500*.0000327)*1.18+.5+.5
    for price,q in [(500.,1),(50.,10)]:
        assert leg_cost(price,q,"sell",100000,0.) == pytest.approx(expected)
    f = pd.DataFrame(dict(entry=[50.,500.],exit=[51.5,515.],event_day=[1,3],
                          adv20=100000,negative_volatility20=0.))
    def fees(v,buy,intra):
        fixed = 0 if buy or intra else (3.5 if v < 100 else 20)
        tax = (0 if buy else .00025) if intra else .001
        stamp = (.00003 if intra else .00015) if buy else 0.
        return (min(5,.025*v)+fixed+.0000327*v)*1.18+v*(tax+stamp+.001)
    for intra in (True,False):
        costs = fees(50,True,intra)+fees(51.5,False,intra)+fees(500,True,False)+fees(515,False,False)
        assert scenario_net(f,same_day_intraday=intra,aggregate=True) == pytest.approx((16.5-costs)/550)


def test_multiple_horizons_one_path():
    from op_data import policy_paths
    days = pd.bdate_range("2022-02-01",periods=21).strftime("%Y-%m-%d").tolist()
    f = pd.DataFrame(dict(session=[days[0]], exchange="NSE", isin="A", symbol="A", series="EQ",
                          origin_close=100.,negative_volatility20=-.02,atr14=.03))
    bars = np.tile([100.,101.,99.,100.,1.], (1,20,1))
    bars[0,9,1] = 105.
    bars[0,19,1:3] = [108.,96.]
    specs = [dict(id="ten",kind="fixed",target=.05,stop=.03,horizon=10),
             dict(id="twenty",kind="fixed",target=.08,stop=.04,horizon=20),
             dict(id="atr",kind="atr",horizon=5)]
    a,b,c = list(policy_paths(f,bars,days,[False]*20,specs))
    assert a.event[0]=="target" and a.planned_end[0]==days[10]
    assert b.event[0]=="ambiguous" and b.exit[0]==96. and b.event_day[0]==20
    assert c.event[0]=="expiry" and c.target_pct[0]==pytest.approx(.048)
    with pytest.raises(ValueError,match="horizon"):
        list(policy_paths(f,bars,days[:-1],[False]*20,specs))


def test_policy_screen_reservation_and_rejection():
    from op_replay import capital_screen
    f = pd.DataFrame(dict(origin_close=[100.],negative_volatility20=-.03,adv20=1e7,
                          target_pct=.08,stop_pct=.04,admitted=True,crosses_special=False))
    p,g = [[.8,.15,.05]],[[.08,-.04,.01]]
    t = capital_screen(f,p,g,10000)
    assert 0 < t.minimum_target_qty[0] <= t.risk_qty[0]
    assert t.break_even[0]<.8 and t.net_loss[0]<=100
    assert capital_screen(f,p,g,10000,opening=[100.],reserved=[3]).risk_qty[0]<=3
    assert capital_screen(f,p,g,10000,opening=[100.01],reserved=[3]).risk_qty[0]==0
    assert capital_screen(f,p,g,500).economic_reason[0] != 'eligible'


def test_prospective_cutoff_before_loading_artifacts(tmp_path):
    from candidates import prospective_h5_records
    sessions = pd.bdate_range("2022-02-01",periods=6).strftime("%Y-%m-%d").tolist()
    with pytest.raises(ValueError,match="pre-entry"):
        prospective_h5_records(tmp_path,None,sessions,"2022-02-01T18:00:00+05:30","2022-02-02T09:00:00+05:30")


def test_intelligence_causality_identity_and_missing_history():
    from types import SimpleNamespace
    from op_data import intelligence_features, IDENTITY, INTELLIGENCE
    dates = pd.bdate_range("2022-01-03", periods=22).strftime("%Y-%m-%d").tolist()
    keys = pd.MultiIndex.from_tuples([("NSE","A","ABC","EQ"),("NSE","B","DEF","EQ")], names=IDENTITY)
    data = np.full((22,2), 100.)
    panel = SimpleNamespace(slate=dates, keys=keys, c=data.copy(), o=data+1,
                            v=data.copy(), boundary=np.ones_like(data,bool))
    high, low = data+1, data-2
    panel.v[20,0] = 200
    frame = keys.to_frame(index=False).assign(session=dates[20],origin_close=100.).iloc[::-1]
    args = (panel,high,low,frame)
    now = dates[20]+"T18:00:00+05:30"
    with pytest.raises(ValueError, match="clock"):
        intelligence_features(*args)
    with pytest.raises(ValueError, match="clock"):
        intelligence_features(*args, decision_at=now, observed_at=dates[20]+"T18:01:00+05:30")
    got = intelligence_features(*args, decision_at=now, observed_at=now)
    assert got.loc[0,"overnight_share"] == pytest.approx(1.)
    assert got.loc[0,"turnover_pressure"] == pytest.approx(1/45)
    assert got.loc[1,"turnover_pressure"] == 0
    assert got.loc[0,"extreme_open_rate"] == 1
    for matrix in (panel.c, panel.o, panel.v, high, low):
        matrix[21] = 1e6
    pd.testing.assert_frame_equal(got, intelligence_features(*args, retrospective=True))
    panel.boundary[7,0] = False
    missing = intelligence_features(*args, retrospective=True)
    assert missing.loc[0,list(INTELLIGENCE)].isna().all()
    assert missing.loc[1,list(INTELLIGENCE)].notna().all()
    with pytest.raises(ValueError, match="identity"):
        intelligence_features(panel,high,low,frame.assign(symbol="UNKNOWN"),retrospective=True)


def test_intelligence_schema_is_opt_in_and_ordered():
    from op_data import FEATURES
    from op_models import transform, xmatrix
    f = pd.DataFrame({k:[1.,2.] for k in FEATURES}).assign(setup="neutral", overnight_share=[-.1,.3])
    old = transform(f)
    new = transform(f, extra=("overnight_share",))
    np.testing.assert_array_equal(xmatrix(f,old),xmatrix(f.drop(columns="overnight_share"),old))
    assert xmatrix(f,new).shape[1] == xmatrix(f,old).shape[1]+2
    np.testing.assert_array_equal(xmatrix(f,new),xmatrix(f[f.columns[::-1]],new))
    with pytest.raises(ValueError):
        transform(f, extra=("event_day",))
    with pytest.raises(KeyError):
        xmatrix(f.drop(columns="overnight_share"),new)

