import pandas as pd
import pytest
from src.intelligence.flow import book,tape,option_changes
from src.intelligence.small_capital import plan

NOW='2026-11-27T10:00:00+05:30'

def test_actual_depth_rejects_crossed_stale_and_missing():
    assert not book(None,NOW)['available']
    s=dict(source='mock:test',timestamp=NOW,bids=[[100,100]],asks=[[101,50]])
    r=book(s,NOW);assert r['depth_imbalance']==pytest.approx(1/3)
    assert not book(s,'2026-11-27T10:01:00+05:30')['available']
    with pytest.raises(ValueError):book(dict(s,asks=[[99,50]]),NOW)

def test_partial_aggressor_information_never_becomes_fake_cvd():
    d=[dict(timestamp=NOW,price=100,quantity=10,source='mock:test',aggressor='UNKNOWN')]
    r=tape(d,NOW);assert r['cumulative_volume_delta'] is None and r['vwap']==100
    d[0]['aggressor']='BUY';assert tape(d,NOW)['cumulative_volume_delta']==10
    d[0]['timestamp']='2026-11-27T10:00:01+05:30'
    with pytest.raises(ValueError):tape(d,NOW)

def test_options_comparison_requires_same_real_contract():
    s=dict(instrument='NIFTY',expiry='2026-12-01',strike=25000,option_type='CE',source='mock:test',timestamp=NOW,oi=10,iv=.2)
    t=dict(s,timestamp='2026-11-27T10:01:00+05:30',oi=15,iv=.21)
    assert option_changes(s,t)['oi_change']==5
    with pytest.raises(ValueError):option_changes(s,dict(t,strike=25100))

@pytest.mark.parametrize('capital',[500,1000])
def test_small_accounts_abstain_when_fixed_cost_exceeds_risk(capital):
    r=plan(50,49,52,capital,average_volume=1000000,asof=NOW,expected_gross_pct=1,qualified=True)
    assert r['action']=='NO TRADE' and r['quantity']==0

def test_valid_practice_sizing_includes_cost_and_never_promotes():
    r=plan(100,99,103,100000,average_volume=1000000,asof=NOW,expected_gross_pct=1)
    assert r['quantity']>0 and r['stop_risk_inr']<=1000 and r['action']=='NO TRADE'
