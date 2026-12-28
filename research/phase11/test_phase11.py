"""Deterministic safeguards for the research runner and future close draft."""
from datetime import date, datetime, time, timedelta, timezone
from dataclasses import replace
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd
import pytest

from acquire_phase11 import APP

sys.path.insert(0,str(APP))
from close_contract_draft import close_contract, eligible_final_archive
from multiday_replay import ScheduledCloseReplay
from phase11_metrics import interval
from phase11_panel import horizon_labels
from phase11_portfolio import ArchiveCalendar, opportunity
from phase11_v3 import approval_check
from src.intelligence.p7_reward import Bar, CashReplay, Observation
from src.intelligence.p8_portfolio import Bar as ReplayBar, Order


def test_overlap_and_proven_future_basis():
    price=np.array([[100.,100.],[105.,105.],[110.,110.],[115.,115.]])
    panel=SimpleNamespace(slate=list(range(4)),c=price,o=price-1,
                          boundary=np.array([[True,True],[True,True],[True,False],[True,True]]))
    one,_,_=horizon_labels(panel,price+1,price-2,0,[0,1],1)
    three,upper,lower=horizon_labels(panel,price+1,price-2,0,[0,1],3)
    assert one.tolist()==pytest.approx([105/104-1]*2)
    assert three[0]==pytest.approx(115/104-1)
    assert upper[0]==pytest.approx(116/104-1)
    assert lower[0]==pytest.approx(103/104-1)
    assert np.isnan(three[1])
    assert interval(np.ones(107),60)==[None,None]
    with pytest.raises(ValueError):
        horizon_labels(panel,price+1,price-2,1,[0],3)


def test_sealed_research_rejects_implicit_approval(tmp_path,monkeypatch):
    protocol=tmp_path/'V3.json'
    approval=tmp_path/'APPROVAL.json'
    protocol.write_text('{"ready": true}')
    approval.write_text('{"decision": "APPROVED_EXACT_RETROSPECTIVE_V2","protocol_sha256": "old"}')
    monkeypatch.setattr('phase11_v3.PROTOCOL',protocol)
    with pytest.raises(ValueError,match='Explicit approval'):
        approval_check(approval)


def test_monday_cash_close_requires_version_and_dated_proof():
    friday=date(2026,12,4)
    monday=date(2026,12,7)
    assert close_contract(friday,None,True)=='legacy_official_cash_close'
    assert close_contract(monday,False,True)=='official_cash_close_non_auction'
    assert close_contract(monday,None,True) is None
    assert close_contract(monday,True,False) is None
    assert close_contract(monday,True,True)=='official_cash_close_auction_or_reference'
    tz=timezone(timedelta(hours=5,minutes=30))
    match=datetime(2026,12,7,15,45,tzinfo=tz)
    assert not eligible_final_archive(monday,True,True,monday,match-timedelta(seconds=1),True)
    assert not eligible_final_archive(monday,True,True,friday,match+timedelta(minutes=30),True)
    assert not eligible_final_archive(monday,True,True,monday,match+timedelta(minutes=30),False)
    assert eligible_final_archive(monday,True,True,monday,match+timedelta(minutes=30),True)


def test_reward_no_trade_and_unverified_execution():
    cal=ArchiveCalendar(['2023-04-10','2023-04-11'])
    first,next_day=cal.dates
    past=Observation(first,30.,100000.,.02)
    next_bar=Bar(next_day,30.,30.,34.,29.,33.,100000.,True,True)
    after=Observation(next_day,33.,100000.,.02)
    cash=CashReplay(1000,past,cal)
    cash.commit('NO TRADE')
    assert cash.advance(next_bar,after)['reward']==0
    assert cash.cash==1000
    buyer=CashReplay(1000,past,cal)
    buyer.commit('BUY',29.7)
    with pytest.raises(ValueError):
        buyer.commit('BUY',29.7)
    invalid_basis=Bar(next_day,30.,30.,34.,29.,33.,100000.,True,False)
    with pytest.raises(ValueError,match='basis'):
        buyer.advance(invalid_basis,after)
    assert len(buyer.journal)==0 and buyer.equity==1000
    result=buyer.advance(next_bar,after)
    assert result['cost_inr']>0
    assert result['reward']<result['net_change_fraction']<0
    assert buyer.cash==pytest.approx(1000-result['buy_value']+result['sell_value']-result['cost_inr'])


def test_delivery_replay_close_after_fixed_sessions_and_preserve_cash():
    calendar=ArchiveCalendar(['2023-02-09','2023-02-10','2023-02-13','2023-02-14'])
    origin,d1,d2,d3=calendar.dates
    seen=datetime.combine(origin,time(12),timezone.utc)
    planned=Order('NSE:TEST','unknown','unknown',seen,30.,28.,100000.,.02,True)
    runner=ScheduledCloseReplay(5000,calendar,2)
    initial=ReplayBar(30.,30.,32.,29.,31.,100000.,True,True,True)
    next_bar=ReplayBar(31.,31.,33.,30.,32.,100000.,True,True,True)
    second=runner.step(d1,{'NSE:TEST':initial},[planned])
    assert second['open_positions']==1 and second['unsettled_inr']==0
    completed=runner.step(d2,{'NSE:TEST':next_bar})
    assert completed['open_positions']==0 and completed['unsettled_inr']>0
    assert completed['log'][-1]['price']==32 and completed['equity_inr']==pytest.approx(
        completed['cash_inr']+completed['unsettled_inr'])
    settled=runner.step(d3,{})
    assert settled['unsettled_inr']==0 and settled['cash_inr']==pytest.approx(completed['equity_inr'])
    missing=ScheduledCloseReplay(5000,calendar,2)
    missing.step(d1,{'NSE:TEST':initial},[planned])
    rejected=missing.step(d2,{'NSE:TEST':replace(next_bar,verified=False)})
    assert rejected['unresolved'] and rejected['equity_inr'] is None


def test_opportunity_screen_preserves_isin_as_data(tmp_path,monkeypatch):
    design=tmp_path/'design.json'
    design.write_text('{"horizons": [1]}')
    monkeypatch.setattr('phase11_portfolio.HERE',tmp_path)
    monkeypatch.setattr('phase11_portfolio.DESIGN',design)
    row=dict(isin='INE123',slot=0,session='2023-02-09',origin_close=30.,negative_volatility20=-.02,
             adv20=100000.,critic_pass=True,v2_order=1.,v2_ranker=.8,v2_logistic_control=.7,v2_ridge=.5,actual_1=.03,
             signal_low_vol_liquidity=.8,signal_mean_reversion=.8,signal_momentum5=.8,signal_random_seed_10=.8)
    data=pd.DataFrame([row])
    screens,result=opportunity(data)
    assert result['top20_slots']==result['critic_retained']==1
    assert screens[(1000,0)]==['INE123']
    assert screens[(500,0)]==[]
