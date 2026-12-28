"""Synthetic fixtures only; never market results or forward evidence."""
import numpy as np
import pandas as pd
import pytest
from src.intelligence.labels import close_times
from src.intelligence.selective.labels import daily_outcomes
from src.intelligence.selective.features import extra_features,task_mask
from src.intelligence.selective.portfolio import simulate,portfolio_metrics


def candles(n=340):
    rng=np.random.default_rng(45);close=100*np.exp(np.cumsum(rng.normal(0,.005,n)));opening=np.r_[close[0],close[:-1]]
    return pd.DataFrame(dict(timestamp=pd.date_range('2021-01-01',periods=n,freq='B',tz='Asia/Kolkata')+pd.Timedelta(hours=9,minutes=15),open=opening,close=close,high=np.maximum(opening,close)*1.005,low=np.minimum(opening,close)*.995,volume=1000000.))


def test_unconditional_direction_keeps_cancelled_gap_as_zero_policy_payoff():
    f=candles();i=250;f.loc[i+1,'open']=f.loc[i,'close']*1.05;f.loc[i+1,'close']=f.loc[i,'close']*1.06;f.loc[i+1,'high']=f.loc[i+1,'close']*1.01;f.loc[i+1,'low']=f.loc[i+1,'open']*.999
    d=daily_outcomes(f,pd.DatetimeIndex(close_times(f,'1d')).tz_convert('UTC'),1);r=d.iloc[i]
    assert r.label_available and r.outcome=='CANCELLED_GAP' and r.label_profit==0 and r.net_return_pct==0
    assert r.label_close_return==pytest.approx(6.) and r.label_target==0


def test_missing_session_does_not_shift_decision_or_create_a_longer_holding_label():
    f=candles();market=pd.DatetimeIndex(close_times(f,'1d')).tz_convert('UTC');short=f.drop(index=251).reset_index(drop=True);d=daily_outcomes(short,market,5)
    assert not d.iloc[250].label_available and pd.isna(d.iloc[250].label_profit)
    assert d.iloc[250].entry_due.tz_convert('Asia/Kolkata').date()==pd.Timestamp(market[251]).tz_convert('Asia/Kolkata').date()


def test_same_day_stop_during_multiday_plan_has_intraday_costs():
    f=candles();i=250;f.loc[i+1,'low']=f.loc[i+1,'open']*.9
    d=daily_outcomes(f,pd.DatetimeIndex(close_times(f,'1d')).tz_convert('UTC'),5)
    assert d.iloc[i].outcome=='STOP' and d.iloc[i]['product']=='intraday'


def test_completed_weekly_and_support_features_do_not_see_future_prices():
    f=candles();before=extra_features(f);f.loc[260:,['open','high','low','close']]*=2;after=extra_features(f)
    pd.testing.assert_frame_equal(before.iloc[:260],after.iloc[:260])


def test_sector_setup_mask_cannot_depend_on_future_sector_outcome_availability():
    f=pd.DataFrame(dict(sector=['Banks','Unclassified'],sector_ret1=[1.,np.nan],label_sector_return=[1.,2.]))
    expected=task_mask(f,'sector_outperformance');f.label_sector_return=np.nan;assert expected.equals(task_mask(f,'sector_outperformance'))


def test_profit_factor_uses_currency_not_unequal_notional_percentages():
    daily=[dict(equity=1000.,gross_equity=1010.,return_pct=0.)];trades=[dict(net_pnl=100.,gross_pnl=105.,charges=5.),dict(net_pnl=-100.,gross_pnl=-95.,charges=5.)]
    assert portfolio_metrics(daily,trades,1000.)['profit_factor']==1.
    assert portfolio_metrics(daily,[],1000.)['confidence_interval']['available'] is False


def test_cash_and_gross_net_curves_reconcile_and_missing_marks_abort():
    times=pd.date_range('2022-01-03 16:00',periods=4,freq='B',tz='Asia/Kolkata').tz_convert('UTC')
    e=pd.DataFrame([dict(instrument='NSE:TEST',origin_time=times[0],entry_due=times[1].tz_convert('Asia/Kolkata').normalize()+pd.Timedelta(hours=9,minutes=15),planned_exit=times[3],event_end=times[3],entry_price=100.,exit_price=103.,stop_price=98.,average_volume=1000000.,volatility=.02,outcome='TIME_EXIT',expected_net=1.,label_available=True,horizon=3)])
    marks=pd.DataFrame(dict(origin_time=times,instrument='NSE:TEST',close=[100.,101.,102.,103.]));r=simulate(e,marks)
    assert r['metrics']['trades']==1 and abs(r['metrics']['accounting_error_inr'])<1e-5
    for d in r['daily']:assert d['gross_equity']-d['equity']==pytest.approx(d['cumulative_charges']) and d['cash']>=0
    missing=marks.drop(index=2);missing=pd.concat([missing,pd.DataFrame([dict(origin_time=times[2],instrument='NSE:OTHER',close=100.)])]);assert not simulate(e,missing)['metrics']['available']
