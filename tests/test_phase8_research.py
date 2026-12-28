from datetime import date,datetime,timezone
from contextlib import closing
from dataclasses import replace
import sqlite3

import pytest

from src.intelligence.daily.calendar import Calendar
from src.intelligence.p8_fundamentals import receive,as_of
from src.intelligence.p8_memory import Memory,SCALES,_write
from src.intelligence.p8_portfolio import Bar,Order,Replay
from src.intelligence.p8_research import ReturnRange,critique,hindsight,interval_diagnostics,opportunity_groups,selective,setups

P=date(2026,12,1)
D=date(2026,12,2)
E=date(2026,12,3)
CAL=Calendar([], [2026])


def t(value):
    return datetime.fromisoformat(value)


def row(day='2026-12-01',known='2026-12-01T13:00:00+00:00',ticker='NSE:MGL',p=.53):
    return dict(day=day,known_at=known,instrument=ticker,probability=p,expected_return_pct=.1,qualified=False,
                record_id=f'{ticker}:{day}',cutoff_at='2026-12-04T03:30:00+00:00',
                features=dict({k:.4 for k in SCALES},known_cost_floor=.35,market_relative5=.3,volatility=.03),
                benchmark_window_calendar_complete=False)


def label(event='2026-12-02',observed='2026-12-03T02:30:00+00:00',net=.1):
    return dict(event_day=event,observed_at=observed,return_pct=.2,direction=1,event_net_pct=net)


def test_scenario_memory_preserves_actual_availability_and_independent_windows(tmp_path):
    mem=Memory(tmp_path/'m.db')
    with closing(sqlite3.connect(mem.path)) as db,db:
        mem.initialise(db)
        for record in (row(),row(ticker='NSE:INFY'),row('2026-11-30','2026-11-30T13:00:00+00:00')):
            key=record['record_id']
            ending='2026-12-01' if record['day']=='2026-11-30' else '2026-12-02'
            outcome=label(ending)
            assert _write(db,'scenarios',key,(record['instrument'],record['day'],record['known_at']),record)==1
            assert _write(db,'scenarios',key,(record['instrument'],record['day'],record['known_at']),record)==0
            _write(db,'results',key,(ending,outcome['observed_at']),outcome)
        with pytest.raises(sqlite3.IntegrityError,match='immutable'):
            db.execute('DELETE FROM scenarios')
    query=row('2026-12-03','2026-12-03T00:00:00+00:00')
    assert mem.similar(query,t('2026-12-03T02:29:59+00:00'))['comparables']==0
    assert mem.similar(query,t('2026-12-03T07:59:59+05:30'))['comparables']==0
    after=mem.similar(query,t('2026-12-03T04:00:00+00:00'))
    assert after['rows_considered']==3 and after['comparables']==1
    assert after['percentiles'] is None
    assert mem.get('NSE:MGL','2026-12-01',t('2026-12-01T12:00:00+00:00')) is None
    assert mem.get('NSE:MGL','2026-12-01',t('2026-12-01T18:29:59+05:30')) is None
    assert mem.get('NSE:MGL','2026-12-01',t('2026-12-01T18:30:00+05:30')) is not None


def test_changed_scenario_under_same_id_fails_closed(tmp_path):
    mem=Memory(tmp_path/'m.db')
    with closing(sqlite3.connect(mem.path)) as db,db:
        mem.initialise(db)
        record=row()
        keys=(record['instrument'],record['day'],record['known_at'])
        _write(db,'scenarios','id',keys,record)
        with pytest.raises(ValueError,match='changed content'):
            _write(db,'scenarios','id',keys,dict(record,probability=.9))


def test_critic_refuses_stale_disagreement_and_expensive_event():
    scenario=row(p=.9)
    result=critique(scenario,t('2026-12-02T03:00:00+00:00'),peer_probabilities=[.8,.3],
                    comparables={'comparables':0},stale_sources=['USDINR'],ood=True)
    assert not result['qualifies'] and result['raw_probability']==.9
    assert any('cost floor' in x for x in result['contradictory'])
    assert any('disagree' in x for x in result['contradictory'])
    assert any('Stale' in x for x in result['rejection_reasons'])
    assert setups({})['delivery_expansion']['triggered'] is None
    assert setups(dict(ret5=5,ret20=9))['momentum']['triggered']
    with pytest.raises(ValueError):ReturnRange(median=.5,low=.6,high=.8,interval_source='fixture')
    assert interval_diagnostics([ReturnRange(low=-.5,high=.5,interval_source='fixture')],[.1])['observed_coverage']==1


def test_research_results_do_not_promote_after_one_date():
    s=row(p=.8)
    values=[(dict(s,instrument=f'NSE:F{i}',record_id=f'fixture:{i}'),label()) for i in range(60)]
    output=opportunity_groups(values)
    assert output['independent_dates']==1 and '50' in output['comparisons'][s['day']]['groups']
    unknown=dict(s,instrument='NSE:UNKNOWN',record_id='unsettled',expected_return_pct=20.)
    group=opportunity_groups(values,[rec for rec,_ in values]+[unknown])['comparisons'][s['day']]['groups']['5']
    assert group['cost_adjusted_point'] is None and group['cost_adjusted_point_resolved']==4
    assert group['random_mean'] is None
    assert not selective(values)['0.8']['qualification']
    assert selective(values)['0.8']['interval']['lower'] is None
    assert 'positive_event_in_hindsight' in hindsight(values)[0]['tags']


def fixture(f='NSE:MGL',overnight=False,cluster='same'):
    return Order(f,'Energy',cluster,t('2026-12-01T13:00:00+00:00'),100.,98.,250000.,.02,overnight)


@pytest.mark.parametrize('capital',[500,1000,5000,10000,100000])
def test_shared_cash_and_risk_caps(capital):
    orders=[fixture(f'NSE:F{i}') for i in range(6)]
    bars={o.instrument:Bar(100,100,106,98.5,104,500000,True,True,True) for o in orders}
    sim=Replay(capital,CAL)
    r=sim.step(D,bars,orders)
    buys=[item for item in r['log'] if item['status']=='BUY']
    assert len(buys)<=5 and all(0<item['q']==int(item['q']) for item in buys)
    assert all(item['reserved_risk_inr']<=capital*.01+1e-9 for item in buys)
    assert sum(x['reserved_risk_inr'] for x in buys)<=capital*.02+1e-8
    assert sum(x['q']*x['price'] for x in buys)<=capital*.3+1e-8
    assert r['cash_inr']+r['unsettled_inr']==pytest.approx(r['equity_inr'])
    assert r['open_positions']==0
    after=sim.step(E,{})
    assert after['cash_inr']==pytest.approx(r['equity_inr']) and after['unsettled_inr']==0


def test_crash_gap_executes_at_open_and_halt_remains_unpriced():
    sim=Replay(100000,CAL)
    order=fixture(overnight=True)
    open_bar=Bar(100,100,104,99,103,500000,True,True,True)
    assert sim.step(D,{'NSE:MGL':open_bar},[order])['open_positions']==1
    halt=Replay(100000,CAL)
    halt.step(D,{'NSE:MGL':open_bar},[order])
    result=sim.step(E,{'NSE:MGL':Bar(103,87,110,87,105,500000,True,True,True)})
    assert result['log'][-1]['price']==87 and result['log'][-1]['reason']=='Gap through stop'
    assert result['max_drawdown']>0
    assert halt.step(E,{'NSE:MGL':Bar(103,50,50,50,50,0,True,True,False)})['equity_inr'] is None
    with pytest.raises(ValueError,match='unresolved'):halt.step(E,{})


def test_future_orders_and_thin_open_are_rejected():
    sim=Replay(100000,CAL)
    order=fixture()
    bar=Bar(100,100,110,98,109,0,True,True,True)
    with pytest.raises(ValueError,match='cutoff'):
        sim.step(D,{'NSE:MGL':bar},[replace(order,observed_at=t('2026-12-02T03:30:00+00:00'))])
    assert sim.day is None
    result=sim.step(D,{'NSE:MGL':bar},[order])
    assert result['equity_inr']==100000 and result['log'][-1]['status']=='REJECTED'


def test_manual_filing_publication_does_not_backdate_availability(tmp_path):
    path=tmp_path/'file.bin';path.write_bytes(b'Synthetic reviewed filing fixture')
    db=tmp_path/'f.db'
    row=dict(instrument='NSE:MGL',period_end='2025-12-31',period_kind='quarter',basis='consolidated',
             units='INR',published_at='2026-01-15T10:00:00+00:00',source='https://nsearchives.nseindia.com/fixture.pdf',
             revenue=1000,operating_profit=200,net_profit=100,equity=500)
    assert receive(db,row,path)==receive(db,row,path)
    assert as_of(db,'NSE:MGL',t('2026-01-16T00:00:00+00:00')) is None
    observed=as_of(db,'NSE:MGL',datetime.now(timezone.utc))
    assert observed['operating_margin']==.2 and observed['return_on_equity']==.2
    assert not observed['admitted_for_training'] and observed['surprise'] is None
    with pytest.raises(ValueError,match='period'):
        receive(db,dict(row,published_at='2025-01-15T10:00:00+00:00'),path)
