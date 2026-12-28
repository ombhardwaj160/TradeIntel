from datetime import date,datetime,timezone
from math import isclose
from pathlib import Path
from hashlib import sha256
import json
import pytest

from src.intelligence.daily.calendar import Calendar
from src.intelligence.p7_reward import Bar,CashReplay,Observation
from src.intelligence.p7_public_feeds import FX_URL,parse_fx,fx_context
from src.intelligence.p7_hierarchy import stock_view,ablation_proposals

D0,D1,D2=date(2026,12,1),date(2026,12,2),date(2026,12,3)


def test_full_cash_replay_and_gap_stop():
    replay=CashReplay(100_000,Observation(D0,100,1e6,.02),Calendar([], [2026]))
    replay.commit('BUY',stop=98)
    bought=replay.advance(Bar(D1,100,100,103,99,102,200_000,True,True),Observation(D1,102,1e6,.02))
    assert 0<bought['shares_held'] and bought['buy_value']<=20_000
    assert isclose(replay.cash,100_000-bought['buy_value']-bought['cost_inr'])
    replay.commit('HOLD')
    closed=replay.advance(Bar(D2,102,95,99,94,97,200_000,True,True),Observation(D2,97,1e6,.03))
    assert closed['status']=='Stop executed' and not closed['shares_held']
    assert closed['sell_value']==95*bought['shares_held']
    assert isclose(replay.equity,100_000-bought['buy_value']+closed['sell_value']-replay.total_cost)
    assert closed['reward']<0 and replay.max_drawdown>0


def test_no_trade_1000_basis_and_causal_guard():
    replay=CashReplay(1_000,Observation(D0,1000,50_000,.02),Calendar([], [2026]))
    next_bar=Bar(D1,1000,1010,1050,990,1020,10_000,True,True)
    with pytest.raises(ValueError,match='Commit'):
        replay.advance(next_bar,Observation(D1,1020,50_000,.02))
    replay.commit('BUY',stop=980)
    assert replay.advance(next_bar,Observation(D1,1020,50_000,.02))['reward']==0
    replay.commit('NO TRADE')
    with pytest.raises(ValueError,match='corporate-action'):
        replay.advance(Bar(D2,500,505,520,495,510,10_000,True,False),Observation(D2,510,50_000,.02))
    assert replay.cash==1000 and replay.observation.day==D1


def test_fred_availability_uses_actual_vintage(tmp_path):
    blob=b'observation_date,DEXINUS\n2026-11-20,92.3\n2026-11-23,92.91\n2026-11-24,\n'
    assert len(parse_fx(blob))==2
    root=tmp_path/'phase7/public'
    root.mkdir(parents=True)
    digest=sha256(blob).hexdigest()
    (root/(digest+'.csv')).write_bytes(blob)
    (root/(digest+'.json')).write_text(json.dumps(dict(first_observed_at='2026-12-03T10:00:00+00:00',sha256=digest,source=FX_URL)))
    assert fx_context(tmp_path,datetime(2026,12,2,tzinfo=timezone.utc)) is None
    assert fx_context(tmp_path,datetime(2026,12,4,tzinfo=timezone.utc))['status']=='stale'


def test_layered_evidence_filters_future_events_and_abstains():
    view=stock_view(dict(session='2026-12-02',cutoff='2026-12-02T11:00:00Z',
        stocks={'NSE:MGL':dict(sector='Energy',source_quality='official')},sectors={},
        market=dict(regime='uncertain',advancer_share=.45,stress={}),
        events=[dict(instrument='NSE:MGL',available_at='2026-12-02T12:00:00Z')]),'NSE:MGL')
    assert view['available'] and view['events']==[] and view['synthetic_probability'] is None
    assert view['risk']['decision']=='NO TRADE'
    assert all(x['status']=='proposed' and x['minimum_matured_origins']==120 for x in ablation_proposals({'reason':'insufficient evidence'}))


@pytest.mark.parametrize('dest,accepted',[('https://www.nseindia.in/api/example',True),
                                         ('https://example.org/unreviewed',False)])
def test_public_archive_redirect_checked_before_request(dest,accepted,monkeypatch):
    from src.intelligence.selective import intake
    urls=[]
    class Response:
        def __init__(self,status_code,headers):
            self.status_code,self.headers=status_code,headers
        def __enter__(self):return self
        def __exit__(self,*_):pass
        def iter_content(self,_):return iter([b'{}'])
    def get(url,**kwargs):
        assert not kwargs['allow_redirects']
        urls.append(url)
        return Response(301,{'Location':dest}) if len(urls)==1 else Response(200,{})
    monkeypatch.setattr(intake.requests,'get',get)
    if accepted:
        assert intake.fetch('https://www.nseindia.com/api/example')==b'{}'
        assert urls[-1]==dest
    else:
        with pytest.raises(ValueError,match='reviewed'):
            intake.fetch('https://www.nseindia.com/api/example')
        assert len(urls)==1


def test_watchdog_leaves_final_status_for_restart(tmp_path,monkeypatch):
    from src.intelligence.daily import workflow
    monkeypatch.setattr(workflow,'home',lambda:tmp_path)
    run='daily_watchdog_test'
    path=tmp_path/'checkpoints'/f'{run}.json'
    workflow.atomic_json(path,dict(id=run,status='running',started_at='2026-12-03T20:00:00+05:30',
        session='2026-12-03',steps={'predictions':{'recorded':998}}))
    workflow.timeout_report(run)
    body=json.loads(path.read_text(encoding='utf-8'))
    assert body['status']=='timeout' and body['steps']['predictions']['recorded']==998


def test_event_enrollment_and_next_morning_gate(tmp_path):
    import pandas as pd
    from src.intelligence.p7_event_study import update
    calendar=Calendar([], [2026])
    record=dict(id='fixture',verified_publication=True,instrument='NSE:MGL',categories=['order_win'],
        publication_at='2026-12-01T11:00:00+00:00',available_at='2026-12-01T11:30:00+00:00',source='fixture')
    info=dict(session=str(D0),cutoff='2026-12-01T12:00:00+00:00',mode='post_close',events=[record])
    dt=datetime.fromisoformat
    result=update(tmp_path,info,calendar,clock=lambda:dt('2026-12-01T12:01:00+00:00'))
    assert result['new_registrations']==1 and result['new_reactions']==0
    def prices(*_):
        return (pd.DataFrame(dict(open=[100],close=[101],low=[99],high=[102],volume=[1000]),index=['MGL']),
                .003,dict(first_observed_at='2026-12-02T12:00:00+00:00',sha256='stock'),
                dict(first_observed_at='2026-12-02T12:00:00+00:00',sha256='benchmark'))
    before=update(tmp_path,info,calendar,clock=lambda:dt('2026-12-03T02:29:00+00:00'),prices=prices)
    assert before['new_reactions']==0
    after=update(tmp_path,info,calendar,clock=lambda:dt('2026-12-03T02:30:00+00:00'),prices=prices)
    assert after['new_reactions']==1 and after['independent_reaction_dates']==1
