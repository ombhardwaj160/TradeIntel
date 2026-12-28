from datetime import datetime,date,timedelta
import hashlib,json,subprocess,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from src.intelligence.daily.calendar import Calendar,IST
from src.intelligence.daily.state import ResearchLock,BusyError
from src.intelligence.daily.data import merge_history
from src.intelligence.daily.setup import verify_frozen
from src.intelligence.daily.research import eligible


def test_missed_startup_never_creates_a_past_entry():
    c=Calendar([], [2026]);session=date(2026,11,30)
    assert c.entry_window(session,datetime(2026,12,1,8,30,tzinfo=IST))['can_predict']
    assert not c.entry_window(session,datetime(2026,12,1,9,0,tzinfo=IST))['can_predict']
    assert not c.entry_window(session,datetime(2026,12,1,11,0,tzinfo=IST))['can_predict']
    assert c.latest_closed(datetime(2026,12,1,11,tzinfo=IST))==session


def test_after_close_release_and_special_session_are_conservative():
    c=Calendar([date(2026,11,8)],[2026])
    assert c.latest_closed(datetime(2026,11,30,18,29,tzinfo=IST))==date(2026,11,27)
    assert c.latest_closed(datetime(2026,11,30,18,30,tzinfo=IST))==date(2026,11,30)
    assert c.latest_closed(datetime(2026,11,8,18,30,tzinfo=IST))==date(2026,11,6)
    assert c.latest_closed(datetime(2026,11,8,21,30,tzinfo=IST))==date(2026,11,8)


def test_unverified_future_calendar_cannot_generate_forecasts():
    with pytest.raises(ValueError,match='unavailable'):Calendar([],[2026]).following(date(2026,12,31))


def test_special_session_does_not_receive_a_fake_morning_entry():
    c=Calendar([date(2026,11,8)],[2026]);window=c.entry_window(date(2026,11,6),datetime(2026,11,6,18,30,tzinfo=IST))
    assert window['entry_due'] is None and not window['can_predict'] and 'unsupported' in window['reason']


def test_merge_keeps_observed_gaps_and_rejects_future_candles():
    times=pd.date_range('2026-11-20',periods=4,tz=IST).tz_convert('UTC')
    d=pd.DataFrame(dict(timestamp=times,open=100.,high=102.,low=99.,close=101.,volume=1000))
    merged,revised=merge_history(d.iloc[:1],d.iloc[2:],date(2026,11,22))
    assert len(merged)==2 and not revised and merged.timestamp.iloc[-1]==times[2]
    altered=d.iloc[:1].copy();altered['close']=100.5
    _,changed=merge_history(d.iloc[:1],altered,date(2026,11,22));assert changed


def test_global_lock_excludes_other_processes_and_releases(tmp_path):
    import os
    lock=tmp_path/'research.lock'
    repo_root=Path(__file__).resolve().parents[1]
    env=os.environ.copy()
    env['PYTHONPATH']=str(repo_root)
    code="from pathlib import Path\nimport sys\nfrom src.intelligence.daily.state import ResearchLock,BusyError\ntry:\n with ResearchLock(Path(sys.argv[1])): pass\nexcept BusyError: sys.exit(5)\n"
    with ResearchLock(lock):
        child=subprocess.run([sys.executable,'-B','-c',code,str(lock)],cwd=repo_root,env=env,capture_output=True,timeout=15)
        assert child.returncode==5,child.stderr
    with ResearchLock(lock):pass


def test_frozen_model_file_change_blocks_inference(tmp_path):
    native=tmp_path/'native';native.write_text('original');m=dict(models={'1':dict(native_files={str(native):hashlib.sha256(native.read_bytes()).hexdigest()})})
    verify_frozen(m);native.write_text('changed')
    with pytest.raises(ValueError,match='Frozen'):verify_frozen(m)


def test_challenger_needs_new_independent_evidence_and_stops():
    config=dict(minimum_challenger_sessions=120,minimum_challenger_rows=3000,maximum_unhelpful_trials=3,minimum_new_sessions_between_trials=20)
    rows=[dict(data_asof=str(date(2025,1,1)+timedelta(days=i))) for i in range(120) for _ in range(25)]
    assert eligible(rows,config)[0]
    assert not eligible(rows[:1000],config)[0]
    assert not eligible(rows,config,dict(unhelpful=3))[0]
    assert not eligible(rows,config,dict(last_origin=rows[-1]['data_asof']))[0]


def test_existing_frozen_origin_is_idempotent(tmp_path, monkeypatch):
    from src.intelligence.daily import workflow
    monkeypatch.setenv('TRADEINTEL_RUNTIME', str(tmp_path))
    monkeypatch.setattr(workflow,'existing_predictions',lambda *args:{'NSE:TEST'})
    d=pd.DataFrame(dict(timestamp=pd.date_range('2026-11-27',periods=1,tz=IST),open=100.,high=101.,low=99.,close=100.,volume=1000))
    class Window:
        def entry_window(self,*args):return dict(can_predict=True)
    result=workflow.predict(None,dict(models={str(h):dict(report={'id':str(h)}) for h in (1,3,5,10,20,60)}),Window(),date(2026,11,27),d,{}, {},time.monotonic()+10,'test')
    assert result['recorded']==0 and result['duplicates_skipped']==6 and result['backdated']==0


def test_no_arbitrary_or_historical_cli_arguments(monkeypatch):
    import importlib.util
    script=Path(__file__).resolve().parents[1]/'scripts/run_daily_research.py';spec=importlib.util.spec_from_file_location('daily_cli',script);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);monkeypatch.setattr(sys,'argv',[str(script),'--asof','2020-01-01'])
    with pytest.raises(ValueError,match='past-session'):module.main()


def test_interrupted_publication_recovers_only_recorded_predictions(tmp_path,monkeypatch):
    import sqlite3
    from src.intelligence.daily import workflow
    from src.intelligence.selective import data
    monkeypatch.setattr(workflow,'home',lambda:tmp_path);monkeypatch.setattr(data,'root',lambda:tmp_path)
    folder=tmp_path/'forecasts/2026-11-27';folder.mkdir(parents=True);snapshot=folder/'1d_test.parquet';pd.DataFrame([dict(instrument='NSE:TEST',p=.4)]).to_parquet(snapshot)
    report=dict(id='frozen',horizon=1,created_at='2026-11-27T18:00:00+00:00',data_asof='2026-11-27 10:30:00+00:00',snapshot_path=str(snapshot),snapshot_sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest());(folder/'1d_test.json').write_text(json.dumps(report));manifest=dict(models={'1':dict(report={'id':'frozen'})})
    with sqlite3.connect(tmp_path/'selective_forward.sqlite3') as c:c.execute('CREATE TABLE forecasts(model_id TEXT,instrument TEXT,data_asof TEXT,created_at TEXT,body TEXT)')
    assert workflow.restore_publications(date(2026,11,27),manifest)==0
    with sqlite3.connect(tmp_path/'selective_forward.sqlite3') as c:c.execute('INSERT INTO forecasts VALUES(?,?,?,?,?)',('frozen','NSE:TEST',report['data_asof'],report['created_at'],json.dumps({'p_profit':.4})))
    assert workflow.restore_publications(date(2026,11,27),manifest)==1
    assert workflow.restore_publications(date(2026,11,27),manifest)==0
    with sqlite3.connect(tmp_path/'selective_forward.sqlite3') as c:assert c.execute('SELECT count(*) FROM forecasts').fetchone()[0]==1


@pytest.mark.parametrize('complete_available',[True,False])
def test_revised_prices_never_mix_adjusted_and_old_history(monkeypatch,complete_available):
    from src.intelligence.daily import data
    session=date(2026,11,23);times=pd.DatetimeIndex(['2026-11-19','2026-11-20','2026-11-23'],tz=IST)
    old=pd.DataFrame(dict(timestamp=times[:2],open=100.,high=102.,low=99.,close=101.,volume=1000));full=pd.DataFrame(dict(timestamp=times,open=50.,high=51.,low=49.5,close=50.5,volume=2000));calls=[];commits=[]
    class Provider:
        price_basis='provider_split_adjusted'
        def fetch(self,ids,**kwargs):
            calls.append(ids)
            if len(calls)==1:return {'NSE:TEST':full.iloc[1:]},{}
            return ({'NSE:TEST':full},{}) if complete_available else ({},{'NSE:TEST':'Unavailable'})
    class Archive:
        def inventory(self):return {'NSE:TEST':{'metadata':{'last':str(times[1])}},**{i:{'metadata':{'last':str(times[2])}} for i in ('NSE:NIFTY50','NSE:BANKNIFTY','NSE:INDIAVIX')}}
        def load(self,ident):return old,{'metadata':{}}
        def commit(self,frame,*args):commits.append((frame,args[-1]))
    monkeypatch.setattr(data,'PublicYahooData',Provider)
    result=data.refresh_prices(Archive(),{'universe':[{'instrument':'NSE:TEST'}]},session,{'max_download_symbols':10,'network_batch':12},time.monotonic()+10)
    assert len(calls)==2
    if complete_available:
        assert len(commits)==1 and commits[0][0].close.eq(50.5).all() and commits[0][1]['history_refetched']
    else:assert not commits and 'NSE:TEST' in result['errors']


def test_downloaded_but_stale_history_is_not_counted_as_refreshed(monkeypatch):
    from src.intelligence.daily import data
    times=pd.date_range('2026-11-19',periods=2,tz=IST);d=pd.DataFrame(dict(timestamp=times,open=100.,high=102.,low=99.,close=101.,volume=1000))
    class Provider:
        price_basis='provider_split_adjusted'
        def fetch(self,*args,**kwargs):return {'NSE:TEST':d},{}
    class Archive:
        def inventory(self):return {'NSE:TEST':{'metadata':{'last':str(times[-1])}},**{i:{'metadata':{'last':'2026-11-23 00:00:00+05:30'}} for i in ('NSE:NIFTY50','NSE:BANKNIFTY','NSE:INDIAVIX')}}
        def load(self,ident):return d,{'metadata':{}}
        def commit(self,*args,**kwargs):pass
    monkeypatch.setattr(data,'PublicYahooData',Provider)
    r=data.refresh_prices(Archive(),{'universe':[{'instrument':'NSE:TEST'}]},date(2026,11,23),{'max_download_symbols':10,'network_batch':12},time.monotonic()+10)
    assert r['downloaded']==1 and r['refreshed_to_session']==0 and r['unrefreshed']==1 and 'Stale' in r['errors']['NSE:TEST']
