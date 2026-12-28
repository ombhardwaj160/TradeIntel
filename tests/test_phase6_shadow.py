import sqlite3
import pandas as pd
import pytest
from src.intelligence.direction_shadow import ShadowLedger
from src.intelligence.reliability import append_official_session,parse_bhavcopy,quality_scorecard


def record():
    return dict(model_id='registered_model',target='close_1',instrument='NSE:TEST',data_asof='2026-12-01T10:30:00Z',entry_due='2026-12-02T03:45:00Z',source_version='original_source',input_sha256='original_features',body={'p_up':.6,'decision':'UNCERTAIN','live_orders':False})


def test_new_session_fetches_official_index_and_keeps_independent_price_gate(tmp_path,monkeypatch):
    from src.intelligence import direction_shadow as shadow
    calls=[]
    def official(root,session,allow_download=False):
        calls.append((root,session,allow_download));return dict(close=101.)
    monkeypatch.setattr(shadow,'official_index_source',official)
    market=pd.DataFrame(dict(timestamp=pd.DatetimeIndex(['2026-12-02'],tz='Asia/Kolkata'),open=100.,high=102.,low=99.,close=101.,volume=0.))
    class Archive:
        def load(self,instrument):return market,None
    assert shadow.verified_market_reference(tmp_path,Archive(),'2026-12-02')['close']==101.
    assert calls[0]==(tmp_path,'2026-12-02',True)
    market.loc[0,'close']=100.5
    with pytest.raises(ValueError,match='independently NSE matched'):shadow.verified_market_reference(tmp_path,Archive(),'2026-12-02')


def test_forward_creation_never_backdates_and_duplicates_are_preserved(tmp_path):
    ledger=ShadowLedger(tmp_path/'shadow.sqlite3');r=record();now=pd.Timestamp('2026-12-01T15:00:00Z')
    assert ledger.record([r],{'cohort':'fixed'},now)==1
    r['body']['p_up']=.9
    assert ledger.record([r],{'cohort':'fixed'},now)==0
    with ledger.connect() as c:
        body=c.execute('select body from predictions').fetchone()[0]
        assert '0.6' in body
        with pytest.raises(sqlite3.IntegrityError):c.execute("update predictions set body='{}'")
        with pytest.raises(sqlite3.IntegrityError):c.execute('delete from predictions')
    with pytest.raises(ValueError,match='late/backdated'):ledger.record([r],{},pd.Timestamp('2026-12-02T04:00:00Z'))


def test_official_append_preserves_history_and_rejects_split_boundary():
    import numpy as np
    from datetime import date
    old=pd.DataFrame(dict(timestamp=pd.DatetimeIndex(['2026-11-30'],tz='Asia/Kolkata'),open=100.,high=102.,low=99.,close=101.,volume=1000.))
    a=pd.DataFrame([dict(symbol='TEST',open=100.,high=102.,low=99.,close=101.,volume=1000.)]).set_index('symbol')
    b=pd.DataFrame([dict(symbol='TEST',open=101.,high=103.,low=100.,close=102.,volume=1200.,previous_close=101.)]).set_index('symbol')
    official={s:dict(frame=d,record=dict(sha256=s,source='official',first_observed_at='now')) for s,d in [('2026-11-30',a),('2026-12-01',b)]}
    class Calendar:
        def following(self,prior,n):return date(2026,12,1)
    merged,proof=append_official_session(old,'TEST','2026-12-01',official,Calendar())
    assert len(merged)==2 and merged.close.tolist()==[101.,102.] and proof['original_input_rows_preserved']
    b.loc['TEST','previous_close']=50.5
    with pytest.raises(ValueError,match='Corporate action'):append_official_session(old,'TEST','2026-12-01',official,Calendar())


def test_quality_score_exposes_missing_and_stale():
    d=pd.DataFrame(dict(timestamp=pd.DatetimeIndex(['2026-11-27','2026-12-01'],tz='Asia/Kolkata'),open=100.,high=102.,low=99.,close=101.,volume=1000.))
    r=quality_scorecard(d,['2026-11-27','2026-11-30','2026-12-01'],'2026-12-02')
    assert not r['eligible'] and r['score']<100 and r['missing_sessions']==['2026-11-30']


def test_undefined_sector_reference_gets_append_only_pre_entry_flag(tmp_path):
    ledger=ShadowLedger(tmp_path/'shadow.sqlite3');r=record();r['target']='sector_relative_1';r['body']['peer_basket']=[];now=pd.Timestamp('2026-12-01T15:00:00Z');ledger.record([r],{},now)
    with ledger.connect() as c:original=c.execute('select sha256 from predictions').fetchone()[0]
    assert ledger.flag_undefined_references(now)==1 and ledger.flag_undefined_references(now)==0
    with ledger.connect() as c:
        assert c.execute('select sha256 from predictions').fetchone()[0]==original
        assert c.execute('select count(*) from prediction_flags').fetchone()[0]==1
        with pytest.raises(sqlite3.IntegrityError):c.execute('delete from prediction_flags')


def test_official_volume_repair_changes_no_price_or_other_session():
    from src.intelligence.reliability import reconcile_official_volumes
    old=pd.DataFrame(dict(timestamp=pd.DatetimeIndex(['2026-11-30','2026-12-01'],tz='Asia/Kolkata'),open=100.,high=102.,low=99.,close=101.,volume=[1000.,800.]))
    raw=pd.DataFrame([dict(symbol='TEST',open=100.,high=102.,low=99.,close=101.,volume=1200.)]).set_index('symbol');official={'2026-12-01':dict(frame=raw,record=dict(sha256='official',source='NSE'))}
    new,proof=reconcile_official_volumes(old,'TEST',official,'2026-12-01')
    assert new.volume.tolist()==[1000.,1200.] and len(proof['volume_changes'])==1
    for col in ['open','high','low','close']:assert new[col].tolist()==old[col].tolist()
    raw.loc['TEST','close']=100.5
    unchanged,proof=reconcile_official_volumes(old,'TEST',official,'2026-12-01')
    assert not proof['volume_changes'] and proof['quarantined'] and unchanged.volume.tolist()==[1000.,800.]


def test_full_current_repair_commits_new_snapshot_and_preserves_old(tmp_path,monkeypatch):
    import hashlib,time
    from datetime import date
    from src.intelligence import phase6_repair as repair
    old=pd.DataFrame(dict(timestamp=pd.DatetimeIndex(['2026-12-01'],tz='Asia/Kolkata'),open=100.,high=102.,low=99.,close=101.,volume=800.))
    path=tmp_path/'original.parquet';old.to_parquet(path,index=False);sha=hashlib.sha256(path.read_bytes()).hexdigest()
    version=dict(id='old',path=str(path),sha256=sha,price_basis='as_traded',metadata={})
    raw=pd.DataFrame([dict(symbol='TEST',open=100.,high=102.,low=99.,close=101.,volume=1200.)]).set_index('symbol')
    official={'2026-12-01':dict(frame=raw,record=dict(sha256='official',source='NSE',first_observed_at='2026-12-01T15:00:00Z'))}
    monkeypatch.setattr(repair,'official_sources',lambda *a,**k:(official,[]))
    class Archive:
        def inventory(self):return {'NSE:TEST':version}
        def load(self,ident):return old.copy(),version
        def commit(self,frame,*a):
            assert frame.volume.iloc[0]==1200. and frame.close.iloc[0]==101.
            return dict(id='new')
    report=repair.repair_current_data(tmp_path,Archive(),None,date(2026,12,1),time.monotonic()+10)
    assert report['new_immutable_versions']==1 and report['independently_current_verified']==1 and not report['unresolved'],report
    assert hashlib.sha256(path.read_bytes()).hexdigest()==sha


def test_paired_matured_resolution_preserves_labels_and_separates_after_cost_pnl(tmp_path,monkeypatch):
    import hashlib,json,time
    import numpy as np
    from contextlib import contextmanager
    from src.intelligence import direction_shadow as shadow
    from src.intelligence.labels import close_times
    close=100+np.sin(np.arange(62))
    data=pd.DataFrame(dict(timestamp=pd.bdate_range('2020-01-01',periods=62,tz='Asia/Kolkata'),open=close,high=close+1,low=close-.2,close=close,volume=1000000.))
    original=data.iloc[:-1].copy();path=tmp_path/'original.parquet';original.to_parquet(path,index=False);sha=hashlib.sha256(path.read_bytes()).hexdigest()
    times=pd.DatetimeIndex(close_times(data,'1d')).tz_convert('UTC');origin=times[-2];due=times[-1].tz_convert('Asia/Kolkata').normalize()+pd.Timedelta(hours=9,minutes=15);created=origin+pd.Timedelta(hours=2)
    db=tmp_path/'archive.sqlite3'
    with sqlite3.connect(db) as c:
        c.execute('create table versions(id text,instrument text,path text,sha256 text,price_basis text,observed_at text)')
        c.execute('insert into versions values(?,?,?,?,?,?)',('old','NSE:TEST',str(path),sha,'as_traded',origin.isoformat()))
    class Archive:
        @contextmanager
        def connect(self):
            with sqlite3.connect(db) as c:
                c.row_factory=sqlite3.Row;yield c
        def load(self,ident):return data.copy(),dict(id='new',price_basis='as_traded')
    official={}
    for i in [-2,-1]:
        day=times[i].tz_convert('Asia/Kolkata').strftime('%Y-%m-%d');r=data.iloc[i][['open','high','low','close','volume']].to_dict();r.update(symbol='TEST',previous_close=float(data.close.iloc[i-1]))
        official[day]=dict(frame=pd.DataFrame([r]).set_index('symbol'),record=dict(source='NSE',sha256=day,first_observed_at='2020-01-01T00:00:00Z'))
    calls=[]
    monkeypatch.setattr(shadow,'official_sources',lambda *a,**k:(calls.append(a) or official,{}))
    ledger=ShadowLedger(tmp_path/'phase6/shadow.sqlite3')
    for model,raw in [('up',1),('down',0)]:
        r=record();r.update(model_id=model,data_asof=str(origin),entry_due=str(due),source_version='old',body=dict(label_end=str(times[-1]+pd.Timedelta(days=1)),horizon=1,raw_class=raw,decision='UNCERTAIN'))
        ledger.record([r],dict(model=model),created)
    result=shadow.resolve(tmp_path,Archive(),time.monotonic()+20)
    assert result['resolved']==2 and not result['blocked'] and len(calls)==1
    with ledger.connect() as c:
        rows=[dict(r) for r in c.execute('select p.body,o.body outcome from predictions p join outcomes o on p.id=o.prediction_id')]
    expected=float((data.close.iloc[-1]/data.close.iloc[-2]-1)*100)
    assert all(abs(json.loads(r['outcome'])['actual_target_return_pct']-expected)<1e-10 for r in rows)
    score=shadow.execution_score(rows)
    assert score['execution_evaluable']==2 and score['raw_long_opportunities']==1 and score['raw_event_charges_inr']>0 and score['qualified_event_net_pnl_inr']==0
    assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
