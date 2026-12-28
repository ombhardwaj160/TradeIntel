from datetime import datetime,timezone,timedelta
import json,sqlite3
import numpy as np
import pandas as pd
import pytest
from src.intelligence.selective import production,ledger,worker
from src.intelligence.selective.validation import probability_metrics


def test_shadow_refit_partitions_keep_labels_out_of_later_stages():
    times=pd.date_range('2010-01-01 16:00',periods=2200,freq='B',tz='Asia/Kolkata').tz_convert('UTC');f=pd.DataFrame(dict(origin_time=times,label_end=pd.Series(times).shift(-60)))
    stages=production._parts(f)
    for a,b in zip(stages[:-1],stages[1:]):
        assert a.label_end.max()<b.origin_time.min()
        assert not set(a.origin_time)&set(b.origin_time)


def test_forward_profit_ledger_is_separate_immutable_and_future_only(tmp_path,monkeypatch):
    monkeypatch.setattr(production,'root',lambda:tmp_path);monkeypatch.setattr(ledger,'root',lambda:tmp_path)
    now=pd.Timestamp.now(tz='UTC');f=pd.DataFrame([dict(instrument='NSE:TEST',origin_time=now-pd.Timedelta(days=2),entry_due=now+pd.Timedelta(days=1),p=.4,expected_net=-.2,net_low=-2.,net_high=2.,source_version='source1')]);report=dict(id='fixed_shadow',created_at=now.isoformat(),horizon=60,frozen_threshold=None,model_integrity='native_hash')
    production.record_snapshot(f,report);production.record_snapshot(f,report)
    assert ledger.scorecard()['predictions']==1 and ledger.scorecard()['matured']==0
    with sqlite3.connect(tmp_path/'selective_forward.sqlite3') as c:
        with pytest.raises(sqlite3.IntegrityError,match='immutable'):c.execute("UPDATE forecasts SET body='{}'")
    f.loc[0,'entry_due']=now-pd.Timedelta(hours=1)
    with pytest.raises(ValueError,match='future'):production.record_snapshot(f,report)


def test_cash_plan_supports_small_accounts_without_fractional_or_fee_blind_size():
    now=pd.Timestamp('2026-11-26 09:15',tz='Asia/Kolkata').tz_convert('UTC');row=pd.Series(dict(close=50.,volatility=.01,average_volume=1000000.,horizon=1,entry_due=now+pd.Timedelta(days=1),planned_exit=now+pd.Timedelta(days=1,hours=6)))
    for capital in (500,1000):
        p=production.plan(row,capital)
        assert p['decision']=='NO TRADE' and p['quantity']>=1 and p['quantity']*50+p['reference_roundtrip_cost']<=capital*.2
        assert p['product']=='intraday'
    row.horizon=5;row.planned_exit=now+pd.Timedelta(days=7)
    assert production.plan(row,500)['quantity']==0


def test_undefined_single_class_metrics_are_unavailable():
    f=pd.DataFrame(dict(origin_time=pd.date_range('2020-01-01',periods=3,tz='UTC')))
    m=probability_metrics([.1,.1,.1],[0,0,0],f,.1)
    assert m['balanced_accuracy'] is None and m['precision'] is None and m['recall'] is None and m['auc'] is None


def test_group_sampling_never_exceeds_resource_limit():
    from src.intelligence.engine import bounded_fit
    f=pd.DataFrame(dict(instrument=np.repeat([str(i) for i in range(67)],100),origin_time=np.tile(pd.date_range('2020-01-01',periods=100,tz='UTC'),67)))
    assert len(bounded_fit(f,1000))<=1000


def test_controlled_worker_rejects_code_and_honours_stop(tmp_path,monkeypatch):
    monkeypatch.setattr(worker,'root',lambda:tmp_path);(tmp_path/'phase4_policy.json').write_text('{}')
    with pytest.raises(ValueError,match='predefined'):worker.run(dict(operation='shell'))
    with pytest.raises(ValueError,match='Self-modification'):worker.run(dict(operation='analyse',code='x'))
    worker.stop();result=worker.run(dict(operation='analyse'))
    assert result['status']=='stopped' and result['automatic_promotion'] is False
    assert not (tmp_path/'worker.lock').exists()
    with sqlite3.connect(tmp_path/'controlled_research.sqlite3') as c:
        with pytest.raises(sqlite3.IntegrityError,match='immutable'):c.execute("DELETE FROM runs")
