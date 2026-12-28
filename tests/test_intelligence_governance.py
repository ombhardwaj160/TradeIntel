from datetime import datetime,timedelta,timezone
import sqlite3
import numpy as np
import pandas as pd
import pytest
from src.intelligence.data import MarketArchive
from src.intelligence.paths import ResearchPaths
from src.intelligence.governance import ResearchLedger
from src.intelligence.models import OOD,pseudo_bayesian_weights,SharedModels
from src.intelligence.factors import expression
from src.intelligence.engine import development_panel
from src.intelligence.validation import chronological_folds
from src.intelligence.costs import labelled_costs
from src.intelligence.intraday import aggregate
from src.intelligence.statistics import holm_adjust,probability_backtest_overfit,deflated_sharpe
from tests.test_intelligence_integrity import candles
UTC=timezone.utc


def test_forward_clock_cannot_be_backdated_and_predictions_are_immutable(tmp_path):
    ledger=ResearchLedger(MarketArchive(ResearchPaths(tmp_path)));now=datetime.now(UTC)
    with pytest.raises(ValueError,match='future entry'):ledger.record('unit','NSE:FIXTURE',now-timedelta(days=3),now-timedelta(days=1),5,dict(p_target=.5))
    ident=ledger.record('unit','NSE:FIXTURE',now-timedelta(days=1),now+timedelta(days=1),5,dict(p_target=.5))
    with ledger.archive.connect() as c:
        with pytest.raises(sqlite3.IntegrityError):c.execute('UPDATE research_predictions SET body=? WHERE id=?',('{}',ident))
    assert ledger.scorecard()['matured']==0 and ledger.scorecard()['brier'] is None
    assert ledger.resolve()==dict(resolved=0,pending=1)


def test_unqualified_models_cannot_be_promoted_even_with_approval(tmp_path):
    ledger=ResearchLedger(MarketArchive(ResearchPaths(tmp_path)));ledger.register(dict(id='failed',qualified=False,qualification_failures=['No edge']),tmp_path)
    with pytest.raises(ValueError,match='Explicit approval'):ledger.promote('failed')
    with pytest.raises(ValueError,match='Qualification'):ledger.promote('failed',True)
    with pytest.raises(ValueError,match='previously approved'):ledger.rollback('failed',True)
    assert not ledger.qualification('failed')['qualified']
    assert not ledger.forward_portfolio('failed')['available']


def test_archive_rejects_future_or_unfinished_prices(tmp_path):
    archive=MarketArchive(ResearchPaths(tmp_path));d=candles(30)
    d['timestamp']=pd.date_range(pd.Timestamp.now(tz='UTC')+pd.Timedelta(days=1),periods=30,freq='D')
    with pytest.raises(ValueError,match='Future or unfinished'):archive.commit(d,'NSE:FIXTURE','1d','UNIT_TEST','UNIT TEST')


def test_fixed_horizon_ends_and_event_ends_both_stay_before_quarantine():
    p=pd.DataFrame(dict(origin_time=pd.to_datetime(['2024-06-20T10:30Z']*3),event_end=pd.to_datetime(['2024-06-21T10:30Z','2024-06-24T10:30Z','2024-06-21T10:30Z']),fixed_end_5=pd.to_datetime(['2024-06-21T10:30Z','2024-06-21T10:30Z','2024-06-24T10:30Z']),target_before_stop=[0,1,0],net_return_pct=[0,1,0],fixed_return_5=[0,1,0],instrument=['NSE:A','NSE:B','NSE:C']))
    out=development_panel(p,dict(development_end='2024-06-23'))
    assert out.instrument.tolist()==['NSE:A']


def test_generated_expression_cannot_read_labels_or_execute_python():
    frame=pd.DataFrame(dict(ret1=[1.,2.],net_return_pct=[9.,9.]))
    with pytest.raises(ValueError):expression(dict(op='feature',name='net_return_pct'),frame)
    with pytest.raises(ValueError):expression(dict(op='exec',code='raise Exception()'),frame)


def test_ood_fits_on_training_and_flags_shifted_inputs():
    rng=np.random.default_rng(4);train=rng.normal(size=(500,5));detector=OOD().fit(train)
    assert detector.score(np.ones((5,5))*100)[1].all()
    assert detector.score(np.full((1,5),np.nan))[1].all()


def test_ensemble_weights_are_fitted_from_observed_date_scores():
    y=np.tile([0,1],100);p=np.array([y*.8+.1,np.full(200,.5)])
    weights,report=pseudo_bayesian_weights(p,y,pd.date_range('2015-01-01',periods=200,tz=UTC))
    assert weights.sum()==pytest.approx(1.) and weights[0]>.9 and report['dates']==200


def test_actual_one_share_execution_does_not_round_down_to_zero():
    e=pd.DataFrame(dict(origin_time=pd.to_datetime(['2026-11-27T10:30Z']),entry_price=[123.45],exit_price=[130.],stop_price=[110.],volatility=[.01],gross_return_pct=[100*(130/123.45-1)]))
    costs=labelled_costs(e,[1000000],quantity=[1])
    assert costs.quantity.iloc[0]==1 and np.isfinite(costs.net_return_pct.iloc[0])


def test_15_minute_aggregation_drops_missing_and_incomplete_windows():
    d=candles(12);d['timestamp']=pd.date_range('2026-11-27 09:15',periods=12,freq='5min',tz='Asia/Kolkata')
    assert len(aggregate(d,15))==4 and len(aggregate(d,60))==1
    missing=d.drop(index=2).reset_index(drop=True)
    assert len(aggregate(missing,15))==3 and aggregate(missing,60).empty


def test_statistics_do_not_invent_evidence_for_tiny_samples():
    assert holm_adjust([.01,.04,.9]).tolist()==pytest.approx([.03,.08,.9])
    assert not probability_backtest_overfit(np.zeros((5,3)))['available']
    assert not deflated_sharpe([0]*100,[0,0,0])['available']


def test_fixed_close_labels_are_purged_even_when_barrier_finishes_early():
    dates=pd.date_range('2015-01-01',periods=1400,freq='B',tz=UTC)
    p=pd.DataFrame(dict(origin_time=dates,event_end=dates,label_end=dates.to_series().shift(-20).to_numpy()))
    for f in chronological_folds(p):
        assert pd.to_datetime(p.iloc[f.fit].label_end,utc=True).max()<pd.Timestamp(f.boundaries['fit_end'])
        for earlier,later in zip((f.weight,f.calibration,f.conformal),(f.calibration,f.conformal,f.test)):
            assert pd.to_datetime(p.iloc[earlier].label_end,utc=True).max()<p.iloc[later].origin_time.min()


def test_hmm_filter_never_uses_a_future_prefix():
    from src.intelligence.regimes import filtered_states
    rng=np.random.default_rng(17);x=rng.normal(size=(390,2));a,_=filtered_states(x)
    changed=x.copy();changed[350:]+=50;b,_=filtered_states(changed)
    np.testing.assert_allclose(a[:350],b[:350],equal_nan=True)


def test_manifest_refresh_keeps_table_and_json_paths_consistent(tmp_path):
    from src.data.manifest import ManifestManager,DatasetManifest
    manager=ManifestManager(tmp_path/'manifests',tmp_path/'metadata.sqlite3')
    original=DatasetManifest(dataset_id='unit-path',instrument_id='NSE:FIXTURE',exchange='NSE',symbol='FIXTURE',timeframe='1d',start_timestamp_utc='2016-01-01T00:00Z',end_timestamp_utc='2016-01-02T00:00Z',record_count=2,file_path=str(tmp_path/'old.parquet'),checksum_sha256='unit-test')
    manager.save_manifest(original);new=original.model_copy(update=dict(file_path=str(tmp_path/'new.parquet')));manager.save_manifest(new)
    with manager._get_connection() as c:row=c.execute('SELECT file_path,manifest_json FROM dataset_manifests WHERE dataset_id=?',('unit-path',)).fetchone()
    import json
    assert row[0]==json.loads(row[1])['file_path']==new.file_path
