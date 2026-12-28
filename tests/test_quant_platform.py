"""Synthetic unit fixtures only; none of these values are market results."""
from datetime import datetime,timedelta,timezone
from pathlib import Path
import json
import sqlite3
import numpy as np
import pandas as pd
import pytest

from src.quant.core import EvidenceStore,decide
from src.quant.universe import Universe,parse_master,coverage,get_public
from src.quant.validation import dataset,splits,classes,temperature,fit_temperature,metrics,psi
from src.quant.market import bs,implied_vol,option_chain,payoff,charges,plan,multi_timeframe
from src.quant.adapters import export_qlib,rd_agent_task
from src.quant.ingestion import import_evidence
from src.quant.replay import Replay
from src.quant.research import scorecard,drift,compare

UTC=timezone.utc


def fixture_bars(n=900):
    rng=np.random.default_rng(217)
    close=100*np.exp(np.cumsum(rng.normal(.0001,.008,n)))
    opening=np.r_[close[0],close[:-1]]
    return pd.DataFrame(dict(timestamp=pd.date_range('2023-01-02',periods=n,freq='B',tz='Asia/Kolkata'),open=opening,
                             high=np.maximum(opening,close)*1.005,low=np.minimum(opening,close)*.995,close=close,volume=rng.integers(10000,20000,n)))


def safe_evidence():
    return dict(fresh=True,verified_data=True,calibrated=True,validated_oos=True,costs_verified=True,trigger_confirmed=True,
                adjustments_verified=True,probabilities=[.1,.1,.8],independent_samples=100,expected_net_pct=1.,net_edge_lower_pct=.2,risk_reward=2.)


@pytest.mark.parametrize('gate',['fresh','verified_data','calibrated','validated_oos','costs_verified','trigger_confirmed','adjustments_verified'])
def test_missing_evidence_vetoes_new_trades(gate):
    evidence=safe_evidence();evidence[gate]=False
    assert decide(evidence)['decision']=='NO TRADE'
    assert decide(evidence,held=True)['decision']=='HOLD'


def test_decisions_require_net_edge_samples_and_probability():
    evidence=safe_evidence()
    assert decide(evidence)['decision']=='BUY'
    evidence['probabilities']=[.8,.1,.1]
    assert decide(evidence,held=True)['decision']=='SELL'
    assert decide(evidence)['decision']=='NO TRADE'
    evidence['independent_samples']=59
    assert decide(evidence)['decision']=='NO TRADE'


def test_universe_beyond_first_fifty_and_bse_codes(tmp_path):
    text='SYMBOL,NAME OF COMPANY,SERIES,ISIN NUMBER\n'+'\n'.join(f'STOCK{i},Company {i},EQ,TEST{i}' for i in range(300))
    universe=Universe(tmp_path)
    result=universe.import_master(text,'NSE','UNIT TEST FIXTURE')
    assert len(result['rows'])==300
    assert next(r for r in result['rows'] if r['symbol']=='STOCK299')['name']=='Company 299'
    bse=parse_master('[{"SCRIP_CD":500325,"Scrip_Name":"Fixture company","ISIN_NUMBER":"TEST"}]','BSE')
    assert bse[0]['symbol']=='500325'
    assert universe.latest('NSE')['historical_membership_verified'] is False


def test_survivorship_safety_rejects_a_future_master(tmp_path):
    universe=Universe(tmp_path)
    universe.import_master('SYMBOL,NAME OF COMPANY\nTEST,Fixture','NSE','UNIT TEST')
    with pytest.raises(ValueError,match='survivorship'): universe.membership('NSE',datetime(2020,1,1,tzinfo=UTC))


def test_empty_master_retains_previous_snapshot(tmp_path):
    universe=Universe(tmp_path)
    universe.import_master('SYMBOL,NAME OF COMPANY\nTEST,Fixture','NSE','UNIT TEST')
    with pytest.raises(ValueError): universe.import_master('<html>Blocked</html>','NSE','UNIT TEST')
    assert len(universe.latest('NSE')['rows'])==1
    with pytest.raises(ValueError): get_public('http://127.0.0.1/private')


def test_coverage_does_not_confuse_search_with_data():
    rows=[dict(exchange='NSE',symbol='A'),dict(exchange='BSE',symbol='500001')]
    result=coverage(rows,{'NSE:A':dict(latest='2026-01-01',bars=300)},'2026-11-28')
    assert [r['data_status'] for r in result]==['Stale','Missing']


def test_strict_purged_partitions():
    for horizon in (1,5,20):
        for fit,weight,cal,test in splits(1000,horizon):
            assert fit[-1]+horizon<weight[0]
            assert weight[-1]+horizon<cal[0]
            assert cal[-1]+horizon<test[0]
            assert np.all(np.diff(test)>=horizon)


def test_features_and_matured_labels_cannot_see_future_prices():
    data=fixture_bars();x,y,_,_=dataset(data)
    changed=data.copy();changed.loc[700:,['open','high','low','close']]*=2
    xx,yy,_,_=dataset(changed)
    np.testing.assert_allclose(x[:500],xx[:500])
    np.testing.assert_allclose(y[:495],yy[:495])
    assert len(x)==701
    assert np.isnan(y[-5:]).all()


def test_missing_invalid_or_duplicate_prices_are_rejected():
    d=fixture_bars();d.loc[300,'close']=np.nan
    with pytest.raises(ValueError): dataset(d)
    d=fixture_bars();d.loc[300,'timestamp']=d.loc[299,'timestamp']
    with pytest.raises(ValueError,match='Duplicate'): dataset(d)


def test_calibration_uses_coherent_probabilities():
    p=np.tile([.01,.01,.98],(100,1));y=np.tile([0,2],50)
    temp=fit_temperature(p,y)
    calibrated=temperature(p,temp)
    np.testing.assert_allclose(calibrated.sum(axis=1),1.)
    assert calibrated[:,2].mean()<p[:,2].mean()
    report=metrics(calibrated,np.tile([-1.,1.],50),np.zeros(100),[.5,0,.5])
    assert report['samples']==100 and 0<=report['ece']<=1


def test_live_ledger_immutable_and_replay_cannot_be_backfilled_as_live(tmp_path):
    store=EvidenceStore(tmp_path/'ledger.sqlite3')
    now=datetime.now(UTC)
    payload=dict(reference_price=100.,probabilities=[.3,.2,.5],estimate_pct=1.)
    ident=store.record_prediction('NSE:TEST','fixture',now-timedelta(days=1),now+timedelta(days=2),payload)
    assert store.record_prediction('NSE:TEST','fixture',now-timedelta(days=1),now+timedelta(days=2),payload)==ident
    with store.connect() as c:
        with pytest.raises(sqlite3.IntegrityError): c.execute('UPDATE predictions SET model=? WHERE id=?',('tampered',ident))
        with pytest.raises(sqlite3.IntegrityError): c.execute('DELETE FROM predictions')
    with pytest.raises(ValueError): store.record_prediction('NSE:TEST','fixture',now-timedelta(days=5),now-timedelta(days=1),payload)
    assert not scorecard(store.predictions())['available']


def test_outcomes_require_the_exact_matured_bar_and_are_immutable(tmp_path):
    store=EvidenceStore(tmp_path/'ledger.sqlite3');now=datetime.now(UTC)
    origin=now-timedelta(days=10);due=now-timedelta(days=5)
    ident=store.record_prediction('NSE:TEST','fixture',origin,due,dict(reference_price=100.,probabilities=[.1,.1,.8],estimate_pct=2.),mode='replay')
    with pytest.raises(ValueError): store.resolve(ident,due+timedelta(days=1),105,'TEST FIXTURE')
    store.resolve(ident,due,105,'TEST FIXTURE')
    with pytest.raises(sqlite3.IntegrityError): store.resolve(ident,due,104,'TEST FIXTURE')
    assert scorecard(store.predictions('replay'))['samples']==1


def test_evidence_is_not_available_before_it_was_observed(tmp_path):
    store=EvidenceStore(tmp_path/'ledger.sqlite3');now=datetime.now(UTC)
    store.event('delivery','NSE:TEST',now-timedelta(days=5),now-timedelta(days=4),'UNIT TEST',dict(delivery_pct=60,delivery_quantity=100))
    assert store.events('delivery','NSE:TEST',now-timedelta(days=2))==[]
    assert len(store.events('delivery','NSE:TEST',datetime.now(UTC)))==1


def test_macro_institutional_flows_cannot_be_falsely_stock_attributed(tmp_path):
    store=EvidenceStore(tmp_path/'ledger.sqlite3')
    text='kind,instrument,asof,published_at,source,payload_json\nfii_dii,NSE:TEST,2026-01-01T10:00:00+00:00,2026-01-02T10:00:00+00:00,UNIT TEST,"{""fii_net_crore"":1,""dii_net_crore"":2}"'
    with pytest.raises(ValueError,match='cannot be attributed'): import_evidence(store,text)
    with store.connect() as c: assert c.execute('SELECT count(*) FROM events').fetchone()[0]==0


def test_options_put_call_parity_and_iv_recovery():
    call=bs(100,100,1,.05,.2,'CE');put=bs(100,100,1,.05,.2,'PE')
    assert call['price']==pytest.approx(10.45058357,rel=1e-6)
    assert call['price']-put['price']==pytest.approx(100-100*np.exp(-.05))
    assert implied_vol(call['price'],100,100,1,.05,'CE')==pytest.approx(.2,rel=1e-6)
    assert implied_vol(200,100,100,1,.05,'CE') is None


def test_option_oi_pcr_and_spread_payoff():
    chain=option_chain([dict(right='CE',oi=100,lot_size=50),dict(right='PE',oi=150,lot_size=50)])
    assert chain['pcr']==1.5
    assert option_chain([dict(right='CE',oi=0,lot_size=50)])['pcr'] is None
    legs=[dict(right='CE',side='BUY',strike=100,premium=5,lots=1,lot_size=50),dict(right='CE',side='SELL',strike=110,premium=2,lots=1,lot_size=50)]
    assert list(payoff(legs,[90,100,120]))==[-150,-150,350]


def test_2026_stt_change_and_position_cash_risk_bounds():
    assert charges(100,110,100,'futures','2026-04-01')['stt']==pytest.approx(5.5)
    assert charges(100,110,100,'futures','2026-03-31')['stt']==pytest.approx(2.2)
    assert charges(100,110,100,'options','2026-04-01')['stt']==pytest.approx(16.5)
    setup=plan(fixture_bars(),capital=100000)
    assert setup['available']
    assert setup['quantity']*setup['entry_zone'][0]+setup['costs']['total']<=100000


def test_qlib_binary_export_never_fabricates_adjustment_factors(tmp_path):
    data=fixture_bars(50)
    report=export_qlib(data,'NSE:TEST',tmp_path/'qlib')
    raw=np.fromfile(tmp_path/'qlib/features/nse_test/close.day.bin',dtype='<f4')
    assert raw[0]==0 and len(raw)==51
    np.testing.assert_allclose(raw[1:],data.close,rtol=1e-6)
    assert not report['factor_available'] and not report['qualified_for_backtest']
    assert not (tmp_path/'qlib/features/nse_test/factor.day.bin').exists()


def test_replay_next_open_fill_close_charges_and_future_hidden():
    data=fixture_bars(35)
    data['timestamp']=pd.date_range('2026-01-01',periods=35,freq='B',tz='Asia/Kolkata')
    data[['open','high','low','close']]=[100.,101.,99.,100.]
    replay=Replay(data)
    assert len(replay.visible)==25
    replay.queue(99.5,100.5,95.,110.,10)
    assert replay.position is None
    replay.step();assert replay.position['entry']==100
    replay.request_close();assert not replay.journal
    replay.step()
    assert replay.position is None and len(replay.journal)==1
    trade=replay.journal[0]
    assert trade['charges']>0 and trade['net_pnl']==-trade['charges']
    assert replay.cash==pytest.approx(100000-trade['charges'])
    assert len(replay.visible)==27


def test_replay_stop_first_if_a_bar_touches_both_levels():
    data=fixture_bars(35)
    data['timestamp']=pd.date_range('2026-01-01',periods=35,freq='B',tz='Asia/Kolkata')
    data[['open','high','low','close']]=[100.,101.,99.,100.]
    data.loc[25,['high','low']]=[120.,90.]
    replay=Replay(data);replay.queue(99.5,100.5,95,110,10);replay.step()
    assert replay.journal[0]['exit']==95.


def test_partial_intraday_resamples_are_not_confirmed():
    data=fixture_bars(30)
    data['timestamp']=pd.date_range('2026-11-26 09:15',periods=30,freq='5min',tz='Asia/Kolkata')
    result=multi_timeframe(data,pd.Timestamp('2026-11-26 09:28',tz='Asia/Kolkata'))
    assert result['15m']['state']=='No setup' and not result['agreement']


def test_drift_and_research_are_controlled():
    assert not drift([.1]*10)['available']
    assert psi(np.arange(100),np.arange(100)+100)>.25
    task=rd_agent_task('NSE:TEST','fixture_hash')
    assert task['constraints']['final_test_access'] is False
    assert task['constraints']['auto_promotion'] is False


def test_governance_refuses_unapproved_champion_promotion(tmp_path):
    store=EvidenceStore(tmp_path/'ledger.sqlite3')
    with pytest.raises(ValueError): store.govern('promote','fixture',dict(validation_passed=True))


def test_benchmark_cutoff_uses_indian_session_date(tmp_path):
    from src.data.storage import ParquetCandleStore
    from src.evaluation.benchmark import ForwardBenchmarkComparison
    candles=fixture_bars(2)
    candles['timestamp']=pd.date_range('2026-11-02',periods=2,freq='B',tz='Asia/Kolkata')
    store=ParquetCandleStore(tmp_path/'prices')
    store.write_candles_atomic(candles,'NSE:NIFTY50','NSE','1d')
    result=ForwardBenchmarkComparison(store).evaluate_benchmark([],cutoff_date='2026-11-01')
    assert result['evaluation_start_date']=='2026-11-02'


def test_real_eod_merge_cannot_relabel_synthetic_history_as_real(tmp_path,monkeypatch):
    from src.data.storage import ParquetCandleStore
    from src.data.manifest import ManifestManager,DatasetManifest,compute_file_sha256
    from src.data.instrument_registry import InstrumentRegistry
    from src.quant.exchange_reports import refresh_nse_prices
    from datetime import date
    store=ParquetCandleStore(tmp_path/'prices');manifests=ManifestManager(tmp_path/'manifests',tmp_path/'market.db');registry=InstrumentRegistry(tmp_path/'market.db')
    candles=fixture_bars(2);candles['timestamp']=pd.date_range('2026-11-02',periods=2,freq='B',tz='Asia/Kolkata')
    store.write_candles_atomic(candles,'NSE:TEST','NSE','1d')
    path=store._get_file_path('NSE','1d','NSE:TEST')
    manifests.save_manifest(DatasetManifest(dataset_id='NSE:TEST:fixture',instrument_id='NSE:TEST',exchange='NSE',symbol='TEST',timeframe='1d',start_timestamp_utc=str(candles.timestamp.min()),end_timestamp_utc=str(candles.timestamp.max()),record_count=2,source_provider='SYNTHETIC',file_path=str(path),checksum_sha256=compute_file_sha256(path),is_synthetic=True))
    text='SYMBOL,SERIES,DATE1,OPEN_PRICE,HIGH_PRICE,LOW_PRICE,CLOSE_PRICE,TTL_TRD_QNTY\nTEST,EQ,04-Nov-2026,100,101,99,100,10000'
    monkeypatch.setattr('src.quant.exchange_reports.get_public',lambda source:text)
    result=refresh_nse_prices(store,manifests,registry,date(2026,11,4))
    assert result['updated']==1
    assert manifests.list_manifests(instrument_id='NSE:TEST')[0].is_synthetic
    assert len(store.load_candles('NSE:TEST','1d','NSE'))==3
    assert list((tmp_path/'manifests').glob('*.json')) # Portable filenames, no NTFS ADS.


def test_repeated_report_downloads_do_not_fake_twenty_sessions(tmp_path):
    store=EvidenceStore(tmp_path/'ledger.sqlite3');now=datetime.now(UTC)
    args=('delivery','NSE:TEST',now-timedelta(days=1))
    payload=dict(delivery_pct=60.,delivery_quantity=100)
    a=store.event(*args,now-timedelta(seconds=1),'UNIT TEST',payload)
    b=store.event(*args,now,'UNIT TEST',payload)
    assert a==b
    assert len(store.events('delivery','NSE:TEST',datetime.now(UTC)))==1


def test_invalid_probability_values_cannot_produce_a_buy():
    evidence=safe_evidence();evidence['probabilities']=[-.3,.1,1.2]
    assert decide(evidence)['decision']=='NO TRADE'


def test_nse_sme_series_and_lot_are_preserved():
    rows=parse_master('SYMBOL,NAME OF COMPANY,SERIES,MARKET LOT\nSMETEST,SME fixture,SM,1200','NSE')
    assert rows[0]['board']=='SME' and rows[0]['lot_size']==1200
