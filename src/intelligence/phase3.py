"""Separate challenger versions, functional health and immutable forward capture."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,gc,uuid
import numpy as np
import pandas as pd
from src.intelligence.alpha_research import read_panel
from src.intelligence.alpha_ensemble import AdaptiveAlpha
from src.intelligence.engine import bounded_fit,write_json
from src.intelligence.validation import chronological_folds
from src.intelligence.output_health import check_outputs
from src.intelligence.paths import ResearchPaths
from src.quant.control import runtime


def root():return runtime()/'phase3'


def latest(horizon=1):
    pointer=root()/'reports'/f'CHALLENGER_{horizon}D_LATEST.json'
    if not pointer.is_file():return pd.DataFrame(),None
    report=json.loads(pointer.read_text());file=(root()/report['predictions']).resolve()
    if not file.is_relative_to(root().resolve()) or hashlib.sha256(file.read_bytes()).hexdigest()!=report['predictions_sha256']:raise ValueError('Challenger prediction snapshot integrity check failed')
    paired=root()/'research_data/paired_final/paired_report.json'
    if horizon==1 and paired.exists():
        m=json.loads(paired.read_text())['after'];report['predictive_validation']=dict(direction_beats_always_up=m['point_direction_accuracy']>m['always_up_accuracy'],up_brier_beats_training_prior=m['up_probability']['brier']<m['up_probability']['baseline_brier'],positive_mae_gain_interval=m['zero_mae_improvement'].get('lower',-1)>0,strict_trades=0,qualified=False)
    else:report['predictive_validation']=dict(qualified=False,reason='No comparable final-period validation for this multi-day challenger')
    return pd.read_parquet(file),report


def fit_challenger(panel_path,selection,horizon=1,archive=None,record_forward=True):
    from src.intelligence.data import MarketArchive
    from src.intelligence.quality import reconciliation_status
    from src.intelligence.governance import ResearchLedger
    from src.intelligence.production import entry_session
    from src.quant.market import daily_freshness
    from src.operations.calendar import IST
    archive=archive or MarketArchive();p=read_panel(panel_path);h=int(horizon)
    if h not in (1,5,20):raise ValueError('Unsupported holding period')
    # A stock's h-th next bar must be the h-th observed market session. Missing
    # sessions cannot silently turn a five-session target into a longer hold.
    market,_=archive.load('NSE:NIFTY50')
    from src.intelligence.labels import close_times
    times=pd.DatetimeIndex(close_times(market,'1d')).tz_convert('UTC');expected=dict(zip(times[:-h],times[h:]));matched=p.origin_time.map(expected)
    p=p[p[f'label_return_{h}'].notna()&(p[f'label_end_{h}']==matched)].copy();p['label_end']=pd.concat([p.event_end,p[f'label_end_{h}']],axis=1).max(axis=1)
    fold=next(chronological_folds(p,folds=1,test_dates=1,window_dates=45));train=bounded_fit(p.iloc[fold.fit],160000)
    model=AdaptiveAlpha(selection,h).fit(train,p.iloc[fold.weight],p.iloc[fold.calibration],p.iloc[fold.conformal]);ident=f'alpha_{h}d_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:6];folder=root()/'challengers'/ident;model.save(folder)
    import duckdb
    con=duckdb.connect(':memory:');con.execute('SET threads=2');source=str(panel_path)
    try:last=con.execute('SELECT * FROM read_parquet(?) WHERE input_available AND cross_section_size>=50 AND origin_time=(SELECT max(origin_time) FROM read_parquet(?) WHERE cross_section_size>=50)',[source,source]).fetchdf()
    finally:con.close()
    if last.empty:raise ValueError('No complete 50-stock observed cross-section; retain the previous snapshot')
    last['origin_time']=pd.to_datetime(last.origin_time,utc=True);last['timestamp']=pd.to_datetime(last.timestamp,utc=True);last=last.reset_index(drop=True)
    from src.intelligence.reliability import require_market_context
    require_market_context(last)
    pred=model.predict(last);reloaded=AdaptiveAlpha.load(folder).predict(last)
    maximum_error=float(np.max(abs(pred.return_estimate-reloaded.return_estimate)))
    if maximum_error>1e-10:raise ValueError('Native challenger round-trip failed')
    for key in pred:last[key]=pred[key]
    last['model_id']=ident;last['horizon']=h;last['prediction_created_at']=datetime.now(timezone.utc).isoformat();last['qualified']=False;last['decision']='NO TRADE'
    file=folder/'latest_predictions.parquet';last.to_parquet(file,index=False);health=check_outputs(last,pred,expected_asof=times.max());ledger=ResearchLedger(archive);checked=reconciliation_status(archive);recorded=0;blocked=[]
    for _,r in last.iterrows():
        if not record_forward:break
        check=checked.get(r.instrument,{})
        if h!=1:continue # The five/twenty-day close challengers have no matching
        # calibrated multi-day barrier head; never mislabel p_up as p_target.
        if not health['usable'] or not daily_freshness(r.timestamp,datetime.now(IST))['fresh'] or check.get('status')!='MATCH' or check.get('source_version')!=r.source_version:
            blocked.append(r.instrument);continue
        body=dict(p_target=float(r.p_target),p_meta=float(r.p_profit),expected_net=float(r.net_estimate),low=float(r.net_low),high=float(r.net_high),expected_close_return=float(r.return_estimate),p_up=float(r.p_up),source_version=str(r.source_version),qualified=False,decision='NO TRADE',baseline_frequency=model.parts[0].target_frequency,volatility=float(r.vol20)/100,primary_signal=bool(r.primary_signal),ood=bool(r.ood),disagreement=float(r.disagreement))
        try:ledger.record(ident,str(r.instrument),r.origin_time,entry_session(r.origin_time),h,body);recorded+=1
        except ValueError:blocked.append(r.instrument)
    report=dict(id=ident,created_at=datetime.now(timezone.utc).isoformat(),horizon=h,method='Phase 3 stock-relative adaptive ensemble challenger',qualified=False,data_asof=str(last.origin_time.max()),predictions=str(file.relative_to(root())),predictions_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),selection_hash=selection['sha256'],health=health,roundtrip_max_error=maximum_error,stocks=len(last),training_stocks=model.parts[0].fit_stocks,training_rows=len(train),weights=model.weights,recorded=recorded,recording_blocked=blocked,refit_not_a_new_test=True,qualification_failures=['Independent forward holdout pending','Current universe: historical membership/delisted coverage unverified','Complete historical corporate actions not reconciled','Observed spread/broker fees unverified'],multi_day_barrier_probability_available=h==1)
    write_json(folder/'report.json',report);write_json(root()/'reports'/f'CHALLENGER_{h}D_LATEST.json',report);ledger.register(report,folder);del p,model;gc.collect();return report
