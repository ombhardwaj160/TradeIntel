"""Bounded, cancellable local research cycles; fixed operations and no promotion."""
from datetime import datetime,timezone
from pathlib import Path
import json,time,uuid,hashlib
import pandas as pd
from src.intelligence.phase3 import root,fit_challenger
from src.intelligence.data import MarketArchive
from src.intelligence.engine import write_json
from src.intelligence.governance import ResearchLedger


def run(request):
    cycles=int(request.get('cycles',1));interval=int(request.get('interval_seconds',900))
    if cycles not in (1,2) or not 60<=interval<=1800:raise ValueError('At most two bounded cycles, 60–1800 seconds apart')
    folder=root()/'cycles'/uuid.uuid4().hex;folder.mkdir(parents=True);write_json(root()/'reports/ACTIVE_CYCLE.json',dict(folder=str(folder),started=datetime.now(timezone.utc).isoformat()))
    archive=MarketArchive();records=[];deadline=time.monotonic()+2400
    for number in range(cycles):
        if (folder/'STOP').exists() or time.monotonic()>deadline:break
        record=dict(number=number+1,created_at=datetime.now(timezone.utc).isoformat(),automatic_promotion=False,live_orders=False);poolfile=root()/'reports/PHASE3_LIQUID_POOL.json';pool=json.loads(poolfile.read_text())
        if request.get('refresh',True):
            from src.intelligence.acquisition import liquid_catalog,collect
            from src.intelligence.quality import reconcile_eod
            from src.quant.market import daily_freshness
            from src.operations.calendar import IST
            from config.settings import BASE_DIR
            try:
                fresh,discovery=liquid_catalog(archive,BASE_DIR/'data/master/universe');prior={r['instrument']:r for r in pool}
                for r in fresh:
                    old=prior.get(r['instrument'],{});r['sector']=old.get('sector') or 'Unclassified'
                pool=fresh;write_json(poolfile,pool);record['discovery']=discovery
                # Refresh the observed benchmark before calculating market
                # labels/context. A missing reference never becomes zero return.
                from src.intelligence.providers import PublicYahooData
                benchmarks=[]
                for ident in ('NSE:NIFTY50','NSE:BANKNIFTY'):
                    data,v=archive.load(ident)
                    if not v or not daily_freshness(v['metadata']['last'],datetime.now(IST))['fresh']:benchmarks.append(ident)
                if benchmarks:
                    values,errors=PublicYahooData().fetch(benchmarks,start='2010-01-01');record['benchmark_errors']=errors;record['benchmark_refreshed']=list(values)
                    for ident,value in values.items():archive.commit(value,ident,'1d','YFINANCE','https://finance.yahoo.com/','provider_split_adjusted',dict(name=ident,adjustment_verified=False))
                versions=archive.inventory();todo=[r for r in pool if r['instrument'] not in versions or not daily_freshness(versions[r['instrument']]['metadata']['last'],datetime.now(IST))['fresh']]
                with archive.connect() as c:
                    exists=c.execute("SELECT 1 FROM sqlite_master WHERE name='download_tasks'").fetchone();attempts={r['instrument']:r['attempts'] for r in c.execute('SELECT instrument,attempts FROM download_tasks')} if exists else {}
                todo.sort(key=lambda r:attempts.get(r['instrument'],0));record['refresh']=collect(archive,todo[:8])
                if todo:record['reconciled']=len(reconcile_eod(archive,datetime.fromisoformat(discovery['session']).date()))
            except Exception as exc:record['refresh_error']=type(exc).__name__+': '+str(exc)[:220]
        from src.intelligence.data_audit import coverage_audit
        health=coverage_audit(archive);health.to_csv(root()/'reports/PHASE3_DATA_HEALTH.csv',index=False);record['quality']=dict(datasets=len(health),fresh=int(health.fresh.sum()),reconciled=int(health.reconciliation.eq('MATCH').sum()))
        ledger=ResearchLedger(archive);record['barrier_resolution']=ledger.resolve()
        from src.intelligence.forward_returns import resolve,scorecard
        record['close_resolution']=resolve(archive);record['forward']=ledger.scorecard();record['close_scorecard']=scorecard(archive)
        record['failure_analysis']=dict(available=record['forward']['matured']>0,independent_sessions=record['forward']['independent_sessions'],reason='Actual mature future outcomes required; no historical substitute')
        factor=root()/'reports/PHASE3_FACTORS.json'
        if factor.exists():
            f=json.loads(factor.read_text());record['weak_features']=[r['name'] for r in f['records'] if not r['retained_for_future_research']];record['factor_shortlist']=f['retained']
        if (folder/'STOP').exists():records.append(record);break
        if request.get('train',True):
            selection=json.loads((root()/'research_data/one_day_study/frozen_selection.json').read_text());panel=root()/'research_data/alpha_panel.parquet'
            changed=record.get('refresh',{}).get('downloaded',0)>0 or bool(record.get('benchmark_refreshed'))
            if changed:
                from src.intelligence.alpha_features import build_alpha_panel
                context={k:pd.read_parquet(root()/'research_data'/f'{k}.parquet') for k in ('us_ret1','us_ret5','vix_change','fx_ret1') if (root()/'research_data'/f'{k}.parquet').is_file()}
                frame,meta=build_alpha_panel(archive,pool,context);temp=panel.with_suffix('.tmp.parquet');frame.to_parquet(temp,index=False);temp.replace(panel);del frame
                write_json(root()/'reports/ALPHA_PANEL.json',meta)
                # Continue the ORIGINAL frozen heads only after a sufficiently
                # populated new market cross-section is available. Their native
                # fits are never changed by this operation.
                from src.intelligence.service import latest_forward
                from src.intelligence.features import build_panel
                from src.intelligence.production import advance_forward
                prior_pool=json.loads((archive.paths.root/'reports/RESEARCH_POOL.json').read_text());record['frozen_forward_updates']=[]
                for horizon in (1,5,20):
                    old,old_report=latest_forward(horizon)
                    frozen_panel,_=build_panel(archive,prior_pool,horizon=horizon);freshest=frozen_panel[frozen_panel.origin_time==frozen_panel.origin_time.max()]
                    if old_report and len(freshest)>=50 and freshest.origin_time.max()>pd.Timestamp(old_report['data_asof']):record['frozen_forward_updates'].append(advance_forward(frozen_panel,old_report['folder'],archive))
                    else:record['frozen_forward_updates'].append(dict(horizon=horizon,advanced=False,reason='No sufficiently populated new session; original snapshot retained'))
                    del frozen_panel
            # A frozen recipe is refitted as a new challenger; no previously
            # observed final benchmark is rerun or used for promotion.
            from src.intelligence.phase3 import latest
            _,current=latest(1)
            if current and not changed and current['selection_hash']==selection['sha256']:
                record['challenger']=current['id'];record['refit_skipped']='Same source snapshots and frozen specification; duplicate forecasts are not new evidence'
            else:
                trained=fit_challenger(panel,selection,1,archive);record['challenger']=trained['id']
            # Rotate bounded, predeclared development checks. No final-period
            # metric feeds this choice; even failures remain in the registry.
            from src.intelligence.alpha_research import read_panel,metrics
            from src.intelligence.alpha_models import AlphaForecaster,KINDS
            from src.intelligence.validation import chronological_folds
            from src.intelligence.engine import bounded_fit
            with archive.connect() as c:
                c.execute('CREATE TABLE IF NOT EXISTS phase3_experiment_registry(id TEXT PRIMARY KEY,created_at TEXT NOT NULL,body TEXT NOT NULL)');count=c.execute('SELECT count(*) FROM phase3_experiment_registry').fetchone()[0]
                for op in ('UPDATE','DELETE'):c.execute(f"CREATE TRIGGER IF NOT EXISTS immutable_phase3_registry_{op} BEFORE {op} ON phase3_experiment_registry BEGIN SELECT RAISE(ABORT,'immutable experiment registry'); END")
            kind=KINDS[count%len(KINDS)];development=read_panel(panel,'2023-02-28T00:00:00+05:30');fold=list(chronological_folds(development,folds=3,test_dates=60,window_dates=45))[-1];fitted=AlphaForecaster(kind,selection['parameters'],selection['features']).fit(bounded_fit(development.iloc[fold.fit],80000),fit_secondary=False);fitted.calibrate(development.iloc[fold.calibration],development.iloc[fold.conformal]);test=development.iloc[fold.test];prediction=fitted.predict(test)
            experiment=dict(id='cycle_'+uuid.uuid4().hex,created_at=datetime.now(timezone.utc).isoformat(),kind=kind,metrics=metrics(test,prediction,fitted.training_frequency),development_only=True,old_final_used=False,qualified=False,recipe_hash=selection['sha256']);write_json(folder/f'experiment_{number+1}.json',experiment)
            with archive.connect() as c:c.execute('INSERT INTO phase3_experiment_registry VALUES(?,?,?)',(experiment['id'],experiment['created_at'],json.dumps(experiment,sort_keys=True)))
            record['experiment']=experiment;del development,fitted,test,prediction
            record['comparison']='Use frozen historical report and genuinely new future outcomes; no final-period re-optimisation'
        record['proposals']=['Keep all models in paper research until independently matured sessions and positive net evidence satisfy existing gates','Review conflicting latest prices and missing historical membership/action evidence','Connect an authorised read-only feed before using order-flow factors']
        record['sha256']=hashlib.sha256(json.dumps(record,sort_keys=True,default=str).encode()).hexdigest();write_json(folder/f'cycle_{number+1}.json',record);records.append(record);write_json(root()/'reports/LATEST_RESEARCH_CYCLE.json',record)
        if number+1<cycles:
            end=min(time.monotonic()+interval,deadline)
            while time.monotonic()<end and not (folder/'STOP').exists():time.sleep(min(5,max(0,end-time.monotonic())))
    result=dict(cycles=len(records),records=records,stopped=(folder/'STOP').exists(),folder=str(folder));write_json(folder/'result.json',result);return result


def stop():
    active=root()/'reports/ACTIVE_CYCLE.json'
    if not active.exists():return False
    folder=Path(json.loads(active.read_text())['folder']).resolve()
    if folder.parent!=(root()/'cycles').resolve():raise ValueError('Invalid cycle stop target')
    (folder/'STOP').touch();return True
