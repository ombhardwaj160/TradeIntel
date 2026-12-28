from datetime import datetime,timezone
from pathlib import Path
import hashlib,json,sqlite3,time,uuid
import numpy as np
import pandas as pd
from src.intelligence.daily.state import home,atomic_json,event,ResearchLock,BusyError
from src.intelligence.daily.calendar import load,IST
from src.intelligence.daily.setup import configure,verify_frozen


def existing_predictions(model,origin):
    from src.intelligence.selective.data import root
    with sqlite3.connect(root()/'selective_forward.sqlite3') as c:
        return {r[0] for r in c.execute('SELECT instrument FROM forecasts WHERE model_id=? AND data_asof=?',(model,str(origin)))}


def restore_publications(session,manifest):
    """Restore UI pointers after interruption, only for already-recorded rows."""
    from src.intelligence.selective.data import root
    folder=home()/'forecasts'/str(session);recovered=0
    for path in sorted(folder.glob('*.json')):
        report=json.loads(path.read_text());h=str(report['horizon']);entry=manifest['models'].get(h)
        if not entry or report['id']!=entry['report']['id']:continue
        target=home()/f'latest_{h}d.json'
        if target.exists() and json.loads(target.read_text())['created_at']>=report['created_at']:continue
        snapshot=Path(report['snapshot_path']).resolve()
        if not snapshot.is_relative_to(folder.resolve()) or not snapshot.exists():continue
        if hashlib.sha256(snapshot.read_bytes()).hexdigest()!=report.get('snapshot_sha256'):continue
        f=pd.read_parquet(snapshot)
        with sqlite3.connect(root()/'selective_forward.sqlite3') as c:
            rows=c.execute('SELECT instrument,created_at,body FROM forecasts WHERE model_id=? AND data_asof=?',(report['id'],report['data_asof'])).fetchall()
        recorded={i:(created,json.loads(body)) for i,created,body in rows}
        if not len(f) or any(str(r.instrument) not in recorded or recorded[str(r.instrument)][0]!=report['created_at'] or abs(recorded[str(r.instrument)][1]['p_profit']-float(r.p))>1e-12 for r in f.itertuples()):continue
        atomic_json(target,report);recovered+=1
    return recovered


def predict(archive,manifest,calendar,session,market,official,config,deadline,run_id):
    from src.intelligence.labels import close_times
    from src.intelligence.daily.data import global_context
    from src.intelligence.daily.features import build,horizon_inputs
    from src.intelligence.selective.models import AdaptiveMixture
    from src.intelligence.selective.production import record_snapshot
    from src.intelligence.selective.data import root as phase4
    origin=pd.DatetimeIndex(close_times(market,'1d')).tz_convert('UTC')[-1];restored=restore_publications(session,manifest);window=calendar.entry_window(session,datetime.now(IST));records=[]
    if not window['can_predict']:return dict(recorded=0,backdated=0,reason=window.get('reason','MISSED ENTRY WINDOW: data may be caught up, but forecasts for a session already opened are never fabricated'),next_entry=str(window['entry_due']))
    known={h:existing_predictions(v['report']['id'],origin) for h,v in manifest['models'].items()}
    todo={}
    for h,entry in manifest['models'].items():
        if known[h]:
            records.append(dict(horizon=int(h),recorded=0,duplicates_skipped=len(known[h])))
            continue
        try:
            calendar.following(session,int(h))
        except ValueError as error:
            records.append(dict(horizon=int(h),recorded=0,error=str(error),blocked=True))
            continue
        todo[h]=entry
    # A session already published by the frozen model is not rerun/reselected.
    # Insufficient-coverage stocks stay explicitly unforecasted for that origin.
    if not todo:return dict(recorded=0,horizons=records,duplicates_skipped=sum(map(len,known.values())),backdated=0,restored_publications=restored)
    globals_,global_errors=global_context(datetime.now(timezone.utc));frame,quality=build(archive,manifest['universe'],market,globals_,session,deadline);matched=[];missing=[]
    for _,r in frame.iterrows():
        expected=official.get(r.instrument.split(':')[1]);ok=expected is not None and abs(float(r.close)-expected)<=max(.05,expected*.0001)
        matched.append(ok)
        if not ok:missing.append(str(r.instrument))
    frame['official_close_matched']=matched
    required=max(config['minimum_cross_section'],int(.8*len(manifest['universe'])))
    if int(frame.official_close_matched.sum())<required:return dict(recorded=0,backdated=0,reason='Insufficient independently matched current cross-section',matched=int(frame.official_close_matched.sum()),required=required,quality=quality,conflicts_or_missing=missing)
    from src.intelligence.daily.provenance import feature_provenance
    provenance=feature_provenance(archive,calendar,session,frame)
    for h,entry in todo.items():
        if time.monotonic()>deadline:raise TimeoutError('Prediction stage exceeded its deadline')
        try:
            inputs=horizon_inputs(frame,int(h),calendar,session);inputs=inputs[inputs.official_close_matched].copy()
            if inputs.empty:raise ValueError('No finite current eligible inputs')
            folder=home()/'inputs'/str(session)/f'{h}d';folder.mkdir(parents=True,exist_ok=True);source=folder/(run_id+'.parquet');inputs.to_parquet(source,index=False)
            model=AdaptiveMixture.load(Path(entry['report']['folder'])/'mixture');values=model.predict(inputs)
            for name in values:inputs[name]=values[name].to_numpy()
            if not calendar.entry_window(session,datetime.now(IST))['can_predict']:raise ValueError('MISSED ENTRY WINDOW during computation; no late forecasts recorded')
            inputs['research_candidate']=False;inputs['decision']='NO TRADE';inputs['model_id']=entry['report']['id'];now=datetime.now(timezone.utc).isoformat();inputs['prediction_created_at']=now
            report=dict(entry['report'],created_at=now,data_asof=str(origin),rows=len(inputs),frozen_evaluation=True,refit=False,daily_run=run_id,source_quality=quality,global_errors=global_errors,input_snapshot_path=str(source),input_snapshot_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),feature_provenance=provenance)
            output=home()/'forecasts'/str(session);output.mkdir(parents=True,exist_ok=True);path=output/(h+'d_'+run_id+'.parquet');inputs.to_parquet(path,index=False);report['snapshot_path']=str(path);report['snapshot_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
            atomic_json(output/(h+'d_'+run_id+'.json'),report)
            if not calendar.entry_window(session,datetime.now(IST))['can_predict']:raise ValueError('Entry cutoff reached before recording; incomplete artifacts are not forward predictions')
            record_snapshot(inputs,report);atomic_json(home()/f'latest_{h}d.json',report)
            records.append(dict(horizon=int(h),recorded=len(inputs),model=report['id'],source_asof=str(origin),created_at=now))
            event(run_id,'predictions_'+h,records[-1]);del model,inputs
        except Exception as exc:records.append(dict(horizon=int(h),recorded=0,error=f'{type(exc).__name__}: {exc}'))
    return dict(recorded=sum(r.get('recorded',0) for r in records),horizons=records,backdated=0,restored_publications=restored,quality=quality,global_errors=global_errors,conflicts_or_missing=missing)


def write_report(report):
    folder=home()/'reports'/report['started_at'][:10];folder.mkdir(parents=True,exist_ok=True);json_path=folder/(report['id']+'.json');atomic_json(json_path,report)
    lines=[f"# TradeIntel daily research — {report['started_at']}",f"Status: **{report['status']}** · Completed session: {report.get('session','Unavailable')} · Free local research · No live orders",'','Frozen model files are retained. Genuine creation timestamps are used. Past-entry forecasts are never generated.','']
    for name,body in report['steps'].items():lines.extend([f'## {name.replace("_"," ").title()}','', '```json',json.dumps(body,indent=2,default=str),'```',''])
    if report.get('error'):lines.append('Error: '+report['error'])
    md=folder/(report['id']+'.md');md.write_text('\n'.join(lines),encoding='utf-8');atomic_json(home()/'latest_report.json',dict(path=str(md),json_path=str(json_path),status=report['status'],created_at=datetime.now(timezone.utc).isoformat(),session=report.get('session')));return str(md)


def run(run_id=None, *, on_lock=None):
    ident=run_id or ('daily_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8])
    report=dict(id=ident,started_at=datetime.now(IST).isoformat(),status='running',steps={},budget_inr=0,automatic_promotion=False,live_orders=False)
    active=home()/'checkpoints'/(ident+'.json')

    def checkpoint():
        atomic_json(active,report)

    def stage(name,operation,minimum=0):
        if time.monotonic()+minimum>=deadline:
            result=dict(deferred=True,reason='Remaining resource budget reserved')
        else:
            report['active_stage']=name
            checkpoint()
            started=time.monotonic()
            try:
                result=operation()
                result['elapsed_seconds']=round(time.monotonic()-started,2)
            except Exception as exc:
                result=dict(error=f'{type(exc).__name__}: {exc}',elapsed_seconds=round(time.monotonic()-started,2))
        report['steps'][name]=result
        report.pop('active_stage',None)
        checkpoint()
        event(ident,name,result)
        return result

    owned=False
    try:
        with ResearchLock():
            owned=True
            if on_lock is not None:
                on_lock()
            # The lock makes any older 'running' record an interrupted process.
            # Keep its finished stages without treating its pending work as success.
            for prior in sorted((home()/'checkpoints').glob('daily_*.json'))[-12:]:
                if prior==active:continue
                previous=json.loads(prior.read_text(encoding='utf-8'))
                if previous.get('status')!='running' or prior.stem!=previous.get('id'):continue
                previous.update(status='interrupted',finished_at=datetime.now(IST).isoformat(),
                                error='Previous process exited with a running checkpoint')
                atomic_json(prior,previous)
                write_report(previous)
            checkpoint()
            now=datetime.now(IST)
            config=json.loads((home()/'config.json').read_text(encoding='utf-8-sig'))
            # Leave space for the final report even when the outer watchdog fires.
            deadline=time.monotonic()+min(2360,config['maximum_seconds']-30)
            manifest=configure()
            verify_frozen(manifest)
            calendar,source=load(now)
            session=calendar.latest_closed(now)
            report['session']=str(session)
            report['steps']['calendar']=source
            report['configuration']=dict(frozen_manifest_sha256=hashlib.sha256((home()/'frozen_evaluation.json').read_bytes()).hexdigest(),
                config_sha256=hashlib.sha256((home()/'config.json').read_bytes()).hexdigest(),
                source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')})
            from src.intelligence.data import MarketArchive
            from src.intelligence.daily.data import official_close,refresh_prices,reference,disclosures
            from src.intelligence.daily.evaluation import scorecards,CachedArchive
            from src.intelligence.direction_shadow import publish,publish_controls,resolve,scorecards as direction_scores
            from src.intelligence.selective.ledger import resolve as resolve_profit
            archive=MarketArchive()
            runtime=home().parent
            with archive.connect() as database:
                database.execute('CREATE INDEX IF NOT EXISTS versions_instrument_timeframe_observed ON versions(instrument,timeframe,observed_at DESC,id DESC)')

            def official_data():
                nonlocal official
                official,record=official_close(session)
                return record
            official=None
            record=stage('official_data',official_data)
            if official is not None:
                from src.intelligence.phase6_repair import repair_current_data
                marker=home()/'reconciliation'/str(session)/(record['sha256']+'.json')
                def repair():
                    if marker.is_file():
                        return dict(json.loads(marker.read_text(encoding='utf-8')),checkpoint_reused=True)
                    result=repair_current_data(runtime,archive,calendar,session,min(deadline-900,time.monotonic()+600))
                    compact={k:v for k,v in result.items() if k!='changes'}
                    if not any(x['reason']=='Resource deadline reached' for x in compact['unresolved_details']):
                        atomic_json(marker,compact)
                    return compact
                stage('official_reconciliation',repair,minimum=900)
            stage('prices',lambda:refresh_prices(archive,manifest,session,config,min(deadline-660,time.monotonic()+440),
                  official_record=record if official is not None else None,calendar=calendar),minimum=670)
            market=None
            def load_reference():
                nonlocal market
                market=reference(archive,session)
                return dict(available=True,asof=str(market.iloc[-1].timestamp))
            stage('market_reference',load_reference,minimum=60)
            if market is not None and official is not None:
                stage('new_predictions',lambda:predict(archive,manifest,calendar,session,market,official,config,min(deadline-420,time.monotonic()+360),ident),minimum=430)
                stage('direction_publication',lambda:publish(runtime,archive,calendar,session,min(deadline-250,time.monotonic()+200)),minimum=260)
                stage('direction_controls',lambda:publish_controls(runtime,session),minimum=30)
            else:
                report['steps']['new_predictions']=dict(recorded=0,error='Latest independently validated market data unavailable')
            cached=CachedArchive(archive)
            stage('direction_resolution',lambda:resolve(runtime,cached,min(deadline-100,time.monotonic()+620)),minimum=120)
            stage('direction_scorecard',lambda:direction_scores(runtime),minimum=75)
            stage('profit_resolution',lambda:resolve_profit(cached,min(deadline-110,time.monotonic()+360)),minimum=135)
            stage('scorecards_and_errors',lambda:scorecards(manifest),minimum=80)
            stage('disclosures',lambda:disclosures(session,datetime.now(IST)),minimum=120)
            verify_frozen(manifest)
            atomic_json(home()/'mandatory'/str(session)/(ident+'.json'),
                        dict(id=ident, session=str(session), recorded_at=datetime.now(IST).isoformat(),
                             frozen_models_verified=True, steps=report['steps'], configuration=report['configuration']))
            from src.intelligence.daily.briefing import run as run_briefing
            stage('market_briefing',lambda:run_briefing(runtime,session,min(deadline-60,time.monotonic()+210),report['steps'],ident),minimum=185)
            from src.intelligence.p8_daily import run as run_scenario_research
            stage('scenario_research',lambda:run_scenario_research(runtime,session,
                  min(deadline-60,time.monotonic()+85),archive=archive,calendar=calendar),minimum=105)

            def update_dashboard():
                from src.intelligence.quality import reconcile_eod
                from src.intelligence.bridge import publish_dashboard_history
                from src.data.storage import ParquetCandleStore
                from src.data.manifest import ManifestManager
                from src.data.instrument_registry import InstrumentRegistry
                from config.settings import BASE_DIR,DATABASE_PATH,MANIFESTS_DIR
                reconciliation_deadline=min(deadline-60,time.monotonic()+150)
                publication=reconcile_eod(archive,session,reference=official,deadline=reconciliation_deadline)
                runtime_config=json.loads((BASE_DIR/'config/quant_runtime.json').read_text())
                store=ParquetCandleStore(runtime_config['market_data_dir'])
                published=publish_dashboard_history(archive,store,ManifestManager(MANIFESTS_DIR,DATABASE_PATH),
                                                      InstrumentRegistry(DATABASE_PATH),deadline=min(deadline-45,time.monotonic()+120))
                if time.monotonic()>reconciliation_deadline and len(publication)<sum(
                        ident.startswith('NSE:') and ident.split(':',1)[1] in official for ident in archive.inventory()):
                    published['deferred']=True
                return dict(reconciled=sum(r['status']=='MATCH' for r in publication),**published)
            if official is not None:stage('dashboard_data',update_dashboard,minimum=180)

            from src.intelligence.governance import ResearchLedger
            from src.intelligence.forward_returns import resolve as legacy_close
            from src.intelligence.selective.errors import analyse_matured
            stage('legacy_barrier',lambda:ResearchLedger(cached).resolve(min(deadline-70,time.monotonic()+60)),minimum=150)
            stage('legacy_close',lambda:legacy_close(cached,min(deadline-55,time.monotonic()+45)),minimum=120)
            stage('legacy_errors',lambda:analyse_matured(cached,min(deadline-40,time.monotonic()+40)),minimum=90)

            import psutil
            battery=psutil.sensors_battery()
            if battery and not battery.power_plugged:
                report['steps']['research']=dict(trained=False,reason='On battery: new challenger training deferred')
            else:
                from src.intelligence.daily.research import run as research
                stage('research',lambda:research(config,manifest),minimum=240)
            verify_frozen(manifest)
            report['steps']['frozen_models']=dict(unchanged=True,horizons=6,models_retrained=0,automatic_promotion=False)
            gaps=any(v.get('error') or v.get('errors') or v.get('deferred') or v.get('failures') or v.get('deadline_limited')
                     or v.get('status') in ('completed_with_gaps','deferred')
                     or v.get('model_errors') or any(x.get('error') for x in v.get('horizons',[])) for v in report['steps'].values())
            report['status']=('completed_with_gaps' if gaps else 'completed') if official is not None and market is not None else 'pending_data'
            event(ident,'completed',dict(session=str(session),status=report['status']))
    except BusyError as exc:
        report.update(status='busy',error=str(exc))
    except Exception as exc:
        import traceback
        traceback.print_exc()
        report.update(status='failed',error=f'{type(exc).__name__}: {exc}')
    finally:
        report['finished_at']=datetime.now(IST).isoformat()
        if owned:
            checkpoint()
            write_report(report)
    return report


def timeout_report(run_id):
    """The watchdog reads only atomically committed stage checkpoints."""
    path=home()/'checkpoints'/(run_id+'.json')
    if path.exists():
        report=json.loads(path.read_text(encoding='utf-8'))
    else:
        report=dict(id=run_id,started_at=datetime.now(IST).isoformat(),steps={})
    report.update(status='timeout',finished_at=datetime.now(IST).isoformat(),
                  error='40-minute resource limit. Completed cohorts are retained for retry.')
    atomic_json(path,report)
    return write_report(report)
