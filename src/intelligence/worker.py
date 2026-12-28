"""Allowlisted research operations; no generated Python, shell or broker orders."""
import argparse,json,sys,traceback
from datetime import datetime,timedelta
from pathlib import Path
import pandas as pd
from config.settings import BASE_DIR
from src.intelligence.paths import ResearchPaths
from src.intelligence.data import MarketArchive
from src.intelligence.engine import run_study,write_json
from src.intelligence.production import fit_forward
from src.intelligence.governance import ResearchLedger
from src.intelligence.providers import PublicYahooData,current_research_universe,download_histories
from src.intelligence.features import build_panel
from src.intelligence.quality import reconcile_eod,health_report
from src.quant.market import daily_freshness
from src.operations.calendar import IST


ACTIONS={'shared_study','forward_refit','refresh_research_data','resolve_forward','download_symbol','alpha_cycle','selective_cycle'}


def execute(request):
    action=request.get('action');paths=ResearchPaths.default().prepare();archive=MarketArchive(paths)
    if action not in ACTIONS:raise ValueError('Unsupported research action')
    if action=='selective_cycle':
        from src.intelligence.selective.worker import run
        return run(request)
    if action=='alpha_cycle':
        from src.intelligence.research_cycle import run
        return run(request)
    h=int(request.get('horizon',5))
    if h not in (1,5,20):raise ValueError('Daily horizons are 1, 5 or 20 sessions')
    if action=='resolve_forward':return ResearchLedger(archive).resolve()
    if action=='download_symbol':
        from src.quant.universe import Universe
        ident=str(request.get('instrument',''));parts=ident.split(':')
        if len(parts)!=2 or parts[0] not in ('NSE','BSE'):raise ValueError('Actual NSE/BSE catalog listing required')
        master=Universe(BASE_DIR/'data/master/universe').latest(parts[0]);meta=next((r for r in master['rows'] if r['symbol']==parts[1]),None) if master else None
        if meta is None:raise ValueError('Symbol is absent from the sourced exchange master')
        cached,existing=archive.load(ident)
        if existing and len(cached)>=750 and daily_freshness(cached.iloc[-1].timestamp,datetime.now(IST))['fresh']:
            frame=cached;failed={}
        else:
            data,failed=PublicYahooData().fetch([ident]);frame=data.get(ident)
        if frame is None:raise ValueError(failed.get(ident,'Provider history unavailable'))
        version=archive.commit(frame,ident,'1d','YFINANCE','https://finance.yahoo.com/',price_basis='provider_split_adjusted',metadata=meta)
        forecast=None
        if ident.startswith('NSE:') and len(frame)>=750:
            session=pd.Timestamp(frame.iloc[-1].timestamp).tz_convert(IST).date();reconcile_eod(archive,session)
            from src.intelligence.service import latest_forward
            base,report=latest_forward(h)
            if report:
                pool=json.loads((paths.root/'reports/RESEARCH_POOL.json').read_text(encoding='utf-8'))
                pool=[r for r in pool if r['instrument']!=ident]+[dict(meta,instrument=ident,sector=meta.get('sector') or 'Unclassified')]
                panel,_=build_panel(archive,pool,horizon=h)
                latest=panel[(panel.instrument==ident)&(panel.origin_time==panel.origin_time.max())].copy()
                if len(latest):
                    from src.intelligence.models import SharedModels
                    from src.intelligence.production import entry_session
                    model=SharedModels.load(report['folder']);prediction=model.predict(latest)
                    for key in prediction:latest[key]=prediction[key]
                    latest['model_id']=report['id'];latest['horizon']=h
                    latest['prediction_created_at']=datetime.now(IST).isoformat()
                    target=paths.root/'stock_predictions';target.mkdir(exist_ok=True);latest.to_parquet(target/(ident.replace(':','_')+f'_{h}d.parquet'),index=False)
                    r=latest.iloc[0];forecast=dict(estimated_change_pct=float(r.expected_close_return),target_probability=float(r.p_target),decision='NO TRADE',training_status='Shared model transfer to an unseen stock; not separately validated')
                    from src.intelligence.quality import reconciliation_status
                    check=reconciliation_status(archive).get(ident,{})
                    if check.get('status')=='MATCH' and check.get('source_version')==version['id']:
                        try:ResearchLedger(archive).record(report['id'],ident,r.origin_time,entry_session(r.origin_time),h,dict(p_target=float(r.p_target),expected_net=float(r.expected_net),baseline_frequency=model.training_frequency,source_version=version['id'],qualified=False))
                        except ValueError:pass
        from src.intelligence.bridge import publish_dashboard_history
        from config.settings import PROCESSED_DATA_DIR,MANIFESTS_DIR,DATABASE_PATH
        from src.data.storage import ParquetCandleStore
        from src.data.manifest import ManifestManager
        from src.data.instrument_registry import InstrumentRegistry
        publication=publish_dashboard_history(archive,ParquetCandleStore(PROCESSED_DATA_DIR),ManifestManager(MANIFESTS_DIR,DATABASE_PATH),InstrumentRegistry(DATABASE_PATH)) if ident.startswith('NSE:') else None
        return dict(instrument=ident,bars=len(frame),version=version['id'],forecast=forecast,dashboard_publication=publication,note='Sourced history downloaded or reused from the fresh cache. Predictions require 750 bars and an existing shared model; BSE fee/validation support is not qualified.')
    if action=='refresh_research_data':
        session=datetime.fromisoformat(daily_freshness(datetime.now(IST),datetime.now(IST))['expected_session']).date()
        pool=current_research_universe(archive,BASE_DIR/'data/master/universe',maximum=300,report_session=session)
        result=download_histories(archive,pool,maximum=300)
        write_json(paths.root/'reports/RESEARCH_POOL.json',pool)
        for horizon in (1,5,20):
            panel,meta=build_panel(archive,pool,horizon=horizon);panel.to_parquet(paths.root/'panels'/f'panel_{horizon}d.parquet',index=False)
            write_json(paths.root/'reports'/f'PANEL_{horizon}D.json',meta)
        result['reconciled']=len(reconcile_eod(archive,session));health_report(archive).to_csv(paths.root/'reports/DATA_HEALTH.csv',index=False)
        from src.intelligence.service import latest_forward
        from src.intelligence.production import advance_forward
        result['frozen_forward_refresh']=[]
        for horizon in (1,5,20):
            _,forward=latest_forward(horizon)
            if forward:result['frozen_forward_refresh'].append(advance_forward(pd.read_parquet(paths.root/'panels'/f'panel_{horizon}d.parquet'),forward['folder'],archive))
        from src.intelligence.bridge import publish_dashboard_history
        from config.settings import PROCESSED_DATA_DIR,MANIFESTS_DIR,DATABASE_PATH
        from src.data.storage import ParquetCandleStore
        from src.data.manifest import ManifestManager
        from src.data.instrument_registry import InstrumentRegistry
        result['dashboard']=publish_dashboard_history(archive,ParquetCandleStore(PROCESSED_DATA_DIR),ManifestManager(MANIFESTS_DIR,DATABASE_PATH),InstrumentRegistry(DATABASE_PATH))
        return result
    panel=pd.read_parquet(paths.root/'panels'/f'panel_{h}d.parquet');policy=json.loads((BASE_DIR/'research_policy.json').read_text(encoding='utf-8'))
    if action=='shared_study':
        import uuid
        folder=paths.root/'artifacts'/f'shared_{h}d_{uuid.uuid4().hex[:10]}'
        result=run_study(panel,policy,folder,h);ResearchLedger(archive).register(result,folder);return result
    from src.intelligence.service import study
    report=study(h)
    if not report:raise ValueError('Complete a frozen shared development study before a forward refit')
    import uuid
    return fit_forward(panel,report['folder'],paths.root/'artifacts'/f'forward_{h}d_{uuid.uuid4().hex[:10]}',archive)


def main():
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    try:
        from src.intelligence.daily.state import ResearchLock
        with ResearchLock():
            request=json.loads(Path(a.input).read_text(encoding='utf-8'));result=execute(request);value=dict(ok=True,result=result)
    except Exception as exc:
        traceback.print_exc();value=dict(ok=False,error=f'{type(exc).__name__}: {str(exc)[:700]}')
    write_json(a.output,value)
    return 0 if value['ok'] else 1
if __name__=='__main__':raise SystemExit(main())
