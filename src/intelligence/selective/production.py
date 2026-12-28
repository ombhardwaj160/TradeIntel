"""Fixed-recipe shadow refits and immutable abstention forecasts, never promotion."""
from datetime import datetime,timezone
from pathlib import Path
import gc,hashlib,json,sqlite3,uuid
import numpy as np
import pandas as pd
from src.intelligence.selective.data import root,read_panel
from src.intelligence.selective.models import ProbabilityModel,AdaptiveMixture,FAMILIES
from src.intelligence.selective.features import target
from src.intelligence.engine import bounded_fit,write_json
from src.intelligence.selective.costs import CashPolicy,quantity_arrays,cash_fees


def _parts(frame):
    dates=pd.DatetimeIndex(sorted(frame.origin_time.unique()));end=len(dates)-1;windows=[]
    # Three independent training-only windows. Sixty-session purge plus
    # sixty-session embargo. No threshold selection on any old-final date.
    for _ in range(3):
        end-=120;start=end-100;windows.append((start,end));end=start
    windows=windows[::-1];fit_end=windows[0][0]-120
    if fit_end<200:raise ValueError('Insufficient dated data for a safe shadow refit')
    fit=frame[(frame.origin_time<dates[fit_end])&(frame.label_end<dates[windows[0][0]-60])]
    stages=[]
    for j,(a,b) in enumerate(windows):
        nxt=windows[j+1][0] if j<2 else len(dates)-1
        stages.append(frame[(frame.origin_time>=dates[a])&(frame.origin_time<dates[b])&(frame.label_end<dates[nxt-60])])
    return fit,*stages


def record_snapshot(frame,report):
    folder=root();now=report['created_at'];database=folder/'selective_forward.sqlite3'
    stamp=pd.Timestamp(now)
    if stamp.tzinfo is None or any(pd.Timestamp(r.origin_time)>stamp or pd.isna(r.entry_due) or pd.Timestamp(r.entry_due)<=stamp for _,r in frame.iterrows()):raise ValueError('Forward forecasts must use past data and precede actual future entry')
    if not frame[['p','expected_net','net_low','net_high']].apply(np.isfinite).all().all() or not frame.p.between(0,1).all():raise ValueError('Finite fitted probabilities and estimates are required')
    with sqlite3.connect(database) as c:
        c.execute('CREATE TABLE IF NOT EXISTS forecasts(id TEXT PRIMARY KEY,model_id TEXT NOT NULL,instrument TEXT NOT NULL,data_asof TEXT NOT NULL,created_at TEXT NOT NULL,horizon INTEGER NOT NULL,body TEXT NOT NULL,sha256 TEXT NOT NULL,UNIQUE(model_id,instrument,data_asof))')
        c.execute('CREATE TABLE IF NOT EXISTS outcomes(prediction_id TEXT PRIMARY KEY,observed_at TEXT NOT NULL,body TEXT NOT NULL,source_version TEXT NOT NULL)')
        for table in ('forecasts','outcomes'):
            for op in ('UPDATE','DELETE'):c.execute(f"CREATE TRIGGER IF NOT EXISTS immutable_{table}_{op} BEFORE {op} ON {table} BEGIN SELECT RAISE(ABORT,'immutable selective forward record'); END")
        for _,row in frame.iterrows():
            body=dict(target='After-cost next-open stop-or-time profit, long cash only',p_profit=float(row.p),expected_net_return_pct=float(row.expected_net),net_low=float(row.net_low),net_high=float(row.net_high),source_version=str(row.source_version),decision='NO TRADE',qualified=False,threshold=report['frozen_threshold'],source_data_asof=str(row.origin_time),entry_due=str(row.entry_due),model_integrity=report['model_integrity'],cost_version=4)
            payload=json.dumps(body,sort_keys=True,allow_nan=False);ident=hashlib.sha256((report['id']+str(row.instrument)+str(row.origin_time)).encode()).hexdigest();digest=hashlib.sha256((ident+now+payload).encode()).hexdigest()
            if report.get('input_snapshot_path'):
                body.update(input_snapshot_path=report['input_snapshot_path'],input_snapshot_sha256=report['input_snapshot_sha256'])
                if report.get('feature_provenance'):
                    body['feature_provenance']=report['feature_provenance']
                payload=json.dumps(body,sort_keys=True,allow_nan=False);digest=hashlib.sha256((ident+now+payload).encode()).hexdigest()
            c.execute('INSERT OR IGNORE INTO forecasts VALUES(?,?,?,?,?,?,?,?)',(ident,report['id'],str(row.instrument),str(row.origin_time),now,report['horizon'],payload,digest))
    return len(frame)


def refresh(horizon):
    if horizon not in (1,3,5,10,20,60):raise ValueError('Unsupported selective horizon')
    folder=root();study=folder/'studies/phase4_v1'/f'{horizon}d';evidence=json.loads((study/'report.json').read_text());parameters=json.loads((folder/'phase4_policy.json').read_text())['parameters'];names=json.loads((study/'feature_spec.json').read_text())['names']
    # A frozen recipe is refit for shadow inference, not reselected. Previous
    # final dates may be used as training data, never as new validation claims.
    frame=read_panel(horizon,cutoff=None);fit,weight,cal,con=_parts(frame);fit=bounded_fit(fit,100000);latest=frame[frame.origin_time==frame.origin_time.max()].copy();models=[]
    ident=f'shadow_{horizon}d_'+uuid.uuid4().hex[:12];destination=folder/'shadow_models'/ident;destination.mkdir(parents=True)
    write_json(destination/'refit_spec.json',dict(fit_rows=len(fit),fit_last_origin=str(fit.origin_time.max()),calibration_last_origin=str(cal.origin_time.max()),conformal_last_origin=str(con.origin_time.max())))
    for family in FAMILIES:
        if (folder/'worker_stop.flag').exists():raise InterruptedError('Stopped at safe model boundary')
        print('Shadow',horizon,family,flush=True);model=ProbabilityModel(family,parameters,names,horizon).fit(fit,target(fit,'profit'),fit_net=family=='lightgbm');model.calibrate(cal,target(cal,'profit'),con,target(con,'profit'));models.append(model)
    mixture=AdaptiveMixture(models).fit_weights(weight,target(weight,'profit')).calibrate(cal,target(cal,'profit'),con,target(con,'profit'));prediction=mixture.predict(latest)
    for name in prediction:latest[name]=prediction[name].to_numpy()
    threshold=evidence['folds'][-1]['threshold_selection']['selected']
    latest['research_candidate']=False if threshold is None else (latest.p>=threshold)&~latest.ood&(latest.expected_net>0)
    latest['decision']='NO TRADE';latest['horizon']=horizon;latest['model_id']=ident
    from src.operations.calendar import NSEMarketCalendar,IST
    for index in latest.index[latest.planned_exit.isna()]:
        day=pd.Timestamp(latest.at[index,'entry_due']).tz_convert(IST).date()
        for _ in range(horizon-1):day=NSEMarketCalendar.get_next_trading_session(day)
        latest.at[index,'planned_exit']=pd.Timestamp(day,tz=IST)+pd.Timedelta(hours=16)
    mixture.save(destination/'mixture');again=AdaptiveMixture.load(destination/'mixture').predict(latest.iloc[:30]);error=float(abs(again.p.to_numpy()-latest.p.iloc[:30].to_numpy()).max())
    if error>1e-9:raise ValueError('Shadow native round trip failed')
    snapshot=folder/'snapshots';snapshot.mkdir(exist_ok=True);latest.to_parquet(snapshot/(ident+'.parquet'),index=False)
    report=dict(id=ident,horizon=horizon,created_at=datetime.now(timezone.utc).isoformat(),data_asof=str(latest.origin_time.max()),rows=len(latest),frozen_threshold=threshold,threshold_source='Final pre-2023 development threshold partition; never reselected during this refit',model_integrity=hashlib.sha256((destination/'mixture/mixture_integrity.json').read_bytes()).hexdigest(),folder=str(destination),fit_rows=len(fit),fit_last_origin=str(fit.origin_time.max()),calibration_last_origin=str(cal.origin_time.max()),conformal_last_origin=str(con.origin_time.max()),roundtrip_max_error=error,qualified=False,refit_is_not_new_test=True,genuine_forward_matured=0,execution_enabled=False,recipe='Fixed four-family profit classifier with separate Platt/CQR stages; net-return head remains one LightGBM, not independent votes')
    record_snapshot(latest,report);write_json(snapshot/(ident+'.json'),report);write_json(snapshot/f'latest_{horizon}d.json',report)
    del frame,fit,weight,cal,con,latest,models,mixture;gc.collect()
    return report


def recover_completed_snapshot(horizon):
    """Resume publication after an I/O failure without fitting or selecting again."""
    folder=root();snapshot=folder/'snapshots'
    for path in sorted(snapshot.glob(f'shadow_{horizon}d_*.parquet')):
        if path.with_suffix('.json').exists():continue
        ident=path.stem;destination=folder/'shadow_models'/ident;model=AdaptiveMixture.load(destination/'mixture');f=pd.read_parquet(path);reloaded=model.predict(f.iloc[:30]);error=float(abs(reloaded.p.to_numpy()-f.p.iloc[:30].to_numpy()).max())
        if error>1e-9:raise ValueError('Recovered native output differs')
        study=json.loads((folder/'studies/phase4_v1'/f'{horizon}d/report.json').read_text());spec=destination/'refit_spec.json';metadata=json.loads(spec.read_text()) if spec.exists() else dict(fit_rows=model.models[0].fit_rows,training_window_metadata='Initial publication failed after successful fitting; window boundaries follow _parts fixed recipe, individual timestamps were not saved')
        report=dict(id=ident,horizon=horizon,created_at=datetime.now(timezone.utc).isoformat(),data_asof=str(f.origin_time.max()),rows=len(f),frozen_threshold=study['folds'][-1]['threshold_selection']['selected'],model_integrity=hashlib.sha256((destination/'mixture/mixture_integrity.json').read_bytes()).hexdigest(),folder=str(destination),roundtrip_max_error=error,qualified=False,refit_is_not_new_test=True,genuine_forward_matured=0,execution_enabled=False,recovered_completed_native=True,**metadata)
        record_snapshot(f,report);write_json(path.with_suffix('.json'),report);write_json(snapshot/f'latest_{horizon}d.json',report);return report
    return None


def latest(horizon):
    from src.intelligence.daily.state import home
    daily=home()/f'latest_{int(horizon)}d.json'
    if daily.exists():
        report=json.loads(daily.read_text());path=Path(report['snapshot_path']).resolve()
        if not path.is_relative_to((home()/'forecasts').resolve()):raise ValueError('Invalid daily forecast path')
        return pd.read_parquet(path),report
    folder=root()/'snapshots';path=folder/f'latest_{int(horizon)}d.json'
    if not path.exists():return pd.DataFrame(),None
    report=json.loads(path.read_text());return pd.read_parquet(folder/(report['id']+'.parquet')),report


def plan(row,capital):
    price=float(row.close);sigma=float(row.volatility);adv=float(row.average_volume);h=int(row.horizon);width=max(.002,sigma*np.sqrt(h));stop=price*(1-width)
    due=pd.Timestamp(row.entry_due);planned=pd.Timestamp(row.planned_exit)
    if pd.isna(due) or pd.isna(planned):return dict(available=False,decision='NO TRADE',reason='No verified expected session schedule')
    policy=CashPolicy(capital=float(capital));qty=int(quantity_arrays([price],[stop],[sigma],[adv],[due],[planned],policy)[0]);fee=cash_fees(price,price,qty,due,planned,sigma,adv,policy) if qty else None
    return dict(available=True,decision='NO TRADE',quantity=qty,reference_price=price,reference_stop=stop,illustrative_target_2r=price+2*(price-stop),reference_roundtrip_cost=fee['charges'] if fee else None,product=fee['product'] if fee else None,capital=capital,reason='No model has passed independent forward and data qualification' if qty else 'Whole shares, stop risk and charges do not fit the capital/risk limits',instruction=f'Wait. This setup is not qualified for investing. A paper reference at ₹{price:,.2f} must be refreshed against an actual quote.',note='Reference levels use the observed last close. The next open and fill are unknown. Primary profit model exits on stop or horizon; the 2R level is illustrative, not its predicted exit.')
