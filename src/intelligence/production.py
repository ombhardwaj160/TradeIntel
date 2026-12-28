"""Frozen-method research refits and conditional, non-actionable trade plans."""
from datetime import datetime,time,timezone
from pathlib import Path
import gc,json,hashlib
import numpy as np
import pandas as pd
from src.intelligence.models import SharedModels
from src.intelligence.engine import bounded_fit,write_json
from src.intelligence.validation import chronological_folds
from src.intelligence.quality import reconciliation_status
from src.intelligence.governance import ResearchLedger
from src.intelligence.data import MarketArchive
from src.operations.calendar import NSEMarketCalendar,IST
from src.quant.market import daily_freshness,charges


def entry_session(origin):
    day=pd.Timestamp(origin).tz_convert(IST).date()
    next_day=NSEMarketCalendar.get_next_trading_session(day)
    if NSEMarketCalendar.get_session_type(next_day)!='REGULAR':raise ValueError('Special-session execution needs an explicit calendar adapter')
    return datetime.combine(next_day,time(9,15),IST)


def fit_forward(panel,study_folder,folder,archive=None):
    """Refit a FIXED specification; these dates cannot become new test results."""
    archive=archive or MarketArchive();study_folder=Path(study_folder);folder=Path(folder)
    spec=json.loads((study_folder/'frozen_spec.json').read_text(encoding='utf-8'));h=spec['horizon']
    p=panel[panel.target_before_stop.notna()&panel.net_return_pct.notna()&panel[f'fixed_return_{h}'].notna()].copy()
    p['fixed_return']=p[f'fixed_return_{h}'];p=p.sort_values(['origin_time','instrument']).reset_index(drop=True)
    p['label_end']=pd.concat([pd.to_datetime(p.event_end,utc=True),pd.to_datetime(p[f'fixed_end_{h}'],utc=True)],axis=1).max(axis=1)
    fold=list(chronological_folds(p,folds=1,test_dates=1))[-1]
    model=SharedModels(spec['features'],spec['parameters']).fit(bounded_fit(p.iloc[fold.fit],spec['maximum_training_rows']))
    model.calibrate(p.iloc[fold.weight],p.iloc[fold.calibration],p.iloc[fold.conformal]);state=model.save(folder)
    latest_time=panel.origin_time.max();latest=panel[panel.origin_time==latest_time].copy();pred=model.predict(latest)
    for key in pred:latest[key]=pred[key]
    latest['model_id']=folder.name;latest['horizon']=h
    # Live collection is separate from historical development metrics.
    report=dict(id=folder.name,created_at=datetime.now(timezone.utc).isoformat(),horizon=h,method='Frozen protocol production research refit',data_asof=str(latest_time),
                qualified=False,qualification_failures=['Untouched forward holdout is pending','Historical membership/corporate-action and observed spread qualification incomplete'],
                features=spec['features'],training_stocks=model.training_stocks,refit_uses_previously_observed_dates=True,refit_dates_are_test_results=False,
                study_id=study_folder.name,files=state['files'],calibration=model.calibration_comparison,ensemble=model.weight_report)
    write_json(folder/'report.json',report);latest.to_parquet(folder/'latest_predictions.parquet',index=False)
    ledger=ResearchLedger(archive)
    reconciliation=reconciliation_status(archive);recorded=[];blocked=[]
    for _,r in latest.iterrows():
        check=reconciliation.get(r.instrument,{})
        fresh=daily_freshness(r.timestamp,datetime.now(IST))['fresh']
        if not fresh or check.get('status')!='MATCH' or check.get('source_version')!=r.source_version:
            blocked.append(dict(instrument=r.instrument,reason='Stale, conflicting or independently unverified latest data'));continue
        body=dict(p_target=float(r.p_target),expected_net=float(r.expected_net),expected_close_return=float(r.expected_close_return),low=float(r.low),high=float(r.high),
                  source_version=r.source_version,qualified=False,decision='NO TRADE',baseline_frequency=model.training_frequency,
                  volatility=float(r.vol20)/100,primary_signal=bool(r.primary_signal),ood=bool(r.ood),disagreement=float(r.disagreement))
        body['p_meta']=float(r.p_meta) if np.isfinite(r.p_meta) else None
        try:recorded.append(ledger.record(folder.name,r.instrument,r.origin_time,entry_session(r.origin_time),h,body))
        except ValueError as exc:blocked.append(dict(instrument=r.instrument,reason=str(exc)))
    report['forward_predictions_recorded']=len(recorded);report['recording_blocked']=blocked;write_json(folder/'report.json',report);ledger.register(report,folder)
    return report


def advance_forward(panel,folder,archive=None):
    """Use the SAME frozen model on newly observed closes; never retrain here.

    Native model/report files remain unchanged. Dated snapshots and immutable
    prediction records allow one model version to accumulate a future holdout.
    """
    archive=archive or MarketArchive();folder=Path(folder).resolve();report=json.loads((folder/'report.json').read_text(encoding='utf-8'))
    model=SharedModels.load(folder);h=int(report['horizon']);latest=panel[panel.origin_time==panel.origin_time.max()].copy();prediction=model.predict(latest)
    for key in prediction:latest[key]=prediction[key]
    now=datetime.now(timezone.utc);latest['model_id']=report['id'];latest['horizon']=h;latest['prediction_created_at']=now.isoformat()
    destination=folder/'snapshots';destination.mkdir(exist_ok=True);file=destination/(now.strftime('%Y%m%dT%H%M%S%fZ')+'.parquet');latest.to_parquet(file,index=False)
    metadata=dict(model_id=report['id'],file=str(file.relative_to(folder)),sha256=hashlib.sha256(file.read_bytes()).hexdigest(),created_at=now.isoformat(),data_asof=str(panel.origin_time.max()),retrained=False)
    pointer=folder/'latest_snapshot.tmp';write_json(pointer,metadata);pointer.replace(folder/'latest_snapshot.json')
    ledger=ResearchLedger(archive);checked=reconciliation_status(archive);recorded=0;blocked=[]
    for _,r in latest.iterrows():
        check=checked.get(r.instrument,{})
        if not daily_freshness(r.timestamp,datetime.now(IST))['fresh'] or check.get('status')!='MATCH' or check.get('source_version')!=r.source_version:continue
        body=dict(p_target=float(r.p_target),p_meta=float(r.p_meta) if np.isfinite(r.p_meta) else None,expected_net=float(r.expected_net),low=float(r.low),high=float(r.high),expected_close_return=float(r.expected_close_return),
                  source_version=r.source_version,qualified=False,decision='NO TRADE',baseline_frequency=model.training_frequency,volatility=float(r.vol20)/100,primary_signal=bool(r.primary_signal),ood=bool(r.ood),disagreement=float(r.disagreement))
        try:ledger.record(report['id'],r.instrument,r.origin_time,entry_session(r.origin_time),h,body);recorded+=1
        except ValueError as exc:blocked.append(dict(instrument=r.instrument,reason=str(exc)))
    return dict(model_id=report['id'],retrained=False,data_asof=metadata['data_asof'],recorded_or_existing=recorded,blocked=blocked)


def opportunity(row,archive=None,capital=100000.,risk_pct=1.,now=None):
    """Plan the trained NEXT-OPEN event, not a different chart trigger."""
    archive=archive or MarketArchive();now=now or datetime.now(IST)
    close=float(row['close']);sigma=float(row['vol20'])/100;h=int(row['horizon']);width=max(.002,sigma*np.sqrt(h))
    zone=(close*(1-1.5*max(sigma,.002)),close*(1+1.5*max(sigma,.002)))
    stop=close*(1-width);target=close*(1+2*width);t1=close*(1+width)
    quantity=int(max(0,np.floor(min(capital*.2/close,max(0,capital*risk_pct/100-16)/max(close-stop+close*.007,.01),float(row['average_volume'])*.001))))
    fee=charges(close,target,max(1,quantity),'delivery',now,dp_charge=15.93)['total'] if quantity and row['instrument'].startswith('NSE:') else None
    status=reconciliation_status(archive).get(row['instrument'],{})
    verified=status.get('status')=='MATCH' and status.get('source_version')==row['source_version'] and status.get('session')==pd.Timestamp(row['timestamp']).tz_convert(IST).date().isoformat()
    fresh=daily_freshness(row['timestamp'],now)['fresh'];due=entry_session(row['origin_time'])
    reasons=[]
    if not fresh:reasons.append('Daily price is stale')
    if not verified:reasons.append('Latest close is not independently reconciled to this exact source version')
    if row['ood']:reasons.append('Features differ from the training distribution')
    if row['disagreement']>.1:reasons.append('Tree models disagree')
    if not row['primary_signal']:reasons.append('Primary trend/relative-strength rule has no setup')
    if row['p_target']<.55:reasons.append('Target-before-stop estimate is below the fixed 55% research threshold')
    if row['low']<=0:reasons.append('The uncertainty range includes a net loss')
    if not row.get('direction_available',True):reasons.append('Closing-price estimates are identical across stocks; no stock-specific direction signal is available')
    if due<=now:reasons.append('The intended next-open entry window has expired')
    reasons.append('Model has no qualified untouched-forward trading edge')
    return dict(instrument=row['instrument'],name=row['name'],sector=row['sector'],price=close,price_timestamp=str(row['timestamp']),model_timestamp=row['model_id'],
                quote_status='Reconciled EOD close' if verified and fresh else 'Stale or unverified EOD close',direction=('UP' if row['expected_close_return']>0 else 'DOWN') if row.get('direction_available',True) else 'Unavailable',
                estimate_pct=float(row['expected_close_return']),estimated_change_inr=close*float(row['expected_close_return'])/100,p_target=float(row['p_target']),
                estimated_net_pct=float(row['expected_net']),uncertainty_low_pct=float(row['low']),uncertainty_high_pct=float(row['high']),
                entry_low=zone[0],entry_high=zone[1],stop=stop,target_1=t1,target_2=target,risk_reward=2.,holding_sessions=h,quantity=quantity,estimated_statutory_charges=fee,
                instruction=f'For paper practice: simulate the next NSE session opening between ₹{zone[0]:,.2f} and ₹{zone[1]:,.2f}. Re-anchor stop and targets to the actual fill.',
                cancels=f'Cancel outside the entry zone, on stale/conflicting data, or after {due:%d %b %Y %H:%M IST}. No overnight short selling is enabled.',
                action='NO TRADE',setup='Conditional primary setup' if row['primary_signal'] else 'No setup',qualified=False,reasons_against=reasons,
                reasons_for=[f"Market-relative 20-session return {row['market_relative20']:+.2f}%",f"Sector-peer-relative 20-session return {row['sector_relative20']:+.2f}%",f"Relative volume {row['rvol20']:.2f}×"],
                cost_note='Brokerage/DP are configured assumptions; spread, slippage and impact are additional scenario costs. Quote is an EOD close, not a live bid/ask.')
