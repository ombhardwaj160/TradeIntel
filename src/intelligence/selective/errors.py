"""Post-outcome associations, not causal stories or retroactive model changes."""
from datetime import datetime,timezone
import hashlib,json,sqlite3
import numpy as np
import pandas as pd
from src.intelligence.selective.data import root
from src.intelligence.engine import write_json


def associations(frame):
    f=frame.copy();tags=pd.DataFrame(index=f.index)
    def known(name):return name in f
    tags['market_direction_mismatch']=((f.p_market>=.5)!=(f.label_market_return>0)).where(f.p_market.notna()&f.label_market_return.notna()) if known('p_market') and known('label_market_return') else None
    tags['sector_weakness']=(f.label_sector_return<0).where(f.label_sector_return.notna()) if known('label_sector_return') else None
    tags['stock_specific_weakness']=((f.label_open_return-f.label_market_return)<0).where(f.label_open_return.notna()&f.label_market_return.notna()) if known('label_open_return') and known('label_market_return') else None
    tags['false_breakout']=(f.breakout20>0)&f.outcome.eq('STOP') if known('breakout20') else None
    tags['unexpected_volatility']=(f.realized_vol>1.5*f.volatility).where(f.realized_vol.notna()&f.volatility.notna()) if known('realized_vol') else None
    tags['entry_timing_association']=(f.label_close_return>0)&(f.label_open_return<=0) if known('label_close_return') else None
    tags['corporate_event_association']=None
    tags['uncertainty']=f.ood|((f.positive_set)&f.negative_set) if known('positive_set') else f.get('ood',pd.Series(None,index=f.index))
    tags['ensemble_disagreement']=f.disagreement>.1 if known('disagreement') else None
    tags['incomplete_outcome']=~f.label_available
    tags['charges_flip']=(f.gross_return_pct>0)&(f.net_return_pct<=0)&f.label_available
    return tags


def historical_summary(frame,model_id,write_cases=True):
    tags=associations(frame);known=frame.label_profit.notna()&frame.p.notna();failed=known&((frame.p>=.5)!=(frame.label_profit>0));rows=[]
    for name in tags:
        observed=tags[name].notna()&known;positive=observed&tags[name].fillna(False).astype(bool)
        rows.append(dict(association=name,known=int(observed.sum()),unknown=int((~tags[name].notna()).sum()),tagged=int(positive.sum()),failures_with_tag=int((failed&positive).sum()),error_rate_when_tagged=float(failed[positive].mean()) if positive.any() else None,error_rate_without_tag=float(failed[observed&~positive].mean()) if (observed&~positive).any() else None))
    if write_cases:
        path=root()/'errors';path.mkdir(exist_ok=True);cases=frame[['instrument','origin_time','p','label_profit','label_available','source_version']].copy();cases['prediction_error']=failed;cases=pd.concat([cases,tags],axis=1);cases.to_parquet(path/(model_id+'.parquet'),index=False)
    return dict(model_id=model_id,scope='Historical out-of-sample research rows only; not genuine forward outcomes',observed=int(known.sum()),missing=int((~known).sum()),errors=int(failed.sum()),associations=rows,note='Tags describe associations or arithmetic cost flips, not proven causes. Corporate-event attribution stays unknown without timestamped evidence. No recorded prediction/outcome is modified.')


def analyse_matured(archive,deadline=None):
    import time
    from src.intelligence.governance import ResearchLedger
    ledger=ResearchLedger(archive);completed=0;pending=0;failures=0;database=root()/'error_analyses.sqlite3'
    with sqlite3.connect(database) as c:
        c.execute('CREATE TABLE IF NOT EXISTS analyses(prediction_id TEXT NOT NULL,analysis_version TEXT NOT NULL,created_at TEXT NOT NULL,prediction_hash TEXT NOT NULL,body TEXT NOT NULL,PRIMARY KEY(prediction_id,analysis_version))')
        for op in ('UPDATE','DELETE'):c.execute(f"CREATE TRIGGER IF NOT EXISTS immutable_analyses_{op} BEFORE {op} ON analyses BEGIN SELECT RAISE(ABORT,'immutable prediction error analysis'); END")
        for r in ledger.predictions():
            if deadline is not None and time.monotonic()>=deadline:return dict(analysed=completed,pending=pending,errors=failures,deferred=True)
            if r['outcome'] is None:pending+=1;continue
            outcome=r['outcome'];actual=outcome.get('target_before_stop');probability=r['body']['p_target'];error=None if actual is None else bool((probability>=.5)!=bool(actual));failures+=bool(error)
            body=dict(error=error,outcome_status=outcome['status'],market_direction=None,sector_weakness=None,stock_specific_weakness=None,false_breakout=None,unexpected_volatility=None,poor_entry_timing=None,corporate_events=None,model_uncertainty=dict(ood=r['body'].get('ood'),disagreement=r['body'].get('disagreement')),data_quality='See immutable source version '+str(r['body'].get('source_version')),transaction_costs=dict(recorded_net_return_pct=outcome.get('net_return_pct'),cost_version='Original forecast label policy, unchanged'),reason='Unsupported attribution remains unknown; new explanations can be appended under a separately versioned analysis')
            old=c.execute('SELECT prediction_hash FROM analyses WHERE prediction_id=? AND analysis_version=?',(r['id'],'v4_associations')).fetchone()
            if old and old[0]!=r['sha256']:raise ValueError('Recorded prediction changed; refusing analysis')
            c.execute('INSERT OR IGNORE INTO analyses VALUES(?,?,?,?,?)',(r['id'],'v4_associations',datetime.now(timezone.utc).isoformat(),r['sha256'],json.dumps(body,sort_keys=True)));completed+=1
    result=dict(analysed=completed,pending=pending,errors=failures,independent_matured_sessions=ledger.scorecard()['independent_sessions'],historical_results_substituted=False,original_records_modified=False);write_json(root()/'reports/MATURED_ERROR_ANALYSIS.json',result);return result
