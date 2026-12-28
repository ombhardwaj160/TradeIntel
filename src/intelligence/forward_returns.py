"""Additional immutable closing-return outcomes; never edits barrier outcomes."""
from datetime import datetime,timezone
import json
import numpy as np
import pandas as pd
from src.intelligence.governance import ResearchLedger
from src.intelligence.labels import close_times
from src.quant.core import canonical


def resolve(archive,deadline=None):
    import time
    ledger=ResearchLedger(archive)
    with archive.connect() as c:
        c.execute('CREATE TABLE IF NOT EXISTS research_close_outcomes(prediction_id TEXT PRIMARY KEY,observed_at TEXT NOT NULL,source_version TEXT NOT NULL,body TEXT NOT NULL)')
        for op in ('UPDATE','DELETE'):c.execute(f"CREATE TRIGGER IF NOT EXISTS immutable_research_close_{op} BEFORE {op} ON research_close_outcomes BEGIN SELECT RAISE(ABORT,'immutable closing outcomes'); END")
        done={r[0] for r in c.execute('SELECT prediction_id FROM research_close_outcomes')}
    market,_=archive.load('NSE:NIFTY50');mt=pd.DatetimeIndex(close_times(market,'1d')).tz_convert('UTC');pos={t:i for i,t in enumerate(mt)};resolved=0;blocked=0
    for record in ledger.predictions():
        if deadline is not None and time.monotonic()>=deadline:return dict(resolved=resolved,blocked=blocked,deferred=True)
        if record['id'] in done:continue
        d,v=archive.load(record['instrument'])
        if d.empty or pd.Timestamp(v['observed_at'])<=pd.Timestamp(record['created_at']):continue
        ts=pd.DatetimeIndex(close_times(d,'1d')).tz_convert('UTC');origin=pd.Timestamp(record['data_asof']);indices=np.flatnonzero(ts==origin)
        if not len(indices):blocked+=1;continue
        start=int(indices[0]);end=start+record['horizon']
        if end>=len(d) or ts[end]>pd.Timestamp.now(tz='UTC'):continue
        if origin not in pos or ts[end] not in pos or pos[ts[end]]-pos[origin]!=record['horizon']:blocked+=1;continue
        old,version=archive.load(record['instrument'],known_at=record['created_at'])
        if old.empty:blocked+=1;continue
        oldts=pd.DatetimeIndex(close_times(old,'1d')).tz_convert('UTC');match=np.flatnonzero(oldts==origin)
        if not len(match) or abs(float(old.iloc[int(match[0])].close)/float(d.iloc[start].close)-1)>.0001:blocked+=1;continue
        actual=float(100*(d.iloc[end].close/d.iloc[start].close-1));body=dict(close_return_pct=actual,up=actual>0,end=ts[end].isoformat(),note='Observed closing-return outcome, separate from conditional barrier result')
        with archive.connect() as c:c.execute('INSERT OR IGNORE INTO research_close_outcomes VALUES(?,?,?,?)',(record['id'],datetime.now(timezone.utc).isoformat(),v['id'],canonical(body)))
        resolved+=1
    return dict(resolved=resolved,blocked=blocked)


def scorecard(archive):
    with archive.connect() as c:
        exists=c.execute("SELECT 1 FROM sqlite_master WHERE name='research_close_outcomes'").fetchone()
        if not exists:return dict(outcomes=0,independent_sessions=0,direction_accuracy=None)
        rows=c.execute('SELECT p.model_id,p.data_asof,p.body AS prediction,o.body AS outcome FROM research_predictions p JOIN research_close_outcomes o ON o.prediction_id=p.id').fetchall()
    models={}
    for r in rows:
        p=json.loads(r['prediction']);o=json.loads(r['outcome']);m=models.setdefault(r['model_id'],[])
        if 'expected_close_return' in p:m.append((r['data_asof'],p,o))
    report={}
    for model,values in models.items():
        report[model]=dict(outcomes=len(values),independent_sessions=len({v[0] for v in values}),direction_accuracy=float(np.mean([(v[1]['expected_close_return']>0)==v[2]['up'] for v in values])),mae_pct=float(np.mean([abs(v[1]['expected_close_return']-v[2]['close_return_pct']) for v in values])))
    return dict(outcomes=len(rows),independent_sessions=len({r['data_asof'] for r in rows}),models=report)
