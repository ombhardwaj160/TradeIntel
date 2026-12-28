"""Separate immutable profit-target ledger; legacy target semantics stay intact."""
from collections import Counter, defaultdict
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json,sqlite3
import pandas as pd
import numpy as np
from src.intelligence.selective.data import root


def scorecard():
    path=root()/'selective_forward.sqlite3'
    if not path.exists():return dict(predictions=0,matured=0,independent_sessions=0,brier=None)
    with sqlite3.connect(path) as c:
        c.row_factory=sqlite3.Row
        rows=[dict(r) for r in c.execute('SELECT f.*,o.body AS outcome FROM forecasts f LEFT JOIN outcomes o ON o.prediction_id=f.id')]
    matured=[r for r in rows if r['outcome']]
    return dict(predictions=len(rows),matured=len(matured),independent_sessions=len({r['data_asof'] for r in matured}),brier=float(np.mean([(json.loads(r['body'])['p_profit']-json.loads(r['outcome'])['profit'])**2 for r in matured])) if matured else None,qualified=False,note='Separate v4 long-cash after-cost profit outcome; cancelled/zero-size attempts have zero policy payoff. Rows are not independent trading sessions.')


def conflict_reason(proof, origin):
    prefix = proof.get('reconciliation', {})
    reason = proof['reason']
    if reason == 'Original input prefix changed':
        columns = {name for name, count in prefix.get('changed_columns', {}).items() if count}
        category = prefix.get('category', 'unclassified')
        return 'Original input prefix: ' + ('volume revised' if category == 'changed_ohlcv' and columns == {'volume'} else category)
    errors = proof.get('official', {}).get('errors', [])
    if errors:
        if any(not x.get('columns') for x in errors):
            return 'Missing independently matched OHLCV'
        dates = 'origin' if all(x['session'] == origin for x in errors) else 'execution window'
        columns = {col for item in errors for col in item['columns']}
        return f"Official {dates} {'volume' if columns == {'volume'} else 'price/OHLCV'} disagreement"
    return reason


def resolution_rows(connection, newest, priority_offset, backlog_offset, priority_only):
    query = '''SELECT f.rowid resume_id,f.* FROM forecasts f LEFT JOIN outcomes o ON o.prediction_id=f.id
               WHERE o.prediction_id IS NULL AND '''
    priority = connection.execute(query + '''f.horizon=1 AND substr(f.data_asof,1,10)=?
                                  ORDER BY (f.rowid<=?),f.rowid''', (newest, priority_offset)).fetchall()
    backlog = [] if priority_only else connection.execute(query + '''NOT (f.horizon=1 AND substr(f.data_asof,1,10)=?)
                                       ORDER BY (f.rowid<=?),f.rowid''', (newest, backlog_offset)).fetchall()
    return priority, backlog


def latest_mature_origin(times, now):
    local = times.tz_convert('Asia/Kolkata')
    mature = local[local.normalize()+pd.Timedelta(days=1,hours=8)<=now]
    return mature[-2].strftime('%Y-%m-%d') if len(mature)>1 else ''


def resolve(archive,deadline=None,*,priority_only=False):
    import time
    from src.intelligence.daily.state import atomic_json
    from src.intelligence.labels import close_times
    from src.intelligence.selective.labels import daily_outcomes
    path=root()/'selective_forward.sqlite3'
    if not path.exists():return dict(resolved=0,pending=0,data_conflicts=0)
    from src.intelligence.reliability import frozen_input_proof,official_sources,POLICY
    market,_=archive.load('NSE:NIFTY50');times=pd.DatetimeIndex(close_times(market,'1d')).tz_convert('UTC');resolved=0;pending=0;conflicts=0;official_cache={};attempted=set();verification_pending=0
    cursor=path.parent/'daily_resolution_cursor.json'
    state=json.loads(cursor.read_text(encoding='utf-8')) if cursor.is_file() else {}
    now = pd.Timestamp.now(tz='UTC')
    newest = latest_mature_origin(times,now)
    offsets=[state.get('priority_rowid',0) if state.get('priority_origin')==newest else 0,state.get('rowid',0)]
    processed=[0,0]
    by_cohort=defaultdict(Counter)
    reasons=Counter()
    with sqlite3.connect(path) as c:
        c.row_factory=sqlite3.Row
        c.execute('CREATE TABLE IF NOT EXISTS verified_reconciliations(id TEXT PRIMARY KEY,prediction_id TEXT NOT NULL,created_at TEXT NOT NULL,body TEXT NOT NULL,sha256 TEXT NOT NULL)')
        for op in ('UPDATE','DELETE'):c.execute(f"CREATE TRIGGER IF NOT EXISTS immutable_verified_reconciliations_{op} BEFORE {op} ON verified_reconciliations BEGIN SELECT RAISE(ABORT,'append-only verification'); END")
        priority,backlog=resolution_rows(c,newest,*offsets,priority_only)
        for lane,r in [(0,r) for r in priority]+[(1,r) for r in backlog]:
            if deadline is not None and time.monotonic()>=deadline:break
            offsets[lane]=r['resume_id']
            processed[lane]+=1
            cohort=by_cohort[f"{r['data_asof'][:10]}|{r['horizon']}"]
            stamp=pd.Timestamp(r['data_asof']);future=times[times>stamp]
            if len(future)<r['horizon']:pending+=1;cohort['awaiting_sessions']+=1;continue
            maturity=future[r['horizon']-1].tz_convert('Asia/Kolkata').normalize()+pd.Timedelta(days=1,hours=8)
            if maturity>now:pending+=1;cohort['awaiting_maturity']+=1;continue
            checksum=hashlib.sha256((r['id']+r['created_at']+r['body']).encode()).hexdigest()
            if checksum!=r['sha256']:
                why='Frozen prediction checksum mismatch';conflicts+=1;reasons[why]+=1;cohort[why]+=1;continue
            body=json.loads(r['body'])
            try:
                frame,version=archive.load(r['instrument'])
                past,pinned=archive.load(r['instrument'],known_at=r['created_at'])
            except (OSError,ValueError):
                why='Source file unavailable or failed integrity check';conflicts+=1;reasons[why]+=1;cohort[why]+=1;continue
            if not version or not pinned or pinned['id']!=body['source_version']:
                why='Pinned or current source version unavailable';conflicts+=1;reasons[why]+=1;cohort[why]+=1;continue
            sessions=[stamp.tz_convert('Asia/Kolkata').strftime('%Y-%m-%d')]+[t.tz_convert('Asia/Kolkata').strftime('%Y-%m-%d') for t in future[:r['horizon']]]
            missing=set(sessions)-set(official_cache)-attempted
            if missing:
                available,_=official_sources(path.parent.parent,sorted(missing),allow_download=False);official_cache.update(available);attempted.update(missing)
            if any(s not in official_cache for s in sessions):pending+=1;verification_pending+=1;cohort['missing_official_session']+=1;continue
            proof=frozen_input_proof(past,frame,stamp,r['instrument'].split(':',1)[1],times,official_cache,pinned['price_basis'],version['price_basis'],r['horizon'])
            if not proof['accepted']:
                why=conflict_reason(proof,sessions[0]);conflicts+=1;reasons[why]+=1;cohort[why]+=1;continue
            proof.update(original_version=pinned['id'],original_sha256=pinned['sha256'],updated_version=version['id'],updated_sha256=version['sha256'],prediction_sha256=r['sha256'])
            event=daily_outcomes(frame,times,r['horizon']);match=event[event.origin_time==stamp]
            if match.empty or not bool(match.iloc[0].label_available):pending+=1;cohort['execution_path_unavailable']+=1;continue
            e=match.iloc[0]
            if pd.Timestamp(e.entry_due)!=pd.Timestamp(body['entry_due']) or pd.Timestamp(e.label_end)>now:
                pending+=1;cohort['execution_clock_mismatch']+=1;continue
            outcome=dict(status=str(e.outcome),profit=int(e.label_profit),net_return_pct=float(e.net_return_pct),gross_return_pct=float(e.gross_return_pct),charges=float(e.estimated_charges),event_end=str(e.event_end),cost_version=4,corporate_event_attribution=None)
            raw=json.dumps(proof,sort_keys=True,allow_nan=False);verification=hashlib.sha256(raw.encode()).hexdigest();outcome.update(reconciliation_policy=POLICY,verification_id=verification)
            c.execute('INSERT OR IGNORE INTO verified_reconciliations VALUES(?,?,?,?,?)',(verification,r['id'],datetime.now(timezone.utc).isoformat(),raw,verification))
            c.execute('INSERT INTO outcomes VALUES(?,?,?,?)',(r['id'],datetime.now(timezone.utc).isoformat(),json.dumps(outcome,sort_keys=True),version['id']));resolved+=1;cohort['resolved']+=1
            if resolved%25==0:c.commit()
    remaining=[len(priority)-processed[0],len(backlog)-processed[1]]
    atomic_json(cursor,dict(rowid=state.get('rowid',0) if priority_only else offsets[1] if remaining[1] else 0,
                deferred=state.get('deferred',0) if priority_only else sum(remaining),priority_origin=newest,
                priority_rowid=offsets[0] if remaining[0] else 0))
    return dict(resolved=resolved,pending=pending,data_conflicts=conflicts,independent_verification_pending=verification_pending,
                deferred=sum(remaining),priority_origin=newest,priority_checked=processed[0],priority_deferred=remaining[0],
                conflict_reasons=dict(reasons),cohorts={k:dict(v) for k,v in by_cohort.items()})
