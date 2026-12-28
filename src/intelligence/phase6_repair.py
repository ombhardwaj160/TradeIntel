"""Audit and independently verify blocked forecasts without changing frozen inputs."""
from datetime import datetime, timezone
from pathlib import Path
import collections
import hashlib
import json
import sqlite3

import numpy as np
import pandas as pd
from src.intelligence.reliability import reconcile_prefix, official_sources, official_match, frozen_input_proof, canonical_candles, POLICY
from src.intelligence.labels import close_times
from src.intelligence.selective.labels import daily_outcomes


def readonly(path):
    c=sqlite3.connect('file:'+Path(path).as_posix()+'?mode=ro',uri=True);c.row_factory=sqlite3.Row;c.execute('PRAGMA query_only=ON');return c


def checksum(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def repair_current_data(runtime,archive,calendar,session,deadline):
    """Authoritative recent volume corrections, plus verified new-session appends."""
    import time
    from src.intelligence.reliability import reconcile_official_volumes,append_official_session
    root=Path(runtime);official,errors=official_sources(root,[str(session)],allow_download=False)
    # Include already archived recent NSE reports without inventing historical availability.
    db=root/'phase4/intake/snapshots.sqlite3'
    if db.exists():
        with readonly(db) as c:records=[json.loads(r[0]) for r in c.execute('SELECT body FROM snapshots')]
        recent=sorted({r['report_date'] for r in records if 'sec_bhavdata_full_' in r.get('source','') and len(r.get('report_date',''))==10 and str(session)>=r['report_date']>=(pd.Timestamp(str(session))-pd.Timedelta(days=30)).strftime('%Y-%m-%d')})
        more,_=official_sources(root,recent,allow_download=False);official.update(more)
    changes=[];failed=[];verified=0
    for ident,version in archive.inventory().items():
        if time.monotonic()>deadline:failed.append(dict(instrument=ident,reason='Resource deadline reached'));break
        if not ident.startswith('NSE:') or ident.split(':',1)[1] not in official.get(str(session),{}).get('frame',pd.DataFrame()).index:continue
        try:
            original,v=archive.load(ident);updated,proof=reconcile_official_volumes(original,ident.split(':',1)[1],official,session)
            last=canonical_candles(updated).session_id.iloc[-1];append=None
            if last!=str(session):updated,append=append_official_session(updated,ident.split(':',1)[1],session,official,calendar)
            match=official_match(updated,ident.split(':',1)[1],[str(session)],official)
            if not match['accepted']:raise ValueError('Current OHLCV remains independently unverified')
            verified+=1
            if proof['volume_changes'] or append:
                record=archive.commit(updated,ident,'1d','NSE_BHAVCOPY_MERGED',official[str(session)]['record']['source'],v['price_basis'],dict(v['metadata'],phase6_official_reconciliation=proof,phase6_official_append=append,parent_source_version=v['id'],adjustment_verified=False))
                assert checksum(v['path'])==v['sha256']
                changes.append(dict(instrument=ident,original_version=v['id'],new_version=record['id'],proof=proof,appended=append))
        except Exception as exc:failed.append(dict(instrument=ident,reason=str(exc)))
    report=dict(created_at=datetime.now(timezone.utc).isoformat(),session=str(session),new_immutable_versions=len(changes),independently_current_verified=verified,unresolved=len(failed),official_errors=errors,changes=changes,unresolved_details=failed,old_files_preserved=True,price_adjustment_inferred=False)
    destination=root/'phase6/reliability';destination.mkdir(parents=True,exist_ok=True);path=destination/('DATA_REPAIR_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'.json');path.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8');return report


def audit(runtime, output, recover=False):
    root=Path(runtime);destination=Path(output);destination.mkdir(parents=True,exist_ok=True)
    archive=readonly(root/'intelligence/research.sqlite3');ledger=readonly(root/'phase4/selective_forward.sqlite3')
    q="SELECT f.* FROM forecasts f LEFT JOIN outcomes o ON o.prediction_id=f.id WHERE f.model_id='shadow_1d_bb50868799ae' AND f.data_asof='2026-11-27 10:30:00+00:00' AND o.prediction_id IS NULL ORDER BY f.instrument"
    forecasts=[dict(r) for r in ledger.execute(q)];versions={r['id']:dict(r) for r in archive.execute("SELECT * FROM versions WHERE timeframe='1d'")};latest={}
    for v in sorted(versions.values(),key=lambda x:(x['observed_at'],x['id'])):latest[v['instrument']]=v
    def load(v):
        if checksum(v['path'])!=v['sha256']:raise ValueError('Immutable source checksum changed')
        return pd.read_parquet(v['path'])
    market=load(latest['NSE:NIFTY50']);times=pd.DatetimeIndex(close_times(market,'1d')).tz_convert('UTC')
    official,official_errors=official_sources(root,['2026-11-27','2026-11-30'],allow_download=False)
    results=[];prepared=[]
    input_file=root/'phase4/snapshots/shadow_1d_bb50868799ae.parquet';input_sha=checksum(input_file);features=pd.read_parquet(input_file).set_index('instrument')
    for i,r in enumerate(forecasts):
        b=json.loads(r['body']);pinned=versions[b['source_version']];current=latest[r['instrument']];old,new=load(pinned),load(current)
        known=[v for v in versions.values() if v['instrument']==r['instrument'] and v['observed_at']<=r['created_at']]
        pin_ok=max(known,key=lambda v:(v['observed_at'],v['id']))['id']==pinned['id']
        saved=features.loc[r['instrument']];input_ok=saved.source_version==pinned['id'] and abs(float(saved.p)-b['p_profit'])<1e-12 and abs(float(saved.expected_net)-b['expected_net_return_pct'])<1e-12
        proof=frozen_input_proof(old,new,r['data_asof'],r['instrument'].split(':',1)[1],times,official,pinned['price_basis'],current['price_basis'])
        proof.update(original_version=pinned['id'],original_sha256=pinned['sha256'],updated_version=current['id'],updated_sha256=current['sha256'],input_snapshot_sha256=input_sha,pinned_version_verified=pin_ok,frozen_feature_row_verified=bool(input_ok))
        proof['accepted'] &= pin_ok and bool(input_ok)
        row=dict(prediction_id=r['id'],instrument=r['instrument'],proof=proof)
        a,z=canonical_candles(old),canonical_candles(new);cut=pd.Timestamp(r['data_asof']).tz_convert('Asia/Kolkata').strftime('%Y-%m-%d');a=a[a.session_id<=cut];z=z[z.session_id<=cut];common=a.index.intersection(z.index)
        difference=~np.isclose(a.loc[common,['open','high','low','close','volume']],z.loc[common,['open','high','low','close','volume']],rtol=1e-10,atol=1e-8).all(axis=1)
        row['candle_changes']=[dict(session=s,original=a.loc[s,['open','high','low','close','volume']].to_dict(),updated=z.loc[s,['open','high','low','close','volume']].to_dict()) for s in common[difference]]
        if proof['accepted']:
            e=daily_outcomes(new,times,1);hit=e[e.origin_time==pd.Timestamp(r['data_asof'])]
            if hit.empty or not bool(hit.iloc[0].label_available):proof.update(accepted=False,reason='Incomplete outcome path')
            else:
                t=hit.iloc[0]
                if pd.Timestamp(t.label_end)>pd.Timestamp.now(tz='UTC') or pd.Timestamp(t.entry_due)!=pd.Timestamp(b['entry_due']):proof.update(accepted=False,reason='Maturity or frozen entry mismatch')
                else:
                    body=dict(status=str(t.outcome),profit=int(t.label_profit),net_return_pct=float(t.net_return_pct),gross_return_pct=float(t.gross_return_pct),charges=float(t.estimated_charges),event_end=str(t.event_end),cost_version=4,corporate_event_attribution=None,reconciliation_policy=POLICY)
                    row['verified_outcome']=body;prepared.append((r['id'],body,current['id'],proof))
        results.append(row)
        if (i+1)%50==0:print('Phase6 blocked-candle audits',i+1,flush=True)
    inserted=0
    if recover:
        from src.intelligence.daily.state import ResearchLock
        with ResearchLock():
            c=sqlite3.connect(root/'phase4/selective_forward.sqlite3',timeout=30)
            try:
                c.execute('CREATE TABLE IF NOT EXISTS verified_reconciliations(id TEXT PRIMARY KEY,prediction_id TEXT NOT NULL,created_at TEXT NOT NULL,body TEXT NOT NULL,sha256 TEXT NOT NULL)')
                for op in ['UPDATE','DELETE']:c.execute(f"CREATE TRIGGER IF NOT EXISTS immutable_verified_reconciliations_{op} BEFORE {op} ON verified_reconciliations BEGIN SELECT RAISE(ABORT,'append-only verification'); END")
                for ident,body,version,proof in prepared:
                    raw=json.dumps(proof,sort_keys=True,allow_nan=False);sha=hashlib.sha256(raw.encode()).hexdigest();body['verification_id']=sha
                    c.execute('INSERT OR IGNORE INTO verified_reconciliations VALUES(?,?,?,?,?)',(sha,ident,datetime.now(timezone.utc).isoformat(),raw,sha))
                    inserted+=c.execute('INSERT OR IGNORE INTO outcomes VALUES(?,?,?,?)',(ident,datetime.now(timezone.utc).isoformat(),json.dumps(body,sort_keys=True),version)).rowcount
                c.commit()
            except BaseException:c.rollback();raise
            finally:c.close()
    report=dict(policy=POLICY,created_at=datetime.now(timezone.utc).isoformat(),audited=len(results),originally_blocked=173,independently_verified=len(prepared),new_outcomes_appended=inserted,remaining=len(results)-len(prepared),categories=dict(collections.Counter(r['proof']['reconciliation']['category'] for r in results)),failure_reasons=dict(collections.Counter(r['proof'].get('reason') for r in results if not r['proof']['accepted'])),official_source_errors=official_errors,rows=results)
    path=destination/('RECOVERY.json' if recover else 'BLOCKED_AUDIT.json');path.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    return report
