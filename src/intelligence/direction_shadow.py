"""Immutable, pre-entry paired direction shadows. No order methods exist here."""
from datetime import datetime,timezone
from decimal import Decimal
from pathlib import Path
import hashlib,json,sqlite3,time
import numpy as np
import pandas as pd
from src.intelligence.reliability import require_market_context,official_sources,official_match,frozen_input_proof,canonical_candles,official_index_source
from src.intelligence.labels import close_times
from src.intelligence.direction_metrics import probability_report


def encode(value):return json.dumps(value,sort_keys=True,allow_nan=False,default=str)
def digest(value):return hashlib.sha256(encode(value).encode()).hexdigest()


class ShadowLedger:
    def __init__(self,path):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.connect() as c:
            c.executescript('CREATE TABLE IF NOT EXISTS predictions(id TEXT PRIMARY KEY,model_id TEXT NOT NULL,target TEXT NOT NULL,instrument TEXT NOT NULL,data_asof TEXT NOT NULL,entry_due TEXT NOT NULL,created_at TEXT NOT NULL,source_version TEXT NOT NULL,input_sha256 TEXT NOT NULL,body TEXT NOT NULL,sha256 TEXT NOT NULL,UNIQUE(model_id,target,instrument,data_asof));CREATE TABLE IF NOT EXISTS outcomes(prediction_id TEXT PRIMARY KEY,observed_at TEXT NOT NULL,source_version TEXT NOT NULL,body TEXT NOT NULL,sha256 TEXT NOT NULL);CREATE TABLE IF NOT EXISTS batches(id TEXT PRIMARY KEY,created_at TEXT NOT NULL,body TEXT NOT NULL,sha256 TEXT NOT NULL);')
            c.execute('CREATE TABLE IF NOT EXISTS prediction_flags(id TEXT PRIMARY KEY,prediction_id TEXT NOT NULL,created_at TEXT NOT NULL,body TEXT NOT NULL,sha256 TEXT NOT NULL)')
            for table in ['predictions','outcomes','batches','prediction_flags']:
                for operation in ['UPDATE','DELETE']:c.execute(f"CREATE TRIGGER IF NOT EXISTS immutable_{table}_{operation} BEFORE {operation} ON {table} BEGIN SELECT RAISE(ABORT,'immutable direction shadow'); END")
    def connect(self):
        c=sqlite3.connect(self.path,timeout=30);c.row_factory=sqlite3.Row;return c
    def existing(self,model,target,origin):
        with self.connect() as c:return c.execute('SELECT count(*) FROM predictions WHERE model_id=? AND target=? AND data_asof=?',(model,target,str(origin))).fetchone()[0]
    def existing_symbols(self,model,target,origin):
        with self.connect() as c:return {r[0] for r in c.execute('SELECT instrument FROM predictions WHERE model_id=? AND target=? AND data_asof=?',(model,target,str(origin)))}
    def input_seen(self,input_sha):
        with self.connect() as c:return any(json.loads(r[0]).get('input_sha256')==input_sha for r in c.execute('SELECT body FROM batches'))
    def record(self,records,batch,now=None):
        now=pd.Timestamp(now or datetime.now(timezone.utc))
        if now.tzinfo is None:raise ValueError('Timezone-aware creation time required')
        for r in records:
            if not now<pd.Timestamp(r['entry_due'])-pd.Timedelta(minutes=15):raise ValueError('Entry cutoff reached: late/backdated shadow forbidden')
            if pd.Timestamp(r['data_asof'])>now:raise ValueError('Future input timestamp forbidden')
        added=0
        with self.connect() as c:
            c.execute('INSERT OR IGNORE INTO batches VALUES(?,?,?,?)',(digest(batch),now.isoformat(),encode(batch),digest(batch)))
            for r in records:
                body=encode(r['body']);ident=digest({k:r[k] for k in ['model_id','target','instrument','data_asof']})
                added+=c.execute('INSERT OR IGNORE INTO predictions VALUES(?,?,?,?,?,?,?,?,?,?,?)',(ident,r['model_id'],r['target'],r['instrument'],r['data_asof'],r['entry_due'],now.isoformat(),r['source_version'],r['input_sha256'],body,hashlib.sha256(body.encode()).hexdigest())).rowcount
        return added
    def flag_undefined_references(self,now=None):
        now=pd.Timestamp(now or datetime.now(timezone.utc));added=0
        with self.connect() as c:
            rows=c.execute("SELECT id,entry_due,body FROM predictions WHERE target='sector_relative_1'").fetchall()
            for r in rows:
                body=json.loads(r['body'])
                if len(body.get('peer_basket',[]))>=4 or now>=pd.Timestamp(r['entry_due']):continue
                flag=dict(reason='Target sector reference unavailable at creation',target_undefined=True,raw_prediction_preserved=True,not_a_model_error_or_loss=True)
                ident=digest(dict(prediction_id=r['id'],reason=flag['reason']))
                added+=c.execute('INSERT OR IGNORE INTO prediction_flags VALUES(?,?,?,?,?)',(ident,r['id'],now.isoformat(),encode(flag),digest(flag))).rowcount
        return added


def verified_market_reference(runtime,archive,session):
    # A new session must obtain its own official report; old cached index files
    # cannot establish that a freshly ingested daily market reference is valid.
    index=official_index_source(Path(runtime),str(session),allow_download=True)
    market,_=archive.load('NSE:NIFTY50');market_rows=canonical_candles(market)
    if str(session) not in market_rows.index or abs(float(market_rows.loc[str(session),'close'])-index['close'])>.00500001:raise ValueError('Current market reference is not independently NSE matched')
    return index


def publish(runtime,archive,calendar,session,deadline):
    import joblib
    root=Path(runtime);folder=root/'phase6';marker=folder/'LATEST_RESEARCH.json'
    if not marker.exists():return dict(recorded=0,reason='No registered direction artifacts')
    metadata=json.loads(marker.read_text());window=calendar.entry_window(session,datetime.now(__import__('zoneinfo').ZoneInfo('Asia/Kolkata')))
    if not window['can_predict']:return dict(recorded=0,reason='Entry already opened; no historical forecasts fabricated')
    override=folder/'LATEST_INPUTS.json';saved=json.loads((root/'daily/latest_1d.json').read_text())
    if override.exists():
        candidate=json.loads(override.read_text())
        if candidate.get('session')==str(session):saved=candidate
    path=Path(saved['input_snapshot_path'])
    if not any(path.resolve().is_relative_to(base.resolve()) for base in [root/'daily/inputs',folder/'inputs']) or hashlib.sha256(path.read_bytes()).hexdigest()!=saved['input_snapshot_sha256']:raise ValueError('Causal input snapshot integrity check failed')
    f=pd.read_parquet(path);f=f[pd.to_datetime(f.origin_time,utc=True).dt.tz_convert('Asia/Kolkata').dt.date==session].copy()
    if f.empty:return dict(recorded=0,reason='No current-session causal input snapshot')
    require_market_context(f)
    due=str(window['entry_due']);origin=str(f.origin_time.iloc[0]);ledger=ShadowLedger(folder/'shadow.sqlite3');artifacts=metadata['models']
    incumbent_id='frozen_alpha_1d_20261129T040637_29332d'
    requests=[];unsupported=[]
    for target,item in artifacts.items():
        try:
            calendar.following(session,int(target.split('_')[-1]))
            requests.append((metadata['id']+'_'+target,target,item))
        except ValueError as error:
            unsupported.append(dict(target=target,error=str(error),blocked=True))
    if ledger.input_seen(saved['input_snapshot_sha256']) and all(ledger.existing(model,target,origin) for model,target,item in requests) and ledger.existing(incumbent_id,'close_1',origin):return dict(recorded=0,reason='Immutable direction cohort already recorded for this input snapshot',model_errors=unsupported)
    verified_market_reference(root,archive,session)
    from src.intelligence.daily.provenance import feature_provenance
    provenance=feature_provenance(archive,calendar,session,f,known_at=saved['created_at'])
    candidates=len(f);official,errors=official_sources(root,[str(session)],allow_download=False);qualified=[];quality_failures=[];versions={}
    for r in f.itertuples():
        if time.monotonic()>deadline:raise TimeoutError('Direction data-quality budget exhausted before recording')
        with archive.connect() as c:row=c.execute('SELECT * FROM versions WHERE id=?',(r.source_version,)).fetchone()
        if row is None or row['instrument']!=r.instrument or pd.Timestamp(row['observed_at'])>pd.Timestamp(saved['created_at']):
            quality_failures.append(dict(instrument=r.instrument,reason='Pinned causal source missing or outside snapshot cutoff'));continue
        v=dict(row);source=Path(v['path'])
        if hashlib.sha256(source.read_bytes()).hexdigest()!=v['sha256']:raise ValueError('Pinned direction source checksum mismatch')
        data=pd.read_parquet(source);match=official_match(data,r.instrument.split(':',1)[1],[str(session)],official)
        if not match['accepted']:quality_failures.append(dict(instrument=r.instrument,reason='Current OHLCV not independently NSE matched',evidence=match));continue
        qualified.append(r.instrument);versions[r.instrument]=v
    f=f[f.instrument.isin(qualified)].reset_index(drop=True)
    if f.empty:return dict(recorded=0,reason='No independently verified current stock inputs',official_errors=errors)
    input_sha=hashlib.sha256(path.read_bytes()).hexdigest();cohort=digest(dict(origin=origin,instruments=sorted(f.instrument.tolist()),input_sha256=input_sha));records=[];model_errors=list(unsupported);added=0
    for model_id,target,item in requests:
        if time.monotonic()>=deadline:
            model_errors.append(dict(target=target,error='Direction publication deadline reached; retry can continue'))
            break
        existing_symbols=ledger.existing_symbols(model_id,target,origin)
        if set(f.instrument)<=existing_symbols:continue
        try:
            if hashlib.sha256(Path(item['path']).read_bytes()).hexdigest()!=item['sha256']:raise ValueError('Direction model artifact checksum mismatch')
            artifact=joblib.load(item['path']);h=int(target.split('_')[-1]);planned=calendar.following(session,h);label_end=pd.Timestamp(planned,tz='Asia/Kolkata')+pd.Timedelta(days=1,hours=8)
            if target=='friction_1':
                m=artifact['model'];raw=m['model'].predict_proba(m['processor'].transform(f));allp=m['calibrator'].predict_proba(np.log(np.clip(raw,1e-6,1)));classes=list(m['calibrator'].classes_);p=allp[:,classes.index(1)];raw_class=np.asarray(classes)[allp.argmax(axis=1)];mean=np.full(len(f),np.nan);drift=m['processor'].drift(f);threshold=None
            else:
                model=artifact['model'];p=model.predict(f);raw_class=(p>=.5).astype(int);mean=model.mean(f) if hasattr(model,'mean') else p*artifact['mean_return_if_up']+(1-p)*artifact['mean_return_if_notup'];processor=model.processor if hasattr(model,'processor') else model.parts[0].processor;drift=processor.drift(f);threshold=artifact['thresholds'].get('0.6')
            for i,r in f.iterrows():
                if str(r.instrument) in existing_symbols:continue
                if target=='sector_relative_1' and (str(r.sector)=='Unclassified' or int(f.sector.eq(r.sector).sum())<5):continue
                selected=threshold is not None and max(p[i],1-p[i])>=threshold['probability_confidence'] and drift[i]<=.2
                decision=(('UP' if p[i]>=.5 else 'DOWN') if selected else 'UNCERTAIN') if artifact.get('qualified',False) else 'UNCERTAIN'
                mu=float(mean[i]) if np.isfinite(mean[i]) else None;radius=artifact.get('return_interval_radius')
                body=dict(p_up=float(p[i]),raw_class=int(raw_class[i]),raw_probability_decision='UP' if p[i]>=.5 else 'NOT_UP',decision=decision,expected_target_return_pct=mu,development_interval=[mu-radius,mu+radius] if mu is not None and radius is not None else None,qualified=False,paper_only=True,live_orders=False,cohort_id=cohort,input_snapshot_path=str(path),input_snapshot_sha256=input_sha,artifact_sha256=item['sha256'],sector=str(r.sector),drift_fraction=float(drift[i]),missing_sector_context=bool(pd.isna(r.sector_ret5)),label_end=str(label_end),horizon=h,known_cost_floor_pct=float(r.known_cost_floor),target_definition=target,feature_admission='Advanced families remain experimental until replicated; no production promotion')
                body['research_selected_levels']={level:bool(rule and max(p[i],1-p[i])>=rule['probability_confidence'] and drift[i]<=.2) for level,rule in artifact.get('thresholds',{}).items()}
                if target!='friction_1':
                    prior=float(artifact['training_class_frequency']);body['baseline_probabilities']=dict(always_up=1.,always_down=0.,historical_frequency=prior,momentum5=float(r.ret5>0),market5=float(r.market_ret5>0),sector5=float(r.sector_ret5>0) if pd.notna(r.sector_ret5) else prior)
                if target=='friction_1':body['p_down']=float(allp[i,classes.index(-1)]);body['p_within_friction']=float(allp[i,classes.index(0)])
                if target=='sector_relative_1':body['peer_basket']=sorted(f.loc[f.sector.eq(r.sector)&f.instrument.ne(r.instrument),'instrument'].tolist()) if str(r.sector)!='Unclassified' else []
                records.append(dict(model_id=model_id,target=target,instrument=str(r.instrument),data_asof=origin,entry_due=due,source_version=str(r.source_version),input_sha256=input_sha,body=body))
            for record in records:record['body']['feature_provenance']=provenance
            added+=ledger.record(records,dict(cohort_id=cohort,model_id=model_id,target=target,input_sha256=input_sha,feature_provenance=provenance))
        except Exception as exc:model_errors.append(dict(target=target,error=str(exc)))
        finally:records=[]
    incumbent_existing=ledger.existing_symbols(incumbent_id,'close_1',origin)
    if not set(f.instrument)<=incumbent_existing and time.monotonic()<deadline:
        from src.intelligence.alpha_ensemble import AdaptiveAlpha
        model=AdaptiveAlpha.load(root/'phase3/challengers/alpha_1d_20261129T040637_29332d');values=model.predict(f);planned=calendar.following(session,1);label_end=pd.Timestamp(planned,tz='Asia/Kolkata')+pd.Timedelta(days=1,hours=8)
        for i,r in f.iterrows():
            if str(r.instrument) in incumbent_existing:continue
            p=float(values.iloc[i].p_up);mu=float(values.iloc[i].return_estimate)
            body=dict(p_up=p,raw_class=int(p>=.5),raw_probability_decision='UP' if p>=.5 else 'NOT_UP',raw_point_decision='UP' if mu>0 else 'NOT_UP',decision='UNCERTAIN',expected_target_return_pct=mu,qualified=False,paper_only=True,live_orders=False,cohort_id=cohort,input_snapshot_path=str(path),input_snapshot_sha256=input_sha,sector=str(r.sector),label_end=str(label_end),horizon=1,target_definition='close_1',note='Unchanged incumbent weights on the same newly verified inputs; original legacy forecasts are never rewritten.')
            prior=float(model.parts[0].training_frequency);body['baseline_probabilities']=dict(always_up=1.,always_down=0.,historical_frequency=prior,momentum5=float(r.ret5>0),market5=float(r.market_ret5>0),sector5=float(r.sector_ret5>0) if pd.notna(r.sector_ret5) else prior)
            records.append(dict(model_id=incumbent_id,target='close_1',instrument=str(r.instrument),data_asof=origin,entry_due=due,source_version=str(r.source_version),input_sha256=input_sha,body=body))
    if not calendar.entry_window(session,datetime.now(__import__('zoneinfo').ZoneInfo('Asia/Kolkata')))['can_predict']:raise ValueError('Entry opened during inference; no forecasts recorded')
    for record in records:record['body']['feature_provenance']=provenance
    batch=dict(cohort_id=cohort,origin=origin,entry_due=due,input_sha256=input_sha,candidate_stocks=candidates,independently_verified_stocks=len(f),quality_coverage=len(f)/candidates,quality_failures=quality_failures,model_errors=model_errors,official_errors=errors,feature_provenance=provenance,qualified=False)
    added+=ledger.record(records,batch);return dict(recorded=added,stocks=len(f),candidate_stocks=candidates,quality_coverage=len(f)/candidates,cohort_id=cohort,quality_failures=len(quality_failures),model_errors=model_errors,all_before_entry=True,automatic_promotion=False,live_orders=False)


def execution_scenario(frame,market_times,origin,horizon):
    """Separate observed cash execution from a price/relative direction label."""
    from src.intelligence.selective.labels import daily_outcomes
    events=daily_outcomes(frame,market_times,horizon);hit=events[events.origin_time==pd.Timestamp(origin)]
    if hit.empty or not bool(hit.iloc[0].label_available):return dict(available=False,reason='Incomplete execution path')
    r=hit.iloc[0]
    return dict(available=True,status=str(r.outcome),entry_price=float(r.entry_price),quantity=int(r.quantity),gross_return_pct=float(r.gross_return_pct),net_return_pct=float(r.net_return_pct),charges_inr=float(r.estimated_charges),net_pnl_inr=float(r.entry_price*r.quantity*r.net_return_pct/100),cost_version=4,note='Frozen next-open long cash stop-or-time scenario; cancelled gaps and no-size events stay cash. This is not the close-to-close direction target or a portfolio return.')


def execution_score(group):
    usable=[(json.loads(r['body']),json.loads(r['outcome']).get('execution_scenario')) for r in group if r.get('outcome')]
    usable=[(p,o) for p,o in usable if o and o.get('available')]
    raw=[o for p,o in usable if p['raw_class']==1];qualified=[o for p,o in usable if p['decision']=='UP']
    return dict(execution_evaluable=len(usable),raw_long_opportunities=len(raw),raw_executable_events=sum(o['status'] not in ['CANCELLED_GAP','NO_SIZE'] for o in raw),raw_event_net_pnl_inr=float(sum(o['net_pnl_inr'] for o in raw)),raw_event_charges_inr=float(sum(o['charges_inr'] for o in raw)),raw_mean_net_return_per_opportunity_pct=float(sum(o['net_return_pct'] for o in raw)/len(usable)) if usable else None,qualified_long_events=len(qualified),qualified_event_net_pnl_inr=float(sum(o['net_pnl_inr'] for o in qualified)),note='Hypothetical independent long events after cost-v4 charges, not an investable portfolio. DOWN/NOT-UP remain cash; no overnight cash shorts or live orders. Price/relative direction and net profit are separate targets.')


def official_return(start,end):
    """Preserve equality of official exchange ticks across vendor float precision."""
    return float(100*(Decimal(str(end))/Decimal(str(start))-1))


def resolve(runtime,archive,deadline):
    root=Path(runtime);path=root/'phase6/shadow.sqlite3'
    if not path.exists():return dict(resolved=0,pending=0)
    ledger=ShadowLedger(path);market,market_version=archive.load('NSE:NIFTY50');times=pd.DatetimeIndex(close_times(market,'1d')).tz_convert('UTC');resolved=0;pending=0;blocked=0
    from src.intelligence.daily.state import atomic_json
    resume=root/'phase6/resolution_cursor.json'
    cursor=json.loads(resume.read_text(encoding='utf-8')).get('instrument') if resume.exists() else None
    with ledger.connect() as c:
        rows=c.execute('''SELECT p.* FROM predictions p LEFT JOIN outcomes o ON o.prediction_id=p.id
            WHERE o.prediction_id IS NULL ORDER BY (p.instrument<=?) ASC,p.instrument,p.source_version,p.data_asof''',(cursor or '',)).fetchall()
    active=None;old_cache={};proof_cache={};scenario_cache={};official_cache={};official_attempted=set();index_cache={}
    now=pd.Timestamp.now(tz='UTC')
    checked=0;last_instrument=cursor;blocks={}
    for r in rows:
        if time.monotonic()>deadline:break
        checked+=1
        if r['instrument']!=active and active is not None:
            last_instrument=active
        b=json.loads(r['body'])
        if hashlib.sha256(r['body'].encode()).hexdigest()!=r['sha256']:raise ValueError('Frozen prediction checksum mismatch')
        if pd.Timestamp(b['label_end'])>now:pending+=1;continue
        if r['target']=='sector_relative_1' and len(b.get('peer_basket',[]))<4:
            blocked+=1
            blocks['Frozen sector reference unavailable']=blocks.get('Frozen sector reference unavailable',0)+1
            continue
        h=int(b['horizon']);origin=pd.Timestamp(r['data_asof']);future=times[times>origin]
        if len(future)<h:pending+=1;continue
        maturity=future[h-1].tz_convert('Asia/Kolkata').normalize()+pd.Timedelta(days=1,hours=8)
        if maturity>now:pending+=1;continue
        if maturity.date()!=pd.Timestamp(b['label_end']).tz_convert('Asia/Kolkata').date():
            blocked+=1
            blocks['Observed path ends on a different session from the frozen label']=blocks.get('Observed path ends on a different session from the frozen label',0)+1
            continue
        if active!=r['instrument']:
            active=r['instrument'];new,version=archive.load(active);old_cache={};proof_cache={};scenario_cache={}
        if r['source_version'] not in old_cache:
            with archive.connect() as c:pin=c.execute('SELECT * FROM versions WHERE id=? AND instrument=?',(r['source_version'],r['instrument'])).fetchone()
            old=None
            if pin is not None:
                if hashlib.sha256(Path(pin['path']).read_bytes()).hexdigest()!=pin['sha256']:raise ValueError('Original shadow input snapshot checksum changed')
                old=pd.read_parquet(pin['path'])
            old_cache[r['source_version']]=(pin,old)
        pin,old=old_cache[r['source_version']]
        if pin is None or version is None or pd.Timestamp(pin['observed_at'])>pd.Timestamp(r['created_at']):blocked+=1;continue
        sessions=[origin.tz_convert('Asia/Kolkata').strftime('%Y-%m-%d')]+[t.tz_convert('Asia/Kolkata').strftime('%Y-%m-%d') for t in future[:h]]
        missing=set(sessions)-official_attempted
        if missing:
            extra,errors=official_sources(root,sorted(missing),allow_download=False);official_cache.update(extra);official_attempted.update(missing)
        official=official_cache;key=(r['source_version'],str(origin),h)
        if key not in proof_cache:proof_cache[key]=frozen_input_proof(old,new,origin,r['instrument'].split(':',1)[1],times,official,pin['price_basis'],version['price_basis'],h)
        proof=proof_cache[key]
        if not proof['accepted']:
            blocked+=1
            cause=proof['reason'] or 'Unknown reconciliation failure'
            blocks[cause]=blocks.get(cause,0)+1
            continue
        symbol=r['instrument'].split(':',1)[1]
        start=official[sessions[0]]['frame'].loc[symbol]
        end=official[sessions[-1]]['frame'].loc[symbol]
        actual=official_return(end.open if r['target']=='open_1' else start.close,end.close)
        reference_proof=None
        if r['target']=='market_relative_1':
            try:
                for day in [sessions[0],sessions[-1]]:
                    if day not in index_cache:index_cache[day]=official_index_source(root,day,allow_download=True)
                a=index_cache[sessions[0]];z=index_cache[sessions[-1]]
                actual-=official_return(a['close'],z['close']);reference_proof=dict(origin=a,outcome=z)
            except Exception:blocked+=1;continue
        if r['target']=='sector_relative_1':
            peers=b.get('peer_basket',[]);peer_returns=[];bad=False
            if len(peers)<4:blocked+=1;continue
            for symbol in peers:
                symbol=symbol.split(':',1)[1]
                try:
                    a=official[sessions[0]]['frame'].loc[symbol];z=official[sessions[-1]]['frame'].loc[symbol]
                    if abs(float(z.previous_close)-float(a.close))>.00500001:raise ValueError('Peer corporate-action/basis discontinuity')
                    peer_returns.append(official_return(a.close,z.close))
                except Exception:bad=True;break
            if bad:blocked+=1;continue
            actual-=float(np.mean(peer_returns));reference_proof=dict(peer_basket=peers,complete=True,mean_return_pct=float(np.mean(peer_returns)),independent_source_sha256=[official[s]['record']['sha256'] for s in sessions])
        label=int(actual>0)
        if r['target']=='friction_1':floor=b['known_cost_floor_pct'];label=1 if actual>floor else -1 if actual < -floor else 0
        eventkey=(str(origin),h)
        if eventkey not in scenario_cache:scenario_cache[eventkey]=execution_scenario(new,times,origin,h)
        body=dict(actual_target_return_pct=actual,label=label,outcome_version='official-nse-prices-v2',
                  verification=proof,reference_verification=reference_proof,event_session=sessions[-1],
                  official_entry_close=float(start.close),official_exit_close=float(end.close),
                  corporate_action_attribution=None,execution_scenario=scenario_cache[eventkey])
        with ledger.connect() as c:resolved+=c.execute('INSERT OR IGNORE INTO outcomes VALUES(?,?,?,?,?)',(r['id'],datetime.now(timezone.utc).isoformat(),version['id'],encode(body),digest(body))).rowcount
    atomic_json(resume,dict(instrument=last_instrument if checked<len(rows) else None,checked=checked,deferred=len(rows)-checked))
    return dict(resolved=resolved,pending=pending,blocked=blocked,block_reasons=blocks,
                checked=checked,deferred=len(rows)-checked,note='Relative targets require a complete independently verified benchmark/peer basket; unknown outcomes never become losses.')


def scorecards(runtime):
    root=Path(runtime);path=root/'phase6/shadow.sqlite3'
    if not path.exists():return dict(predictions=0,matured=0,independent_dates=0)
    with ShadowLedger(path).connect() as c:
        rows=[dict(r) for r in c.execute('SELECT p.*,o.body outcome FROM predictions p LEFT JOIN outcomes o ON o.prediction_id=p.id')]
        batches=[json.loads(r[0]) for r in c.execute('SELECT body FROM batches ORDER BY created_at')]
        flags={r[0] for r in c.execute('SELECT prediction_id FROM prediction_flags')}
    groups={}
    for r in rows:groups.setdefault((r['model_id'],r['target']),[]).append(r)
    result={}
    for (model,target),group in groups.items():
        mature=[r for r in group if r['outcome']];entry=dict(target=target,predictions=len(group),matured=len(mature),pending=len(group)-len(mature),undefined_reference_predictions=sum(r['id'] in flags for r in group),independent_dates=len({r['data_asof'] for r in mature}),qualified=False)
        if mature:
            entry['hypothetical_execution']=execution_score(mature)
            predictions=[json.loads(r['body']) for r in mature];outcomes=[json.loads(r['outcome']) for r in mature]
            if target!='friction_1':
                frame=pd.DataFrame(dict(origin_time=[pd.Timestamp(r['data_asof']) for r in mature],actual=[o['actual_target_return_pct'] for o in outcomes]));entry['metrics']=probability_report(frame,[o['label'] for o in outcomes],[b['p_up'] for b in predictions],selected=np.array([b['decision']!='UNCERTAIN' for b in predictions]))
                entry['baselines']={name:probability_report(frame,[o['label'] for o in outcomes],[b['baseline_probabilities'][name] for b in predictions]) for name in predictions[0].get('baseline_probabilities',{})}
                entry['research_selective_levels']={level:probability_report(frame,[o['label'] for o in outcomes],[b['p_up'] for b in predictions],selected=np.array([b.get('research_selected_levels',{}).get(level,False) for b in predictions])) for level in ['0.6','0.7','0.8','0.9']} if 'research_selected_levels' in predictions[0] else {}
            else:
                truth=np.array([o['label'] for o in outcomes]);raw=np.array([b['raw_class'] for b in predictions]);frame=pd.DataFrame(dict(origin_time=[pd.Timestamp(r['data_asof']) for r in mature],actual=[o['actual_target_return_pct'] for o in outcomes]))
                entry['ordinary_three_state_accuracy']=float(np.mean(raw==truth));entry['raw_directional_coverage']=float(np.mean(raw!=0));entry['qualified_coverage']=float(np.mean([b['decision']!='UNCERTAIN' for b in predictions]))
                entry['up_one_vs_rest']=probability_report(frame,truth==1,[b['p_up'] for b in predictions]);entry['down_one_vs_rest']=probability_report(frame,truth==-1,[b['p_down'] for b in predictions]);entry['constant_class_accuracy']={str(label):float(np.mean(truth==label)) for label in [-1,0,1]}
        result[model]=entry
    latest_batch=next((b for b in reversed(batches) if 'independently_verified_stocks' in b),{});verified=latest_batch.get('independently_verified_stocks',0);candidates=latest_batch.get('candidate_stocks',verified+len(latest_batch.get('quality_failures',[])))
    summary=dict(created_at=datetime.now(timezone.utc).isoformat(),models=result,predictions=len(rows),matured=sum(bool(r['outcome']) for r in rows),independent_dates=len({r['data_asof'] for r in rows if r['outcome']}),latest_quality=dict(verified_stocks=verified,candidate_stocks=candidates,coverage=verified/candidates if candidates else None,rejected_before_forecasting=candidates-verified),qualified=False,automatic_promotion=False,live_orders=False)
    (root/'phase6/FORWARD_SCORECARD.json').write_text(encode(summary),encoding='utf-8');return summary


def daily(runtime,archive,calendar,session,deadline):
    folder=Path(runtime)/'phase6'
    if not (folder/'LATEST_RESEARCH.json').exists():return dict(enabled=False,reason='No registered artifacts')
    path=folder/'shadow.sqlite3'
    annotations=ShadowLedger(path).flag_undefined_references() if path.exists() else 0
    resolution=resolve(runtime,archive,deadline);published=publish(runtime,archive,calendar,session,deadline) if time.monotonic()+10<deadline else dict(recorded=0,reason='Daily resource budget reached')
    controls=publish_controls(runtime,session) if time.monotonic()+5<deadline else dict(recorded=0,reason='Resource deadline')
    return dict(resolution=resolution,publication=published,controls=controls,pre_entry_reference_annotations=annotations,scorecard=scorecards(runtime),models_retrained=0,live_orders=False)


def publish_controls(runtime,session):
    """Use each incumbent's exact original input vintage for paired controls."""
    import joblib
    root=Path(runtime);metadata=json.loads((root/'phase6/LATEST_RESEARCH.json').read_text());controls=metadata.get('controls',{})
    if not controls:return dict(recorded=0)
    ledger=ShadowLedger(root/'phase6/shadow.sqlite3');incumbent='frozen_alpha_1d_20261129T040637_29332d';added=0
    with ledger.connect() as c:rows=[dict(r) for r in c.execute("SELECT * FROM predictions WHERE model_id=? AND target='close_1'",(incumbent,)) if pd.Timestamp(r['data_asof']).tz_convert('Asia/Kolkata').date()==session]
    for model_id,item in controls.items():
        path=Path(item['path'])
        if hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:raise ValueError('Control model integrity failed')
        artifact=joblib.load(path);model=artifact['model'];groups={};existing_by_origin={origin:ledger.existing_symbols(model_id,'close_1',origin) for origin in {r['data_asof'] for r in rows}}
        for r in rows:
            if r['instrument'] in existing_by_origin[r['data_asof']]:continue
            if pd.Timestamp.now(tz='UTC')>=pd.Timestamp(r['entry_due'])-pd.Timedelta(minutes=15):continue
            body=json.loads(r['body']);groups.setdefault((body['input_snapshot_path'],body['input_snapshot_sha256']),[]).append((r,body))
        for (source,sha),group in groups.items():
            if hashlib.sha256(Path(source).read_bytes()).hexdigest()!=sha:raise ValueError('Paired incumbent input snapshot changed')
            full=pd.read_parquet(source).set_index('instrument');f=full.loc[[r['instrument'] for r,b in group]].reset_index();p=model.predict(f);mu=p*artifact['mean_return_if_up']+(1-p)*artifact['mean_return_if_notup'];drift=model.processor.drift(f);records=[]
            for i,(r,inc) in enumerate(group):
                radius=artifact['return_interval_radius'];body=dict(inc,p_up=float(p[i]),raw_class=int(p[i]>=.5),raw_probability_decision='UP' if p[i]>=.5 else 'NOT_UP',raw_point_decision='UP' if mu[i]>0 else 'NOT_UP',decision='UNCERTAIN',expected_target_return_pct=float(mu[i]),development_interval=[float(mu[i]-radius),float(mu[i]+radius)],artifact_sha256=item['sha256'],paired_with_prediction_id=r['id'],drift_fraction=float(drift[i]),feature_admission='Only the pre-registered price-and-volume baseline features; no advanced family promoted',note='Fixed price-and-volume control on the exact incumbent input snapshot; all raw incumbent forecasts are preserved.',research_selected_levels={level:bool(rule and max(p[i],1-p[i])>=rule['probability_confidence'] and drift[i]<=.2) for level,rule in artifact['thresholds'].items()})
                body['baseline_probabilities']=dict(inc['baseline_probabilities'],historical_frequency=artifact['training_class_frequency'])
                records.append(dict(model_id=model_id,target='close_1',instrument=r['instrument'],data_asof=r['data_asof'],entry_due=r['entry_due'],source_version=r['source_version'],input_sha256=r['input_sha256'],body=body))
            added+=ledger.record(records,dict(control=model_id,paired_incumbent=incumbent,input_sha256=sha,opportunities=len(records),qualified=False))
    return dict(recorded=added,paired_exact_input_vintages=True,qualified=False)
