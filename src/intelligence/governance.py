"""Append-only forward predictions, outcomes, experiments and model approvals."""
from datetime import datetime,timezone
import json,uuid,hashlib
import numpy as np
import pandas as pd
from src.intelligence.data import MarketArchive
from src.intelligence.labels import triple_barriers,BarrierSpec
from src.intelligence.costs import labelled_costs
from src.quant.core import canonical


class ResearchLedger:
    def __init__(self,archive=None):
        self.archive=archive or MarketArchive()
        with self.archive.connect() as c:
            c.executescript('''
            CREATE TABLE IF NOT EXISTS research_predictions(id TEXT PRIMARY KEY,created_at TEXT NOT NULL,model_id TEXT NOT NULL,instrument TEXT NOT NULL,data_asof TEXT NOT NULL,entry_due TEXT NOT NULL,horizon INTEGER NOT NULL,body TEXT NOT NULL,sha256 TEXT NOT NULL,UNIQUE(model_id,instrument,data_asof));
            CREATE TABLE IF NOT EXISTS research_outcomes(prediction_id TEXT PRIMARY KEY,observed_at TEXT NOT NULL,source_version TEXT NOT NULL,body TEXT NOT NULL,FOREIGN KEY(prediction_id) REFERENCES research_predictions(id));
            CREATE TABLE IF NOT EXISTS research_experiments(id TEXT PRIMARY KEY,created_at TEXT NOT NULL,path TEXT NOT NULL,report_hash TEXT NOT NULL,body TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS research_transitions(id TEXT PRIMARY KEY,created_at TEXT NOT NULL,model_id TEXT NOT NULL,action TEXT NOT NULL,body TEXT NOT NULL);
            ''')
            for table in ('research_predictions','research_outcomes','research_experiments','research_transitions'):
                for op in ('UPDATE','DELETE'):c.execute(f"CREATE TRIGGER IF NOT EXISTS immutable_{table}_{op} BEFORE {op} ON {table} BEGIN SELECT RAISE(ABORT,'immutable research evidence'); END")

    def register(self,report,path):
        payload=canonical(report);ident=report['id'];now=datetime.now(timezone.utc).isoformat()
        with self.archive.connect() as c:c.execute('INSERT OR IGNORE INTO research_experiments VALUES(?,?,?,?,?)',(ident,now,str(path),hashlib.sha256(payload.encode()).hexdigest(),payload))
        return ident

    def record(self,model_id,instrument,data_asof,entry_due,horizon,body):
        now=datetime.now(timezone.utc);asof=pd.Timestamp(data_asof);due=pd.Timestamp(entry_due)
        if asof.tzinfo is None or due.tzinfo is None or asof.to_pydatetime()>now or due.to_pydatetime()<=now:raise ValueError('Prediction must precede a future entry and use past data')
        if not 1<=horizon<=20:raise ValueError('Supported daily holding periods are 1–20 sessions')
        p=float(body['p_target'])
        if not np.isfinite(p) or not 0<=p<=1:raise ValueError('Fitted model probability required')
        ident=uuid.uuid4().hex;payload=canonical(body);stamp=now.isoformat()
        digest=hashlib.sha256((stamp+model_id+instrument+asof.isoformat()+due.isoformat()+str(horizon)+payload).encode()).hexdigest()
        with self.archive.connect() as c:
            old=c.execute('SELECT id FROM research_predictions WHERE model_id=? AND instrument=? AND data_asof=?',(model_id,instrument,asof.isoformat())).fetchone()
            if old:return old['id']
            c.execute('INSERT INTO research_predictions VALUES(?,?,?,?,?,?,?,?,?)',(ident,stamp,model_id,instrument,asof.isoformat(),due.isoformat(),horizon,payload,digest))
        return ident

    def predictions(self):
        with self.archive.connect() as c:rows=c.execute('SELECT p.*,o.observed_at AS outcome_observed_at,o.body AS outcome FROM research_predictions p LEFT JOIN research_outcomes o ON o.prediction_id=p.id ORDER BY p.created_at DESC').fetchall()
        return [dict(r,body=json.loads(r['body']),outcome=json.loads(r['outcome']) if r['outcome'] else None) for r in rows]

    def resolve(self,deadline=None):
        import time
        resolved=[];pending=[]
        for record in self.predictions():
            if deadline is not None and time.monotonic()>=deadline:return dict(resolved=len(resolved),pending=len(pending),deferred=True)
            if record['outcome'] is not None:continue
            frame,version=self.archive.load(record['instrument'])
            if frame.empty:pending.append(record['id']);continue
            if pd.Timestamp(version['observed_at'])<=pd.Timestamp(record['created_at']):pending.append(record['id']);continue
            labels=triple_barriers(frame,BarrierSpec(horizon=record['horizon']))
            match=labels.index[labels.origin_time==pd.Timestamp(record['data_asof'])]
            if not len(match):pending.append(record['id']);continue
            i=int(match[0]);event=labels.iloc[i]
            if i+1>=len(frame):pending.append(record['id']);continue
            entry_date=pd.Timestamp(frame.iloc[i+1].timestamp).tz_convert('Asia/Kolkata').normalize()+pd.Timedelta(hours=9,minutes=15)
            if entry_date!=pd.Timestamp(record['entry_due']):pending.append(record['id']);continue
            if event.outcome=='CANCELLED_GAP':body=dict(status='CANCELLED_GAP',target_before_stop=None,net_return_pct=None)
            elif not np.isfinite(event.target_before_stop) or event.event_end>pd.Timestamp.now(tz='UTC'):pending.append(record['id']);continue
            else:
                adv=frame.volume.shift(1).rolling(20).mean().iloc[i]
                fees=labelled_costs(labels.iloc[[i]],[adv]).iloc[0]
                if not np.isfinite(fees.net_return_pct):pending.append(record['id']);continue
                body=dict(status=event.outcome,target_before_stop=int(event.target_before_stop),net_return_pct=float(fees.net_return_pct),entry=float(event.entry_price),exit=float(event.exit_price),event_end=event.event_end.isoformat(),charges=float(fees.estimated_charges))
            with self.archive.connect() as c:c.execute('INSERT OR IGNORE INTO research_outcomes VALUES(?,?,?,?)',(record['id'],datetime.now(timezone.utc).isoformat(),version['id'],canonical(body)))
            resolved.append(record['id'])
        return dict(resolved=len(resolved),pending=len(pending))

    def scorecard(self,model_id=None):
        records=[r for r in self.predictions() if model_id is None or r['model_id']==model_id]
        matured=[r for r in records if r['outcome'] and r['outcome']['target_before_stop'] is not None]
        result=dict(predictions=len(records),matured=len(matured),pending=sum(r['outcome'] is None for r in records),cancelled=sum(bool(r['outcome'] and r['outcome']['status']=='CANCELLED_GAP') for r in records),independent_sessions=len(set(r['data_asof'] for r in matured)))
        result['brier']=float(np.mean([(r['body']['p_target']-r['outcome']['target_before_stop'])**2 for r in matured])) if matured else None
        result['mean_event_net_return_pct']=float(np.mean([r['outcome']['net_return_pct'] for r in matured])) if matured else None
        result['note']='Live means recorded before actual future entry; event statistics are not a capital-constrained portfolio return.'
        return result

    def promote(self,model_id,explicit_approval=False):
        if not explicit_approval:raise ValueError('Explicit approval is required to promote a qualified model')
        with self.archive.connect() as c:row=c.execute('SELECT body FROM research_experiments WHERE id=?',(model_id,)).fetchone()
        if row is None:raise ValueError('Model is not registered')
        card=self.scorecard(model_id);qualification=self.qualification(model_id)
        if not qualification['qualified'] or card['independent_sessions']<60:raise ValueError('Qualification failed: need 60 independently timestamped matured forward sessions and verified data/cost/edge gates')
        return self._transition(model_id,'PROMOTE',dict(explicit_approval=True,scorecard=card,qualification=qualification))

    def rollback(self,model_id,explicit_approval=False):
        if not explicit_approval:raise ValueError('Explicit approval required')
        with self.archive.connect() as c:row=c.execute("SELECT id FROM research_transitions WHERE model_id=? AND action='PROMOTE'",(model_id,)).fetchone()
        if row is None:raise ValueError('Rollback target must have been a previously approved champion')
        return self._transition(model_id,'ROLLBACK',dict(explicit_approval=True))

    def _transition(self,model_id,action,body):
        ident=uuid.uuid4().hex
        with self.archive.connect() as c:c.execute('INSERT INTO research_transitions VALUES(?,?,?,?,?)',(ident,datetime.now(timezone.utc).isoformat(),model_id,action,canonical(body)))
        return ident

    def research_suggestions(self):
        card=self.scorecard();suggestions=[]
        if card['independent_sessions']<60:suggestions.append(dict(action='COLLECT_FORWARD_OUTCOMES',reason='Too few independent future sessions; changing models now cannot establish a new edge'))
        matured=[r for r in self.predictions() if r['outcome'] and r['outcome']['target_before_stop'] is not None]
        if len(matured)>=40:
            from river.drift import ADWIN
            detector=ADWIN(delta=.002)
            daily={}
            for r in matured:daily.setdefault(r['data_asof'],[]).append((r['body']['p_target']-r['outcome']['target_before_stop'])**2)
            changes=0
            for _,values in sorted(daily.items()):detector.update(float(np.mean(values)));changes+=detector.drift_detected
            if changes:suggestions.append(dict(action='REVIEW_CALIBRATION',reason=f'ADWIN detected {changes} date-level error changes; challenger retraining is separate from promotion'))
        return dict(scorecard=card,suggestions=suggestions,allowed_actions=['COLLECT_FORWARD_OUTCOMES','REVIEW_CALIBRATION','TRAIN_FROZEN_CHALLENGER'],generated_code_execution=False,automatic_promotion=False)

    def qualification(self,model_id):
        """Compute gates from immutable outcomes; never accept a claimed win rate."""
        from src.intelligence.statistics import block_bootstrap_ci
        rows=[r for r in self.predictions() if r['model_id']==model_id and r['outcome'] and r['outcome']['target_before_stop'] is not None]
        failed=[];dates={};versions=self.archive.inventory()
        for r in rows:
            y=r['outcome']['target_before_stop'];p=r['body']['p_target'];base=r['body'].get('baseline_frequency')
            if base is None:failed.append('Forward class-frequency baseline is missing');continue
            dates.setdefault(r['data_asof'],[]).append(dict(edge=(base-y)**2-(p-y)**2,net=r['outcome']['net_return_pct']))
        if len(dates)<60:failed.append('Fewer than 60 independent matured forward sessions')
        edge=block_bootstrap_ci([np.mean([v['edge'] for v in group]) for group in dates.values()]);net=block_bootstrap_ci([np.mean([v['net'] for v in group]) for group in dates.values()])
        if not edge.get('available') or edge.get('lower',-1)<=0:failed.append('No positive lower confidence bound for forward Brier improvement')
        if not net.get('available') or net.get('lower',-1)<=0:failed.append('No positive lower confidence bound for scenario net event returns')
        needed=('adjustment_verified','historical_membership_verified','calendar_verified','observed_spread_verified','broker_costs_verified')
        for field in needed:
            if not rows or any(not versions.get(r['instrument'],{}).get('metadata',{}).get(field,False) for r in rows):failed.append('Data qualification missing: '+field)
        portfolio=self.forward_portfolio(model_id)
        if not portfolio.get('qualified'):failed.append('Capital-constrained untouched-forward portfolio has insufficient evidence or no positive net edge')
        return dict(model_id=model_id,qualified=not failed,qualification_failures=sorted(set(failed)),independent_sessions=len(dates),brier_improvement=edge,net_event_return=net,portfolio=portfolio,automatic_promotion=False)

    def forward_portfolio(self,model_id):
        """Replay only genuinely timestamped future forecasts; no user account writes."""
        from src.intelligence.costs import labelled_costs
        from src.intelligence.labels import close_times
        from src.intelligence.backtest import simulate
        from src.intelligence.engine import confidence_gate
        rows=[r for r in self.predictions() if r['model_id']==model_id and r['outcome'] and r['outcome']['target_before_stop'] is not None]
        sessions=len(set(r['data_asof'] for r in rows))
        if sessions<60:return dict(available=False,qualified=False,reason='Need 60 matured independent future decision sessions',sessions=sessions)
        required={'p_target','expected_net','low','primary_signal','ood','disagreement'}
        if any(not required.issubset(r['body']) for r in rows):return dict(available=False,qualified=False,reason='Immutable forecasts lack the complete original execution-gate fields')
        # An absent meta score cannot create an entry. Earlier records with a
        # target probability below the fixed gate are provably NO TRADE anyway.
        eligible=[r for r in rows if r['body']['p_target']>=.55 and r['body']['expected_net']>0 and r['body']['low']>0 and r['body']['primary_signal'] and not r['body']['ood'] and r['body']['disagreement']<=.1]
        if any(r['body'].get('p_meta') is None for r in eligible):return dict(available=False,qualified=False,reason='Potential entries lack their original meta probability')
        eligible=[r for r in eligible if r['body']['p_meta']>=.55]
        if not eligible:
            from src.intelligence.statistics import return_metrics
            return dict(available=True,qualified=False,metrics=return_metrics(np.zeros(sessions)),sessions=sessions,reason='No immutable forward forecast passed the frozen entry gates; no positive trading edge')
        first=min(pd.Timestamp(r['data_asof']) for r in rows);last=max(pd.Timestamp(r['outcome']['event_end']) for r in eligible)
        events=[];marks=[];used=set()
        with self.archive.connect() as c:
            for record in eligible:
                version=c.execute('SELECT * FROM versions WHERE id=?',(record.get('outcome_source_version') or self._outcome_version(record['id']),)).fetchone()
                if version is None:return dict(available=False,qualified=False,reason='Matured source version missing')
                path=__import__('pathlib').Path(version['path']).resolve()
                if not path.is_relative_to((self.archive.paths.root/'data').resolve()) or hashlib.sha256(path.read_bytes()).hexdigest()!=version['sha256']:raise ValueError('Forward portfolio source integrity failure')
                frame=pd.read_parquet(path);labels=triple_barriers(frame,BarrierSpec(horizon=record['horizon']));match=labels[labels.origin_time==pd.Timestamp(record['data_asof'])]
                if len(match)!=1:return dict(available=False,qualified=False,reason='Recorded origin missing from immutable outcome version')
                i=int(match.index[0]);event=match.iloc[0].to_dict();adv=float(frame.volume.shift(1).rolling(20).mean().iloc[i])
                if not np.isfinite(adv):return dict(available=False,qualified=False,reason='Missing pre-entry volume')
                event.update(record['body']);event.update(instrument=record['instrument'],average_volume=adv)
                fees=labelled_costs(match,[adv]).iloc[0]
                for key in fees.index:event[key]=fees[key]
                events.append(event)
                if version['id'] not in used:
                    marked=pd.DataFrame(dict(origin_time=pd.DatetimeIndex(close_times(frame,'1d')).tz_convert('UTC'),instrument=record['instrument'],close=frame.close));marks.append(marked[(marked.origin_time>=first)&(marked.origin_time<=last)]);used.add(version['id'])
        if not events:return dict(available=False,qualified=False,reason='No executable immutable forward events')
        result=simulate(pd.DataFrame(events),pd.concat(marks).drop_duplicates(['instrument','origin_time'],keep='last'),gate=confidence_gate)
        metrics=result['metrics'];interval=metrics.get('confidence_interval',{})
        qualified=bool(metrics.get('trades',0)>=30 and interval.get('available') and interval.get('lower',-1)>0 and metrics.get('maximum_drawdown_pct',-100)>-20)
        return dict(available=True,qualified=qualified,metrics=metrics,sessions=sessions,scenario=result['assumptions'],note='Forward scenario portfolio; verified market/spread/broker gates are evaluated separately')

    def _outcome_version(self,ident):
        with self.archive.connect() as c:row=c.execute('SELECT source_version FROM research_outcomes WHERE prediction_id=?',(ident,)).fetchone()
        return row['source_version'] if row else None
