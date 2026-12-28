"""Optional bounded daily research stage. Call under the existing global job lock."""
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from contextlib import closing
import gzip
import json
import os
import shutil
import sqlite3
import tempfile
import time

from src.intelligence.daily.state import atomic_json


def archive(root, session, kind, value):
    raw=json.dumps(value,allow_nan=False,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
    packed=gzip.compress(raw,compresslevel=3,mtime=0)
    digest=sha256(packed).hexdigest()
    folder=root/'phase7'/'observations'/str(session)
    folder.mkdir(exist_ok=True,parents=True)
    dst=folder/(kind+'_'+digest+'.json.gz')
    if dst.exists():
        if sha256(dst.read_bytes()).hexdigest()!=digest:
            raise ValueError('Existing observation checksum mismatch')
    else:
        with tempfile.NamedTemporaryFile(dir=folder,delete=False) as f:
            f.write(packed)
            tmp=Path(f.name)
        try:
            os.replace(tmp,dst)
        finally:
            tmp.unlink(missing_ok=True)
    return dict(path=dst.relative_to(root/'phase7').as_posix(),sha256=digest,bytes=len(packed))


def read_observation(root, record):
    folder=(Path(root)/'phase7').resolve()
    path=(folder/record['path']).resolve()
    if not path.is_relative_to(folder/'observations') or path.stat().st_size>16_000_000:
        raise ValueError('Observation path or size is invalid')
    packed=path.read_bytes()
    if sha256(packed).hexdigest()!=record['sha256']:
        raise ValueError('Observation integrity check failed')
    with gzip.open(path,'rb') as f:
        raw=f.read(32_000_001)
    if len(raw)>32_000_000:
        raise ValueError('Observation exceeds read limit')
    return json.loads(raw)


def session_stats(root,session):
    """Count all published rows for this origin, including previous runs."""
    result={}
    for name,rel,table in [('direction','phase6/shadow.sqlite3','predictions'),('profit','phase4/selective_forward.sqlite3','forecasts')]:
        path=root/rel
        if not path.is_file():
            result[name]=None
            continue
        with closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)) as db:
            count,stocks,matured=db.execute(f"""SELECT count(*),count(DISTINCT instrument),count(o.prediction_id)
                FROM {table} p LEFT JOIN outcomes o ON o.prediction_id=p.id WHERE substr(p.data_asof,1,10)=?""",(str(session),)).fetchone()
            result[name]=dict(records=count,stocks=stocks,resolved_for_origin=matured)
    return result


def briefing_checkpoint(root, session, now, steps):
    from .daily.calendar import IST

    official_sha = steps.get('official_data', {}).get('sha256')
    if not official_sha:
        return None, {}
    key = dict(official_sha256=official_sha, observation_date=now.astimezone(IST).date().isoformat())
    path = root/'phase7/checkpoints'/f'{session}.json'
    try:
        prior = json.loads(path.read_text(encoding='utf-8'))
        if prior.get('key') == key and isinstance(prior.get('stages'), dict):
            return path, prior
    except (OSError, ValueError):
        pass
    return path, dict(key=key, stages={})


def outcome_watermark(root):
    counts = []
    for relative in ('phase6/shadow.sqlite3', 'phase4/selective_forward.sqlite3'):
        path = root/relative
        if not path.is_file():
            counts.append(None)
            continue
        with closing(sqlite3.connect(path.as_uri()+'?mode=ro', uri=True, timeout=3)) as db:
            counts.append(list(db.execute('SELECT count(*),max(rowid) FROM outcomes').fetchone()))
    return counts


def run(runtime, session, deadline, steps=None):
    from .p7_information import collect
    from .p7_learning import daily as remember
    root=Path(runtime).resolve()
    start=time.monotonic()
    if shutil.disk_usage(root).free<256*1024**2 or deadline-start<120:
        return dict(status='deferred',reason='Insufficient disk or remaining daily time',session=str(session))
    now=datetime.now(timezone.utc)
    from psutil import Process
    process=Process()
    cpu_before=sum(process.cpu_times()[:2])
    refs={}
    errors={}
    steps=steps or {}
    summary=dict(session=str(session),observed_at=now.isoformat(),observations=refs,
                 session_publications=session_stats(root,session),stage_errors=errors,
                 live_orders=False,training=False,adaptive_weights_enabled=False)
    path, checkpoint=briefing_checkpoint(root,session,now,steps)
    completed=checkpoint.get('stages',{})
    reused=[]

    def restore(name, watermark=None):
        saved=completed.get(name)
        if not saved or saved.get('watermark')!=watermark:
            return False
        if 'observation' in saved:
            try:
                read_observation(root,saved['observation'])
            except (OSError, ValueError, KeyError):
                return False
            refs[name]=saved['observation']
        summary.update(saved['fields'])
        reused.append(name)
        return True

    def commit(name, fields, watermark=None):
        if path is None:
            return
        completed[name]=dict(fields={field:summary[field] for field in fields},watermark=watermark)
        if name in refs:
            completed[name]['observation']=refs[name]
        atomic_json(path,checkpoint)

    try:
        if not restore('public_feeds'):
            from .p7_public_feeds import collect as public_feeds
            summary['public_feeds']=public_feeds(root,min(deadline-90,time.monotonic()+18))
            commit('public_feeds',('public_feeds',))
    except Exception as error:
        errors['public_feeds']=str(error)[:200]
    try:
        if not restore('information'):
            if restore('information_snapshot'):
                info=read_observation(root,refs.pop('information_snapshot'))
                refs['information']=completed['information_snapshot']['observation']
            else:
                info=collect(root,session,cutoff=datetime.now(timezone.utc),workers=2,deadline=deadline-15)
                from .daily.calendar import load
                from .p7_benchmark import frozen_hmm,official_window
                calendar,_=load(refresh=False)
                info['market']['official_benchmark_window']=official_window(root,calendar,session,info['cutoff'])
                info['market']['frozen_hmm']=frozen_hmm(root,session,info['cutoff'])
                refs['information']=archive(root,session,'information',info)
                refs['information_snapshot']=refs['information']
                commit('information_snapshot',())
                refs.pop('information_snapshot')
            summary['market']=dict(regime=info['market']['regime'],prices=len(info['stocks']),sectors=len(info['sectors']),
                                   advances=info['market']['advance'],declines=info['market']['decline'])
            summary['events_in_snapshot']=len(info['events'])
            from .daily.calendar import load
            from .p7_event_study import update
            calendar,_=load(refresh=False)
            summary['event_study']=update(root,info,calendar)
            summary['source_health']={k:{key:v for key,v in item.items() if key in ('status','rows','reason','count')}
                                      for k,item in info['source_health'].items() if isinstance(item,dict)}
            commit('information',('market','events_in_snapshot','event_study','source_health'))
    except Exception as error:
        errors['information']=f'{type(error).__name__}: {error}'[:320]
    try:
        watermark=outcome_watermark(root) if path else None
        if not restore('learning',watermark):
            if deadline-time.monotonic()<12:
                raise TimeoutError('Daily resource budget reached before monitoring')
            learning=remember(root,session,as_of=now,deadline=deadline)
            refs['learning']=archive(root,session,'learning',learning)
            summary['memory']=dict(added=learning['appended'],matured_in_scope=learning['matured_predictions'],
                                   independent_origins=learning['matured_origins'],complete=learning['complete'])
            if not learning['complete']:
                errors['monitoring_scan']='Incomplete ledger scan; consult source coverage'
            summary['research_eligibility']=learning['eligibility']
            from .p7_hierarchy import ablation_proposals
            summary['ablation_proposals']=ablation_proposals(learning['eligibility'])
            summary['drift_alerts']=len(learning['monitoring']['alerts'])
            summary['performance']=[]
            for g in learning['monitoring']['groups']:
                if len(g['group'])!=2 or not g['latest']:
                    continue
                s=g['latest']
                fields={k:s.get(k) for k in ('brier','predicted_up_rate','observed_up_rate','ranking_spearman','selected_coverage','average_execution_net_return_pct')}
                freq=fields['observed_up_rate']
                summary['performance'].append(dict(model=g['group'][0],target=g['group'][1],evaluated_dates=g['evaluated_dates'],
                    latest_window_accuracy=1-s['error'] if s.get('error') is not None else None,
                    always_positive_accuracy=freq,always_nonpositive_accuracy=1-freq if freq is not None and g['group'][1]!='friction_1' else None,**fields))
            if learning['complete']:
                commit('learning',('memory','research_eligibility','ablation_proposals','drift_alerts','performance'),watermark)
    except Exception as error:
        errors['learning']=f'{type(error).__name__}: {error}'[:320]
    summary['reused_stages']=reused
    summary['daily_resolution']=steps.get('direction_resolution')
    summary['paper']=steps.get('scorecards_and_errors',{}).get('paper',dict(available=False))
    summary['disclosure_attempts']=steps.get('disclosures',{}).get('source_health',{})
    summary['direction_scorecard']=dict(steps.get('direction_scorecard',{}))
    summary['daily_publication_errors']={**steps.get('publication_errors',{}),
        **{k:v['error'] for k,v in steps.items() if isinstance(v,dict) and v.get('error')}}
    summary['daily_horizon_errors']=[r for r in steps.get('new_predictions',{}).get('horizons',[]) if r.get('error')]
    summary['resources']=dict(wall_seconds=round(time.monotonic()-start,2),cpu_seconds=round(sum(process.cpu_times()[:2])-cpu_before,2),
        process_rss_mib=round(process.memory_info().rss/1024**2,1),process_peak_working_set_mib=round(getattr(process.memory_info(),'peak_wset',process.memory_info().rss)/1024**2,1),
        disk_free_gib=round(shutil.disk_usage(root).free/1024**3,1),gpu_jobs=0)
    summary['status']='completed_with_gaps' if errors or summary['daily_publication_errors'] or summary['daily_horizon_errors'] else 'completed'
    filename='run_'+now.strftime('%Y%m%dT%H%M%S%fZ')+'.json'
    dest=root/'phase7/reports'/str(session)/filename
    atomic_json(dest,summary)
    md=dest.with_suffix('.md')
    m=summary.get('market',{}); mem=summary.get('memory',{})
    lines=[f'# TradeIntel research · {session}', '',f"Observed {now.isoformat()}. {summary['status'].replace('_',' ')}.",
           '',f"Market breadth: {m.get('advances','unavailable')} advances and {m.get('declines','unavailable')} declines.",
           f"Official outcome memory: {mem.get('matured_in_scope','unavailable')} records across {mem.get('independent_origins','unavailable')} distinct origins.",
           f"Event snapshot: {summary.get('events_in_snapshot','unavailable')}. Drift alerts: {summary.get('drift_alerts','unavailable')}.",'',
           '| Model and target | Latest accuracy | Positive baseline | Rank correlation |','| --- | ---: | ---: | ---: |']
    def fmt(value): return 'Pending' if value is None else f'{value:.3f}'
    for item in summary.get('performance',[]):
        lines.append(f"| {item['model']} · {item['target']} | {fmt(item['latest_window_accuracy'])} | {fmt(item['always_positive_accuracy'])} | {fmt(item['ranking_spearman'])} |")
    lines+=['',summary.get('research_eligibility',{}).get('reason') or 'See registered research eligibility.','',
            'Paper research. Financial results in the machine-readable report describe simulated events.']
    for kind,msg in {**summary['daily_publication_errors'],**errors}.items(): lines.append(f'- {kind}: {msg}')
    md.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    atomic_json(root/'phase7/latest.json',dict(report=dest.relative_to(root/'phase7').as_posix(),
                sha256=sha256(dest.read_bytes()).hexdigest(),session=str(session),status=summary['status']))
    return dict(status=summary['status'],report=str(dest),errors=errors,resources=summary['resources'])
