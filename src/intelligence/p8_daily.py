"""Bounded Phase 8 reports built from frozen and independently resolved evidence."""
from collections import Counter
from contextlib import closing
from datetime import date,datetime,timezone
from hashlib import sha256
from pathlib import Path
import json
import os
import shutil
import sqlite3
import time

from .daily.calendar import load
from .daily.state import atomic_json
from .p7_daily import read_observation
from .p7_learning import readonly
from .p8_memory import Memory,ingest,instant,number,sha
from .p8_portfolio import Bar,Order,Replay
from .p8_research import SETUPS,critique,fingerprint,hindsight,opportunity_groups,proposals,selective,setups,specialist_evidence,statistical_risks
from .reliability import official_sources


def corpus(memory,as_of,day):
    cutoff=instant(as_of).isoformat()
    with readonly(memory.path) as db:
        current=[memory._checked(raw,digest) for raw,digest in db.execute(
            'SELECT body,sha256 FROM scenarios WHERE day=? AND known_at<=? ORDER BY instrument',(str(day),cutoff))]
        pairs=[(memory._checked(a,b),memory._checked(c,d)) for a,b,c,d in db.execute(
            '''SELECT s.body,s.sha256,r.body,r.sha256 FROM scenarios s JOIN results r USING(id)
               WHERE r.observed_at<=? AND s.known_at<=?
               ORDER BY s.day DESC,s.instrument LIMIT 8000''',(cutoff,cutoff))]
        if pairs:
            oldest=min(s['day'] for s,_ in pairs)
            universe=[memory._checked(a,b) for a,b in db.execute(
                'SELECT body,sha256 FROM scenarios WHERE day>=? AND known_at<=? ORDER BY day,instrument LIMIT 40000',
                (oldest,cutoff))]
        else:universe=[]
    return current,pairs,universe


def briefing(root,session,as_of):
    folder=root/'phase7'
    marker=folder/'latest.json'
    if not marker.is_file():return {}
    pointer=json.loads(marker.read_text(encoding='utf-8'))
    report=(folder/pointer['report']).resolve()
    if not report.is_relative_to(folder/'reports') or report.stat().st_size>1_000_000 or sha(report)!=pointer['sha256']:
        raise ValueError('Phase 7 briefing checksum or path mismatch')
    body=json.loads(report.read_text(encoding='utf-8'))
    if body['session']!=str(session) or instant(body['observed_at'])>as_of:return {}
    observations=body.get('observations',{})
    if 'information' not in observations:return {}
    info=read_observation(root,observations['information'])
    if instant(info['cutoff'])>as_of:return {}
    model_scores={name:entry['metrics'] for name,entry in body.get('direction_scorecard',{}).get('models',{}).items()
                  if entry.get('target')=='close_1' and 'metrics' in entry}
    return dict(session=body['session'],cutoff=info['cutoff'],report_sha256=pointer['sha256'],close_direction=model_scores,
                sources=body.get('source_health',{}),globals={k:v.get('status') for k,v in info['global'].items()},
                verified_index_window=info['market'].get('official_benchmark_window',{}),
                market_regime=body.get('market',{}).get('regime'),verified_events=body.get('event_study',{}),
                independent_monitoring=body.get('memory',{}),disclosures=body.get('disclosure_attempts',{}),
                paper=body.get('paper',{}),research_eligibility=body.get('research_eligibility',{}),
                drift_alerts=body.get('drift_alerts'))


def _store_analysis(root,misses,experiments):
    """Append immutable exact-vintage hindsight and experiment receipts."""
    from .p8_memory import _write
    with closing(sqlite3.connect(root/'scenarios.sqlite3',timeout=5)) as db,db:
        for table in ('hindsight_v1','proposals_v1'):
            db.execute(f'CREATE TABLE IF NOT EXISTS {table}(id TEXT PRIMARY KEY,body TEXT NOT NULL,sha256 TEXT NOT NULL)')
            for operation in ('UPDATE','DELETE'):
                db.execute(f'''CREATE TRIGGER IF NOT EXISTS {table}_{operation.lower()} BEFORE {operation} ON {table}
                               BEGIN SELECT RAISE(ABORT,'immutable research observation'); END''')
        result=dict(new_hindsight=sum(_write(db,'hindsight_v1',row['prediction_id'],(),row) for row in misses),
                    new_proposals=sum(_write(db,'proposals_v1',row['sha256'],(),row) for row in experiments))
        result['stored_hindsight']=db.execute('SELECT count(*) FROM hindsight_v1').fetchone()[0]
        result['stored_proposals']=db.execute('SELECT count(*) FROM proposals_v1').fetchone()[0]
        return result


def portfolio_example(runtime,rows,universe,calendar):
    """Replay a fixed top-five rule on the latest completed, verified one-day cohort."""
    if not rows:return dict(status='unavailable')
    origin,label=max(rows,key=lambda item:(item[1]['event_day'],item[0]['day']))
    session=label['event_day']
    labels={s['record_id']:y for s,y in rows}
    eligible=[s for s in universe if s['day']==origin['day'] and s['expected_return_pct'] is not None and
              all(number(s['features'].get(k)) is not None for k in ('close','known_cost_floor','average_volume','volatility'))]
    ranked=sorted(eligible,key=lambda s:(-(s['expected_return_pct']-s['features']['known_cost_floor']),s['instrument']))[:5]
    if not ranked:return dict(status='unavailable')
    sources,errors=official_sources(runtime,[session],allow_download=False)
    if errors:return dict(status='unavailable',errors=errors)
    report=sources[session]
    prices=report['frame']
    bars,orders={},[]
    for s in ranked:
        y=labels.get(s['record_id'])
        ticker=s['instrument'];symbol=ticker.split(':',1)[1]
        if y is None or symbol not in prices.index or report['record']['sha256']!=y['independent_source_sha256'][-1]:
            return dict(status='unavailable',reason='Preselected top group contains an unresolved price path',instrument=ticker)
        row=prices.loc[symbol]
        f=s['features'];close=float(row.previous_close);sigma=f['volatility']
        if abs(close-f['close'])>.00500001 or sigma<=0 or sigma>=1:
            return dict(status='unavailable',reason='Preselected top group contains invalid opening inputs',instrument=ticker)
        bars[ticker]=Bar(close,float(row.open),float(row.high),float(row.low),float(row.close),float(row.volume),True,True,True)
        orders.append(Order(ticker,s['sector'] or 'unclassified','same_equities_book',instant(s['known_at']),close,
                            close*(1-max(.002,sigma)),f['average_volume'],sigma))
    values={str(capital):Replay(capital,calendar).step(date.fromisoformat(session),bars,orders)
            for capital in (500,1000,5000,10000,100000)}
    return dict(status='descriptive shared-cash replay',session=session,independent_dates=1,
                eligibility='Only available verified target-day OHLCV, no T+0 cash reuse',
                order_preselection='Fixed top five expected price return minus cost floor from the original signed universe',
                requested=len(ranked),executable_bars=len(bars),simulations=values)


def run(runtime,session,deadline,*,output=None,archive=None,calendar=None):
    from psutil import Process
    root=Path(runtime).resolve()
    work=Path(output or root/'phase8').resolve()
    start=time.monotonic()
    wall=Process()
    cpu0=sum(wall.cpu_times()[:2])
    if shutil.disk_usage(work if work.exists() else work.parent).free<256*1024**2 or deadline-start<12:
        return dict(status='deferred',reason='Insufficient disk or time')
    now=datetime.now(timezone.utc)
    index_day=date.fromisoformat(str(session))
    imported=ingest(root,work,now,min(deadline-9,start+45))
    memory=Memory(work/'scenarios.sqlite3')
    current,paired,universe=corpus(memory,now,index_day)
    existing=briefing(root,index_day,now)
    fit=json.loads((root/'phase6/FIT_BUDGET.json').read_text(encoding='utf-8'))
    limits=json.loads((root/'daily/config.json').read_text(encoding='utf-8-sig'))
    marker=root/'daily/challenger_state.json'
    challenger=json.loads(marker.read_text(encoding='utf-8')) if marker.is_file() else {}
    eligibility=dict(existing.get('research_eligibility',{}),
        phase6_remaining_fits=fit['remaining_fits'],policies=dict(
        minimum_dates=limits['minimum_challenger_sessions'],minimum_rows=limits['minimum_challenger_rows'],
        failed_trial_limit=limits['maximum_unhelpful_trials'],cooldown_dates=limits['minimum_new_sessions_between_trials']),
        observed_failures=challenger.get('unhelpful',0),trained=False)
    detected={name:[] for name in [r.name for r in SETUPS]}
    display=[]
    clock_now=datetime.now(timezone.utc)
    for row in current:
        evaluated=setups(row['features'])
        for name,item in evaluated.items():detected[name].append(item['triggered'])
        if row['instrument'] in ('NSE:RELIANCE','NSE:MGL','NSE:INFY'):
            case=memory.similar(row,clock_now,limit=12)
            display.append(dict(instrument=row['instrument'],similars=case,critique=critique(row,clock_now,comparables=case,
                setup_evidence=evaluated),specialists=specialist_evidence(row['features']),
                fingerprint_risks=statistical_risks(row['features'])))
    availability={k:dict(checked=len(v),known=sum(x is not None for x in v),triggered=sum(x is True for x in v),
                         coverage=sum(x is not None for x in v)/len(v) if v else 0.) for k,v in detected.items()}
    planned=proposals(availability,eligibility)
    mistakes=hindsight(paired)
    stored=_store_analysis(work,mistakes,planned)
    if calendar is None:calendar,_=load(refresh=False)
    replay=portfolio_example(root,paired,universe,calendar) if time.monotonic()+4<deadline else dict(status='deferred')
    if archive is None:
        from .data import MarketArchive
        from .paths import ResearchPaths
        archive=MarketArchive(ResearchPaths(root/'intelligence'))
    footprints={}
    for instrument in ('NSE:RELIANCE','NSE:INFY','NSE:SBIN'):
        if time.monotonic()+2>=deadline:break
        try:footprints[instrument]=fingerprint(archive,instrument,now)
        except (KeyError,ValueError,OSError) as exc:footprints[instrument]=dict(status='unavailable',reason=str(exc)[:150])
    stats=Counter(tag for row in mistakes for tag in row['tags'])
    accuracy={}
    for _,y in paired:accuracy.setdefault(y['event_day'],[]).append(bool(y['direction']))
    benchmark={d:dict(positive=sum(flags),observations=len(flags),always_not_up=1-sum(flags)/len(flags))
               for d,flags in sorted(accuracy.items())}
    result=dict(schema='phase8-research-report-v1',session=str(session),observed_at=now.isoformat(),
                status='completed_with_gaps' if imported['deferred'] or imported['blocked'] or not existing else 'completed',
                memory=imported,markets=existing,paper_replay=replay,fingerprints=footprints,
                historical_setup_availability=availability,samples=display,selective_bins=selective(paired),
                opportunity_ranks=opportunity_groups(paired,universe),hindsight=dict(stats,**stored),
                proposed_experiments=planned,eligibility=eligibility,independent_market_dates=len(benchmark),baselines=benchmark,
                fundamentals=dict(status='manual receipt available',admitted_for_training=False),
                resource=dict(wall_seconds=round(time.monotonic()-start,2),cpu_seconds=round(sum(wall.cpu_times()[:2])-cpu0,2),
                              rss_mib=round(wall.memory_info().rss/1024**2,1),gpu_jobs=0),
                hypotheses=['Test sector-relative ranking beyond market-only indicators when enough dates mature',
                            'Test whether independently observed liquidity adds incremental information after costs'],
                no_promotion=True,training=False,live_orders=False,budget_inr=0)
    report=work/'reports'/str(session)/(now.strftime('%Y%m%dT%H%M%S%fZ')+'.json')
    atomic_json(report,result)
    report_md=report.with_suffix('.md')
    md_tmp=report_md.with_suffix('.md.tmp')
    winning=max(existing.get('close_direction',{}).items(),key=lambda x:x[1]['accuracy'],default=None)
    best=f'{winning[0]} · {winning[1]["accuracy"]:.2%} raw direction accuracy' if winning else 'Awaiting reconciled close scores'
    lines=[f'# TradeIntel scenario research · {session}','',
        f"{imported['scenarios']:,} signed scenarios and {imported['settled']:,} verified outcomes in the current registry.",
        f"{len(benchmark)} independent market dates with reconciled labels. Best saved frozen model: {best}.",
        f"Rejected forecasts with positive net events in hindsight: {stats['positive_event_in_hindsight']}.",
        'The after-cost replay is a simulated shared capital portfolio. Positive past moves do not imply forecastability.',
        f"Registered Phase 6 fits remaining: {fit['remaining_fits']}. Phase 8 does not fit or promote models.",
        '', 'See the machine-readable report for baseline rates, rank comparisons, source health, and the next prioritised experiments.']
    md_tmp.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    os.replace(md_tmp,report_md)
    atomic_json(work/'latest.json',dict(report=report.relative_to(work).as_posix(),markdown=report_md.relative_to(work).as_posix(),
                                      sha256=sha(report),session=str(session)))
    return dict(status=result['status'],memory=imported,files=str(report),training=False,resources=result['resource'],
                pending=imported['scenarios']-imported['settled'])
