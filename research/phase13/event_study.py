"""Point-in-time contracts and bounded retrospective event evaluation."""
import csv
from datetime import date,datetime,time,timedelta
from hashlib import sha256
import os
import re
import sys
from zoneinfo import ZoneInfo

from probe import APP,HERE,P11,ROOT,put,read

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_MAX_THREADS'):
    os.environ[key]='2'
sys.path[:0]=[str(APP),str(P11)]

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from phase11_panel import digest,horizon_labels,verify
from phase11_metrics import interval
from phase11_portfolio import ArchiveCalendar,order
from src.intelligence.p8_portfolio import Bar,Replay
from src.intelligence.v2_stock_features import Panel,signal_scores

IST=ZoneInfo('Asia/Kolkata')
HORIZONS=(1,3,5,10,20)
SIGNALS={
 'results':r'financial results|quarterly results|audited results|press release.*results',
 'orders':r'order win|letter of award|contract award|order received',
 'acquisition_merger':r'acquisition|merger|amalgamation|scheme of arrangement',
 'management':r'appointment|resignation|change in director|key managerial personnel',
 'credit_rating':r'credit rating|rating upgrade|rating downgrade',
 'regulatory':r'regulatory action|penalty|litigation|adjudication',
 'insider_promoter':r'insider trading|promoter|sast|disclosure under regulation (?:7|29|30\(2\))',
 'bulk_block':r'bulk deal|block deal',
 'actions':r'buyback|dividend|bonus|stock split|rights issue|record date',
}


def classify(text):
    headline=' '.join(text.lower().split())
    matches=[name for name,pattern in SIGNALS.items() if re.search(pattern,headline)]
    upside=bool(re.search(r'letter of award|order win|rating upgrade|rating upgraded',headline))
    downside=bool(re.search(r'rating downgrad|production halted|plant shutdown|imposed a penalty',headline))
    implication='upside_hypothesis' if upside and not downside else 'downside_hypothesis' if downside and not upside else 'ambiguous'
    return matches or ['other'],implication,'material_candidate' if matches else 'unscored_category'


def exchange_time(text):
    if not text:
        return None
    try:
        return datetime.strptime(text,'%d-%b-%Y %H:%M:%S').replace(tzinfo=IST)
    except (ValueError,TypeError):
        return None


def first_cutoff(stamp,sessions):
    if stamp is None or stamp.tzinfo is None:
        return None
    return next((day for day in sessions if datetime.combine(date.fromisoformat(day),time(9),IST)>stamp),None)


def publication_bucket(stamp,sessions):
    if stamp.date().isoformat() not in sessions:
        return 'non_session'
    clock=stamp.astimezone(IST).time()
    return 'premarket' if clock<time(9) else 'after_market' if clock>=time(15,30) else 'after_cutoff_before_close'


def route(source):
    path=verify(source['path'],source['hash'])
    data=read(path)
    return data if isinstance(data,list) else data['data']


def events(source,sessions,bars,design):
    output=[]
    by_symbol={s:bars[bars.symbol.eq(s)] for s in design['issuers']}
    for symbol in design['issuers']:
        for document in ('nse','results'):
            archive=source[symbol+'_'+document]
            observed=datetime.fromisoformat(archive['observed_utc'])
            for raw in route(archive):
                published=exchange_time(raw.get('exchdisstime'))
                received=exchange_time(raw.get('an_dt') or raw.get('broadCastDate'))
                text=raw.get('desc') or 'Quarterly Financial Results'
                filing_text=raw.get('attchmntText') or ''
                categories,side,significance=classify(text+' '+filing_text)
                provider=raw.get('seq_id') or raw.get('seqNumber')
                isin=raw.get('sm_isin') or raw.get('isin')
                in_window=published and design['event_window'][0]<=published.date().isoformat()<=design['event_window'][1]
                clock=first_cutoff(published,sessions) if in_window and published<=observed and (
                    received is None or received<=published) else None
                ticker=by_symbol[symbol]
                if in_window:
                    eligible=ticker[ticker.day.le(published.date().isoformat())]
                    day=eligible.day.max() if not eligible.empty else None
                    matches=eligible[eligible.day.eq(day)]
                else:
                    matches=ticker.iloc[:0]
                matched=len(matches)==1 and matches.iloc[0]['isin']==isin and published.date()-date.fromisoformat(matches.iloc[0].day)<=timedelta(days=5)
                if document=='results' and not in_window:
                    continue
                event_id=sha256(f'NSE:{symbol}:{document}:{provider}:{raw.get("exchdisstime")}:{text}'.encode()).hexdigest()
                output.append(dict(event_id=event_id,symbol=symbol,isin=isin,
                    publication_ist=published.isoformat() if published else None,
                    exchange_received_ist=received.isoformat() if received else None,
                    source=archive['source'],source_sha256=archive['hash'],observed_utc=archive['observed_utc'],
                    provider_id=str(provider) if provider is not None else None,headline=text,
                    related_document=raw.get('attchmntFile') or raw.get('xbrl'),family='|'.join(categories),
                    interpretation=side,significance=significance,source_reliability='exchange_dissemination' if published else 'unknown_clock',
                    revision_marker=('possible_amendment' if re.search(r'corrigendum|revis(?:ed|ion)|rectifi',text,re.I)
                                     else raw.get('old_new') or raw.get('reInd') or raw.get('oldNewFlag')),
                    revision_link=raw.get('orgid'),
                    earliest_public_cutoff=clock,earliest_observed_cutoff=None,
                    publication_bucket=publication_bucket(published,sessions) if published else 'unknown',
                    lead_minutes_to_cutoff=(datetime.combine(date.fromisoformat(clock),time(9),IST)-published).total_seconds()/60 if clock else None,
                    strict_observed=False,identity_day=matches.iloc[0].day if matched else None,
                    disposition='retrospective_clock_only' if clock and matched else 'clock_or_identity_unverified'))
    result=pd.DataFrame(output).drop_duplicates('event_id').sort_values(['publication_ist','event_id'],kind='stable')
    result['novelty']=np.where(result.duplicated(['symbol','publication_ist','headline']),'same_time_repeat','new_record')
    return result


def market_data(p,high,low,entry,hs):
    if entry<=30:
        return None
    f,columns,_=p.features(entry-1)
    if f.empty:
        return None
    prior=np.prod(1+p.market[entry-5:entry])-1
    f['factor']=signal_scores(f,p.slate[entry-1],prior).low_vol_liquidity
    f['adv20']=p.v[entry-20:entry,columns].mean(axis=0)
    prior_intra=p.intraday[entry-20:entry,columns]
    f['prior_rms']=np.sqrt(np.mean(prior_intra**2,axis=0))
    for name, values in [('entry_open',p.o),('exit_1',p.c),('entry_high',high),('entry_low',low),
                         ('entry_volume',p.v),('official_previous',p.previous),('basis',p.boundary)]:
        f[name]=values[entry,columns]
    for h in hs:
        ret,mfe,mae=horizon_labels(p,high,low,entry-1,columns,h)
        f[f'return_{h}']=ret
        f[f'mae_{h}']=mae
        window=p.intraday[entry:entry+h,columns]
        f[f'vol_{h}']=np.sqrt(np.where(np.isfinite(ret),np.mean(window**2,axis=0),np.nan))
    return f.reset_index()


def group_stats(work):
    rows=[]
    for group in ('all','premarket','after_market','after_cutoff_before_close','non_session'):
        for h in HORIZONS:
            x=work[work.horizon.eq(h)] if group=='all' else work[work.horizon.eq(h)&work.bucket.eq(group)]
            d=x[x.status.eq('matched')]
            byday=d.groupby('entry')
            def mean(key):
                return float(byday[key].mean().mean()) if not d.empty else None
            labels=d[d.direction_score.ne(0)]
            auc=None
            if labels.direction_score.nunique()==2 and labels.gross.gt(0).nunique()==2:
                auc=float(roc_auc_score(labels.gross.gt(0),labels.direction_score))
            ic=None
            if len(labels)>=10 and labels.direction_score.nunique()>1:
                ic=float(labels.direction_score.corr(labels.market_relative,method='spearman'))
            spaced=0
            for _,g in d.groupby('symbol'):
                previous=-1
                for entry in sorted(g.slot.unique()):
                    if entry>previous:
                        spaced+=1
                        previous=entry+h-1
            bounds=[None,None]
            if d.entry.nunique()>=30:
                chronological=d.groupby('slot').matched_excess.mean()
                bounds=interval(chronological.reindex(range(int(work.slot.min()),int(work.slot.max())+1)),max(5,h),.01)
            rows.append(dict(bucket=group,horizon=h,candidate_events=len(x),matched_events=len(d),independent_date_clusters=d.entry.nunique(),
                             issuer_nonoverlap_bundles=spaced,mean_gross=mean('gross'),mean_market_relative=mean('market_relative'),
                             mean_factor_matched_excess=mean('matched_excess'),mean_downside_excursion=mean('downside'),
                             mean_change_intraday_rms=mean('vol_change'),directional_auc_exploratory=auc,rank_ic_exploratory=ic,
                             ci_low=bounds[0],ci_high=bounds[1],
                             inference='retrospective interval' if bounds[0] is not None else 'insufficient date blocks for interval'))
    return pd.DataFrame(rows)


def event_rows(cohorts,ev,sessions,sample):
    result=[]
    eligible=ev[ev.disposition.eq('retrospective_clock_only')&ev.significance.eq('material_candidate')]
    groups=eligible.groupby(['symbol','earliest_public_cutoff'],sort=True)
    for (symbol,entry),group in groups:
        side=set(group.interpretation)-{'ambiguous'}
        score=1 if side=={'upside_hypothesis'} else -1 if side=={'downside_hypothesis'} else 0
        month=cohorts.get(entry,pd.DataFrame())
        item=month[month.symbol.eq(symbol)&month['isin'].eq(group.iloc[0]['isin'])] if not month.empty else month
        bucket=group.iloc[0].publication_bucket
        for h in HORIZONS:
            rec=dict(symbol=symbol,entry=entry,slot=sessions.index(entry),horizon=h,bucket=bucket,
                     event_records=len(group),direction_score=score,status='insufficient_identity_or_prices')
            if len(item)==1:
                target=item.iloc[0]
                controls=month[~month.symbol.isin(sample)].assign(gap=lambda f:(f.factor-target.factor).abs()).sort_values(
                    ['gap','isin','symbol'],kind='stable').head(5)
                col=f'return_{h}'
                if pd.notna(target[col]) and len(controls)==5 and controls[col].notna().all():
                    rec.update(status='matched',gross=float(target[col]),market_relative=float(target[col]-month[col].mean()),
                               matched_excess=float(target[col]-controls[col].mean()),downside=float(target[f'mae_{h}']),
                               vol_change=float(target[f'vol_{h}']-target.prior_rms))
            result.append(rec)
    return pd.DataFrame(result)


def simulate(cohorts,details,sessions):
    anchor=ArchiveCalendar(sessions)
    selected=details[details.horizon.eq(1)&details.direction_score.gt(0)]
    if selected.empty:
        return dict(proposed=0,executed=0,affordable=0,net_pnl_inr=0.,no_trade_inr=0.,actual_trades=0)
    runner=Replay(1000,anchor)
    start=sessions.index(selected.entry.min())
    end=sessions.index(selected.entry.max())
    proposals=affordable=0
    for idx in range(start,end+1):
        entry=sessions[idx]
        bars={}
        orders=[]
        if entry in cohorts:
            group=cohorts[entry]
            chosen=selected[selected.entry.eq(entry)]
            for r in group[group.symbol.isin(chosen.symbol)].itertuples(index=False):
                instruction=order(r,date.fromisoformat(sessions[idx-1]))
                proposals+=1
                affordable+=runner._size(r.origin_close,instruction,200,10)>0
                orders.append(instruction)
                is_liquid=np.isfinite(r.entry_open) and r.entry_open>0 and r.entry_volume>=400/r.entry_open
                bars[instruction.instrument]=Bar(r.official_previous,r.entry_open,r.entry_high,r.entry_low,r.exit_1,
                                                 r.entry_volume,bool(is_liquid),True,bool(r.basis))
        runner.step(date.fromisoformat(entry),bars,orders)
    state=runner.snapshot()
    return dict(proposed=proposals,affordable=affordable,executed=sum(x['status']=='BUY' for x in state['log']),
                net_pnl_inr=state['realised_pnl_inr'],charges_inr=state['charges_inr'],no_trade_inr=0.,actual_trades=0)


def global_study(sources,p):
    rows=[]
    for label,source in sorted(sources.items()):
        if not label.startswith('vix_') or 'path' not in source:
            continue
        anchor=date.fromisoformat(label.removeprefix('vix_'))
        vintage=anchor-timedelta(days=2)
        with verify(source['path'],source['hash']).open(encoding='utf-8',newline='') as f:
            reader=csv.DictReader(f)
            field='VIXCLS_'+vintage.strftime('%Y%m%d')
            if reader.fieldnames!=['observation_date',field]:
                continue
            points=[(date.fromisoformat(row['observation_date']),float(row[field])) for row in reader if row[field] not in ('','.')]
        if len(points)<2 or points[-1][0]>vintage:
            continue
        session=next((d for d in p.slate if d>=str(anchor)),None)
        if not session or (date.fromisoformat(session)-anchor).days>3:
            continue
        slot=p.slate.index(session)
        stock=p.intraday[slot]
        good=stock[np.isfinite(stock)]
        if len(good)<100:
            continue
        rows.append(dict(anchor=str(anchor),vintage=str(vintage),latest_observation=str(points[-1][0]),entry=session,
                         delta=float(points[-1][1]-points[-2][1]),market_gross=float(good.mean()),
                         market_dispersion=float(good.std()),source_sha256=source['hash'],observed_utc=source['observed_utc']))
    df=pd.DataFrame(rows).drop_duplicates('entry')
    info=dict(dates=len(df),strict_clock_rows=0,series='VIXCLS',fit_attempts=0,rows=rows)
    if len(df)>=5:
        usable=df[df.delta.ne(0)]
        info.update(direction_accuracy=float((usable.delta.lt(0)==usable.market_gross.gt(0)).mean()),
                    always_not_up=float(usable.market_gross.le(0).mean()),direction_dates=len(usable),
                    volatility_spearman=float(df.delta.corr(df.market_dispersion,method='spearman')))
    return info


def main(job):
    archive=read(P11/'PHASE11_ARCHIVE_RECEIPT_2021.json')
    design=read(HERE/'DESIGN.json')
    first=read(HERE/'PROBE_RECEIPT.json')
    second=read(HERE/'ALTERNATE_PROBE_RECEIPT.json')
    assert first['complete'] and second['complete']
    src=second['sources']
    start='2021-02-25'
    end='2021-09-09'
    days=[d for d in read(P11/'NSE_ARCHIVE_SLATE_2021.json')['regular'] if start<=d<=end]
    a=pd.read_parquet(verify(archive['path'],archive['sha256']),filters=[('day','>=',start),('day','<=',end)])
    a=a[a['isin'].str.startswith('INE')]
    panel=Panel(a,days)
    identity=['exchange','isin','symbol','series']
    def matrix(field):
        return a.pivot(index='day',columns=identity,values=field).reindex(index=days,columns=panel.keys).to_numpy(float)
    hi,lo=matrix('high'),matrix('low')
    ev=events(src,days,a,design)
    wanted=set(ev.loc[ev.disposition.eq('retrospective_clock_only'),'earliest_public_cutoff'].dropna())
    cohorts={day:market_data(panel,hi,lo,days.index(day),HORIZONS) for day in sorted(wanted) if days.index(day)+20<=len(days)}
    cohorts={k:v for k,v in cohorts.items() if v is not None}
    details=event_rows(cohorts,ev,days,design['issuers'])
    if details.empty:
        raise ValueError('No event opportunities admitted')
    stats=group_stats(details)
    stats.to_csv(HERE/'EVENT_INTELLIGENCE_RESULTS.csv',index=False)
    for name,data in [('events',ev),('event_labels',details)]:
        data.to_parquet(ROOT/(name+'.parquet'),index=False,compression='zstd')
    global_notes=global_study(src,panel)
    put(HERE/'GLOBAL_STATS.json',global_notes)
    put(HERE/'EVENT_STUDY_RECEIPT.json',dict(events=len(ev),design_sha256=digest(HERE/'DESIGN.json'),
        archive_sha256=archive['sha256'],matched_hypothesis_only=True,strict_events=int(ev.strict_observed.sum()),
        identity_clock_matches=int(ev.disposition.eq('retrospective_clock_only').sum()),event_rows=len(details),
        category_counts=ev.family.str.split('|').explode().value_counts().to_dict(),
        revisions=int(ev.revision_link.notna().sum()),possible_amendment_rows=int(ev.revision_marker.eq('possible_amendment').sum()),
        market=global_notes['dates'],job=job.status(),
        portfolio=simulate(cohorts,details,days),additional_fits=0,
        files={name:dict(path=str(ROOT/(name+'.parquet')),sha256=digest(ROOT/(name+'.parquet'))) for name in ('events','event_labels')}))


if __name__=='__main__':
    import psutil
    from src.intelligence.research_job_guard import ResearchJob
    proc=psutil.Process()
    proc.cpu_affinity(proc.cpu_affinity()[:2])
    main(ResearchJob(4*2**30))
