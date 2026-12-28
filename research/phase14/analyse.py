"""Evaluate the registered retrospective hypotheses without fitting or opening holdout outcomes."""
from collections import Counter
import csv
from datetime import date, datetime, timedelta, timezone
import io
import json
import re

from acquire import HERE, ROOT, WORK, admitted, digest, put, read
from supplement import setup

SIGNED = {
    'material_order': (r'letter of award|order win|wins? (?:a |an )?(?:new )?(?:contract|order)|contract award', 1),
    'rating_upgrade': (r'rating (?:has been )?upgrad|upgrad(?:e|ed) (?:its |the )?(?:credit )?rating', 1),
    'rating_downgrade': (r'rating (?:has been )?downgrad|downgrad(?:e|ed) (?:its |the )?(?:credit )?rating', -1),
}
INVENTORY = {
    'financial_results': r'financial results|quarterly results|audited results',
    'orders': r'order win|order receiv|order award|letter of award|contract award',
    'management': r'appointment|resignation|change in director|key managerial',
    'acquisitions': r'acquisition|merger|amalgamation|scheme of arrangement',
    'credit_rating': r'credit rating|rating upgrad|rating downgrad',
    'regulatory': r'regulatory action|penalty|litigation|adjudication',
    'promoter': r'promoter|sast',
    'insider': r'insider trading|prohibition of insider|pit regulation',
    'buyback': r'buy.?back',
    'corporate_action': r'dividend|bonus issue|stock split|sub.division|rights issue|record date',
}


def classify(headline, attachment):
    text = f'{headline} {attachment}'.lower()
    if re.search(r'corrigendum|revis(?:ed|ion)|rectifi', headline, flags=re.I):
        return {}
    labels = {label:side for label,(phrase,side) in SIGNED.items() if re.search(phrase,text)}
    if 'promoter' in text and 'encumber' not in text:
        buy = bool(re.search(r'acqui(?:re[ds]?|sition)|purchas',text))
        sell = bool(re.search(r'dispos|sale|sold',text))
        if buy != sell:
            labels['promoter_transaction'] = 1 if buy else -1
    if labels or re.search(r'financial results|quarterly results|audited results',text):
        labels.update(event_volatility=0,post_announcement_drift=0)
    return labels


def source_rows(bars, sessions, acquisition, universe, design):
    from event_study import exchange_time, first_cutoff, publication_bucket, pd
    records, coverage = [], []
    for issuer in universe['registered']:
        symbol, isin = issuer['symbol'], issuer['isin']
        archived = acquisition['items'].get(symbol)
        coverage_row = dict(issuer,status='not_attempted_stage_gate',historical_sector=None,market_cap=None)
        if archived is None:
            coverage.append(coverage_row)
            continue
        if digest(archived['path'])!=archived['sha256']:
            raise ValueError('Phase 14 archive hash mismatch')
        blob = read(archived['path'])
        ticker = bars[bars.symbol.eq(symbol)]
        reasons, isins = Counter(), Counter()
        for item in blob if isinstance(blob,list) else blob['data']:
            stamp = exchange_time(item.get('exchdisstime'))
            event_day = stamp.date().isoformat() if stamp else None
            source_isin = item.get('sm_isin')
            isins[str(source_isin)] += 1
            cutoff = None
            dated = None
            clock = datetime.fromisoformat(archived['first_observed_utc'])
            if item.get('symbol') != symbol or source_isin != isin:
                reason = 'archive_isin_or_symbol_mismatch'
            elif not admitted(item,symbol,isin,*design['period']) or stamp>clock:
                reason = 'source_clock_outside_contract'
            else:
                past = ticker[ticker.day.le(event_day)]
                dated = past.day.max() if not past.empty else None
                match = past[past.day.eq(dated)]
                if len(match) != 1 or match.iloc[0]['isin'] != isin or stamp.date()-date.fromisoformat(dated) > timedelta(days=5):
                    reason = 'no_verified_identity_near_event'
                else:
                    cutoff = first_cutoff(stamp,sessions)
                    reason = 'retrospective_exchange_clock' if cutoff else 'no_next_verified_session'
            reasons[reason] += 1
            headline = str(item.get('desc') or '')
            attachment = item.get('attchmntFile') or ''
            text = str(item.get('attchmntText') or '')
            labels = classify(headline,text) if cutoff else {}
            categories = '|'.join(k for k,p in INVENTORY.items() if re.search(p,f'{headline} {text}',re.I))
            records.append(dict(symbol=symbol,isin=isin,source_symbol=item.get('symbol'),source_isin=source_isin,
                 provider_id=str(item.get('seq_id') or item.get('orgid') or ''),headline=headline,attachment=attachment,
                 categories=categories or 'uncategorized',labels=json.dumps(labels),
                 revision_marker=item.get('old_new') or item.get('orgid'),
                 exchange_received_ist=item.get('an_dt'),publication_ist=stamp.isoformat() if stamp else None,
                 observed_utc=archived['first_observed_utc'],source=archived['source'],source_sha256=archived['sha256'],
                 earliest_public_cutoff=cutoff,earliest_observed_cutoff=None,
                 timing=publication_bucket(stamp,sessions) if stamp else 'unknown',
                 dated_identity_session=dated,disposition=reason))
        coverage.append(dict(coverage_row,status=archived['status'],http=archived['http'],records=archived['records'],
                             passes_stage_identity_clock=archived['admitted'],
                             verified_event_identity=reasons['retrospective_exchange_clock'],
                             reported_isins=json.dumps(isins,sort_keys=True),
                             exclusions=json.dumps(reasons,sort_keys=True),
                             first_observed_utc=archived['first_observed_utc'],source_sha256=archived['sha256']))
    return pd.DataFrame(records),pd.DataFrame(coverage)


def bundles(events,sessions):
    eligible = events[events.earliest_public_cutoff.notna()].drop_duplicates(
        ['symbol','publication_ist','provider_id','headline','attachment']).sort_values('publication_ist',kind='stable')
    previous = {}
    combined = {}
    for event in eligible.itertuples(index=False):
        labels = json.loads(event.labels)
        slot = sessions.index(event.earliest_public_cutoff)
        if event.attachment and set(labels)&{'material_order','rating_upgrade'}:
            history = previous.setdefault(event.symbol,{})
            if any(slot-19 <= prior <= slot and name!=event.attachment for name,prior in history.items()):
                labels['repeated_positive'] = 1
            history.setdefault(event.attachment,slot)
        for label,side in labels.items():
            key = (event.symbol,event.isin,event.earliest_public_cutoff,label)
            row = combined.setdefault(key,dict(sides=set(),timing=event.timing))
            row['sides'].add(side)
    return eligible,combined


def test_events(panel,bars,events,days,design):
    from event_study import market_data, np, pd
    eligible, combined = bundles(events,days)
    def matrix(field):
        return bars.pivot(index='day',columns=['exchange','isin','symbol','series'],values=field).reindex(
            index=days,columns=panel.keys).to_numpy(float)
    hi,lo = matrix('high'),matrix('low')
    by_day = eligible.groupby('earliest_public_cutoff')['symbol'].agg(set).to_dict()
    cohorts, measured = {}, []
    hs = design['horizons']
    for (symbol,isin,entry,label),row in combined.items():
        slot = days.index(entry)
        if entry not in cohorts:
            cohorts[entry] = market_data(panel,hi,lo,slot,hs)
        frame = cohorts[entry]
        target = frame[frame.symbol.eq(symbol)&frame['isin'].eq(isin)]
        stock = target.iloc[0] if len(target)==1 else None
        if stock is not None:
            use = frame[~frame.symbol.isin(by_day[entry])].assign(gap=lambda f:(f.factor-stock.factor).abs())
            neighbors = use.sort_values(['gap','isin','symbol'],kind='stable').head(5)
        for horizon in hs:
            observation = dict(symbol=symbol, isin=isin, entry=entry, label=label,horizon=horizon,
                               timing=row['timing'],status='missing_identity_price_or_controls')
            field = f'return_{horizon}'
            if stock is not None and len(neighbors)==5 and np.isfinite(stock[field]) and np.isfinite(neighbors[field]).all():
                side = next(iter(row['sides'])) if len(row['sides'])==1 else 0
                observation.update(status='matched', gross=stock[field],
                    matched_excess=stock[field]-neighbors[field].mean(),side=side,
                    downside=stock[f'mae_{horizon}'],
                    vol_change=stock[f'vol_{horizon}']-stock.prior_rms,
                    high_liquidity=bool(stock.adv20*stock.origin_close >= (frame.adv20*frame.origin_close).median()),
                    low_volatility=bool(stock.negative_volatility20>=frame.negative_volatility20.median()),
                    positive_momentum=bool(stock.momentum5>0),regime=panel.regime(slot-1)[0])
            measured.append(observation)
    sample = pd.DataFrame(measured)
    summary = []
    gap = design['minimum_date_clusters']
    for label in design['primary_families']+design['conditional_families']:
        for h in hs:
            subset = sample[sample.label.eq(label)&sample.horizon.eq(h)] if not sample.empty else sample
            rows = subset[subset.status.eq('matched')] if len(subset) else subset
            item = dict(hypothesis=label,horizon=h,event_bundles=len(subset),matched_bundles=len(rows),
                        matched_coverage=len(rows)/len(subset) if len(subset) else None,
                        dates=0,disjoint_dates=0,strict_pre_cutoff_records=0,
                        acceptance='holdout_unopened_insufficient_calendar'
                        if label in design['conditional_families'] else 'no_admissible_examples' if rows.empty
                        else 'insufficient_independent_dates')
            if not rows.empty:
                daily = rows.groupby('entry')[['gross','matched_excess','downside','vol_change']].mean()
                non_overlapping = []
                for day in sorted(daily.index):
                    idx = days.index(day)
                    if not non_overlapping or idx>=non_overlapping[-1]+h:
                        non_overlapping.append(idx)
                assert len(non_overlapping)<gap
                item.update(dates=len(daily),disjoint_dates=len(non_overlapping),
                            **{'date_mean_'+key:value for key,value in daily.mean().items()})
                signed = rows[rows.side.ne(0)].assign(aligned=lambda f:f.side*f.matched_excess)
                if not signed.empty:
                    item['date_mean_signed_excess']=signed.groupby('entry').aligned.mean().mean()
            summary.append(item)
    interaction = []
    if not sample.empty:
        matched = sample[sample.status.eq('matched')]
        for field in ('timing','high_liquidity','low_volatility','positive_momentum','regime'):
            for (label,h,value), group in matched.groupby(['label','horizon',field]):
                daily=group.groupby('entry').matched_excess.mean()
                interaction.append(dict(hypothesis=label,horizon=h,interaction=field,level=str(value),
                                        pairs=len(group),dates=len(daily),date_mean_excess=daily.mean()))
    return pd.DataFrame(summary),sample,pd.DataFrame(interaction)


def globals_test(panel):
    from event_study import np,pd
    supplement = read(HERE/'SUPPLEMENT_RECEIPT.json')
    detail = []
    for label,receipt in supplement['sources'].items():
        if not label.startswith(('VIXCLS_','NASDAQCOM_')) or receipt['status']!='archived':
            continue
        series, day = label.split('_',1)
        vintage = date.fromisoformat(day)-timedelta(days=2)
        pin = receipt['content_sha256']
        body = ROOT/'collector'/'body'/f'{pin}.bin'
        if digest(body)!=pin:
            raise ValueError('Global archive corrupted')
        reader = csv.DictReader(io.StringIO(body.read_text(encoding='utf-8-sig')))
        key = f'{series}_{vintage:%Y%m%d}'
        if reader.fieldnames!=['observation_date',key]:
            continue
        points = [(date.fromisoformat(r['observation_date']),float(r[key]))
                  for r in reader if r[key] not in ('','.')]
        if len(points)<2 or sorted(points)!=points or points[-1][0]>vintage:
            continue
        slot = panel.slate.index(day)
        current = panel.intraday[slot]
        previous = panel.ret[slot-1]
        good, prior = current[np.isfinite(current)],previous[np.isfinite(previous)]
        if min(len(good),len(prior))<100:
            continue
        delta = points[-1][1]-points[-2][1]
        if delta==0:
            continue
        detail.append(dict(series=series,day=day,vintage=str(vintage),
                           observed_utc=receipt['observed_utc'],sha256=pin,
                           latest_release_observation=str(points[-1][0]),delta=delta,
                           predicted_up=delta<0 if series=='VIXCLS' else delta>0,
                           breadth_up=(prior>0).mean()>.5,mean_return=good.mean(),dispersion=good.std()))
    frame = pd.DataFrame(detail)
    summary = []
    for key in ('VIXCLS','NASDAQCOM'):
        rows = frame[frame.series.eq(key)] if len(frame) else frame
        info = dict(source=key,dates=len(rows),strict_live_origin_dates=0,
                    status='small_dated_vintage_diagnostic' if len(rows) else 'matching_vintage_unavailable')
        if len(rows):
            actual = rows.mean_return.gt(0)
            info.update(accuracy=(rows.predicted_up==actual).mean(),
                        prior_breadth_accuracy=(rows.breadth_up==actual).mean(),
                        always_up=actual.mean(),always_not_up=(~actual).mean(),
                        change_dispersion_spearman=rows.delta.corr(rows.dispersion,method='spearman'))
        summary.append(info)
    for name in ('India VIX','S&P 500','USD/INR','Brent','FII/DII','sector relative strength'):
        summary.append(dict(source=name, dates=0,strict_live_origin_dates=0,
                            status='no_new_matched_pre_cutoff_vintage_at_required_cadence'))
    return pd.DataFrame(summary),frame


def main():
    job = setup()
    from event_study import ArchiveCalendar,Panel,Replay,pd
    phase11=WORK/'phase11'
    design=read(HERE/'DESIGN.json')
    acquisition=read(HERE/'ACQUISITION.json')
    universe=read(HERE/'UNIVERSE.json')
    if digest(HERE/'DESIGN.json')!=universe['design_sha256']:
        raise ValueError('Locked design hash mismatch')
    start,end='2021-02-25','2021-09-09'
    days=[d for d in read(phase11/'NSE_ARCHIVE_SLATE_2021.json')['regular'] if start<=d<=end]
    archive=read(phase11/'PHASE11_ARCHIVE_RECEIPT_2021.json')
    if digest(archive['path'])!=archive['sha256'] or archive['sha256']!=universe['historical_archive_sha256']:
        raise ValueError('Historical source pin mismatch')
    bars=pd.read_parquet(archive['path'],filters=[('day','>=',start),('day','<=',end)])
    bars=bars[bars['isin'].str.startswith('INE')]
    panel=Panel(bars,days)
    events,coverage=source_rows(bars,days,acquisition,universe,design)
    summary,detail,interactions=test_events(panel,bars,events,days,design)
    global_summary,global_detail=globals_test(panel)
    no_trade=Replay(1000,ArchiveCalendar(days))
    for day in days:
        if design['period'][0]<=day<=design['period'][1]:
            no_trade.step(date.fromisoformat(day),{},[])
    cash=no_trade.snapshot()
    assert cash['realised_pnl_inr']==0 and cash['charges_inr']==0
    coverage.to_csv(HERE/'ISSUER_COVERAGE_REPORT.csv',index=False)
    summary.to_csv(HERE/'EVENT_SIGNAL_COMPARISON.csv',index=False)
    global_summary.to_csv(HERE/'GLOBAL_SIGNAL_RESULTS.csv',index=False)
    for label,frame in [('events',events),('event_labels',detail),('interactions',interactions),('global',global_detail)]:
        frame.to_parquet(ROOT/f'{label}.parquet',index=False,compression='zstd')
    first,last=design['period']
    category_counts=Counter(category for cell in events.loc[events.earliest_public_cutoff.notna(),'categories']
                            for category in cell.split('|'))
    output=dict(event_disposition=events.disposition.value_counts().to_dict(),
        admitted_category_counts=dict(category_counts),
        primary_period_sessions=sum(first<=day<=last for day in days),
        matched_by_hypothesis=summary[summary.horizon.eq(1)].set_index('hypothesis').matched_bundles.to_dict(),
        raw_archive_bytes=sum(r['bytes'] for r in acquisition['items'].values()),
        unique_matched_entry_dates=int(detail[detail.status.eq('matched')].entry.nunique()) if not detail.empty else 0,
        holdout_calendar_sessions=sum(design['held_out_conditional_window'][0]<=day<=design['held_out_conditional_window'][1]
                                      for day in read(phase11/'NSE_ARCHIVE_SLATE_2021.json')['regular']),
        validated_executable_event_signals=0,fit_attempts=0,job=job.status(),
        no_trade_replay=dict(starting_inr=1000,max_allocation_inr=200,max_risk_inr=10,
                             executed=0,net_inr=cash['realised_pnl_inr'],charges_inr=cash['charges_inr']),
        finished_utc=datetime.now(timezone.utc).isoformat())
    put(HERE/'ANALYSIS_RECEIPT.json',output)
    print(output,flush=True)


if __name__=='__main__':
    main()
