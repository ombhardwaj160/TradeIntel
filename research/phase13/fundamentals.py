"""Validate original filing contexts and compute auditable statement comparisons."""
from datetime import datetime
from decimal import Decimal,InvalidOperation
import xml.etree.ElementTree as ET

from event_study import HERE,ROOT,exchange_time,pd,put,read,verify

TAGS={
    'revenue':'RevenueFromOperations',
    'profit':'ProfitLossForPeriod',
    'operating_profit':'OperatingProfitLoss',
    'debt':'Borrowings',
    'cash_from_operations':'CashFlowsFromUsedInOperatingActivities',
}


def name(element):
    return element.tag.rsplit('}',1)[-1]


def validate_xbrl(raw,record):
    if b'<!DOCTYPE' in raw.upper() or b'<!ENTITY' in raw.upper():
        raise ValueError('Unsafe XML type declaration')
    root=ET.fromstring(raw)
    contexts={}
    for ctx in root:
        if name(ctx)=='context':
            if ctx.get('id') in contexts:
                raise ValueError('Duplicate XBRL context')
            contexts[ctx.get('id')]={name(n):n.text for n in ctx.iter() if n.text}
    start=datetime.strptime(record['period_start'],'%d-%b-%Y').date().isoformat()
    end=datetime.strptime(record['period_end'],'%d-%b-%Y').date().isoformat()
    currency={unit.get('id') for unit in root if name(unit)=='unit' and any(
        name(m)=='measure' and m.text=='iso4217:INR' for m in unit)}
    facts={}
    orphan=0
    for field,tag in TAGS.items():
        found=[]
        for fact in root:
            if name(fact)!=tag or fact.get('unitRef') not in currency:
                continue
            k=fact.get('contextRef')
            ctx=contexts.get(k)
            if ctx is None:
                orphan+=1
                continue
            scope=next((node.text for node in root if name(node)=='NatureOfReportStandaloneConsolidated' and node.get('contextRef')==k),None)
            same_period=ctx.get('instant')==end if field=='debt' else ctx.get('startDate')==start and ctx.get('endDate')==end
            if ctx.get('identifier')!=record['symbol'] or scope!='Consolidated' or not same_period or 'explicitMember' in ctx or 'typedMember' in ctx:
                continue
            try:
                number=Decimal(fact.text)
            except (InvalidOperation,TypeError):
                continue
            if number.is_finite():
                found.append(number)
        facts[field]=float(found[0]) if found and len(set(found))==1 else None
    return facts,orphan


def growth(now,previous):
    return now/previous-1 if now is not None and previous is not None and previous>0 else None


def published_prior(previous,current):
    return previous['published_ist']<current['published_ist'] and previous['isin']==current['isin']


def main():
    from src.intelligence.research_job_guard import ResearchJob
    import psutil
    proc=psutil.Process()
    proc.cpu_affinity(proc.cpu_affinity()[:2])
    job=ResearchJob(4*2**30)
    suite=read(HERE/'FILING_PROBE_RECEIPT.json')['records']
    parsed=[]
    for label,row in suite.items():
        if row['status']!='archived':
            continue
        raw=verify(row['path'],row['sha256']).read_bytes()
        facts,orphans=validate_xbrl(raw,row)
        parsed.append(dict(id=label,sha256=row['sha256'],unbound_references=orphans,**facts))
    official=read(HERE/'ALTERNATE_PROBE_RECEIPT.json')['sources']
    extracted=[
        ('30-Jun-2020','TCS_issuer_yearago_release',38322,7008,.236,9290,None,1),
        ('31-Mar-2021','TCS_nse_previous_attachment',43705,9246,.268,None,.149,35),
        ('30-Jun-2021','TCS_nse_attachment',45411,9008,.255,10296,None,16),
    ]
    reported=[]
    for end,key,revenue,profit,margin,cash,prior_yoy,page in extracted:
        src=official[key]
        pdf=verify(src['path'],src['hash'])
        with pdf.open('rb') as f:
            assert f.read(5)==b'%PDF-'
        meta=suite['TCS_'+end]
        stamp=exchange_time(meta['published_ist'])
        if stamp is None:
            raise ValueError('Missing exchange dissemination time for extracted results')
        observed=max(datetime.fromisoformat(src['observed_utc']),datetime.fromisoformat(meta['observed_utc']))
        assert stamp<observed
        reported.append(dict(symbol='TCS',isin=meta['isin'],period_end=end,scope='consolidated_press_release',
            official_metadata_id=meta['provider_id'],published_ist=stamp.isoformat(),observed_utc=observed.isoformat(),
            source_sha256=src['hash'],source=src['source'],source_page=page,quarter_revenue_crore=revenue,
            attributable_profit_crore=profit,reported_operating_margin=margin,quarter_operating_cash_crore=cash,
            debt_crore=None,reported_profit_yoy=prior_yoy,strict_live_as_of=False))
    past,prev,now=reported
    assert published_prior(past,prev) and published_prior(prev,now)
    now['revenue_yoy']=growth(now['quarter_revenue_crore'],past['quarter_revenue_crore'])
    now['profit_yoy']=growth(now['attributable_profit_crore'],past['attributable_profit_crore'])
    now['revenue_qoq']=growth(now['quarter_revenue_crore'],prev['quarter_revenue_crore'])
    now['profit_qoq']=growth(now['attributable_profit_crore'],prev['attributable_profit_crore'])
    now['margin_yoy_pp']=100*(now['reported_operating_margin']-past['reported_operating_margin'])
    now['margin_qoq_pp']=100*(now['reported_operating_margin']-prev['reported_operating_margin'])
    now['operating_cash_yoy']=growth(now['quarter_operating_cash_crore'],past['quarter_operating_cash_crore'])
    now['earnings_acceleration_pp']=100*(now['profit_yoy']-prev['reported_profit_yoy'])
    now['debt_change']=None
    now['earnings_surprise']=None
    out=ROOT/'fundamentals_tcs.parquet'
    pd.DataFrame(reported).to_parquet(out,index=False,compression='zstd')
    put(HERE/'FUNDAMENTAL_FACTS.json',dict(xbrl=parsed,curated=reported,
         source_match_nse_bse=official['TCS_nse_attachment']['hash']==read(HERE/'PROBE_RECEIPT.json')['sources']['TCS_bse_attachment']['hash'],
         strict_rows=0,path=str(out),job=job.status()))


if __name__=='__main__':
    main()
