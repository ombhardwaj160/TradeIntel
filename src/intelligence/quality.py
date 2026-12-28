"""Provider reconciliation, explicit price bases and corporate-action guards."""
from datetime import datetime,date,time,timezone
from io import StringIO
import json
import re
import numpy as np
import pandas as pd
from src.quant.core import canonical,digest,instant
from src.quant.universe import get_public


def reconcile_eod(archive,session,reference=None,deadline=None):
    import time
    url=f'https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{session:%d%m%Y}.csv'
    if reference is None:
        raw=pd.read_csv(StringIO(get_public(url))).rename(columns=lambda x:x.strip())
        raw=raw[raw.SERIES.str.strip()=='EQ']
        reference={str(r.SYMBOL).strip():float(r.CLOSE_PRICE) for r in raw.itertuples()}
    result=[];now=datetime.now(timezone.utc).isoformat()
    for ident,version in archive.inventory().items():
        if deadline is not None and time.monotonic()>deadline:break
        if not ident.startswith('NSE:') or ident.split(':')[1] not in reference:continue
        frame,_=archive.load(ident)
        dates=pd.to_datetime(frame.timestamp,utc=True).dt.tz_convert('Asia/Kolkata').dt.date
        match=frame[dates==session]
        if len(match)!=1:
            payload=dict(status='MISSING_SESSION',reference_source=url,source_version=version['id'],session=str(session))
        else:
            actual=float(match.iloc[0].close);official=reference[ident.split(':')[1]]
            tolerance=max(.05,official*.0001)
            payload=dict(status='MATCH' if abs(actual-official)<=tolerance else 'CONFLICT',provider_close=actual,official_close=official,
                         tolerance_inr=tolerance,reference_source=url,source_version=version['id'],session=str(session),
                         note='Independent closing-price comparison only; not a claim about live bid/ask or all historical adjustments')
        ident_hash=digest(dict(instrument=ident,**payload))
        with archive.connect() as c:c.execute('INSERT OR IGNORE INTO reconciliation VALUES(?,?,?,?,?)',(ident_hash,ident,str(session),now,canonical(payload)))
        result.append(dict(instrument=ident,**payload))
    return result


def reconciliation_status(archive):
    with archive.connect() as c:rows=c.execute('SELECT * FROM reconciliation ORDER BY session,observed_at').fetchall()
    result={}
    for r in rows:result[r['instrument']]=dict(json.loads(r['payload']),observed_at=r['observed_at'])
    return result


def parse_action(row):
    """Only explicit split/bonus/cash-dividend wording is machine-interpreted."""
    text=str(row.get('subject','')).strip();lower=text.lower();kind='OTHER';ratio=None;cash=None
    bonus=re.search(r'bonus\D+(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)',lower)
    split=re.search(r'(?:split|sub.division).*?(?:from|rs\.?)\s*(\d+(?:\.\d+)?).*?(?:to|into).*?(?:rs\.?\s*)?(\d+(?:\.\d+)?)',lower)
    dividend=re.search(r'(?:dividend).*?(?:rs\.?|rupees)\s*(\d+(?:\.\d+)?)',lower)
    if bonus:
        new,old=map(float,bonus.groups())
        if old>0:kind='BONUS';ratio=(new+old)/old
    elif split:
        old,new=map(float,split.groups())
        if new>0:kind='SPLIT';ratio=old/new
    elif dividend:kind='CASH_DIVIDEND';cash=float(dividend.group(1))
    return dict(kind=kind,share_ratio=ratio,cash_per_share=cash,subject=text,requires_manual_review=kind=='OTHER')


def refresh_actions(archive,symbol,start='01-01-2015',end=None):
    from urllib.parse import quote
    if not re.fullmatch(r'[A-Z0-9&_.-]{1,40}',symbol):raise ValueError('Invalid NSE symbol')
    end=end or datetime.now().strftime('%d-%m-%Y')
    url=f'https://www.nseindia.com/api/corporates-corporateActions?index=equities&symbol={quote(symbol)}&from_date={start}&to_date={end}'
    rows=json.loads(get_public(url));count=0
    for r in rows:
        if r.get('symbol')!=symbol:continue
        try:ex=pd.Timestamp(datetime.strptime(r['exDate'],'%d-%b-%Y')).tz_localize('Asia/Kolkata')
        except (KeyError,ValueError,TypeError):continue
        parsed=parse_action(r);parsed.update(official_record=True,source_publication_time=None)
        archive.event('corporate_action','NSE:'+symbol,ex.to_pydatetime(),url,parsed)
        count+=1
    return dict(instrument='NSE:'+symbol,records=count,source=url,point_in_time_publication_verified=False)


def adjust_as_traded(frame,actions,asof,price_basis):
    """Apply only verified, already known share changes to as-traded data.

    Provider split-adjusted data cannot be adjusted a second time. Cash
    dividends need a separate total-return cash-flow model and are not hidden
    inside a share-count factor.
    """
    if price_basis!='as_traded':raise ValueError('Adjustment requires an as-traded price basis; do not double-adjust provider prices')
    d=frame.copy();timestamps=pd.to_datetime(d.timestamp,utc=True)
    cutoff=instant(asof);factor=np.ones(len(d))
    for r in actions:
        effective=instant(r['effective_at'])
        if effective>cutoff:continue
        available=instant(r['published_at']) if r.get('verified_publication') and r.get('published_at') else instant(r['observed_at'])
        if available>cutoff:continue
        payload=r['payload']
        if not payload.get('official_record'):raise ValueError('Unverified corporate action cannot change historical prices')
        if payload['kind'] in ('BONUS','SPLIT'):
            ratio=payload.get('share_ratio')
            if ratio is None or not np.isfinite(ratio) or ratio<=0:raise ValueError('Unambiguous positive share ratio required')
            factor[timestamps<effective]*=1/ratio
        elif payload['kind']!='CASH_DIVIDEND':raise ValueError('Unsupported corporate action requires manual review')
    for key in ('open','high','low','close'):d[key]=d[key].to_numpy()*factor
    d['volume']=d.volume.to_numpy()/factor
    d['split_factor']=factor
    return d


def health_report(archive):
    from src.quant.market import daily_freshness
    from src.operations.calendar import IST
    inventory=archive.inventory();reconciled=reconciliation_status(archive)
    rows=[]
    for ident,v in inventory.items():
        m=v['metadata'];h=m['health'];r=reconciled.get(ident,{})
        fresh=daily_freshness(m['last'],datetime.now(IST)) if ident.startswith('NSE:') else dict(fresh=False,expected_session='Calendar not independently verified for this exchange')
        same_version=r.get('source_version')==v['id'] and r.get('session')==pd.Timestamp(m['last']).tz_convert('Asia/Kolkata').date().isoformat()
        rows.append(dict(instrument=ident,bars=m['rows'],first=m['first'],last=m['last'],provider=v['provider'],basis=v['price_basis'],fresh=fresh['fresh'],expected_session=fresh['expected_session'],
                         source_version=v['id'],checksum=v['sha256'],duplicate_rows=h['duplicates'],missing_gap_flags=h['large_gaps'],
                         suspicious_jumps=h['suspicious_price_jumps'],zero_volume=h['zero_volume'],
                         reconciliation=r.get('status','Not independently reconciled') if same_version else 'Latest version not reconciled',reconciliation_session=r.get('session'),
                         corporate_actions_verified=bool(m.get('adjustment_verified')),historical_point_in_time=m.get('point_in_time_historical',False)))
    return pd.DataFrame(rows)
