"""Bounded public snapshots. Old report dates never become old first-known times."""
from datetime import datetime,timezone,date
from pathlib import Path
from io import BytesIO,StringIO
from urllib.parse import urlparse,urljoin
import hashlib,json,sqlite3,time,zipfile,os
import xml.etree.ElementTree as ET
import requests
import pandas as pd
from src.intelligence.selective.data import root
from src.intelligence.engine import write_json

HOSTS={'nsearchives.nseindia.com','www.nseindia.com','www.nseindia.in','economictimes.indiatimes.com'}


def fetch(url,limit=8000000):
    headers={'User-Agent':'TradeIntel-Research/1.0','Accept':'application/json,text/csv,application/rss+xml,application/zip',
             'Referer':'https://www.nseindia.com/'}
    for _ in range(3):
        parsed=urlparse(url)
        if parsed.scheme!='https' or parsed.hostname not in HOSTS or parsed.username or parsed.port not in (None,443):
            raise ValueError('Only reviewed free public HTTPS sources')
        with requests.get(url,headers=headers,timeout=(5,20),stream=True,allow_redirects=False) as response:
            if response.status_code in (301,302,303,307,308) and response.headers.get('Location'):
                url=urljoin(url,response.headers['Location'])
                continue
            if response.status_code!=200:raise ValueError('HTTP '+str(response.status_code)+'; no challenge/access restriction bypassed')
            result=bytearray()
            for part in response.iter_content(65536):
                result.extend(part)
                if len(result)>limit:raise ValueError('Public report exceeds size budget')
            return bytes(result)
    raise ValueError('Public source exceeded the redirect limit')


def save_snapshot(kind,url,body,asof,rows,published_at=None,publication_verified=False):
    folder=root()/'intake';folder.mkdir(exist_ok=True);digest=hashlib.sha256(body).hexdigest();path=folder/(digest+'.bin')
    if not path.exists():
        temp=path.with_name(path.name+f'.{os.getpid()}.tmp')
        temp.write_bytes(body)
        os.replace(temp,path)
    elif hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError('Archived public source checksum differs')
    record=dict(kind=kind,source=url,report_date=str(asof),published_at=published_at,publication_verified=bool(publication_verified),first_observed_at=datetime.now(timezone.utc).isoformat(),sha256=digest,path=str(path),rows=int(rows),budget_inr=0,historical_original_vintage_verified=False)
    with sqlite3.connect(folder/'snapshots.sqlite3') as c:
        c.execute('CREATE TABLE IF NOT EXISTS snapshots(id TEXT PRIMARY KEY,body TEXT NOT NULL)')
        for op in ('UPDATE','DELETE'):c.execute(f"CREATE TRIGGER IF NOT EXISTS immutable_snapshots_{op} BEFORE {op} ON snapshots BEGIN SELECT RAISE(ABORT,'immutable sourced intake'); END")
        ident=hashlib.sha256((kind+url+digest).encode()).hexdigest()
        c.execute('INSERT OR IGNORE INTO snapshots VALUES(?,?)',(ident,json.dumps(record,sort_keys=True)))
        return json.loads(c.execute('SELECT body FROM snapshots WHERE id=?',(ident,)).fetchone()[0])


def collect():
    records=[];failures=[];presence=[];dates=['2019-12-31','2020-03-31','2020-06-30','2020-09-30','2020-12-31','2021-03-31','2021-06-30','2021-09-30','2021-12-31','2022-03-31','2022-06-30','2022-09-30','2022-11-30','2026-11-27']
    denied=0
    for value in dates:
        day=date.fromisoformat(value);url=f'https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{day:%d%m%Y}.csv'
        try:
            body=fetch(url);d=pd.read_csv(BytesIO(body)).rename(columns=lambda c:c.strip())
            if not {'SYMBOL','SERIES','CLOSE_PRICE','TTL_TRD_QNTY','DELIV_PER'}<=set(d):raise ValueError('Unexpected official bhavcopy/delivery schema')
            equity=d[d.SERIES.str.strip()=='EQ'].copy();equity['SYMBOL']=equity.SYMBOL.str.strip();record=save_snapshot('bhavcopy_delivery',url,body,value,len(equity));records.append(record);presence.append(pd.DataFrame(dict(report_date=value,symbol=equity.SYMBOL,delivery_pct=pd.to_numeric(equity.DELIV_PER,errors='coerce'))));print('Official bhavcopy',value,len(equity),flush=True)
        except Exception as exc:
            failures.append(dict(kind='bhavcopy_delivery',source=url,error=str(exc)));print('Unavailable',value,str(exc),flush=True)
            if any(code in str(exc) for code in ('403','429')):denied+=1
            if denied>=3:break
        time.sleep(.35)
    urls=[('bulk','https://www.nseindia.com/api/historical/bulk-deals?from=01-11-2022&to=30-11-2022'),('block','https://www.nseindia.com/api/historical/block-deals?from=01-11-2022&to=30-11-2022'),('fii_dii','https://www.nseindia.com/api/fiidiiTradeReact'),('announcements','https://www.nseindia.com/api/corporate-announcements?index=equities&from_date=20-11-2026&to_date=27-11-2026'),('historical_announcements','https://www.nseindia.com/api/corporate-announcements?index=equities&from_date=01-11-2022&to_date=30-11-2022'),('quarterly_results','https://www.nseindia.com/api/corporates-financial-results?index=equities&period=Quarterly&from_date=01-07-2022&to_date=30-11-2022'),('options_statistics','https://www.nseindia.com/api/option-chain-indices?symbol=NIFTY')]
    denied=0
    for kind,url in urls:
        try:
            body=fetch(url);value=json.loads(body);data=value.get('data',value) if isinstance(value,dict) else value
            if not data:raise ValueError('No sourced records returned')
            rows=len(data) if isinstance(data,(list,dict)) else 0
            if rows<1:raise ValueError('Unexpected report structure')
            records.append(save_snapshot(kind,url,body,'See each official row; not inferred publication time',rows));print('Official',kind,rows,flush=True)
        except Exception as exc:
            failures.append(dict(kind=kind,source=url,error=str(exc)));print('Unavailable',kind,str(exc),flush=True)
            if any(code in str(exc) for code in ('403','429')):denied+=1
            if denied>=3:break
        time.sleep(.5)
    url='https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms'
    try:
        body=fetch(url,2000000)
        if b'<!DOCTYPE' in body.upper() or b'<!ENTITY' in body.upper():raise ValueError('DTD/entity content is not accepted')
        # Guarded: DTD and ENTITY declarations explicitly rejected above.
        feed=ET.fromstring(body);items=feed.findall('.//item')[:100]  # nosec B314
        if not items:raise ValueError('No publisher RSS items')
        headlines=[dict(title=(i.findtext('title') or '')[:1000],link=i.findtext('link'),reported_pubdate=i.findtext('pubDate'),first_known_at=datetime.now(timezone.utc).isoformat()) for i in items];write_json(root()/'reports/FREE_NEWS_HEADLINES.json',dict(rows=headlines,stock_up_probability=None,note='Publisher headlines and reported times only; not a historical sentiment backtest'))
        records.append(save_snapshot('financial_news_rss',url,body,'Publisher item dates',len(items)))
    except Exception as exc:failures.append(dict(kind='financial_news_rss',source=url,error=str(exc)))
    if presence:
        history=pd.concat(presence,ignore_index=True);history.to_parquet(root()/'intake/trading_presence_delivery.parquet',index=False)
        from src.quant.universe import Universe
        from config.settings import BASE_DIR
        master=Universe(BASE_DIR/'data/master/universe').latest('NSE');current={r['symbol'] for r in master['rows']};past=set(history.loc[history.report_date<'2023','symbol']);missing=sorted(past-current)
    else:missing=[]
    report=dict(records=records,failures=failures,historical_symbols_not_in_current_master=missing,note='Absence may reflect renaming, merger, suspension or delisting; identities require ISIN verification. Sparse snapshots are not a complete daily history and were not backdated into model training.',intelligence_sources_used_as_predictive_features=False,paid_requests=0,cloud_requests=0)
    write_json(root()/'reports/FREE_DATA_INTAKE.json',report);return report
