"""Resumable public-history collection with per-instrument availability evidence."""
from datetime import datetime,date,timedelta,timezone
from io import StringIO,BytesIO
from pathlib import Path
import json,sqlite3,time,zipfile
import numpy as np
import pandas as pd
from src.quant.universe import Universe,get_public
from src.intelligence.providers import PublicYahooData
from src.quant.market import daily_freshness
from src.operations.calendar import IST


def liquid_catalog(archive,master_folder,minimum_turnover=10000000.):
    session=date.fromisoformat(daily_freshness(datetime.now(IST),datetime.now(IST))['expected_session'])
    url=f'https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{session:%d%m%Y}.csv'
    frame=pd.read_csv(StringIO(get_public(url))).rename(columns=lambda c:c.strip());frame['SYMBOL']=frame.SYMBOL.str.strip();frame['SERIES']=frame.SERIES.str.strip()
    frame=frame[frame.SERIES=='EQ'].copy();frame['turnover']=pd.to_numeric(frame.CLOSE_PRICE,errors='coerce')*pd.to_numeric(frame.TTL_TRD_QNTY,errors='coerce')
    master=Universe(master_folder).latest('NSE');names={r['symbol']:r for r in master['rows']};pool=[]
    for row in frame[(frame.turnover>=minimum_turnover)&(pd.to_numeric(frame.CLOSE_PRICE,errors='coerce')>=5)].sort_values('turnover',ascending=False).to_dict('records'):
        if row['SYMBOL'] not in names:continue
        item=names[row['SYMBOL']];pool.append(dict(item,instrument='NSE:'+row['SYMBOL'],sector=item.get('sector') or 'Unclassified',turnover=float(row['turnover']),reference_close=float(row['CLOSE_PRICE']),reference_session=str(session),reference_source=url))
    seen={r.get('isin') for r in pool if r.get('isin')};errors=[]
    # This is a public exchange file, not an authenticated market feed. No
    # scraping challenge, CAPTCHA or access denial is bypassed.
    bse_url=f'https://www.bseindia.com/download/BhavCopy/Equity/BhavCopy_BSE_CM_0_0_0_{session:%Y%m%d}_F_0000.CSV.ZIP'
    try:
        import urllib.request
        if not bse_url.startswith('https://www.bseindia.com/'):raise ValueError('Only official BSE HTTPS endpoints are accepted')
        request=urllib.request.Request(bse_url,headers={'User-Agent':'Mozilla/5.0','Accept':'application/zip'})
        # Guarded: BSE HTTPS scheme/host explicitly validated above.
        with urllib.request.urlopen(request,timeout=20) as response:raw=response.read(12000001)  # nosec B310
        if len(raw)>12000000:raise ValueError('BSE report exceeds bounded download size')
        with zipfile.ZipFile(BytesIO(raw)) as z:
            files=[n for n in z.namelist() if n.lower().endswith('.csv')]
            if len(files)!=1:raise ValueError('Expected one BSE report CSV')
            bse=pd.read_csv(z.open(files[0]))
        required={'FinInstrmId','ISIN','ClsPric','TtlTradgVol'}
        if not required.issubset(bse):raise ValueError('Unsupported BSE UDiFF schema')
        master=Universe(master_folder).latest('BSE');lookup={str(r.get('scrip_code',r.get('trading_symbol',r['symbol']))):r for r in master['rows']}
        for row in bse.to_dict('records'):
            isin=str(row['ISIN']);code=str(row['FinInstrmId']);item=lookup.get(code)
            turnover=float(row['ClsPric'])*float(row['TtlTradgVol'])
            if item and isin not in seen and turnover>=minimum_turnover and float(row['ClsPric'])>=5:
                pool.append(dict(item,instrument='BSE:'+item['symbol'],sector=item.get('sector') or 'Unclassified',turnover=turnover,reference_close=float(row['ClsPric']),reference_session=str(session),reference_source=bse_url));seen.add(isin)
    except Exception as exc:errors.append(dict(provider='BSE official bhavcopy',error=f'{type(exc).__name__}: {str(exc)[:180]}',url=bse_url))
    archive.membership('PHASE3_LIQUID_CURRENT',pool,url+'; '+bse_url,datetime.now(timezone.utc))
    return pool,dict(session=str(session),minimum_turnover_inr=minimum_turnover,nse=sum(r['exchange']=='NSE' for r in pool),bse_unique=sum(r['exchange']=='BSE' for r in pool),failures=errors,historical_membership_verified=False)


def collect(archive,rows,progress=None,maximum=None):
    """Completed instruments resume without requests; stale data uses overlap.

    Split-adjusted series are merged only when overlapping OHLC prices agree.
    A basis/revision change triggers a full snapshot instead of mixing scales.
    """
    with archive.connect() as c:c.execute('CREATE TABLE IF NOT EXISTS download_tasks(instrument TEXT PRIMARY KEY,state TEXT NOT NULL,attempts INTEGER NOT NULL,updated_at TEXT NOT NULL,body TEXT NOT NULL)')
    rows=rows if maximum is None else rows[:maximum];latest=archive.inventory();provider=PublicYahooData();todo=[];cached=0;downloaded=0;errors={}
    for row in rows:
        old=latest.get(row['instrument'])
        if old and old['metadata']['rows']>=20 and daily_freshness(old['metadata']['last'],datetime.now(IST))['fresh']:cached+=1;continue
        todo.append(row)
    for start in range(0,len(todo),8):
        batch=todo[start:start+8];full=[];updates=[]
        for row in batch:
            ident=row['instrument'];old=latest.get(ident)
            with archive.connect() as c:c.execute("INSERT INTO download_tasks VALUES(?,?,?,?,?) ON CONFLICT(instrument) DO UPDATE SET state='running',attempts=attempts+1,updated_at=excluded.updated_at",(ident,'running',1,datetime.now(timezone.utc).isoformat(),'{}'))
            if old:updates.append(row)
            else:full.append(row)
        values,failed=provider.fetch(full,start='2010-01-01') if full else ({},{})
        for row in updates:
            ident=row['instrument'];oldframe,v=archive.load(ident);begin=(pd.Timestamp(oldframe.timestamp.max())-pd.Timedelta(days=14)).date().isoformat()
            data,err=provider.fetch([row],start=begin);failed.update(err)
            if ident not in data:continue
            overlap=oldframe.merge(data[ident],on='timestamp',suffixes=('_old','_new'))
            mismatch=overlap.empty or any((abs(overlap[k+'_old']/overlap[k+'_new']-1)>.0001).any() for k in ('open','high','low','close'))
            if mismatch:
                data,err=provider.fetch([row],start='2010-01-01');failed.update(err)
                if ident in data:values[ident]=data[ident]
            else:values[ident]=pd.concat([oldframe,data[ident]],ignore_index=True).drop_duplicates('timestamp',keep='last').sort_values('timestamp').reset_index(drop=True)
        for row in batch:
            ident=row['instrument'];now=datetime.now(timezone.utc).isoformat()
            try:
                if ident not in values:raise ValueError(failed.get(ident,'Provider omitted history'))
                frame=values[ident];version=archive.commit(frame,ident,'1d','YFINANCE','https://finance.yahoo.com/','provider_split_adjusted',dict(row,adjustment_verified=False))
                downloaded+=1;body=dict(version=version['id'],bars=len(frame),source='Public Yahoo research history; not streaming')
                with archive.connect() as c:c.execute('UPDATE download_tasks SET state=?,updated_at=?,body=? WHERE instrument=?',('complete',now,json.dumps(body),ident))
            except Exception as exc:
                errors[ident]=str(exc)
                with archive.connect() as c:c.execute('UPDATE download_tasks SET state=?,updated_at=?,body=? WHERE instrument=?',('failed',now,json.dumps(dict(error=str(exc))),ident))
        if progress:progress(dict(requested=len(rows),cached=cached,downloaded=downloaded,attempted=min(start+8,len(todo)),pending=len(todo),failed=len(errors)))
        time.sleep(.3)
    return dict(requested=len(rows),cached=cached,downloaded=downloaded,failures=errors,resumable=True)
