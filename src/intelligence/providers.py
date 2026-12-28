"""Read-only data adapters. This module exposes no order/execution methods."""
from datetime import datetime,date,time,timedelta,timezone
from io import StringIO
import json
from pathlib import Path
import re
from urllib.parse import quote
import urllib.request

import numpy as np
import pandas as pd
from src.quant.universe import get_public,Universe
from src.intelligence.data import MarketArchive,validate_candles

NIFTY500='https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv'
NSE_INDEX_TICKERS={
    'NSE:NIFTY50':'^NSEI','NSE:BANKNIFTY':'^NSEBANK',
    'NSE:INDIAVIX':'^INDIAVIX','NSE:NIFTYNEXT50':'^NSMIDCP',
    'NSE:NIFTYAUTO':'^CNXAUTO','NSE:NIFTYENERGY':'^CNXENERGY',
    'NSE:NIFTYFMCG':'^CNXFMCG','NSE:NIFTYIT':'^CNXIT',
    'NSE:NIFTYMETAL':'^CNXMETAL','NSE:NIFTYPHARMA':'^CNXPHARMA',
    'NSE:NIFTYPSUBANK':'^CNXPSUBANK','NSE:NIFTYREALTY':'^CNXREALTY',
}


def current_research_universe(archive,master_folder,maximum=300,report_session=None):
    """Current liquid research pool, explicitly not historical membership."""
    raw=get_public(NIFTY500)
    names=pd.read_csv(StringIO(raw)).rename(columns=lambda c:c.strip())
    if not {'Symbol','Industry','ISIN Code'}.issubset(names):raise ValueError('Unexpected Nifty 500 master schema')
    from src.quant.market import daily_freshness
    from src.operations.calendar import IST
    day=report_session or date.fromisoformat(daily_freshness(datetime.now(IST),datetime.now(IST))['expected_session'])
    source=f'https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{day:%d%m%Y}.csv'
    report=pd.read_csv(StringIO(get_public(source))).rename(columns=lambda c:c.strip())
    report['SYMBOL']=report.SYMBOL.str.strip();report['SERIES']=report.SERIES.str.strip()
    report=report[report.SERIES=='EQ']
    report['turnover']=pd.to_numeric(report.CLOSE_PRICE,errors='coerce')*pd.to_numeric(report.TTL_TRD_QNTY,errors='coerce')
    turnover=dict(zip(report.SYMBOL,report.turnover))
    master=Universe(master_folder).latest('NSE')
    catalog={r['symbol']:r for r in master['rows']} if master else {}
    rows=[]
    for r in names.to_dict('records'):
        symbol=str(r['Symbol']).strip().upper()
        if symbol not in catalog:continue
        info=catalog[symbol]
        rows.append(dict(instrument='NSE:'+symbol,symbol=symbol,exchange='NSE',name=str(r.get('Company Name',info['name'])),
                         sector=str(r['Industry']),isin=str(r['ISIN Code']),turnover=float(turnover.get(symbol,0)),
                         current_membership=True,historical_membership_verified=False,source=NIFTY500))
    rows.sort(key=lambda r:(-r['turnover'],r['instrument']))
    seen=set();unique=[]
    for r in rows:
        if r['isin'] in seen:continue
        seen.add(r['isin']);unique.append(r)
    now=datetime.now(timezone.utc)
    archive.membership('NIFTY500_CURRENT',unique,NIFTY500,now)
    chosen=unique[:max(1,min(1000,int(maximum)))]
    archive.membership('RESEARCH_POOL',chosen,NIFTY500+'; selection turnover '+source,now)
    return chosen


class PublicYahooData:
    name='Yahoo public historical data'
    price_basis='provider_split_adjusted'
    supports_orders=False

    def fetch(self,instruments,start='2015-01-01',end=None,timeframe='1d'):
        import yfinance as yf
        import os
        from src.intelligence.paths import ResearchPaths
        # A process-local cache on D avoids contention with a running dashboard
        # and keeps the provider's SQLite cache off the nearly full C drive.
        from src.data.yahoo_runtime import configure_yahoo_cache
        configure_yahoo_cache()
        ids={r['instrument'] if isinstance(r,dict) else r:None for r in instruments}
        for ident in ids:
            exchange,symbol=ident.split(':',1)
            ids[ident]=NSE_INDEX_TICKERS.get(ident,symbol+'.NS' if exchange=='NSE' else symbol+'.BO' if exchange=='BSE' else symbol)
        tickers=list(ids.values())
        args=dict(tickers=tickers,interval=timeframe,group_by='ticker',auto_adjust=False,actions=False,progress=False,threads=2,timeout=15)
        if timeframe=='5m':args.update(period='59d')
        else:args.update(start=start,end=end)
        raw=yf.download(**args)
        result={};errors={}
        for ident,ticker in ids.items():
            try:
                if isinstance(raw.columns,pd.MultiIndex):
                    if ticker in raw.columns.get_level_values(0):data=raw[ticker].copy()
                    elif ticker in raw.columns.get_level_values(1):data=raw.xs(ticker,axis=1,level=1).copy()
                    else:raise ValueError('Provider omitted this requested ticker')
                elif len(tickers)==1:data=raw.copy()
                else:raise ValueError('Unlabelled multi-stock response rejected')
                data=data.rename(columns=lambda c:str(c).lower().replace(' ','_'))
                data=data.dropna(subset=['open','high','low','close','volume'],how='all')
                if data.empty:raise ValueError('No observed OHLCV returned')
                index=pd.DatetimeIndex(data.index)
                if index.tz is None:
                    # Daily provider dates are Indian session dates. Global
                    # instruments use a separate explicit market-close adapter.
                    index=index.tz_localize('Asia/Kolkata')
                data['timestamp']=index.tz_convert('UTC')
                available=data.timestamp.dt.tz_convert('Asia/Kolkata').dt.normalize()+pd.Timedelta(hours=16) if timeframe=='1d' else data.timestamp+pd.Timedelta(minutes=5)
                data=data[available<=pd.Timestamp.now(tz='UTC')]
                result[ident]=validate_candles(data.reset_index(drop=True),timeframe)[0]
            except Exception as exc:errors[ident]=str(exc)
        return result,errors


def download_histories(archive,rows,maximum=300,progress=None,include_intraday=0):
    """Incremental, bounded free downloads; every failure is retained."""
    provider=PublicYahooData();latest=archive.inventory('1d')
    from src.quant.market import daily_freshness
    from src.operations.calendar import IST
    expected=daily_freshness(datetime.now(IST),datetime.now(IST))['expected_session']
    eligible=rows[:maximum];pending=[];cached=[];errors={};imported=[]
    for r in eligible:
        old=latest.get(r['instrument'])
        if old and old['metadata']['rows']>=750 and pd.Timestamp(old['metadata']['last']).tz_convert(IST).date().isoformat()==expected:cached.append(r['instrument'])
        else:pending.append(r)
    for start in range(0,len(pending),12):
        batch=pending[start:start+12]
        values,failed=provider.fetch(batch,start='2015-01-01',end=(date.today()+timedelta(days=1)).isoformat())
        errors.update(failed)
        for row in batch:
            ident=row['instrument']
            if ident not in values:continue
            try:
                archive.commit(values[ident],ident,'1d','YFINANCE',f'https://finance.yahoo.com/quote/{ident.split(":")[1]}.NS/history',provider.price_basis,
                               dict(row,adjustment_verified=False,calendar_verified=False,availability='Downloaded now; historical original publication times unknown'))
                imported.append(ident)
            except Exception as exc:errors[ident]=str(exc)
        if progress:progress(dict(downloaded=len(imported),cached=len(cached),attempted=min(start+12,len(pending)),pending=len(pending),errors=len(errors)))
    if include_intraday:
        for start in range(0,min(include_intraday,len(eligible)),8):
            batch=eligible[start:min(start+8,include_intraday)]
            values,failed=provider.fetch(batch,timeframe='5m')
            errors.update({k+':5m':v for k,v in failed.items()})
            for row in batch:
                if row['instrument'] in values:
                    try:archive.commit(values[row['instrument']],row['instrument'],'5m','YFINANCE','https://finance.yahoo.com/',provider.price_basis,dict(row,adjustment_verified=False,delay_verified=False))
                    except Exception as exc:errors[row['instrument']+':5m']=str(exc)
    return dict(requested=len(eligible),downloaded=len(imported),cached=len(cached),failures=errors,source='Public Yahoo; research use, not a guaranteed licensed realtime feed')


class BrokerReadOnly:
    """Read-only Upstox history adapter; no broker account is configured by default."""
    supports_orders=False
    provider='UPSTOX'
    def __init__(self,access_token):
        if not access_token:raise ValueError('Broker read-only access token is not configured')
        self._token=access_token

    def history(self,instrument_key,start,end,unit='days',interval=1):
        if unit not in ('days','minutes','hours') or interval not in (1,5,15,60):raise ValueError('Unsupported read-only interval')
        if not re.fullmatch(r'(NSE|BSE)_[A-Z]+\|[A-Z0-9]+',instrument_key):raise ValueError('Use an actual supported broker instrument key')
        start=date.fromisoformat(start);end=date.fromisoformat(end)
        if end<start:raise ValueError('Invalid date range')
        url=f'https://api.upstox.com/v3/historical-candle/{quote(instrument_key,safe="")}/{unit}/{interval}/{end}/{start}'
        if not url.startswith('https://api.upstox.com/'):raise ValueError('Only official Upstox HTTPS endpoints are accepted')
        request=urllib.request.Request(url,headers={'Authorization':'Bearer '+self._token,'Accept':'application/json'})
        # Guarded: Upstox HTTPS endpoint explicitly validated above.
        with urllib.request.urlopen(request,timeout=20) as response:  # nosec B310
            body=response.read(10_000_001)
        if len(body)>10_000_000:raise ValueError('Broker response too large')
        payload=json.loads(body)
        if payload.get('status')!='success':raise ValueError('Broker historical request failed; credentials are not logged')
        rows=payload.get('data',{}).get('candles',[])
        if not rows:raise ValueError('Broker returned no historical candles')
        return pd.DataFrame([dict(timestamp=pd.Timestamp(r[0]),open=r[1],high=r[2],low=r[3],close=r[4],volume=r[5]) for r in reversed(rows)])
