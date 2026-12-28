from datetime import datetime,timedelta,timezone
from io import BytesIO
from pathlib import Path
import hashlib,json,time
import numpy as np
import pandas as pd
from src.intelligence.daily.state import home,atomic_json
from src.intelligence.daily.calendar import IST
from src.intelligence.selective.intake import fetch,save_snapshot
from src.intelligence.providers import PublicYahooData
from src.intelligence.labels import close_times
from src.intelligence.data import validate_candles


def official_close(session):
    from src.intelligence.reliability import official_sources

    saved, _ = official_sources(home().parent, [str(session)], allow_download=False)
    if str(session) in saved:
        item = saved[str(session)]
        return item['frame'].close.to_dict(), dict(item['record'], checkpoint_reused=True)
    url=f'https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{session:%d%m%Y}.csv';raw=fetch(url);d=pd.read_csv(BytesIO(raw)).rename(columns=lambda c:c.strip())
    if not {'SYMBOL','SERIES','CLOSE_PRICE','DATE1'}<=set(d):raise ValueError('Unexpected NSE bhavcopy columns')
    dates=pd.to_datetime(d.DATE1.astype(str).str.strip(),format='%d-%b-%Y',errors='coerce').dt.date
    if not dates.eq(session).all():raise ValueError('Official response date differs from requested session')
    d=d[d.SERIES.str.strip()=='EQ'].copy();d['SYMBOL']=d.SYMBOL.str.strip();d['CLOSE_PRICE']=pd.to_numeric(d.CLOSE_PRICE,errors='coerce')
    if d.SYMBOL.duplicated().any() or (d.CLOSE_PRICE<=0).any():raise ValueError('Invalid official equity close records')
    record=save_snapshot('daily_bhavcopy_delivery',url,raw,session,len(d))
    return dict(zip(d.SYMBOL,d.CLOSE_PRICE)),record


def merge_history(old,new,session):
    from src.intelligence.reliability import canonical_candles,incremental_merge
    columns=['timestamp','open','high','low','close','volume'];new=new[columns].copy();new['timestamp']=pd.to_datetime(new.timestamp,utc=True)
    new=new[new.timestamp.dt.tz_convert(IST).dt.date<=session]
    if new.empty:raise ValueError('No complete observed daily candles')
    if old.empty:return validate_candles(new,'1d')[0],False
    canonical_candles(old);canonical_candles(new)
    old=old[columns].copy();old['timestamp']=pd.to_datetime(old.timestamp,utc=True);both=old.merge(new,on='timestamp',suffixes=('_old','_new'));changed=False
    if len(both):changed=not np.allclose(both[[c+'_old' for c in columns[1:]]],both[[c+'_new' for c in columns[1:]]],rtol=1e-7,atol=1e-5)
    if not changed:
        try:return validate_candles(incremental_merge(old,new,session)[0],'1d')[0],False
        except ValueError:changed=True
    result=pd.concat([old,new]).drop_duplicates('timestamp',keep='last').sort_values('timestamp').reset_index(drop=True)
    return validate_candles(result,'1d')[0],changed


def refresh_prices(archive,manifest,session,config,deadline,official_record=None,calendar=None):
    inventory=archive.inventory();references={'NSE:NIFTY50','NSE:BANKNIFTY','NSE:INDIAVIX'};ids=sorted(set(inventory)|references|{r['instrument'] for r in manifest['universe']});ids=[i for i in ids if i.startswith(('NSE:','BSE:'))];todo=[];cached=[];errors={};changed=[];downloaded=[];fresh_downloads=[]
    for ident in ids:
        version=inventory.get(ident)
        if version and pd.Timestamp(version['metadata']['last']).tz_convert(IST).date()==session:cached.append(ident)
        else:todo.append(ident)
    official_appends=[];official_errors={}
    if official_record is not None and calendar is not None:
        from src.intelligence.reliability import official_sources,append_official_session
        from src.quant.control import runtime
        prior_dates={pd.Timestamp(inventory[i]['metadata']['last']).tz_convert(IST).date().isoformat() for i in todo if i in inventory and i.startswith('NSE:') and i not in references}
        official,_=official_sources(runtime(),sorted(prior_dates|{str(session)}),allow_download=False)
        for ident in list(todo):
            if time.monotonic()>deadline:break
            if ident in references or not ident.startswith('NSE:') or ident not in inventory:continue
            try:
                old,version=archive.load(ident);merged,proof=append_official_session(old,ident.split(':',1)[1],session,official,calendar)
                meta=dict(version['metadata'],daily_ingestion=True,independent_official_append=proof,overlap_revised=False,history_refetched=False)
                archive.commit(merged,ident,'1d','NSE_BHAVCOPY_MERGED',official_record['source'],version['price_basis'],meta)
                official_appends.append(ident);downloaded.append(ident);fresh_downloads.append(ident);todo.remove(ident)
            except Exception as exc:official_errors[ident]=str(exc)[:200]
    todo.sort(key=lambda i:(i not in references,i not in {r['instrument'] for r in manifest['universe']},i));allowed=todo[:config['max_download_symbols']]
    provider=PublicYahooData()
    for begin in range(0,len(allowed),config['network_batch']):
        if time.monotonic()>deadline:break
        batch=allowed[begin:begin+config['network_batch']];starts=[]
        for ident in batch:
            version=inventory.get(ident);starts.append((pd.Timestamp(version['metadata']['last']).date()-timedelta(days=10)).isoformat() if version else '2010-01-01')
        values,failures=provider.fetch(batch,start=min(starts),end=(session+timedelta(days=1)).isoformat());errors.update(failures)
        for ident,new in values.items():
            try:
                old,version=archive.load(ident);merged,revised=merge_history(old,new,session)
                if revised:
                    if time.monotonic()>deadline:raise TimeoutError('Restated price history needs a fresh full download')
                    start=min('2010-01-01',pd.Timestamp(old.timestamp.min()).date().isoformat());complete,failed=provider.fetch([ident],start=start,end=(session+timedelta(days=1)).isoformat())
                    if ident not in complete:raise ValueError('Provider restated overlapping prices; complete consistent history unavailable: '+str(failed.get(ident)))
                    full,_=merge_history(pd.DataFrame(),complete[ident],session)
                    if full.timestamp.min()>pd.to_datetime(old.timestamp,utc=True).min():raise ValueError('Full restated history lost the earlier observed coverage')
                    merged=full
                meta=dict(version['metadata']) if version else dict(name=ident,sector='Unclassified')
                meta.update(daily_ingestion=True,overlap_revised=revised,history_refetched=bool(revised),adjustment_verified=False)
                archive.commit(merged,ident,'1d','YFINANCE','https://finance.yahoo.com/',provider.price_basis,meta);downloaded.append(ident)
                actual=pd.Timestamp(merged.timestamp.max()).tz_convert(IST).date()
                if actual==session:fresh_downloads.append(ident)
                else:errors[ident]=f'Stale provider data: latest observed candle {actual}; expected completed session {session}'
                if revised:changed.append(ident)
            except Exception as exc:errors[ident]=str(exc)[:250]
        time.sleep(.25)
    return dict(cached=len(cached),downloaded=len(downloaded),refreshed_to_session=len(fresh_downloads),official_incremental_appends=len(official_appends),official_boundary_unavailable=official_errors,unrefreshed=max(0,len(todo)+len(official_appends)-len(fresh_downloads)),errors=errors,revised_source_prefixes=changed,scope='All cached NSE/BSE datasets and pinned research equities; searchable listings without history stay on demand',deadline_limited=time.monotonic()>deadline)


def reference(archive,session):
    current,version=archive.load('NSE:NIFTY50');frozen=pd.read_parquet(home().parent/'phase4/research_data/reference_nifty50.parquet')
    frame,_=merge_history(frozen,current,session)
    if pd.Timestamp(frame.iloc[-1].timestamp).tz_convert(IST).date()!=session:raise ValueError('Market reference is stale')
    # Append a separately versioned extended reference. Existing versions,
    # frozen panels and the original reference file remain untouched.
    archive.commit(frame,'NSE:NIFTY50','1d','YFINANCE','https://finance.yahoo.com/quote/%5ENSEI/',price_basis='provider_split_adjusted',metadata=dict(name='Nifty 50',daily_reference=True,adjustment_verified=False))
    return frame


def global_context(now):
    import yfinance as yf
    from src.data.yahoo_runtime import configure_yahoo_cache
    configure_yahoo_cache();folder=home()/'global';folder.mkdir(exist_ok=True);result={};errors={}
    try:
        raw=yf.download(['^GSPC','^VIX'],period='1y',interval='1d',auto_adjust=False,actions=False,group_by='ticker',threads=2,timeout=15,progress=False)
        for ticker,fields in [('^GSPC',[(1,'us_ret1'),(5,'us_ret5')]),('^VIX',[(1,'vix_change')])]:
            d=raw[ticker].dropna(subset=['Close']);dates=pd.DatetimeIndex(d.index).tz_localize(None).normalize();available=(dates+pd.Timedelta(hours=16,minutes=30)).tz_localize('America/New_York').tz_convert('UTC')
            for lag,key in fields:
                data=pd.DataFrame(dict(available_at=available,**{key:d.Close.pct_change(lag).to_numpy()*100}));data=data[data.available_at<=pd.Timestamp(now)]
                if data.empty:raise ValueError('Empty global series')
                path=folder/(key+'_'+hashlib.sha256(data.to_json(date_format='iso').encode()).hexdigest()[:16]+'.parquet');data.to_parquet(path,index=False);atomic_json(folder/(key+'.json'),dict(path=str(path),observed_at=now.isoformat(),source='https://finance.yahoo.com/',availability='16:30 New York conservative daily-close proxy, not original dissemination time'));result[key]=data
    except Exception as exc:errors['global_download']=str(exc)[:250]
    for key in ('us_ret1','us_ret5','vix_change','fx_ret1'):
        if key in result:continue
        marker=folder/(key+'.json');old=home().parent/'phase3/research_data'/f'{key}.parquet'
        path=Path(json.loads(marker.read_text())['path']) if marker.exists() else old
        if path.exists():result[key]=pd.read_parquet(path)
        else:errors[key]='Unavailable; not replaced by zero'
    return result,errors


def disclosures(session,now):
    from src.intelligence.daily.state import last_stage
    prior=last_stage('disclosures');start=max(session-timedelta(days=30),datetime.fromisoformat(prior['through']).date()-timedelta(days=1)) if prior and prior.get('through') else session-timedelta(days=7)
    end=now.astimezone(IST).date();records=[];errors=[];health={}
    sources=[('announcements',f'https://www.nseindia.com/api/corporate-announcements?index=equities&from_date={start:%d-%m-%Y}&to_date={end:%d-%m-%Y}'),('fii_dii','https://www.nseindia.com/api/fiidiiTradeReact'),('bulk_block','https://www.nseindia.com/api/snapshot-capital-market-largedeal?index=bulk_deals')]
    for kind,url in sources:
        try:
            try:
                raw=fetch(url)
            except ValueError as exc:
                if not str(exc).startswith(('HTTP 502','HTTP 503','HTTP 504')):raise
                time.sleep(.8)
                raw=fetch(url)
            value=json.loads(raw);data=value.get('data',value) if isinstance(value,dict) else value
            if kind=='bulk_block':count=sum(len(value.get(k,[])) for k in ('BULK_DEALS_DATA','BLOCK_DEALS_DATA'))
            else:count=len(data) if isinstance(data,(list,dict)) else 0
            item=save_snapshot('daily_'+kind,url,raw,'Source publication and session dates are retained in each row',count)
            records.append(item)
            health[kind]=dict(status='observed',rows=count,source=url,first_observed_at=item['first_observed_at'])
        except Exception as exc:
            errors.append(dict(kind=kind,error=str(exc)[:250]))
            health[kind]=dict(status='unavailable',source=url,error=str(exc)[:250])
        time.sleep(.3)
    return dict(through=str(end),requested_from=str(start),snapshots=records,errors=errors,source_health=health,first_known_at=now.isoformat(),missed_older_than_30_days_unavailable=True,publication_times='Retained in raw source rows; first-known time is never backdated',historical_institutional_coverage='Current FII/DII and deal snapshots only; missed historical disclosures may remain unavailable')
