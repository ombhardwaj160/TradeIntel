"""Public NSE reports with conservative first-known timestamps, never estimates."""
import csv
from datetime import datetime,timezone,time
from io import StringIO
import json
from src.operations.calendar import IST
from src.quant.universe import get_public


def refresh_institutional(store,session):
    now=datetime.now(timezone.utc)
    asof=datetime.combine(session,time(15,30),tzinfo=IST)
    if asof>now: raise ValueError('Report session has not closed')
    result=dict(delivery=0,bulk=0,block=0,fii_dii=0,missing=[])
    source=f'https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{session:%d%m%Y}.csv'
    try:
        rows=list(csv.DictReader(StringIO(get_public(source))))
        validated=[]
        for raw in rows:
            r={k.strip():str(v).strip() for k,v in raw.items()}
            if r.get('SERIES')!='EQ' or r.get('DELIV_PER') in ('-','') or r.get('DELIV_QTY') in ('-',''): continue
            percentage=float(r['DELIV_PER']);qty=float(r['DELIV_QTY'])
            if not 0<=percentage<=100 or qty<0: continue
            validated.append((r['SYMBOL'],dict(delivery_pct=percentage,delivery_quantity=qty,source_publication_time=None,publication_policy='First observed now; original publication time not provided')))
        for symbol,payload in validated:
            store.event('delivery','NSE:'+symbol,asof,now,source,payload);result['delivery']+=1
    except Exception as exc: result['missing'].append('Delivery: '+str(exc))
    source='https://www.nseindia.com/api/fiidiiTradeReact'
    try:
        rows=json.loads(get_public(source));groups={}
        for r in rows:
            day=datetime.strptime(r['date'],'%d-%b-%Y').date()
            category=r['category'].upper()
            kind='dii_net_crore' if category=='DII' else 'fii_net_crore' if 'FII' in category or 'FPI' in category else None
            if kind: groups.setdefault(day,{})[kind]=float(str(r['netValue']).replace(',',''))
        for day,p in groups.items():
            if set(p)!={'fii_net_crore','dii_net_crore'}: continue
            p.update(provisional=True,source_publication_time=None,publication_policy='First observed now')
            store.event('fii_dii','MARKET',datetime.combine(day,time(15,30),tzinfo=IST),now,source,p)
            result['fii_dii']+=1
    except Exception as exc: result['missing'].append('FII/DII: '+str(exc))
    source='https://www.nseindia.com/api/snapshot-capital-market-largedeal?index=bulk_deals'
    try:
        data=json.loads(get_public(source))
        for kind,key in [('bulk','BULK_DEALS_DATA'),('block','BLOCK_DEALS_DATA')]:
            if key not in data: result['missing'].append(kind+' disclosures absent from response');continue
            for r in data[key]:
                day=datetime.strptime(r['date'],'%d-%b-%Y').date()
                payload=dict(participant=r['clientName'],side=r['buySell'].upper(),quantity=float(str(r['qty']).replace(',','')),price=float(str(r['watp']).replace(',','')),
                             source_publication_time=None,publication_policy='First observed now; participant classification not inferred')
                if payload['side'] not in ('BUY','SELL') or payload['quantity']<=0 or payload['price']<=0: continue
                store.event(kind,'NSE:'+r['symbol'],datetime.combine(day,time(15,30),tzinfo=IST),now,source,payload);result[kind]+=1
    except Exception as exc: result['missing'].append('Deals: '+str(exc))
    return result


def refresh_nse_prices(candle_store,manifests,registry,session,only_instruments=None):
    """Merge one official EOD bar per supported EQ listing. Never invent history."""
    import pandas as pd
    from src.data.schemas import InstrumentMetadata
    from src.data.manifest import DatasetManifest,compute_file_sha256
    now=datetime.now(timezone.utc)
    if datetime.combine(session,time(16,0),tzinfo=IST)>now: raise ValueError('Wait for completed EOD publication')
    source=f'https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{session:%d%m%Y}.csv'
    raw=list(csv.DictReader(StringIO(get_public(source))))
    updated=[];failed=[];skipped=0
    for original in raw:
        r={k.strip():str(v).strip() for k,v in original.items()}
        symbol=r.get('SYMBOL','')
        if r.get('SERIES')!='EQ' or (only_instruments is not None and symbol not in only_instruments): skipped+=1;continue
        try:
            day=datetime.strptime(r['DATE1'],'%d-%b-%Y').date()
            if day!=session: raise ValueError('Unexpected report session')
            ident='NSE:'+symbol
            path=candle_store._get_file_path('NSE','1d',ident)
            previous=manifests.list_manifests(instrument_id=ident,timeframe='1d')
            old=previous[0] if previous else None
            existed=path.is_file()
            history_verified=not existed or bool(old and not old.is_synthetic and old.checksum_sha256==compute_file_sha256(path)
                                                and old.validation_summary.get('historical_provenance_verified',True))
            bar=pd.DataFrame([dict(timestamp=pd.Timestamp(datetime.combine(day,time.min,tzinfo=IST)),open=float(r['OPEN_PRICE']),high=float(r['HIGH_PRICE']),low=float(r['LOW_PRICE']),close=float(r['CLOSE_PRICE']),volume=float(r['TTL_TRD_QNTY']))])
            result=candle_store.write_candles_atomic(bar,ident,'NSE','1d')
            if result.get('conflicts',0):
                failed.append(dict(instrument=ident,error='Official EOD conflicts with cached data; previous candle retained for review'));continue
            if registry.get_instrument(ident) is None: registry.register_instrument(InstrumentMetadata(symbol=symbol,name=symbol,exchange='NSE'))
            path=candle_store._get_file_path('NSE','1d',ident)
            data=candle_store.load_candles(ident,'1d','NSE')
            manifests.save_manifest(DatasetManifest(dataset_id=f'official_{symbol}_{session}_{compute_file_sha256(path)[:12]}',instrument_id=ident,exchange='NSE',symbol=symbol,timeframe='1d',
                                                   start_timestamp_utc=str(data.timestamp.min()),end_timestamp_utc=str(data.timestamp.max()),record_count=len(data),source_provider='NSE_BHAVCOPY_MERGED',
                                                   source_filename=source,file_path=str(path),checksum_sha256=compute_file_sha256(path),is_synthetic=bool(old and old.is_synthetic),
                                                   validation_summary={'historical_provenance_verified':history_verified},
                                                   known_limitations=['Latest EOD bar from official report; older bars retain their previous provider lineage. Corporate-action adjustment is not independently verified.']))
            updated.append(ident)
        except Exception as exc: failed.append(dict(instrument='NSE:'+symbol,error=str(exc)))
    return dict(session=str(session),updated=len(updated),instruments=updated,failed=failed,skipped=skipped,source=source,
                note='One observed session merged; a new symbol with one bar still has insufficient prediction history')


def refresh_announcements(store,instrument):
    import re
    from urllib.parse import quote
    if not re.fullmatch(r'NSE:[A-Z0-9&_.-]{1,40}',instrument): raise ValueError('NSE corporate disclosures require an NSE equity symbol')
    symbol=instrument.split(':')[1]
    source='https://www.nseindia.com/api/corporate-announcements?index=equities&symbol='+quote(symbol)
    rows=json.loads(get_public(source));now=datetime.now(timezone.utc)
    news=[]
    for r in rows:
        if r.get('symbol')!=symbol: continue
        stamp=r.get('exchdisstime') or r.get('an_dt')
        try: published=datetime.strptime(stamp,'%d-%b-%Y %H:%M:%S').replace(tzinfo=IST)
        except (ValueError,TypeError): continue
        headline=' · '.join(str(r[k]).strip() for k in ('desc','attchmntText') if r.get(k))[:2000]
        if not headline or published>now: continue
        news.append((published,headline))
    news.sort(reverse=True)
    for published,headline in news[:32]:
        store.event('news',instrument,published,published,source,dict(headline=headline,type='Exchange corporate disclosure; not an independent news article'))
    return dict(imported=min(32,len(news)),source=source,latest_published=news[0][0].isoformat() if news else None)
