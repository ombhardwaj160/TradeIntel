"""Bounded acquisition on the preregistered, previously downloaded price slates."""
from datetime import datetime,timezone
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
APP=HERE.parents[1]
LAB=Path(os.environ.get('TRADEINTEL_RUNTIME',str(APP/'runtime')))/'phase10/lab_a/phase12'
P11=HERE.parent/'phase11'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def put(path,value):
    path=Path(path)
    temp=path.with_suffix('.partial')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
    temp.replace(path)


def main():
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_MAX_THREADS'):
        os.environ[name]='2'
    sys.path.insert(0,str(APP))
    from src.intelligence.research_job_guard import ResearchJob
    job=ResearchJob(4*2**30)
    import pandas as pd
    import psutil
    import requests
    proc=psutil.Process()
    proc.cpu_affinity(proc.cpu_affinity()[:2])
    start=time.monotonic()
    selected=read(HERE/'DESIGN.json')
    windows=[]
    archive_parts=[]
    for year,(first,last) in zip(selected['archives'],selected['delivery_source_windows']):
        archive=read(P11/f'PHASE11_ARCHIVE_RECEIPT_{year}.json')
        price=Path(archive['path'])
        if sha256(price.read_bytes()).hexdigest()!=archive['sha256']:
            raise ValueError('Unsealed historical parent')
        sessions=read(P11/f'NSE_ARCHIVE_SLATE_{year}.json')['regular']
        windows.extend(d for d in sessions if first<=d<=last)
        archive_parts.append(pd.read_parquet(price,columns=['day','symbol','volume','close','isin'],
                                             filters=[('day','>=',first),('day','<=',last)]))
    prices=pd.concat(archive_parts,ignore_index=True)
    rawdir=LAB/'delivery'
    rawdir.mkdir(parents=True,exist_ok=True)
    report=HERE/'DELIVERY_ACQUISITION.json'
    records={}
    admitted=[]
    blocked=False
    failures=0
    probes=selected['delivery_probes']
    for session in probes+[d for d in windows if d not in probes]:
        if session not in probes and (blocked or failures>=4 or any(records[d].get('coverage',0)<.90 for d in probes)):
            break
        source='https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_'+pd.Timestamp(session).strftime('%d%m%Y')+'.csv'
        path=rawdir/(session+'.csv')
        meta=rawdir/(session+'.json')
        record=dict(day=session,source=source,status='unavailable')
        records[session]=record
        fresh=not path.exists()
        requested=time.monotonic()
        try:
            if fresh:
                with requests.get(source,stream=True,timeout=(5,8),allow_redirects=False,
                                  headers={'User-Agent':'TradeIntel-Research/1.0'}) as res:
                    record['http']=res.status_code
                    blocked=res.status_code in (401,403,429)
                    res.raise_for_status()
                    data=bytearray()
                    for chunk in res.iter_content(16384):
                        data.extend(chunk)
                        if len(data)>2_000_000 or time.monotonic()-requested>20:
                            raise ValueError('Delivery download bound reached')
                stamp=datetime.now(timezone.utc).isoformat()
                pin=dict(sha256=sha256(data).hexdigest(),source=source,first_observed_utc=stamp,
                         original_release_utc=None,http=record['http'])
                with path.open('xb') as out:
                    out.write(data)
                put(meta,pin)
            data=path.read_bytes()
            pin=read(meta)
            if sha256(data).hexdigest()!=pin['sha256'] or pin['source']!=source:
                raise ValueError('Inconsistent cached raw receipt')
            record.update(pin)
            table=pd.read_csv(BytesIO(data),skipinitialspace=True)
            table.columns=table.columns.str.strip()
            eq=table[table.SERIES.str.strip().eq('EQ')].copy()
            eq['symbol']=eq.SYMBOL.str.strip()
            if eq.empty or not pd.to_datetime(eq.DATE1.str.strip(),format='%d-%b-%Y').dt.strftime('%Y-%m-%d').eq(session).all():
                raise ValueError('Invalid session inside delivery archive')
            for key in ('CLOSE_PRICE','TTL_TRD_QNTY','DELIV_QTY','DELIV_PER'):
                eq[key]=pd.to_numeric(eq[key],errors='coerce')
            m=prices[prices.day.eq(session)].merge(eq,on='symbol',how='left',validate='one_to_one')
            good=(m.TTL_TRD_QNTY.eq(m.volume)&m.volume.gt(0)&(m.close-m.CLOSE_PRICE).abs().le(.00500001)&
                  m.DELIV_QTY.between(0,m.volume)&(m.DELIV_PER-100*m.DELIV_QTY/m.volume).abs().le(.011))
            matched=m.loc[good,['day','symbol','isin','close','volume','DELIV_QTY']].copy()
            matched=matched.assign(delivery_share=matched.DELIV_QTY/matched.volume,
                                   delivery_value_inr=matched.DELIV_QTY*matched.close,
                                   observed_utc=pin['first_observed_utc'],source_sha256=pin['sha256'])
            admitted.append(matched)
            status='reconciled' if len(m) else 'source_available_no_price_reference'
            record.update(status=status,matched=len(matched),reference_rows=len(m),
                          coverage=len(matched)/max(1,len(m)),raw_bytes=len(data))
        except (ValueError,KeyError,OSError,requests.RequestException) as exc:
            failures+=1
            record.update(reason=f'{type(exc).__name__}: {exc}'[:190])
        finally:
            if fresh:
                time.sleep(max(0,2-(time.monotonic()-requested)))
        put(report,dict(planned=len(windows),source_stopped=blocked,records=list(records.values()),complete=False))
        if blocked:
            break
    result=dict(planned=len(windows),source_stopped=blocked,records=list(records.values()),
                elapsed_seconds=round(time.monotonic()-start,2),job=job.status(),complete=True,strict_point_in_time_rows=0)
    if admitted:
        panel=pd.concat(admitted,ignore_index=True)
        partial=LAB/'delivery.partial.parquet'
        panel.to_parquet(partial,index=False,compression='zstd')
        pin=sha256(partial.read_bytes()).hexdigest()
        final=LAB/f'delivery_{pin[:16]}.parquet'
        partial.replace(final)
        result.update(panel=dict(path=str(final),sha256=pin,rows=len(panel),bytes=final.stat().st_size))
    put(report,result)
    print({k:v for k,v in result.items() if k!='records'},flush=True)


if __name__=='__main__':
    main()
