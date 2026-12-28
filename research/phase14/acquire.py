"""Nested, bounded NSE issuer expansion using a fixed dated archive universe."""
import csv
from datetime import datetime,timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
APP=HERE.parents[1]
ROOT=Path(os.environ.get('TRADEINTEL_RUNTIME',str(APP/'runtime')))/'phase10/lab_a/phase14'
WORK=HERE.parent


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    from hashlib import file_digest
    with Path(path).open('rb') as handle:
        return file_digest(handle,'sha256').hexdigest()


def put(path,doc):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(doc,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(path)


def freeze_universe(design):
    import pandas as pd
    previous=WORK/'phase11'
    archive=read(previous/'PHASE11_ARCHIVE_RECEIPT_2021.json')
    if digest(archive['path'])!=archive['sha256']:
        raise ValueError('Saved historical parent hash mismatch')
    sessions=read(previous/'NSE_ARCHIVE_SLATE_2021.json')['regular']
    end=sessions.index(design['universe_anchor'])
    history=sessions[end-19:end+1]
    bars=pd.read_parquet(archive['path'],filters=[('day','in',history)])
    bars=bars[bars['isin'].str.startswith('INE') & ~bars.duplicated(['day','isin'],keep=False)].sort_values('day')
    bars=bars.assign(value=bars.close*bars.volume)
    g=bars.groupby(['symbol','isin'],sort=True)
    bars['previous']=g.close.shift(1)
    bars['edge']=bars.previous.isna()|(bars.previous-bars.official_previous_close).abs().le(.00500001)
    stats=bars.groupby(['symbol','isin']).agg(days=('day','nunique'),value=('value','mean'),
        coherent=('edge','all'),liquid=('volume','min')).reset_index()
    stats=stats[stats.days.eq(20)&stats.coherent&(stats.liquid.gt(0))&~stats.symbol.isin(['TCS','INFY','RELIANCE'])].copy()
    stats['quintile']=pd.qcut(stats.value.rank(method='first'),5,labels=False)+1
    stats['ordering']=stats['isin'].map(lambda z:sha256(('tradeintel14:'+z).encode()).hexdigest())
    groups=[g.sort_values(['ordering','isin']).head(50).to_dict(orient='records') for _,g in stats.groupby('quintile',sort=True)]
    if len(groups)!=5 or any(len(g)<50 for g in groups):
        raise ValueError('Insufficient eligible issuers across all five strata')
    cohort=[]
    for i in range(50):
        for group in groups:
            item=group[i]
            cohort.append(dict(symbol=item['symbol'],isin=item['isin'],quintile=item['quintile'],
                prior_adv_value_inr=item['value'],first_stage='A' if i<5 else 'B' if i<20 else 'C'))
    keys={(r['symbol'],r['isin']) for r in cohort}
    assert len(keys)==250 and len({a for a,_ in keys})==250
    return dict(design_sha256=digest(HERE/'DESIGN.json'),historical_archive_sha256=archive['sha256'],
                slate=history,eligible_population=len(stats),registered=cohort)


def admitted(record,symbol,isin,first,last):
    try:
        pub=datetime.strptime(record['exchdisstime'],'%d-%b-%Y %H:%M:%S')
        submitted=record.get('an_dt')
        earlier=datetime.strptime(submitted,'%d-%b-%Y %H:%M:%S') if submitted else pub
    except (KeyError,ValueError,TypeError):
        return False
    return record.get('symbol')==symbol and record.get('sm_isin')==isin and first<=pub.date().isoformat()<=last and earlier<=pub


def stage_ok(rows):
    successful=[r for r in rows if r['status']=='available']
    total=sum(r['records'] for r in successful)
    kept=sum(r['admitted'] for r in successful)
    return len(successful)>=.90*len(rows) and total>0 and kept>=.90*total


def main():
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_MAX_THREADS'):
        os.environ[key]='2'
    sys.path.insert(0,str(APP))
    from src.intelligence.research_job_guard import ResearchJob
    job=ResearchJob(4*2**30)
    import psutil
    import requests
    from urllib.parse import urlencode
    proc=psutil.Process()
    proc.cpu_affinity(proc.cpu_affinity()[:2])
    spec=read(HERE/'DESIGN.json')
    folder=ROOT/'raw'
    folder.mkdir(parents=True,exist_ok=True)
    universe=HERE/'UNIVERSE.json'
    if not universe.exists():
        put(universe,freeze_universe(spec))
    frozen=read(universe)
    if frozen['design_sha256']!=digest(HERE/'DESIGN.json'):
        raise ValueError('Frozen issuer design changed')
    path=HERE/'ACQUISITION.json'
    first,last=spec['period']
    started=datetime.now(timezone.utc)
    before=read(path) if path.exists() else {'started_utc':started.isoformat(),'items':{}}
    started=datetime.fromisoformat(before['started_utc'])
    items=before['items']
    reason=before.get('stop_reason')
    if before.get('complete'):
        raise ValueError('Acquisition already reached its configured terminal checkpoint')
    failures=0
    audit=[]
    for n in spec['stage_sizes']:
        for index,row in enumerate(frozen['registered'][:n],1):
            if reason:
                break
            s=row['symbol']
            if s in items:
                continue
            if (datetime.now(timezone.utc)-started).total_seconds()>=spec['resource']['wall_seconds']-90:
                reason='60 minute research budget'
                break
            params=dict(index='equities',symbol=s,from_date='19-04-2021',to_date='30-07-2021')
            url='https://www.nseindia.in/api/corporate-announcements?'+urlencode(params)
            item=dict(row,source=url,status='unavailable',records=0,admitted=0)
            began=time.monotonic()
            try:
                with requests.get(url,stream=True,timeout=(6,12),allow_redirects=False,
                                  headers={'User-Agent':'TradeIntel-Research/1.0','Accept':'application/json'}) as response:
                    item['http']=response.status_code
                    if response.status_code in (401,403,429):
                        reason=f'Exchange access response HTTP {response.status_code}'
                    if response.status_code!=200:
                        raise ValueError(f'HTTP {response.status_code}')
                    payload=bytearray()
                    for chunk in response.iter_content(16384):
                        payload.extend(chunk)
                        if len(payload)>2500000 or time.monotonic()-began>25:
                            raise ValueError('Bounded payload exceeded')
                published=datetime.now(timezone.utc).isoformat()
                data=json.loads(payload)
                if isinstance(data,dict):
                    data=data.get('data')
                if not isinstance(data,list) or any(not isinstance(r,dict) for r in data):
                    raise ValueError('Unexpected archive structure')
                checksum=sha256(payload).hexdigest()
                dest=folder/f'{checksum}.json'
                if not dest.exists():
                    with dest.open('xb') as file:
                        file.write(payload)
                item.update(status='available',sha256=checksum,path=str(dest),first_observed_utc=published,
                            bytes=len(payload),records=len(data),
                            admitted=sum(admitted(r,s,row['isin'],first,last) for r in data))
                failures=0
            except (ValueError,OSError,requests.RequestException) as exc:
                failures+=1
                item['reason']=str(exc)[:160]
                if failures>=4 and not reason:
                    reason='Four consecutive source errors'
            finally:
                items[s]=item
                put(path,dict(started_utc=started.isoformat(),items=items,stop_reason=reason,complete=False))
                time.sleep(max(0,2-(time.monotonic()-began)))
            if index%25==0 or reason:
                print(f'{index} issuers attempted; last {item["status"]}; {reason or "continuing"}',flush=True)
        tested=[items[x['symbol']] for x in frozen['registered'][:n] if x['symbol'] in items]
        gate=len(tested)==n and stage_ok(tested)
        audit.append(dict(target=n,attempted=len(tested),passed=gate))
        if reason or not gate:
            reason=reason or f'Quality gate failed at target {n}'
            break
    result=dict(started_utc=started.isoformat(),items=items,stop_reason=reason,complete=True,stages=audit,
                job=job.status(),wall_seconds=(datetime.now(timezone.utc)-started).total_seconds())
    put(path,result)
    print({k:v for k,v in result.items() if k!='items'},flush=True)


if __name__=='__main__':
    main()
