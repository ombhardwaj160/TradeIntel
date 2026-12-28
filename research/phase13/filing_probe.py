"""Acquire a bounded, verified subset of links from authenticated NSE result metadata."""
from datetime import datetime,timezone
from hashlib import sha256
import os
from pathlib import Path
import sys
import time
from urllib.parse import urlsplit

from probe import APP,HERE,ROOT,put,read

PERIODS={'31-Mar-2020','30-Jun-2020','31-Mar-2021','30-Jun-2021'}


def picks(source):
    rows=read(source)
    if isinstance(rows,dict):
        rows=rows['data']
    seen=set()
    for row in sorted(rows,key=lambda x: datetime.strptime(x['exchdisstime'],'%d-%b-%Y %H:%M:%S') if x.get('exchdisstime') else datetime.max):
        p=row['toDate']
        if p not in PERIODS or p in seen or not (row['consolidated']=='Consolidated' and row['cumulative']=='Non-cumulative'
                                               and row.get('exchdisstime') and row.get('xbrl')):
            continue
        link=urlsplit(row['xbrl'])
        if link.scheme!='https' or link.hostname not in {'nsearchives.nseindia.in','nsearchives.nseindia.com'} or not link.path.startswith('/corporate/xbrl/'):
            continue
        seen.add(p)
        yield row


def main():
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_MAX_THREADS'):
        os.environ[name]='2'
    sys.path.insert(0,str(APP))
    from src.intelligence.research_job_guard import ResearchJob
    job=ResearchJob(4*2**30)
    import requests
    import psutil
    proc=psutil.Process()
    proc.cpu_affinity(proc.cpu_affinity()[:2])
    src=read(HERE/'ALTERNATE_PROBE_RECEIPT.json')['sources']
    target=HERE/'FILING_PROBE_RECEIPT.json'
    receipts=read(target)['records'] if target.exists() else {}
    blocked={urlsplit(v['source']).hostname for v in receipts.values() if v.get('http') in (401,403,429)}
    for symbol in read(HERE/'DESIGN.json')['issuers']:
        item=src[symbol+'_results']
        if not item.get('path'):
            continue
        raw=Path(item['path'])
        assert sha256(raw.read_bytes()).hexdigest()==item['hash']
        for data in picks(raw):
            key=symbol+'_'+data['toDate']
            if key in receipts:
                continue
            url=data['xbrl']
            row=dict(symbol=symbol,period_end=data['toDate'],period_start=data['fromDate'],isin=data['isin'],
                     published_ist=data['exchdisstime'],provider_id=data['seqNumber'],source=url,
                     metadata_sha256=item['hash'],status='unavailable')
            receipts[key]=row
            host=urlsplit(url).hostname
            if host in blocked:
                row['status']='host_denied'
                continue
            started=time.monotonic()
            try:
                with requests.get(url,timeout=(6,12),allow_redirects=False,stream=True,
                                  headers={'User-Agent':'TradeIntel-Research/1.0'}) as response:
                    row['http']=response.status_code
                    if response.status_code in (401,403,429):
                        blocked.add(host)
                    if response.status_code!=200:
                        continue
                    body=bytearray()
                    for chunk in response.iter_content(16384):
                        body.extend(chunk)
                        if len(body)>2000000 or time.monotonic()-started>25:
                            raise ValueError('Bounded filing size/time exceeded')
                pin=sha256(body).hexdigest()
                path=ROOT/'raw'/f'{key}_{pin[:16]}.xml'
                if not path.exists():
                    with path.open('xb') as f: f.write(body)
                row.update(status='archived',path=str(path),sha256=pin,bytes=len(body),
                           observed_utc=datetime.now(timezone.utc).isoformat())
            except (ValueError,OSError,requests.RequestException) as exc:
                row['reason']=str(exc)[:180]
            finally:
                put(target,dict(records=receipts,complete=False,job=job.status()))
                time.sleep(max(0,2-(time.monotonic()-started)))
    put(target,dict(records=receipts,complete=True,job=job.status()))
    print({k:(r['status'],r.get('http')) for k,r in receipts.items()},flush=True)


if __name__=='__main__':
    main()
