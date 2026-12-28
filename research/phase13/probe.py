"""Small official endpoint samples. Keep responses and observation receipts on D:."""
from datetime import datetime,timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time
from urllib.parse import urlencode,urlsplit

HERE=Path(__file__).resolve().parent
P11=HERE.parent/'phase11'
APP=HERE.parents[1]
ROOT=Path(os.environ.get('TRADEINTEL_RUNTIME',str(APP/'runtime')))/'phase10/lab_a/phase13'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def put(path,doc):
    path=Path(path)
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(doc,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(path)


def url(base,**params):
    return base+'?'+urlencode(params)


def urls(spec):
    n='https://www.nseindia.com/api/'
    for symbol,code in spec['issuers'].items():
        yield symbol+'_nse',url(n+'corporate-announcements',index='equities',symbol=symbol,from_date='19-04-2021',to_date='30-07-2021')
        yield symbol+'_results',url(n+'corporates-financial-results',index='equities',symbol=symbol,period='Quarterly',from_date='01-01-2020',to_date='30-07-2021')
        yield symbol+'_bse',url('https://api.bseindia.com/BseIndiaAPI/api/AnnSubCategoryGetData/w',
            pageno=1,strCat='-1',strPrevDate='20210419',strScrip=code,strSearch='P',strToDate='20210730',strType='C',subcategory='-1')
    for kind in ('bulk','block'):
        yield kind,url(n+f'historical/{kind}-deals',**{'from':'08-07-2021','to':'16-07-2021'})
    yield 'actions',url(n+'corporates-corporateActions',index='equities',symbol='TCS',from_date='19-04-2021',to_date='30-07-2021')
    yield 'TCS_bse_attachment','https://www.bseindia.com/xml-data/corpfiling/AttachHis/4b3a8de7-b8f2-471b-97b2-f7f25cc88ed9.pdf'
    yield 'india_vix_archive','https://nsearchives.nseindia.com/content/indices/ind_close_all_09072021.csv'
    for name in ('SP500','NASDAQCOM','VIXCLS','DEXINUS','DCOILBRENTEU'):
        yield name,url('https://alfred.stlouisfed.org/graph/alfredgraph.csv',id=name,
                       cosd='2021-04-12',coed='2021-07-30',vintage_date='2021-08-06')


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--alternate',action='store_true')
    options=parser.parse_args()
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_MAX_THREADS'):
        os.environ[key]='2'
    sys.path.insert(0,str(APP))
    from src.intelligence.research_job_guard import ResearchJob
    job=ResearchJob(4*2**30)
    import psutil
    import requests
    proc=psutil.Process()
    proc.cpu_affinity(proc.cpu_affinity()[:2])
    spec=read(HERE/'DESIGN.json')
    folder=ROOT/'raw'
    folder.mkdir(parents=True,exist_ok=True)
    checkpoint=HERE/('ALTERNATE_PROBE_RECEIPT.json' if options.alternate else 'PROBE_RECEIPT.json')
    out=read(checkpoint)['sources'] if checkpoint.exists() else {}
    stopped={urlsplit(v['source']).hostname for v in out.values() if v.get('http') in (401,403,429)}
    candidates=list(urls(spec))
    if options.alternate:
        candidates=[(key,endpoint.replace('www.nseindia.com','www.nseindia.in'))
                    for key,endpoint in candidates if 'www.nseindia.com/api/' in endpoint]
        candidates.append(('TCS_nse_attachment','https://nsearchives.nseindia.com/corporate/TCS_08072021184708_SEFiling.pdf'))
        candidates.append(('TCS_nse_previous_attachment','https://nsearchives.nseindia.com/corporate/TCS_12042021184708_SEfilingPg1and2.pdf'))
        candidates.append(('TCS_nse_yearago_attachment','https://nsearchives.nseindia.com/corporate/TCS_09072020175225_SEFiling.pdf'))
        candidates.append(('TCS_issuer_yearago_release','https://www.tcs.com/content/dam/tcs/investor-relations/financial-statements/2020-21/q1/IND%20AS/Press%20Release%20-%20INR.pdf'))
        from datetime import date,timedelta
        for i in range(15):
            cutoff=date(2021,4,19)+timedelta(days=i*7)
            vintage=cutoff-timedelta(days=2)
            candidates.append((f'vix_{cutoff}',url('https://alfred.stlouisfed.org/graph/alfredgraph.csv',
                id='VIXCLS',cosd=str(vintage-timedelta(days=14)),coed=str(vintage),vintage_date=str(vintage))))
    for key,endpoint in candidates:
        if key in out and out[key].get('outcome')!='skipped_host':
            continue
        began=time.monotonic()
        row=dict(source=endpoint,outcome='unavailable',clock=None)
        out[key]=row
        host=urlsplit(endpoint).hostname
        if host in stopped:
            row['outcome']='skipped_host'
            continue
        try:
            headers={'User-Agent':'TradeIntel-Research/1.0','Accept':'application/json,text/csv,application/pdf'}
            with requests.get(endpoint,headers=headers,allow_redirects=False,stream=True,timeout=(6,12)) as response:
                row.update(http=response.status_code,content_type=response.headers.get('Content-Type',''))
                if response.status_code in (401,403,429):
                    stopped.add(host)
                if response.status_code!=200:
                    continue
                raw=bytearray()
                for part in response.iter_content(16384):
                    raw.extend(part)
                    if len(raw)>spec['source_limits']['max_bytes_each'] or time.monotonic()-began>25:
                        raise ValueError('Bounded HTTP download exceeded')
            observed=datetime.now(timezone.utc).isoformat()
            digest=sha256(raw).hexdigest()
            path=folder/(key+'_'+digest[:20]+'.raw')
            if not path.exists():
                with path.open('xb') as stream:
                    stream.write(raw)
            row.update(hash=digest,path=str(path),bytes=len(raw),observed_utc=observed,outcome='response_recorded')
        except (OSError,ValueError,requests.RequestException) as exc:
            row['reason']=str(exc)[:180]
        finally:
            put(checkpoint,dict(sources=out,complete=False,job=job.status()))
            time.sleep(max(0,2-(time.monotonic()-began)))
    put(checkpoint,dict(sources=out,complete=True,job=job.status()))
    print({k:(x.get('http'),x['outcome'],x.get('bytes')) for k,x in out.items()},flush=True)


if __name__=='__main__':
    main()
