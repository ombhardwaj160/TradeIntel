"""Low-rate public observations for the briefing. No forecast feature admission."""
from datetime import datetime, timezone, timedelta
from hashlib import sha256
from io import StringIO
from pathlib import Path
import csv
import json
import math
import re
import time
import xml.etree.ElementTree as ET
import requests

from src.intelligence.daily.state import atomic_json

FX_URL='https://fred.stlouisfed.org/graph/fredgraph.csv?id=DEXINUS'
NEWS_URL='https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms'


def fetch_public(url,deadline,get=requests.get):
    if url not in (FX_URL,NEWS_URL):raise ValueError('Unreviewed public feed')
    for attempt in range(2):
        if time.monotonic()+7>=deadline:raise TimeoutError('Public-feed deadline reached')
        with get(url,timeout=(3,5),stream=True,allow_redirects=False,
                 headers={'User-Agent':'TradeIntel-Research/1.0'}) as response:
            if response.status_code==200:
                buffer=bytearray()
                for chunk in response.iter_content(32768):
                    buffer.extend(chunk)
                    if len(buffer)>1_000_000 or time.monotonic()>=deadline:
                        raise ValueError('Public-feed size or time limit')
                return bytes(buffer)
            if response.status_code not in (502,503,504) or attempt:
                raise ValueError(f'HTTP {response.status_code}')
        time.sleep(.25)


def parse_fx(raw):
    rows=csv.DictReader(StringIO(raw.decode('utf-8-sig')))
    if rows.fieldnames!=['observation_date','DEXINUS']:raise ValueError('Unexpected FRED CSV schema')
    values={}
    for row in rows:
        try:value=float(row['DEXINUS'])
        except (TypeError,ValueError):continue
        effective=datetime.fromisoformat(row['observation_date']).date()
        if not math.isfinite(value) or value<=0 or effective in values:
            raise ValueError('Invalid or duplicate FRED observation')
        values[effective]=value
    return sorted(values.items())[-2:]


def collect(runtime,deadline,*,intake=True):
    root=Path(runtime)/'phase7/public'
    root.mkdir(parents=True,exist_ok=True)
    result={}
    for name,url in [('usdinr',FX_URL),('publisher_news',NEWS_URL)]:
        if name=='publisher_news' and not intake:continue
        marker=root/(name+'_latest.json')
        if marker.is_file():
            previous=json.loads(marker.read_text(encoding='utf-8'))
            if datetime.now(timezone.utc)-datetime.fromisoformat(previous['checked_at'])<timedelta(hours=4):
                result[name]=dict(previous,reused=True)
                continue
        try:
            raw=fetch_public(url,deadline)
            observed=datetime.now(timezone.utc)
            digest=sha256(raw).hexdigest()
            if name=='usdinr':
                values=parse_fx(raw)
                if len(values)!=2 or values[-1][0]>observed.date():raise ValueError('Missing or future FRED reference dates')
                file=root/(digest+'.csv')
                if not file.exists():
                    temp=file.with_suffix('.tmp')
                    temp.write_bytes(raw)
                    temp.replace(file)
                snapshot=root/(digest+'.json')
                if not snapshot.exists():
                    atomic_json(snapshot,dict(source=url,first_observed_at=observed.isoformat(),sha256=digest,rows=2))
                result[name]=dict(status='observed',observation_date=str(values[-1][0]),rows=2,snapshot=snapshot.name)
            else:
                # No external links or attachments are opened. XML size is bounded above.
                if b'<!DOCTYPE' in raw.upper() or b'<!ENTITY' in raw.upper():raise ValueError('Unsafe XML declaration')
                # Guarded: DTD and ENTITY declarations explicitly rejected above.
                items=ET.fromstring(raw).findall('.//item')  # nosec B314
                if not items or len(items)>500:raise ValueError('Unexpected publisher RSS schema')
                from src.intelligence.selective.intake import save_snapshot
                archived=save_snapshot('financial_news_rss',url,raw,'Publisher times are retained in each item',len(items))
                result[name]=dict(status='observed',rows=len(items),snapshot_sha256=archived['sha256'])
        except (OSError,ValueError,ET.ParseError,requests.RequestException) as exc:
            result[name]=dict(status='unavailable',error=str(exc)[:180],rows=0)
        result[name]['checked_at']=datetime.now(timezone.utc).isoformat()
        atomic_json(marker,result[name])
    return result


def fx_context(runtime,cutoff):
    root=Path(runtime)/'phase7/public'
    candidates=[]
    snapshots=(p for p in root.glob('*.json') if re.fullmatch('[a-f0-9]{64}',p.stem))
    for path in sorted(snapshots,key=lambda p:p.stat().st_mtime,reverse=True)[:32]:
        row=json.loads(path.read_text(encoding='utf-8'))
        if row['sha256']!=path.stem:raise ValueError('FRED receipt checksum identity mismatch')
        observed=datetime.fromisoformat(row['first_observed_at'])
        if observed<=cutoff:candidates.append((observed,row))
    if not candidates:return None
    observed,row=max(candidates,key=lambda item:item[0])
    raw=(root/(row['sha256']+'.csv')).read_bytes()
    if sha256(raw).hexdigest()!=row['sha256'] or row['source']!=FX_URL:
        raise ValueError('FRED reference snapshot integrity failure')
    values=parse_fx(raw)
    day,fx=values[-1]
    return dict(status='stale' if (cutoff.date()-day).days>4 else 'delayed',value=fx,
                return_1d=fx/values[-2][1]-1,source=row['source'],effective_date=str(day),
                available_at=observed.isoformat(),snapshot_sha256=row['sha256'],
                timestamp_policy='First observed weekly H.10 release. Historical publication time is unavailable.')
