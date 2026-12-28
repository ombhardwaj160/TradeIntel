"""Atomic schema validation for sourced institutional/news inputs."""
import csv
from io import StringIO
import json
import math
from src.quant.core import instant


def import_evidence(store,text):
    if len(text)>5_000_000: raise ValueError('Evidence import exceeds 5 MB')
    rows=list(csv.DictReader(StringIO(text)))
    validated=[]
    for r in rows:
        kind=r['kind'];instrument=r['instrument'].upper();p=json.loads(r['payload_json'])
        if kind not in ('delivery','bulk','block','fii_dii','news'): raise ValueError('Unsupported evidence kind')
        if not r['source'].strip() or instant(r['asof'])>instant(r['published_at']): raise ValueError('Source/publication chronology is required')
        if kind=='fii_dii':
            if instrument!='MARKET': raise ValueError('FII/DII aggregates cannot be attributed to an individual stock')
            for k in ('fii_net_crore','dii_net_crore'):
                if not math.isfinite(float(p[k])): raise ValueError('Invalid market flow')
            p['provisional']=bool(p.get('provisional',True))
        elif kind=='delivery':
            if not 0<=float(p['delivery_pct'])<=100 or float(p['delivery_quantity'])<0: raise ValueError('Invalid delivery values')
        elif kind in ('bulk','block'):
            if not p.get('participant') or p['side'] not in ('BUY','SELL') or float(p['quantity'])<=0 or float(p['price'])<=0: raise ValueError('Invalid disclosed deal')
        elif kind=='news':
            if not p.get('headline') or len(p['headline'])>4000: raise ValueError('A bounded sourced headline is required')
        if kind!='fii_dii' and not instrument.startswith(('NSE:','BSE:')): raise ValueError('Exchange-prefixed instrument required')
        validated.append((kind,instrument,r['asof'],r['published_at'],r['source'],p))
    # Validate the entire batch before any write (including current clock rules).
    from datetime import datetime,timezone
    now=datetime.now(timezone.utc)
    for _,_,asof,pub,_,_ in validated:
        if instant(pub)>now or instant(asof)>now: raise ValueError('Future evidence is not accepted')
    for args in validated: store.event(*args)
    return len(validated)
