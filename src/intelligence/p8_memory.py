"""Immutable pre-entry scenario vintages and reconciled outcomes."""
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from hashlib import file_digest, sha256
from pathlib import Path
import json
import math
import sqlite3
import time

import numpy as np
import pandas as pd

from .p7_learning import candidate, instant as parse_instant, outcome, readonly
from .daily.calendar import IST

VERSION='phase8-frozen-scenario-v1'
ANCHOR='frozen_alpha_1d_20261129T040637_29332d'
FIELDS=('close','market_ret1','market_ret5','market_ret20','market_vol20','sector_ret5','sector_ret20',
        'sector_relative5','market_relative5','breadth_advancers','breadth_above20','ret1','ret5','ret20','rvol20',
        'vol20','vol_ratio','gap_today','volume_shock','log_turnover','compression5_20','vol_expansion',
        'volatility','average_volume','known_cost_floor','known_quantity','hmm_high_vol','us_ret1','fx_ret1',
        'india_vix','rsi14','momentum_acceleration','liquidity_change','vol_price_divergence')
# Fixed units from the registered definition, never estimated on the forward outcomes.
SCALES=dict(market_ret1=1.5,market_ret5=3.,market_vol20=1.,sector_ret5=3.,
            breadth_advancers=.25,ret5=4.,rvol20=1.,vol20=2.,gap_today=2.)


def instant(value):
    # Indexed receipt timestamps must use one offset for chronological text ordering.
    return parse_instant(value.isoformat() if isinstance(value,datetime) else value).astimezone(timezone.utc)


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)


def sha(path):
    with Path(path).open('rb') as file:
        return file_digest(file,'sha256').hexdigest()


def number(value):
    try:
        result=float(value)
        return result if math.isfinite(result) else None
    except (TypeError,ValueError):
        return None


class Memory:
    def __init__(self,path):
        self.path=Path(path).resolve()

    def initialise(self,connection):
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS scenarios(id TEXT PRIMARY KEY, instrument TEXT NOT NULL,
                day TEXT NOT NULL, known_at TEXT NOT NULL, body TEXT NOT NULL, sha256 TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS scenarios_day ON scenarios(day,instrument);
            CREATE INDEX IF NOT EXISTS scenarios_symbol_day ON scenarios(instrument,day);
            CREATE TABLE IF NOT EXISTS results(id TEXT PRIMARY KEY REFERENCES scenarios(id),
                event_day TEXT NOT NULL, observed_at TEXT NOT NULL, body TEXT NOT NULL, sha256 TEXT NOT NULL);
        """)
        for name in ('scenarios','results'):
            for action in ('UPDATE','DELETE'):
                connection.execute(f"""CREATE TRIGGER IF NOT EXISTS {name}_immutable_{action} BEFORE {action} ON {name}
                    BEGIN SELECT RAISE(ABORT,'immutable scenario evidence'); END""")

    @staticmethod
    def _checked(raw,digest):
        if sha256(raw.encode()).hexdigest()!=digest:
            raise ValueError('Scenario receipt checksum mismatch')
        return json.loads(raw)

    def get(self,instrument,day,as_of):
        cutoff=instant(as_of).isoformat()
        with readonly(self.path) as db:
            result=db.execute('''SELECT body,sha256 FROM scenarios WHERE instrument=? AND day=? AND known_at<=?
                ORDER BY known_at DESC,id LIMIT 1''',(instrument,str(day),cutoff)).fetchone()
        return self._checked(*result) if result is not None else None

    def _history(self,day,cutoff,instrument=None):
        with readonly(self.path) as db:
            raw=db.execute('''SELECT s.body,s.sha256,r.body,r.sha256 FROM scenarios s JOIN results r USING(id)
                    WHERE s.day<? AND r.event_day<? AND s.known_at<=? AND r.observed_at<=?
                      AND (? IS NULL OR s.instrument=?)
                    ORDER BY s.day DESC,s.instrument LIMIT 25000''',
                    (str(day),str(day),cutoff,cutoff,instrument,instrument)).fetchall()
        return [(self._checked(a,b),self._checked(c,d)) for a,b,c,d in raw]

    def similar(self,query,as_of,*,limit=30,same_stock=False):
        if not 1<=limit<=100:raise ValueError('Similarity limit must be between 1 and 100')
        cutoff=instant(as_of)
        if instant(query['known_at'])>cutoff:raise ValueError('Query snapshot has not been observed yet')
        q=query['features']
        scored=[]
        for item,label in self._history(query['day'],cutoff.isoformat(),query['instrument'] if same_stock else None):
            f=item['features']
            common=[k for k in SCALES if q.get(k) is not None and f.get(k) is not None]
            if len(common)<6:continue
            distance=math.sqrt(sum(min(25,((q[k]-f[k])/SCALES[k])**2) for k in common)/len(common))
            scored.append((distance,item,label))
        comparisons=[]
        used=[]
        for distance,item,label in sorted(scored,key=lambda z:(z[0],z[1]['day'],z[1]['instrument'])):
            start=date.fromisoformat(item['day']);end=date.fromisoformat(label['event_day'])
            if any(start<=b and end>=a for a,b in used):continue
            used.append((start,end))
            comparisons.append(dict(instrument=item['instrument'],origin=item['day'],event_day=label['event_day'],
                                    distance=distance,return_pct=label['return_pct'],event_net_pct=label['event_net_pct']))
            if len(comparisons)==limit:break
        return distribution(comparisons,rows_considered=len(scored))


def distribution(comparisons,rows_considered):
    returns=np.array([r['return_pct'] for r in comparisons],dtype=float)
    net=[r['event_net_pct'] for r in comparisons if r['event_net_pct'] is not None]
    result=dict(comparables=len(returns),rows_considered=rows_considered,comparison_rows=comparisons,
                risk='Descriptive examples with non-overlapping windows. No fitted similarity or trade qualification.',
                uncertainty='Insufficient independent events' if len(returns)<20 else 'Empirical percentiles; serial dependence can remain')
    if len(returns):
        result.update(up_frequency=float((returns>0).mean()),mean_pct=float(returns.mean()),min_pct=float(returns.min()),
                      max_pct=float(returns.max()),volatility_pct=float(returns.std(ddof=1)) if len(returns)>1 else None,
                      percentiles=dict(zip(['p10','median','p90'],map(float,np.percentile(returns,[10,50,90])))) if len(returns)>=20 else None,
                      mean_independent_after_cost_event_pct=float(np.mean(net)) if net else None)
    return result


def _write(connection,table,key,fields,value):
    data=canonical(value);digest=sha256(data.encode()).hexdigest()
    previous=connection.execute(f'SELECT sha256 FROM {table} WHERE id=?',(key,)).fetchone()
    if previous is not None:
        if previous[0]!=digest:raise ValueError(f'Research id changed content: {key}')
        return 0
    params=(key,*fields,data,digest)
    connection.execute(f"INSERT INTO {table} VALUES ({','.join('?' for _ in params)})",params)
    return 1


def ingest(runtime,output,as_of,deadline,lookback_days=30):
    """Import genuine signed forecasts. Label admission reuses Phase 7's independent maturity proof."""
    runtime=Path(runtime).resolve();output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    cutoff=instant(as_of);today=cutoff.astimezone(IST).date()
    memory=Memory(output/'scenarios.sqlite3')
    blocked={};added=settled=seen=0;deferred=0

    @lru_cache(maxsize=12)
    def snapshot(name,digest):
        path=Path(name).resolve()
        if not any(path.is_relative_to(runtime/p) for p in ('daily/inputs','phase6/inputs')) or path.stat().st_size>25_000_000:
            raise ValueError('Feature snapshot outside reviewed storage')
        if sha(path)!=digest:raise ValueError('Frozen features failed checksum')
        frame=pd.read_parquet(path)
        names=['instrument','origin_time','source_version']+[k for k in FIELDS if k in frame]
        return frame[names].set_index('instrument',verify_integrity=True).to_dict('index')

    with (readonly(runtime/'phase6/shadow.sqlite3') as predictions,
          readonly(runtime/'intelligence/research.sqlite3') as sources,
          closing(sqlite3.connect(memory.path,timeout=8)) as db,db):
        memory.initialise(db)
        predictions.row_factory=sources.row_factory=sqlite3.Row
        records=predictions.execute("""SELECT 'phase6' ledger,1 horizon,p.*,o.body outcome,o.observed_at,
               o.source_version outcome_version,o.sha256 outcome_sha FROM predictions p
               LEFT JOIN outcomes o ON p.id=o.prediction_id
               WHERE p.model_id=? AND p.target='close_1' AND substr(p.data_asof,1,10) BETWEEN ? AND ?
               ORDER BY p.data_asof DESC,p.instrument LIMIT 40000""",
               (ANCHOR,str(today-timedelta(days=lookback_days)),str(today))).fetchall()
        identifiers=sorted({r['source_version'] for r in records})
        versions={}
        for offset in range(0,len(identifiers),500):
            ids=identifiers[offset:offset+500]
            placeholders=','.join('?' for _ in ids)
            found=sources.execute(f"""SELECT id,instrument,timeframe,observed_at,price_basis,sha256,source
                FROM versions WHERE timeframe='1d' AND id IN ({placeholders})""",ids)
            versions.update((row['id'],dict(row)) for row in found)
        for record in records:
            if time.monotonic()>=deadline:
                deferred=len(records)-seen
                break
            seen+=1
            row=dict(record)
            try:
                b,origin,due,p=candidate(row,cutoff,today)
                created=instant(row['created_at'])
                if created>=due-timedelta(minutes=15):raise ValueError('Recorded after the legitimate cutoff')
                version=versions[row['source_version']]
                if version['instrument']!=row['instrument'] or instant(version['observed_at'])>created:
                    raise ValueError('Source version postdates forecast')
                item=snapshot(b['input_snapshot_path'],b['input_snapshot_sha256'])[row['instrument']]
                if (item['source_version']!=row['source_version'] or
                    pd.Timestamp(item['origin_time'])!=pd.Timestamp(row['data_asof'])):
                    raise ValueError('Feature row identity mismatch')
                features={k:number(item.get(k)) for k in FIELDS}
                lineage=b.get('feature_provenance',{})
                if lineage and instant(lineage['benchmark_observed_at'])>created:
                    raise ValueError('Benchmark postdates forecast')
                payload=dict(version=VERSION,origin_time=row['data_asof'],day=str(origin),instrument=row['instrument'],
                    known_at=created.isoformat(),entry_at=due.isoformat(),cutoff_at=(due-timedelta(minutes=15)).isoformat(),
                    sector=b.get('sector'),features=features,
                    feature_freshness='current at the recorded origin; external series retain their original availability limitations',
                    missing=[k for k,v in features.items() if v is None],source=version,
                    publication_status='provider observation verified; historical publication vintage unavailable',
                    benchmark_version=lineage.get('benchmark_version'),calendar_version=lineage.get('calendar_sha256'),
                    benchmark_window_calendar_complete=lineage.get('benchmark_window_calendar_complete'),
                    feature_code_sha256=lineage.get('feature_code_sha256'),input_sha256=b['input_snapshot_sha256'],
                    forecast_sha256=row['sha256'],probability=p,expected_return_pct=b.get('expected_target_return_pct'),
                    record_id=row['id'],qualified=False)
            except (ValueError,KeyError,TypeError,FileNotFoundError) as error:
                why=str(error)[:100];blocked[why]=blocked.get(why,0)+1
                continue
            added+=_write(db,'scenarios',row['id'],(row['instrument'],str(origin),created.isoformat()),payload)
            if row['outcome'] is None:continue
            try:
                label=outcome(row,b,origin,due,cutoff,today)
                if label is None:continue
                actual,proof_hashes,event_day=label
                scenario=actual.get('execution_scenario',{})
                result=dict(event_day=event_day,observed_at=instant(row['observed_at']).isoformat(),return_pct=actual['actual_target_return_pct'],
                    direction=int(actual['label']),event_net_pct=number(scenario.get('net_return_pct')) if scenario.get('available') else None,
                    execution_status=scenario.get('status'),outcome_sha256=row['outcome_sha'],independent_source_sha256=proof_hashes)
            except (ValueError,KeyError,TypeError) as error:
                why=str(error)[:100];blocked[why]=blocked.get(why,0)+1
                continue
            settled+=_write(db,'results',row['id'],(event_day,result['observed_at']),result)
        n,dates=db.execute('SELECT count(*),count(DISTINCT day) FROM scenarios').fetchone()
        y,origins=db.execute('SELECT count(*),count(DISTINCT s.day) FROM scenarios s JOIN results r USING(id)').fetchone()
    return dict(seen=seen,new_scenarios=added,new_results=settled,scenarios=n,origin_dates=dates,
                settled=y,settled_origin_dates=origins,blocked=blocked,deferred=deferred,
                window_days=lookback_days,training=False)
