"""Immutable Parquet versions and point-in-time availability metadata.

Historical prices acquired today are useful for retrospective research. They
are never described as an archive that was already known years ago.
"""
from contextlib import contextmanager
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import uuid

import numpy as np
import pandas as pd
from src.quant.core import canonical,digest,instant
from src.intelligence.paths import ResearchPaths

REQUIRED=('timestamp','open','high','low','close','volume')


def validate_candles(frame,timeframe='1d'):
    if timeframe not in ('1d','5m'):raise ValueError('Store supports observed daily or five-minute candles')
    if not set(REQUIRED).issubset(frame) or frame.empty:raise ValueError('Nonempty sourced OHLCV required')
    d=frame[list(REQUIRED)].copy()
    stamps=[pd.Timestamp(v) for v in d.timestamp]
    if any(v.tzinfo is None for v in stamps):raise ValueError('Naive candle timestamps are not accepted')
    d['timestamp']=pd.to_datetime(d.timestamp,utc=True)
    if d.timestamp.duplicated().any() or not d.timestamp.is_monotonic_increasing:raise ValueError('Duplicate or unsorted candles')
    if timeframe=='1d' and d.timestamp.dt.tz_convert('Asia/Kolkata').dt.date.duplicated().any():raise ValueError('Duplicate daily trading session')
    values=d[list(REQUIRED[1:])].apply(pd.to_numeric,errors='raise')
    if not np.isfinite(values).all().all() or (values[['open','high','low','close']]<=0).any().any() or (values.volume<0).any():raise ValueError('Missing, negative or nonfinite market values')
    if ((values.high<values[['open','low','close']].max(axis=1))|(values.low>values[['open','high','close']].min(axis=1))).any():raise ValueError('OHLC range is inconsistent')
    d[list(REQUIRED[1:])]=values.astype(float)
    local=d.timestamp.dt.tz_convert('Asia/Kolkata')
    if timeframe=='5m':
        minutes=local.dt.hour*60+local.dt.minute
        if ((minutes<555)|(minutes>=930)|(minutes%5!=0)).any():raise ValueError('Intraday candle outside regular Indian cash session or five-minute grid')
        if (local.dt.dayofweek>=5).any():raise ValueError('Weekend intraday session requires an explicit special-session adapter')
    gaps=int((d.timestamp.diff().dt.total_seconds()>10*86400).sum()) if timeframe=='1d' else int(((d.timestamp.diff().dt.total_seconds()>300)&(local.dt.date==local.shift().dt.date)).sum())
    returns=d.close.pct_change()
    return d,dict(rows=len(d),duplicates=0,invalid=0,zero_volume=int((d.volume<=0).sum()),large_gaps=gaps,
                  suspicious_price_jumps=int((returns.abs()>.45).sum()),calendar_verified=False,
                  note='No missing candle is filled. Gaps and possible action/basis changes require review.')


class MarketArchive:
    def __init__(self,paths=None):
        self.paths=(paths or ResearchPaths.default()).prepare()
        with self.connect() as c:
            c.executescript('''
            CREATE TABLE IF NOT EXISTS versions(
              id TEXT PRIMARY KEY,instrument TEXT NOT NULL,timeframe TEXT NOT NULL,
              observed_at TEXT NOT NULL,source TEXT NOT NULL,provider TEXT NOT NULL,
              price_basis TEXT NOT NULL,path TEXT NOT NULL,sha256 TEXT NOT NULL,
              metadata TEXT NOT NULL,UNIQUE(instrument,timeframe,sha256));
            CREATE INDEX IF NOT EXISTS ix_versions ON versions(instrument,timeframe,observed_at);
            CREATE TABLE IF NOT EXISTS memberships(
              id TEXT PRIMARY KEY,name TEXT NOT NULL,effective_at TEXT NOT NULL,
              published_at TEXT,observed_at TEXT NOT NULL,source TEXT NOT NULL,
              verified_publication INTEGER NOT NULL,rows TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS evidence(
              id TEXT PRIMARY KEY,kind TEXT NOT NULL,instrument TEXT NOT NULL,
              effective_at TEXT NOT NULL,published_at TEXT,observed_at TEXT NOT NULL,
              verified_publication INTEGER NOT NULL,source TEXT NOT NULL,payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS reconciliation(
              id TEXT PRIMARY KEY,instrument TEXT NOT NULL,session TEXT NOT NULL,
              observed_at TEXT NOT NULL,payload TEXT NOT NULL);
            ''')
            for t in ('versions','memberships','evidence','reconciliation'):
                for op in ('UPDATE','DELETE'):
                    c.execute(f"CREATE TRIGGER IF NOT EXISTS immutable_{t}_{op} BEFORE {op} ON {t} BEGIN SELECT RAISE(ABORT,'append-only archive'); END")

    @contextmanager
    def connect(self):
        c=sqlite3.connect(self.paths.database,timeout=30);c.row_factory=sqlite3.Row
        c.execute('PRAGMA journal_mode=WAL');c.execute('PRAGMA foreign_keys=ON')
        try:
            with c:yield c
        finally:c.close()

    def commit(self,frame,instrument,timeframe,provider,source,price_basis='unknown',metadata=None):
        if not re.fullmatch(r'(NSE|BSE|GLOBAL):[A-Z0-9&_.^=:-]{1,50}',instrument):raise ValueError('Invalid canonical instrument')
        if not source or not provider:raise ValueError('Source and provider required')
        if price_basis not in ('as_traded','provider_split_adjusted','total_return_adjusted','unknown'):raise ValueError('Price basis must be explicit')
        d,health=validate_candles(frame,timeframe)
        now=datetime.now(timezone.utc).isoformat()
        known=pd.to_datetime(d.timestamp,utc=True)
        if not instrument.startswith('GLOBAL:'):
            known=known.dt.tz_convert('Asia/Kolkata').dt.normalize()+pd.Timedelta(hours=16) if timeframe=='1d' else known+pd.Timedelta(minutes=5)
        if (known>pd.Timestamp(now)).any():raise ValueError('Future or unfinished candles cannot enter the observed archive')
        record=dict(metadata or {},health=health,instrument=instrument,timeframe=timeframe,provider=provider,source=source,
                    price_basis=price_basis,rows=len(d),first=d.timestamp.iloc[0].isoformat(),last=d.timestamp.iloc[-1].isoformat(),
                    observed_at=now,point_in_time_historical=False)
        content=hashlib.sha256(pd.util.hash_pandas_object(d,index=False).to_numpy().tobytes()).hexdigest()
        ident=digest(dict(instrument=instrument,timeframe=timeframe,provider=provider,price_basis=price_basis,content=content))
        with self.connect() as c:
            old=c.execute('SELECT * FROM versions WHERE id=?',(ident,)).fetchone()
            if old:return dict(old,metadata=json.loads(old['metadata']))
        folder=self.paths.root/'data'/timeframe/instrument.replace(':','_');folder.mkdir(parents=True,exist_ok=True)
        path=folder/(ident+'.parquet');temp=folder/(uuid.uuid4().hex+'.tmp')
        stored=d.assign(instrument=instrument)
        if timeframe=='1d':
            stored['session_id']=d.timestamp.dt.tz_convert('Asia/Kolkata').dt.strftime('%Y-%m-%d')
            record['canonical_session_policy']='Indian exchange local trading date; UTC timestamps remain explicit'
        stored.to_parquet(temp,index=False)
        sha=hashlib.sha256(temp.read_bytes()).hexdigest();temp.replace(path)
        with self.connect() as c:
            c.execute('INSERT OR IGNORE INTO versions VALUES(?,?,?,?,?,?,?,?,?,?)',
                      (ident,instrument,timeframe,now,source,provider,price_basis,str(path),sha,canonical(record)))
        return dict(id=ident,instrument=instrument,timeframe=timeframe,path=str(path),sha256=sha,metadata=record,observed_at=now,provider=provider,source=source,price_basis=price_basis)

    def inventory(self,timeframe='1d',known_at=None):
        stamp=instant(known_at).isoformat() if known_at is not None else datetime.now(timezone.utc).isoformat()
        with self.connect() as c:
            rows=c.execute('SELECT * FROM versions WHERE timeframe=? AND observed_at<=? ORDER BY observed_at,id',(timeframe,stamp)).fetchall()
        latest={}
        for r in rows:latest[r['instrument']]=dict(r,metadata=json.loads(r['metadata']))
        return latest

    def load(self,instrument,timeframe='1d',known_at=None,verify=True):
        stamp=instant(known_at).isoformat() if known_at is not None else datetime.now(timezone.utc).isoformat()
        with self.connect() as c:row=c.execute('SELECT * FROM versions WHERE instrument=? AND timeframe=? AND observed_at<=? ORDER BY observed_at DESC,id DESC LIMIT 1',(instrument,timeframe,stamp)).fetchone()
        version=dict(row,metadata=json.loads(row['metadata'])) if row is not None else None
        if version is None:return pd.DataFrame(columns=REQUIRED),None
        path=Path(version['path']).resolve()
        if not path.is_relative_to((self.paths.root/'data').resolve()):raise ValueError('Archive path outside research data directory')
        if verify and hashlib.sha256(path.read_bytes()).hexdigest()!=version['sha256']:raise ValueError('Dataset checksum changed')
        return pd.read_parquet(path),version

    def membership(self,name,rows,source,effective_at,published_at=None,verified_publication=False):
        now=datetime.now(timezone.utc).isoformat();effective=instant(effective_at).isoformat()
        published=instant(published_at).isoformat() if published_at else None
        if not rows or not source:raise ValueError('Sourced membership rows required')
        if verified_publication and not published:raise ValueError('Verified publication needs a timestamp')
        record=dict(name=name,rows=rows,source=source,effective_at=effective,published_at=published,verified_publication=verified_publication)
        ident=digest(record)
        with self.connect() as c:c.execute('INSERT OR IGNORE INTO memberships VALUES(?,?,?,?,?,?,?,?)',(ident,name,effective,published,now,source,int(verified_publication),canonical(rows)))
        return ident

    def members_at(self,name,at):
        stamp=instant(at).isoformat()
        with self.connect() as c:
            rows=c.execute('SELECT * FROM memberships WHERE name=? AND effective_at<=? ORDER BY effective_at,observed_at',(name,stamp)).fetchall()
        eligible=[r for r in rows if (r['published_at'] if r['verified_publication'] else r['observed_at'])<=stamp]
        if not eligible:raise ValueError('Historical membership unavailable at this decision time; survivorship qualification blocked')
        return json.loads(eligible[-1]['rows'])

    def event(self,kind,instrument,effective_at,source,payload,published_at=None,verified_publication=False):
        now=datetime.now(timezone.utc).isoformat();effective=instant(effective_at).isoformat()
        published=instant(published_at).isoformat() if published_at else None
        if verified_publication and not published:raise ValueError('Verified source publication timestamp required')
        record=dict(kind=kind,instrument=instrument,effective_at=effective,source=source,payload=payload,published_at=published)
        ident=digest(record)
        with self.connect() as c:c.execute('INSERT OR IGNORE INTO evidence VALUES(?,?,?,?,?,?,?,?,?)',(ident,kind,instrument,effective,published,now,int(verified_publication),source,canonical(payload)))
        return ident

    def events(self,kind,instrument,at=None):
        stamp=instant(at).isoformat() if at else datetime.now(timezone.utc).isoformat()
        with self.connect() as c:rows=c.execute('SELECT * FROM evidence WHERE kind=? AND instrument=? AND effective_at<=? ORDER BY effective_at,observed_at',(kind,instrument,stamp)).fetchall()
        return [dict(r,payload=json.loads(r['payload'])) for r in rows if (r['published_at'] if r['verified_publication'] else r['observed_at'])<=stamp]

    def query_summary(self,timeframe='1d'):
        import duckdb
        paths=[r['path'] for r in self.inventory(timeframe).values()]
        if not paths:return pd.DataFrame()
        c=duckdb.connect(':memory:')
        try:
            c.execute("SET threads=2");c.execute("SET memory_limit='1GB'")
            c.execute('SET temp_directory=?',[str(self.paths.root/'tmp')])
            return c.execute('SELECT instrument,count(*) AS bars,min(timestamp) AS first,max(timestamp) AS last,avg(close*volume) AS average_turnover FROM read_parquet(?,union_by_name=true) GROUP BY instrument', [paths]).fetchdf()
        finally:c.close()
