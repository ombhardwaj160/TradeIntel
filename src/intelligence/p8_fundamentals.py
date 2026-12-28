"""Point-in-time receipt and read interfaces for reviewed local filing values."""
from hashlib import sha256
from pathlib import Path
from datetime import date,datetime,timezone
from urllib.parse import urlparse
import json
import sqlite3
from contextlib import closing

from .p7_learning import readonly
from .p8_memory import canonical,instant,number

HOSTS={'www.nseindia.com','www.nseindia.in','nsearchives.nseindia.com','www.bseindia.com'}
FIELDS=('revenue','net_profit','operating_profit','debt','cash','operating_cash_flow','equity',
        'capital_employed','promoter_holding_pct','promoter_pledge_pct','valuation_pe','valuation_pb')


def receive(path, record, source_file):
    """Archive supplied bytes with a manual-review tier and an actual first observation time."""
    observed=datetime.now(timezone.utc)
    published=instant(record['published_at'])
    period=date.fromisoformat(record['period_end'])
    kind=record['period_kind']
    source=urlparse(record['source'])
    if source.scheme!='https' or source.hostname not in HOSTS or source.username:
        raise ValueError('Unreviewed financial filing origin')
    if (period>published.date() or published>observed or kind not in ('quarter','annual','trailing') or
        record['basis'] not in ('standalone','consolidated') or record['units']!='INR' or
        not record['instrument'].startswith(('NSE:','BSE:'))):
        raise ValueError('Invalid filing period, publication timestamp, units or basis')
    original=Path(source_file)
    if original.stat().st_size>8_000_000:raise ValueError('Filing exceeds size cap')
    raw=original.read_bytes()
    digest=sha256(raw).hexdigest()
    data=dict(instrument=record['instrument'],period_end=str(period),period_kind=kind,basis=record['basis'],
        published_at=published.isoformat(),source=record['source'],source_sha256=digest,
        values={key:number(record.get(key)) for key in FIELDS},
        confidence='local transcription pending independent verification',surprise=None)
    if not any(v is not None for v in data['values'].values()):raise ValueError('No usable filing fields')
    dest=Path(path)
    dest.parent.mkdir(parents=True,exist_ok=True)
    archive=dest.parent/'filings'
    archive.mkdir(exist_ok=True)
    stored=archive/(digest+'.bin')
    if not stored.exists():
        tmp=stored.with_suffix('.tmp')
        tmp.write_bytes(raw);tmp.replace(stored)
    if sha256(stored.read_bytes()).hexdigest()!=digest:raise ValueError('Archived filing checksum mismatch')
    encoded=canonical(data)
    key=sha256(encoded.encode()).hexdigest()
    with closing(sqlite3.connect(dest)) as db,db:
        db.executescript("""CREATE TABLE IF NOT EXISTS filings(id TEXT PRIMARY KEY,instrument TEXT,published_at TEXT,observed_at TEXT,body TEXT);
            CREATE TRIGGER IF NOT EXISTS immutable_filings_u BEFORE UPDATE ON filings BEGIN SELECT RAISE(ABORT,'immutable filing'); END;
            CREATE TRIGGER IF NOT EXISTS immutable_filings_d BEFORE DELETE ON filings BEGIN SELECT RAISE(ABORT,'immutable filing'); END;""")
        db.execute('INSERT OR IGNORE INTO filings VALUES(?,?,?,?,?)',(key,data['instrument'],data['published_at'],observed.isoformat(),encoded))
    return key


def as_of(path,instrument,cutoff):
    """Only show compatible observations. Manual receipts are excluded from validation and training."""
    path=Path(path)
    if not path.is_file():return None
    cutoff=instant(cutoff).isoformat()
    with readonly(path) as db:
        values=db.execute("""SELECT id,observed_at,body FROM filings WHERE instrument=? AND published_at<=?
            AND observed_at<=? ORDER BY published_at DESC,observed_at DESC,id LIMIT 25""",(instrument,cutoff,cutoff)).fetchall()
    if not values:return None
    records=[]
    for key,seen,body in values:
        if sha256(body.encode()).hexdigest()!=key:raise ValueError('Filing receipt checksum mismatch')
        row=json.loads(body)
        raw=(path.parent/'filings'/(row['source_sha256']+'.bin')).read_bytes()
        if sha256(raw).hexdigest()!=row['source_sha256']:raise ValueError('Filed source checksum mismatch')
        records.append(dict(row,observed_at=seen))
    recent=records[0]
    v=recent['values']
    ratio=lambda a,b: v[a]/v[b] if v[a] is not None and v[b] is not None and v[b]>0 else None
    end=date.fromisoformat(recent['period_end'])
    prior=next((r['values'] for r in records[1:] if r['basis']==recent['basis'] and r['period_kind']==recent['period_kind']
              and 350<=(end-date.fromisoformat(r['period_end'])).days<=380),None)
    def growth(field):
        if prior is None or v[field] is None or prior[field] is None or prior[field]<=0:return None
        return v[field]/prior[field]-1
    return dict(recent,operating_margin=ratio('operating_profit','revenue'),return_on_equity=ratio('net_profit','equity'),
                return_on_capital=ratio('operating_profit','capital_employed'),debt_to_equity=ratio('debt','equity'),
                revenue_growth=growth('revenue'),profit_growth=growth('net_profit'),admitted_for_training=False)
