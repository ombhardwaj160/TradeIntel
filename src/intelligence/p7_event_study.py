"""Prospective event cohorts and their descriptive next-session reactions."""
from collections import Counter
from contextlib import closing
from datetime import date,datetime,time,timedelta,timezone
import json
import math
from pathlib import Path
import sqlite3

from .daily.calendar import IST


def _prices(runtime, day):
    from .reliability import official_sources,official_index_source
    from .p7_information import read_payload
    from .p7_information_sources import official_indices
    source,errors=official_sources(runtime,[day],allow_download=False)
    if errors:
        raise ValueError(errors[str(day)])
    index=official_index_source(runtime,day,allow_download=False)['record']
    eq=source[str(day)]
    raw=read_payload(runtime/'phase4/intake',index)
    nifty=official_indices(raw,day)[day]['NSE:NIFTY50']
    return eq['frame'],nifty['close']/nifty['open']-1,eq['record'],index


def update(runtime, info, calendar, *, output_root=None, clock=None, prices=_prices):
    now=(clock or (lambda: datetime.now(timezone.utc)))()
    if now.tzinfo is None:
        raise ValueError('Aware publication time required')
    session=date.fromisoformat(info['session'])
    cutoff=datetime.fromisoformat(info['cutoff'])
    if cutoff.tzinfo is None or cutoff>now:
        raise ValueError('Observation cutoff must precede registration')
    window=calendar.entry_window(session,now)
    folder=Path(output_root or runtime/'phase7')
    folder.mkdir(exist_ok=True,parents=True)
    added=resolved=0
    gaps=Counter()
    with closing(sqlite3.connect(folder/'events.sqlite3')) as db,db:
        db.executescript("""CREATE TABLE IF NOT EXISTS cohorts(event_id TEXT PRIMARY KEY,symbol TEXT,category TEXT,
            published_at TEXT,known_at TEXT,registered_at TEXT,entry_day TEXT,source TEXT);
            CREATE TABLE IF NOT EXISTS reactions(event_id TEXT PRIMARY KEY,observed_at TEXT,absolute_return REAL,
            nifty_return REAL,relative_return REAL,price_sha TEXT,index_sha TEXT);
            CREATE INDEX IF NOT EXISTS cohort_entry ON cohorts(entry_day);""")
        for table in ('cohorts','reactions'):
            for op in ('UPDATE','DELETE'):
                db.execute(f"""CREATE TRIGGER IF NOT EXISTS immutable_{table}_{op} BEFORE {op} ON {table}
                    BEGIN SELECT RAISE(ABORT,'Immutable event study'); END""")
        if info['mode']=='post_close' and window['can_predict']:
            for e in info['events']:
                if not e['verified_publication'] or not e['instrument'] or not e['instrument'].startswith('NSE:'):
                    continue
                published=datetime.fromisoformat(e['publication_at'])
                known=datetime.fromisoformat(e['available_at'])
                if published.tzinfo is None or known.tzinfo is None or not published<=known<=cutoff:
                    continue
                # Current-session announcements only. Older news is still visible in the briefing.
                if published.astimezone(IST).date()!=session:
                    continue
                created=(clock or (lambda: datetime.now(timezone.utc)))()
                if created>=window['cutoff']:
                    break
                added+=db.execute('INSERT OR IGNORE INTO cohorts VALUES(?,?,?,?,?,?,?,?)',
                    (e['id'],e['instrument'],json.dumps(e['categories']),e['publication_at'],e['available_at'],
                     created.isoformat(),window['entry_due'].date().isoformat(),e['source'])).rowcount
        pending=db.execute('''SELECT c.entry_day,c.event_id,c.symbol FROM cohorts c LEFT JOIN reactions r
                            USING(event_id) WHERE r.event_id IS NULL ORDER BY c.entry_day DESC,c.event_id''').fetchall()
        eligible={}
        for day,ident,key in pending:
            d=date.fromisoformat(day)
            if now < datetime.combine(d+timedelta(days=1),time(8),IST):
                continue
            eligible.setdefault(d,[]).append((ident,key.split(':',1)[1]))
        for d,events in list(eligible.items())[:10]:
            try:
                bars,benchmark,eq,index=prices(runtime,d)
                if max(datetime.fromisoformat(r['first_observed_at']) for r in (eq,index))>now or not math.isfinite(benchmark):
                    raise ValueError('Independent observations unavailable at scoring time')
            except (KeyError,OSError,ValueError,ZeroDivisionError) as exc:
                gaps[str(exc)[:120]]+=len(events)
                continue
            for ident,symbol in events:
                if symbol not in bars.index:
                    gaps['Missing EQ bar']+=1
                    continue
                bar=bars.loc[symbol]
                if not (bar.low>0 and bar.volume>0 and bar.low<=min(bar.open,bar.close)<=max(bar.open,bar.close)<=bar.high):
                    gaps['Invalid EQ bar']+=1
                    continue
                ret=float(bar.close/bar.open-1)
                resolved+=db.execute('INSERT OR IGNORE INTO reactions VALUES(?,?,?,?,?,?,?)',
                    (ident,now.isoformat(),ret,benchmark,ret-benchmark,eq['sha256'],index['sha256'])).rowcount
        totals=db.execute('''SELECT count(*),count(r.event_id),count(DISTINCT CASE WHEN r.event_id IS NOT NULL
                     THEN c.entry_day END) FROM cohorts c LEFT JOIN reactions r USING(event_id)''').fetchone()
    return dict(new_registrations=added,new_reactions=resolved,total_registered=totals[0],total_resolved=totals[1],
                independent_reaction_dates=totals[2],gaps=dict(gaps),deferred_older_dates=max(0,len(eligible)-10),
                target='Next regular session open-to-close stock return minus Nifty open-to-close return',
                interpretation='Descriptive price reaction. Same-stock and same-date events can overlap. No causal or after-cost claim.')
