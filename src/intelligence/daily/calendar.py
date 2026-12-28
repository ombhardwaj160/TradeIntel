"""A separately sourced calendar; never changes frozen historical semantics."""
from datetime import datetime,date,time,timedelta,timezone
from zoneinfo import ZoneInfo
import json,hashlib
from src.intelligence.daily.state import home,atomic_json
IST=ZoneInfo('Asia/Kolkata')
SOURCE='https://www.nseindia.com/api/holiday-master?type=trading'
SPECIAL={date(2026,11,8):'https://www.nseindia.in/resources/exchange-communication-holidays/'}


class Calendar:
    def __init__(self,holidays,years):self.holidays=set(holidays);self.years=set(years)
    def session(self,day):
        if day.year not in self.years:raise ValueError(f'Official NSE calendar unavailable for {day.year}; no calendar assumption made')
        return day in SPECIAL or (day.weekday()<5 and day not in self.holidays)
    def following(self,day,count=1):
        for _ in range(count):
            day+=timedelta(days=1)
            while not self.session(day):day+=timedelta(days=1)
        return day
    def latest_closed(self,now):
        now=now.astimezone(IST);day=now.date()
        for _ in range(12):
            if self.session(day):
                release=time(21,30) if day in SPECIAL else time(18,30)
                if day<now.date() or now.time()>=release:return day
            day-=timedelta(days=1)
        raise ValueError('No verified completed market session in the last 12 days')
    def entry_window(self,session,now):
        next_day=self.following(session)
        if next_day in SPECIAL:return dict(entry_due=None,cutoff=None,can_predict=False,reason='Special-session entry timing is unsupported; no standard-session forecast generated')
        due=datetime.combine(next_day,time(9,15),IST);cutoff=due-timedelta(minutes=15)
        return dict(entry_due=due,cutoff=cutoff,can_predict=now.astimezone(IST)<cutoff)


def load(now=None,refresh=True):
    now=now or datetime.now(IST);folder=home()/'calendar';folder.mkdir(exist_ok=True);error=None
    marker=folder/'latest.json';existing=json.loads(marker.read_text()) if marker.exists() else None
    stale=not existing or (now.astimezone(timezone.utc)-datetime.fromisoformat(existing['fetched_at'])).total_seconds()>43200
    if refresh and stale:
        try:
            from src.intelligence.selective.intake import fetch
            raw=fetch(SOURCE);value=json.loads(raw);rows=value['CM'];holidays=[datetime.strptime(r['tradingDate'],'%d-%b-%Y').date() for r in rows];years={d.year for d in holidays}
            if not holidays or any(sum(d.year==y for d in holidays)<10 for y in years):raise ValueError('Incomplete official cash-market holiday schema')
            digest=hashlib.sha256(raw).hexdigest();(folder/(digest+'.json')).write_bytes(raw)
            existing=dict(fetched_at=now.astimezone(timezone.utc).isoformat(),source=SOURCE,sha256=digest,holidays=[str(d) for d in holidays],years=sorted(years));atomic_json(marker,existing)
        except Exception as exc:error=f'{type(exc).__name__}: {exc}'
    if not existing:raise ValueError('No verified NSE calendar: '+str(error))
    return Calendar([date.fromisoformat(d) for d in existing['holidays']],existing['years']),dict(**existing,refresh_error=error)
