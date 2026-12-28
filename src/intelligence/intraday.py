"""Complete intraday aggregation and explicit absence of qualified models."""
import pandas as pd
from src.intelligence.data import validate_candles


def aggregate(frame,minutes=15):
    if minutes not in (15,60):raise ValueError('Supported aggregation is 15 or 60 minutes')
    d,_=validate_candles(frame,'5m');d=d.set_index('timestamp').tz_convert('Asia/Kolkata');parts=[]
    for day,g in d.groupby(d.index.tz_convert('Asia/Kolkata').date):
        grouped=g.resample(f'{minutes}min',origin='start_day',offset='9h15min')
        out=grouped.agg(dict(open='first',high='max',low='min',close='last',volume='sum'));counts=grouped.close.count()
        # Require the exact constituent grid; never complete a missing candle.
        for t,row in out[counts==minutes//5].iterrows():
            chunk=g.loc[(g.index>=t)&(g.index<t+pd.Timedelta(minutes=minutes))]
            if len(chunk)==minutes//5 and (chunk.index.to_series().diff().dropna()==pd.Timedelta(minutes=5)).all():parts.append(dict(timestamp=t,**row.to_dict()))
    return pd.DataFrame(parts,columns=['timestamp','open','high','low','close','volume'])


def checks(frame):
    result={}
    for n in (15,60):
        data=aggregate(frame,n)
        if len(data)<50:result[str(n)]=dict(available=False,reason='Needs 50 complete sourced candles');continue
        c=data.close;previous=data.high.shift(1).rolling(20).max().iloc[-1]
        result[str(n)]=dict(available=True,bars=len(data),data_asof=str(data.iloc[-1].timestamp+pd.Timedelta(minutes=n)),close=float(c.iloc[-1]),average20=float(c.tail(20).mean()),average50=float(c.tail(50).mean()),resistance20=float(previous),above_resistance=bool(c.iloc[-1]>previous),prediction_available=False,
                            reason='Free intraday history overlaps the quarantined old-test period; no clean shared calibration/test history. Forward collection is required.')
    return result
