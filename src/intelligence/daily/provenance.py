"""Attach the observed benchmark and verified calendar to new frozen research rows."""
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import pandas as pd


def feature_provenance(archive, calendar, session, inputs, known_at=None):
    market,version=archive.load('NSE:NIFTY50',known_at=known_at)
    dates=pd.to_datetime(market.timestamp,utc=True).dt.tz_convert('Asia/Kolkata').dt.date
    tail=market.loc[dates<=session].tail(21)
    if version is None or len(tail)!=21 or dates.iloc[-1]!=session:
        raise ValueError('Current benchmark vintage not available')
    closes=tail.close.astype(float)
    observed_tail=dates.loc[tail.index].tolist()
    if len(set(observed_tail))!=21:
        raise ValueError('Duplicate benchmark sessions')
    values={f'market_ret{n}':100*(closes.iloc[-1]/closes.iloc[-n-1]-1) for n in (1,5,20)}
    values['market_vol20']=100*closes.pct_change().std()
    for field,value in values.items():
        if not np.allclose(inputs[field],value,atol=1e-5,rtol=0):
            raise ValueError(f'Pinned benchmark does not reproduce {field}')
    expected=[]
    day=session
    while len(expected)<21:
        if calendar.session(day):expected.append(day)
        day-=timedelta(days=1)
    missing=sorted(map(str,set(expected)-set(observed_tail)))
    from .calendar import SPECIAL
    calendar_payload=dict(years=sorted(calendar.years),holidays=sorted(map(str,calendar.holidays)),
                          special_sessions=sorted(map(str,SPECIAL)))
    return dict(schema='frozen-feature-lineage-v1',benchmark_version=version['id'],benchmark_sha256=version['sha256'],
                benchmark_observed_at=version['observed_at'],benchmark_feature_values=values,
                benchmark_window_calendar_complete=not missing,missing_benchmark_sessions=missing,
                calendar=calendar_payload,calendar_sha256=sha256(json.dumps(calendar_payload,sort_keys=True).encode()).hexdigest(),
                feature_code_sha256=sha256(Path(__file__).with_name('features.py').read_bytes()).hexdigest(),
                independent_full_window_verified=False,qualification_supported=False)
