"""Read-only research interfaces for specialist inputs and a separate pre-open snapshot."""
from datetime import datetime, time
import re
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

IST=ZoneInfo('Asia/Kolkata')
FEEDS=('NIFTY50','BANKNIFTY','INDIAVIX','NSE_BREADTH','SECTOR_INDICES','USDINR','GIFT_NIFTY',
       'SP500','NASDAQ','ASIA_INDICES','CRUDE','GLOBAL_VOLATILITY','ANNOUNCEMENTS','FII_DII',
       'DELIVERY','BULK','BLOCK')


def premarket_snapshot(session, official_calendar, records):
    """Seal only bytes and source clocks observed within the registered collection window."""
    if not official_calendar.session(session) or session.weekday()>=5:
        raise ValueError('Verified regular trading session required')
    start=datetime.combine(session,time(8,45),IST)
    cutoff=datetime.combine(session,time(8,55),IST)
    candidates={}
    for report in records:
        seen=report['observed_at']
        event=report['data_asof']
        if seen.tzinfo is None or event.tzinfo is None:
            raise ValueError('Timezone-aware source evidence required')
        if report['feed'] not in FEEDS or not start<=seen<=cutoff or event>seen:
            continue
        if not report.get('source') or not re.fullmatch('[0-9a-f]{64}',report.get('archive_sha256','')):
            continue
        previous=candidates.get(report['feed'])
        if previous is None or previous['observed_at']<seen:
            candidates[report['feed']]=report
    return {'schema':'premarket-observation-v1','session':str(session),'cutoff_ist':cutoff.isoformat(),
            'sources':{label:candidates.get(label,{'status':'unavailable'}) for label in FEEDS},
            'published_forecasts':0,'research_only':True}


def trailing_residual(stock_returns, index_returns, expected_sessions):
    """Calculate trailing beta and residual features only across an exact verified window."""
    if not stock_returns.index.equals(expected_sessions) or not index_returns.index.equals(expected_sessions):
        raise ValueError('Missing, mismatched or future benchmark sessions')
    asset=stock_returns.to_numpy(dtype=float)
    market=index_returns.to_numpy(dtype=float)
    if len(asset)<20 or not np.isfinite(np.column_stack([asset,market])).all() or np.var(market)<=0:
        return {'status':'unavailable','beta':None,'residual_momentum':None,'residual_volatility':None}
    beta=np.cov(asset,market,ddof=1)[0,1]/np.var(market,ddof=1)
    residual=asset-beta*market
    return {'status':'available','beta':float(beta),'residual_momentum':float(residual[-5:].sum()),
            'residual_volatility':float(np.std(residual,ddof=1))}
