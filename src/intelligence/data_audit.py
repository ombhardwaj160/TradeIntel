"""Observed benchmark-session coverage and transparent operational quality."""
import numpy as np
import pandas as pd
from src.intelligence.quality import health_report


def coverage_audit(archive):
    health=health_report(archive);benchmark,_=archive.load('NSE:NIFTY50')
    if benchmark.empty:raise ValueError('Observed benchmark sessions required for coverage audit')
    sessions=pd.DatetimeIndex(pd.to_datetime(benchmark.timestamp,utc=True)).normalize();extra=[]
    for row in health.itertuples():
        d,_=archive.load(row.instrument)
        if d.empty:continue
        observed=pd.DatetimeIndex(d.timestamp).normalize();expected=sessions[(sessions>=observed.min())&(sessions<=observed.max())];missing=expected.difference(observed);recent=sessions[-20:];recent_missing=recent.difference(observed)
        parts=dict(fresh=25 if row.fresh else 0,reconciled=25 if row.reconciliation=='MATCH' else 0,history=20 if row.bars>=750 else 10 if row.bars>=250 else 0,session_coverage=20*max(0,1-len(missing)/max(1,len(expected))),actions=10 if row.corporate_actions_verified else 0)
        extra.append(dict(instrument=row.instrument,missing_observed_benchmark_sessions=len(missing),recent_20_missing=len(recent_missing),first_missing=str(missing.min()) if len(missing) else None,operational_quality_score=round(sum(parts.values()),2),quality_components=str(parts),coverage_reference='Actual NIFTY50 daily observations; not a historical constituent calendar',delisted_coverage_verified=False))
    return health.merge(pd.DataFrame(extra),on='instrument',how='left',validate='one_to_one')
