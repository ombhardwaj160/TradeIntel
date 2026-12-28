"""Reject collapsed/stale forecasts; variability alone never qualifies a model."""
import numpy as np
import pandas as pd


def check_outputs(frame,prediction,expected_asof=None,reference_mae=None,baseline_mae=None):
    issues=[]
    if len(frame)!=len(prediction) or len(frame)==0:return dict(usable=False,issues=['Missing or misaligned prediction rows'])
    value=np.asarray(prediction.return_estimate,float)
    if not np.isfinite(value).all():issues.append('Nonfinite return forecasts')
    dispersion=pd.DataFrame(dict(time=frame.origin_time.to_numpy(),estimate=value)).groupby('time').estimate.std()
    median=float(dispersion.fillna(0).median());unique=int(len(np.unique(np.round(value,8))))
    if unique<2 or median<1e-5:issues.append('Collapsed cross-sectional return forecasts')
    for column in ('p_up','p_target','p_profit'):
        if column in prediction:
            p=np.asarray(prediction[column],float)
            if not np.isfinite(p).all() or ((p<0)|(p>1)).any():issues.append('Invalid probability: '+column)
    if expected_asof is not None and not pd.to_datetime(frame.origin_time,utc=True).eq(pd.Timestamp(expected_asof).tz_convert('UTC')).all():issues.append('Stale forecast/data timestamp mismatch')
    if reference_mae is not None and baseline_mae is not None and reference_mae>=baseline_mae:issues.append('Return error does not improve on the declared baseline')
    return dict(usable=not issues,issues=issues,rows=len(frame),distinct_estimates=unique,median_cross_sectional_std_pct=median,qualification=False,note='Passing health checks only establishes functional output, not a validated trading edge')
