"""Reconciled market context for briefing and gated research, with exact session coverage."""
from datetime import timedelta
from pathlib import Path
import json
import numpy as np
import pandas as pd

from .reliability import official_index_source
from .p7_bias_reference import benchmark_sessions


def official_window(runtime,calendar,session,cutoff):
    dates=benchmark_sessions(calendar,session)
    values,pins,missing=[],{},[]
    for day in dates:
        try:
            source=official_index_source(runtime,day,allow_download=False)
            record=source['record']
            if pd.Timestamp(record['first_observed_at'])>pd.Timestamp(cutoff):
                raise ValueError('Report observed after cutoff')
            values.append(source['close'])
            pins[str(day)]=record['sha256']
        except (ValueError,OSError,KeyError) as exc:
            missing.append(dict(session=str(day),reason=str(exc)))
    result=dict(status='incomplete' if missing else 'verified',expected=len(dates),verified=len(pins),pins=pins,missing=missing)
    if not missing:
        values=np.array(values)
        result.update({f'ret{n}_pct':float(100*(values[-1]/values[-n-1]-1)) for n in (1,5,20)})
        result['vol20_pct']=float(100*np.std(values[1:]/values[:-1]-1,ddof=1))
    return result


def frozen_hmm(runtime,session,cutoff):
    from hashlib import file_digest
    path=Path(runtime)/'daily/latest_1d.json'
    try:
        saved=json.loads(path.read_text(encoding='utf-8'))
        created=pd.Timestamp(saved['created_at'])
        if created>pd.Timestamp(cutoff) or pd.Timestamp(saved['data_asof']).tz_convert('Asia/Kolkata').date()!=session:
            raise ValueError('No current as-of frozen input')
        source=Path(saved['input_snapshot_path']).resolve()
        if not source.is_relative_to((Path(runtime)/'daily/inputs').resolve()):
            raise ValueError('Snapshot outside frozen inputs')
        with source.open('rb') as f:
            if file_digest(f,'sha256').hexdigest()!=saved['input_snapshot_sha256']:
                raise ValueError('Frozen feature snapshot checksum mismatch')
        cols=['hmm_risk_off','hmm_risk_on','hmm_high_vol']
        values=pd.read_parquet(source,columns=cols).drop_duplicates()
        if len(values)!=1 or not np.isfinite(values.iloc[0]).all() or abs(float(values.iloc[0].sum())-1)>1e-5:
            raise ValueError('Missing or contradictory shared HMM inputs')
        values={k:float(values.iloc[0][k]) for k in cols}
        return dict(status='experimental',probabilities=values,saturated=max(values.values())>=.999,
                    feature_snapshot_sha256=saved['input_snapshot_sha256'])
    except (OSError,ValueError,KeyError) as exc:
        return dict(status='unavailable',reason=str(exc)[:180])
