"""Isolated, fixed same-origin model collaboration. No model or ledger access."""
from dataclasses import dataclass
from datetime import date,datetime

import numpy as np
import pandas as pd

RULES = {'ranking': (.5,.25), 'return': (0.,.01), 'probability': (.5,.15)}


@dataclass(frozen=True)
class ModelBatch:
    model_id: str
    contract: tuple[date,date,int,str,str]
    values: pd.Series
    sha256: str
    observed_at: datetime | None


def align_batches(keys, batches, contract, cutoff, *, retrospective=False):
    """Align immutable batch inputs by exchange instrument identity and exact target clock."""
    validate_cohort(keys)
    if cutoff.tzinfo is None or cutoff.date()!=contract[0] or contract[1]<=contract[0] or contract[2]<1:
        raise ValueError('Invalid origin or horizon contract')
    if len(set(batch.model_id for batch in batches))!=len(batches) or not batches:
        raise ValueError('Missing or duplicate model input')
    aligned=[]
    for batch in batches:
        stamp=batch.observed_at
        if (batch.contract!=contract or len(batch.sha256)!=64 or
                any(char not in '0123456789abcdef' for char in batch.sha256)):
            raise ValueError('Incompatible contract or missing provenance')
        if (stamp is None and not retrospective) or (stamp is not None and
                (stamp.tzinfo is None or stamp>cutoff or stamp.astimezone(cutoff.tzinfo).date()!=contract[0])):
            raise ValueError('Missing, stale or future input observation')
        validate_cohort(batch.values.index)
        if not batch.values.index.isin(keys).all():
            raise ValueError('Member prediction outside the requested instrument cohort')
        aligned.append(batch.values.reindex(keys).to_numpy(float))
    return np.column_stack(aligned)


def validate_cohort(keys):
    keys = list(keys)
    if len(set(keys))!=len(keys) or any(
            len(key)!=4 or key[0]!='NSE' or not isinstance(key[1],str) or not key[1].startswith('INE') or
            not key[2] or key[3]!='EQ' for key in keys):
        raise ValueError('Duplicate or invalid NSE instrument identity')


def historical_weights(observations, cutoff, members):
    """Use source-verified date-equal losses once per origin before the cutoff."""
    rows = {}
    conflicts = set()
    for origin, observed, verified, raw in observations:
        if not verified or origin.tzinfo is None or observed.tzinfo is None or not origin<observed<cutoff:
            continue
        losses = np.asarray(raw,dtype=float)
        if losses.shape!=(members,) or not np.isfinite(losses).all() or (losses<0).any():
            continue
        if origin in rows and not np.array_equal(rows[origin],losses):
            conflicts.add(origin)
        rows.setdefault(origin,losses)
    values = [rows[key] for key in sorted(rows.keys()-conflicts)[-60:]]
    equal = np.full(members,1/members)
    if len(values)<20:
        return equal,len(values)
    inverse=1/np.maximum(1e-6,np.mean(values,axis=0))
    return .5*equal+.5*inverse/inverse.sum(),len(values)


def critic(values, kind, *, match=True, stale=False, calibrated=True,
           out_of_distribution=False, weights=None, verified_history=True):
    scores=np.asarray(values,dtype=float)
    if not match or kind not in RULES:
        return 'reject','incompatible_identity_or_target'
    if weights is not None:
        weights=np.asarray(weights,dtype=float)
        if weights.shape!=scores.shape or not np.isfinite(weights).all() or (weights<0).any() or not np.isclose(weights.sum(),1):
            return 'reject','invalid_weights'
    if scores.ndim!=1 or scores.size<2 or not np.isfinite(scores).all():
        return 'abstain','missing_predictions'
    if stale:
        return 'abstain','stale_inputs'
    if out_of_distribution:
        return 'abstain','out_of_distribution'
    if kind=='probability':
        if ((scores<0)|(scores>1)).any():
            return 'reject','invalid_probability'
        if ((scores==0)|(scores==1)).any():
            return 'abstain','extreme_probability'
        if not calibrated:
            return 'abstain','calibration_unverified'
    if not verified_history:
        return 'abstain','insufficient_verified_history'
    if np.ptp(scores)>RULES[kind][1]+1e-12:
        return 'abstain','excessive_disagreement'
    return 'accept',None


def combine(values, kind, reliability=None):
    """Combine only commensurate values or within-origin rank percentiles."""
    raw=np.asarray(values,dtype=float)
    if raw.ndim!=2 or raw.shape[1]<2 or kind not in RULES:
        raise ValueError('Multiple same-target member outputs are required')
    n, members=raw.shape
    valid=np.isfinite(raw).all(axis=1)
    if kind=='probability':
        valid &= ((raw>0)&(raw<1)).all(axis=1)
    complete=raw[valid]
    ranks=pd.DataFrame(complete).rank(pct=True).to_numpy()
    active=ranks if kind=='ranking' else complete
    equal=np.full(members,1/members)
    diverse=equal.copy()
    if len(complete)>=100:
        corr=pd.DataFrame(ranks).corr().fillna(0).abs().to_numpy()
        np.fill_diagonal(corr,0)
        inverse=1/(1+corr.sum(axis=1)/(members-1))
        diverse=.5*equal+.5*inverse/inverse.sum()
    reliability=equal if reliability is None else np.asarray(reliability,dtype=float)
    if reliability.shape!=(members,) or not np.isfinite(reliability).all() or (reliability<0).any() or not np.isclose(reliability.sum(),1):
        raise ValueError('Invalid reliability weights')
    mean_name='rank_percentile' if kind=='ranking' else 'equal_weight'
    result={key:np.full(n,np.nan) for key in (mean_name,'reliability','diversity','selective','disagreement')}
    result[mean_name][valid]=active@equal
    result['reliability'][valid]=active@reliability
    result['diversity'][valid]=active@diverse
    threshold, tolerance=RULES[kind]
    minimum,maximum=active.min(axis=1,initial=np.inf),active.max(axis=1,initial=-np.inf)
    sides=(minimum>threshold)|(maximum<=threshold) if kind=='return' else (minimum>=threshold)|(maximum<threshold)
    selected=sides & ((maximum-minimum)<=tolerance+1e-12)
    result['disagreement'][valid]=maximum-minimum
    result['selective'][np.flatnonzero(valid)[selected]]=(active@equal)[selected]
    return result|{'valid_members':valid,'weights':{mean_name:equal,'reliability':reliability,
                                                     'diversity':diverse,'selective':equal}}
