"""Versioned pure research features and a fixed stock-only ranking benchmark."""
from hashlib import sha256

import numpy as np
import pandas as pd

VERSION='tradeintel-stock-only-percentile-v0'
IDENTITY=['exchange','isin','symbol','series']
FEATURES={
    'ret1': ('C[S]/C[S-1]-1','fraction',2),
    'momentum5': ('C[S]/C[S-5]-1','fraction',6),
    'momentum20': ('C[S]/C[S-20]-1','fraction',21),
    'relative_volume': ('V[S]/mean(V[S-20:S-1])','multiple',21),
    'volume_confirmation': ('sign(momentum5)*max(0, ln(relative_volume))','signed log multiple',21),
    'negative_volatility20': ('-stdev_ddof1(C[t]/C[t-1]-1), t=S-19…S','fraction',21),
}
RANK_INPUTS=('ret1','momentum5','momentum20','volume_confirmation','negative_volatility20')
ACTION_BOUNDARIES={'INE263A01024':{'2022-09-15'}, 'INE081A01012':{'2022-07-28','2022-07-29'},
                   'INE081A01020':{'2022-07-28','2022-07-29'}}


def action_break(isin, sessions):
    return bool(ACTION_BOUNDARIES.get(isin,set()).intersection(sessions))


def percentile(series):
    if len(series)<2 or not np.isfinite(series).all():
        raise ValueError('Complete same-session scores are required')
    return (series.rank(method='average')-1)/(len(series)-1)


def features_for_origin(history, sessions):
    """Use only the exact supplied close window. Raw symbols and ISINs cannot be spliced."""
    if len(sessions)!=21 or sessions!=sorted(set(sessions)):
        raise ValueError('Exactly 21 ordered distinct regular sessions are required')
    if not history.price_basis.eq('as_traded').all():
        raise ValueError('Stock-only archive expected the official as-traded price basis')
    if set(history.day)-set(sessions):
        raise ValueError('Unexpected dates in feature input')
    last=history[history.day.eq(sessions[-1])]
    last=last[last['isin'].str.startswith('INE')]
    opportunity_count=len(last)
    unique=last[~last.duplicated(['exchange','isin'],keep=False)]
    keys=pd.MultiIndex.from_frame(unique[IDENTITY])
    subset=history[history['isin'].str.startswith('INE')]
    c,v,reference=(subset.pivot(index='day',columns=IDENTITY,values=name).reindex(index=sessions,columns=keys)
                   for name in ('close','volume','official_previous_close'))
    closes=c.to_numpy(float)
    volume=v.to_numpy(float)
    complete=(np.isfinite(closes)&np.isfinite(volume)&(closes>0)&(volume>0)).all(axis=0)
    contiguous=(np.abs(reference.to_numpy(float)[1:]-closes[:-1])<=.00500001).all(axis=0)
    actions=np.array([action_break(k[1],sessions) for k in keys],dtype=bool)
    allowed=complete&contiguous&~actions
    closes,volume=closes[:,allowed],volume[:,allowed]
    ret=closes[1:]/closes[:-1]-1
    relative=volume[-1]/volume[:-1].mean(axis=0)
    m5=closes[-1]/closes[-6]-1
    result=pd.DataFrame(dict(ret1=ret[-1],momentum5=m5,momentum20=closes[-1]/closes[0]-1,
                             relative_volume=relative,volume_confirmation=np.sign(m5)*np.maximum(0,np.log(relative)),
                             negative_volatility20=-ret.std(axis=0,ddof=1),origin_close=closes[-1]),index=keys[allowed])
    result=result.sort_index()
    counts=dict(opportunities=opportunity_count,duplicate_origin_isin=opportunity_count-len(unique),
                incomplete_history=int((~complete).sum()),noncontinuous_boundary=int((complete&~contiguous).sum()),
                known_action_boundary=int((complete&contiguous&actions).sum()),scorable=len(result))
    if sum(v for k,v in counts.items() if k!='opportunities')!=opportunity_count:
        raise RuntimeError('Feature coverage does not reconcile to the sealed universe')
    return result,counts


def ranks(features,session,minimum=20):
    if len(features)<minimum:
        raise ValueError('Insufficient complete stocks for ranking')
    rank=pd.DataFrame({c:percentile(features[c]) for c in RANK_INPUTS},index=features.index)
    seed=int.from_bytes(sha256(f'10:{session}'.encode()).digest()[:8],'little')
    random=np.random.default_rng(seed).permutation(len(rank))/(len(rank)-1)
    return pd.DataFrame({'stock_only':rank.mean(axis=1),'momentum5':rank.momentum5,'momentum20':rank.momentum20,
                         'mean_reversion':percentile(-features.ret1),'relative_volume':percentile(features.relative_volume),
                         'low_volatility':rank.negative_volatility20,'random_seed_10':random},index=features.index)


def labels(features, next_session):
    """Join later observations to the sealed score keys without changing their ranks."""
    actual=next_session.set_index(IDENTITY,verify_integrity=True).reindex(features.index)
    basis_ok=(actual.official_previous_close-features.origin_close).abs()<=.00500001
    action=pd.Series([action_break(k[1],{s}) if isinstance(s,str) else False
                      for k,s in zip(features.index,actual.day)],index=features.index)
    actual=actual.where(basis_ok&~action)
    return pd.DataFrame(dict(open_to_close=100*(actual.close/actual.open-1),
                             close_to_close=100*(actual.close/features.origin_close-1),
                             overnight=100*(actual.open/features.origin_close-1),
                             intraday_range=100*(actual.high-actual.low)/actual.open),index=features.index)


def opportunity_critic(*, complete_input, continuity, actual_publication, verified_membership=None):
    """Report provenance exclusions without converting checks into probabilities."""
    blocked=[name for name,ok in [('incomplete_inputs',complete_input),('disputed_action_basis',continuity),
                                  ('unverified_publication_vintage',actual_publication)] if not ok]
    return {'status':'exploratory_only' if blocked else 'data_checks_passed',
            'data_gaps':blocked,'sector_specialist_available':verified_membership is True,
            'eligible_for_promotion':False,'qualified_trade':False}
