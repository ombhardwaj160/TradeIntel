"""Origin-only specialised setup masks and daily/completed-weekly confirmation."""
import numpy as np
import pandas as pd
from src.intelligence.alpha_features import FEATURES as PREVIOUS

EXTRA=['known_price','known_cost_floor','support_distance','resistance_distance','trend_strength','weekly_trend','daily_weekly_agreement','interaction_breakout_volume','interaction_compression_volume','interaction_relative_trend','interaction_gap_volume','india_vix','india_vix_change']
FEATURES=list(dict.fromkeys(PREVIOUS+EXTRA))
TASKS=('profit','close_direction','breakout_success','trend_continuation','pullback_recovery','mean_reversion','volatility_expansion','gap_continuation','gap_reversal','sector_outperformance','residual_return','relative_strength','target_before_stop')


def extra_features(frame):
    from src.intelligence.labels import close_times
    d=frame.reset_index(drop=True);c=d.close;sigma=c.pct_change().rolling(20).std();scale=(c*sigma).replace(0,np.nan);times=pd.DatetimeIndex(close_times(d,'1d')).tz_convert('UTC');high=d.high.shift(1).rolling(20).max();low=d.low.shift(1).rolling(20).min()
    x=pd.DataFrame(dict(origin_time=times,known_price=c,support_distance=(c-low)/scale,resistance_distance=(c-high)/scale))
    up=d.high.diff().clip(lower=0);down=(-d.low.diff()).clip(lower=0);tr=pd.concat([d.high-d.low,(d.high-c.shift()).abs(),(d.low-c.shift()).abs()],axis=1).max(axis=1);atr=tr.ewm(alpha=1/14,adjust=False).mean();plus=100*up.ewm(alpha=1/14,adjust=False).mean()/atr;minus=100*down.ewm(alpha=1/14,adjust=False).mean()/atr;x['trend_strength']=(abs(plus-minus)/(plus+minus).replace(0,np.nan)).ewm(alpha=1/14,adjust=False).mean()*100
    daily=pd.Series(c.to_numpy(),index=times.tz_convert('Asia/Kolkata'));weekly=daily.resample('W-FRI').last();weekly.index=weekly.index.normalize()+pd.Timedelta(hours=16);w=pd.DataFrame(dict(available_at=weekly.index.tz_convert('UTC'),weekly_trend=(weekly/weekly.rolling(20).mean()-1)*100)).reset_index(drop=True)
    x=pd.merge_asof(x.sort_values('origin_time'),w.sort_values('available_at'),left_on='origin_time',right_on='available_at',direction='backward').drop(columns='available_at');x['daily_weekly_agreement']=((c>c.rolling(20).mean()).to_numpy()&(x.weekly_trend>0)).astype(float)
    return x


def attach_interactions(p):
    p=p.copy();p['interaction_breakout_volume']=p.breakout20*np.log1p(p.rvol20.clip(lower=0));p['interaction_compression_volume']=p.compression5_20*p.volume_shock;p['interaction_relative_trend']=p.market_relative20*p.trend20;p['interaction_gap_volume']=p.cs_gap*p.volume_shock;return p


def task_mask(frame,task):
    if task not in TASKS:raise ValueError('Unknown specialised task')
    if task in ('profit','close_direction','volatility_expansion','residual_return','target_before_stop'):return pd.Series(True,index=frame.index)
    if task=='breakout_success':return frame.breakout20>0
    if task=='trend_continuation':return (frame.trend20>0)&(frame.trend60>0)&(frame.ret20>0)
    if task=='pullback_recovery':return (frame.trend60>0)&(frame.ret5<0)&(frame.rsi14.between(35,60))
    if task=='mean_reversion':return (frame.rsi14<35)&(frame.trend20<0)
    if task in ('gap_continuation','gap_reversal'):return frame.gap_today.abs()>.5*frame.vol20
    if task=='sector_outperformance':return frame.sector.ne('Unclassified')&frame.sector_ret1.notna()
    if task=='relative_strength':return frame.rank_momentum>.8


def target(frame,task):
    if task=='close_direction':y=frame.label_close_return>0
    elif task in ('breakout_success','target_before_stop'):return frame.label_target
    elif task=='volatility_expansion':return frame.label_vol_expansion
    elif task=='gap_continuation':y=frame.label_open_return*np.sign(frame.gap_today)>0
    elif task=='gap_reversal':y=frame.label_open_return*np.sign(frame.gap_today)<0
    elif task=='sector_outperformance':return (frame.label_open_return>frame.label_sector_return).astype(float).where(frame.label_available&frame.label_sector_return.notna())
    elif task=='residual_return':return (frame.label_open_return>frame.label_market_return).astype(float).where(frame.label_available&frame.label_market_return.notna())
    else:return frame.label_profit
    return y.astype(float).where(frame.label_available)
