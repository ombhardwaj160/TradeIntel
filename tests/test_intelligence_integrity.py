"""Synthetic unit fixtures; never displayed as market or strategy results."""
from datetime import datetime,timedelta,timezone
import numpy as np
import pandas as pd
import pytest
from src.intelligence.data import MarketArchive,validate_candles
from src.intelligence.paths import ResearchPaths
from src.intelligence.labels import BarrierSpec,triple_barriers,sample_uniqueness
from src.intelligence.features import stock_features
from src.intelligence.validation import chronological_folds,BinaryCalibration,conformal_radius
from src.intelligence.quality import adjust_as_traded

UTC=timezone.utc


def candles(n=1100):
    rng=np.random.default_rng(715)
    close=100*np.exp(np.cumsum(rng.normal(.0001,.01,n)))
    opening=np.r_[close[0],close[:-1]]
    return pd.DataFrame(dict(timestamp=pd.date_range('2016-01-01',periods=n,freq='B',tz='Asia/Kolkata'),open=opening,
                             high=np.maximum(opening,close)*1.002,low=np.minimum(opening,close)*.998,close=close,volume=rng.integers(10000,20000,n)))


def test_price_versions_cannot_be_seen_before_collection(tmp_path):
    a=MarketArchive(ResearchPaths(tmp_path))
    before=datetime.now(UTC)-timedelta(seconds=1)
    v=a.commit(candles(30),'NSE:FIXTURE','1d','UNIT_TEST','UNIT TEST FIXTURE')
    assert a.load('NSE:FIXTURE',known_at=before)[0].empty
    assert len(a.load('NSE:FIXTURE')[0])==30
    assert a.commit(candles(30),'NSE:FIXTURE','1d','UNIT_TEST','UNIT TEST FIXTURE')['id']==v['id']
    changed=candles(30);changed.loc[5,['open','high','low','close']]*=2
    vv=a.commit(changed,'NSE:FIXTURE','1d','UNIT_TEST','UNIT TEST FIXTURE')
    assert vv['id']!=v['id']
    prior=a.load('NSE:FIXTURE',known_at=datetime.fromisoformat(v['observed_at']))[0]
    assert prior.iloc[5].close!=changed.iloc[5].close


def test_current_membership_does_not_make_a_survivorship_free_past(tmp_path):
    a=MarketArchive(ResearchPaths(tmp_path));now=datetime.now(UTC)
    a.membership('TEST',[dict(instrument='NSE:FIXTURE')],'UNIT TEST',now)
    with pytest.raises(ValueError,match='survivorship'):a.members_at('TEST',now-timedelta(days=1))


def test_bad_or_naive_candles_are_rejected():
    d=candles(30);d['timestamp']=d.timestamp.dt.tz_localize(None)
    with pytest.raises(ValueError,match='Naive'):validate_candles(d)
    d=candles(30);d.loc[2,'high']=.001
    with pytest.raises(ValueError,match='OHLC'):validate_candles(d)
    d=candles(30);d.loc[2,'timestamp']=d.loc[1,'timestamp']
    with pytest.raises(ValueError,match='Duplicate'):validate_candles(d)


def test_future_price_changes_cannot_change_past_features():
    d=candles();x=stock_features(d)
    d.loc[800:,['open','high','low','close']]*=3
    changed=stock_features(d)
    pd.testing.assert_frame_equal(x.iloc[:800],changed.iloc[:800])


def test_barrier_collision_is_a_loss_and_last_labels_are_unknown():
    d=candles(60);d[['open','high','low','close']]=[100.,100.1,99.9,100.]
    d.loc[31,['high','low']]=[120.,80.]
    events=triple_barriers(d,BarrierSpec(horizon=5))
    assert events.iloc[30].collision and events.iloc[30].outcome=='STOP'
    assert events.iloc[30].target_before_stop==0
    assert events.iloc[-5:].target_before_stop.isna().all()


def test_gap_cancellation_is_not_a_fabricated_losing_fill():
    d=candles(60);d[['open','high','low','close']]=[100.,100.1,99.9,100.]
    d.loc[31,['open','high','low','close']]=[150.,151.,149.,150.]
    events=triple_barriers(d,BarrierSpec(horizon=5))
    assert events.iloc[30].outcome=='CANCELLED_GAP'
    assert pd.isna(events.iloc[30].target_before_stop)


def test_intraday_barriers_cannot_span_a_missing_bar_or_overnight():
    d=candles(100);d['timestamp']=pd.date_range('2026-11-26 09:15',periods=75,freq='5min',tz='Asia/Kolkata').append(pd.date_range('2026-11-27 09:15',periods=25,freq='5min',tz='Asia/Kolkata'))
    e=triple_barriers(d,BarrierSpec(horizon=12),timeframe='5m')
    assert e.iloc[65:75].target_before_stop.isna().all()
    missing=d.drop(index=35).reset_index(drop=True)
    e=triple_barriers(missing,BarrierSpec(horizon=3),timeframe='5m')
    assert pd.isna(e.iloc[33].target_before_stop)


def test_sample_uniqueness_is_computed_per_instrument():
    events=pd.DataFrame(dict(instrument=['NSE:A','NSE:A','NSE:B'],event_start_index=[1,2,1],event_end_index=[3,4,3]))
    w=sample_uniqueness(events)
    assert w.iloc[0]==pytest.approx(2/3) and w.iloc[1]==pytest.approx(2/3)
    assert w.iloc[2]==1


def test_cross_sectional_folds_keep_dates_together_and_purge_event_ends():
    times=pd.date_range('2015-01-01',periods=1400,freq='B',tz=UTC)
    p=pd.DataFrame([dict(instrument=s,origin_time=t,event_end=times[min(i+5,len(times)-1)]) for i,t in enumerate(times) for s in ('NSE:A','NSE:B')])
    for f in chronological_folds(p):
        parts=[p.iloc[v] for v in (f.fit,f.weight,f.calibration,f.conformal,f.test)]
        for a,b in zip(parts,parts[1:]):
            assert a.event_end.max()<b.origin_time.min()
            assert not set(a.origin_time)&set(b.origin_time)


@pytest.mark.parametrize('method',['temperature','isotonic'])
def test_calibrated_probabilities_are_data_fitted_and_coherent(method):
    p=np.repeat([.1,.3,.7,.9],100);y=np.tile([0,1],200)
    c=BinaryCalibration(method).fit(p,y)
    q=c.predict([.1,.5,.9])
    assert np.isfinite(q).all() and (q>=0).all() and (q<=1).all()
    assert c.state()['method']==method


def test_conformal_requires_observed_calibration_outcomes():
    with pytest.raises(ValueError):conformal_radius([1],[0])
    radius=conformal_radius(np.arange(100),np.arange(100)-2)
    assert radius==2


def test_verified_split_adjustment_cannot_be_applied_twice():
    d=candles(30);now=datetime.now(UTC);effective=d.iloc[15].timestamp.to_pydatetime()
    action=dict(effective_at=effective,observed_at=now-timedelta(days=1),published_at=None,verified_publication=False,
                payload=dict(official_record=True,kind='SPLIT',share_ratio=2.))
    adjusted=adjust_as_traded(d,[action],now,'as_traded')
    assert adjusted.iloc[0].close==pytest.approx(d.iloc[0].close/2)
    assert adjusted.iloc[0].volume==pytest.approx(d.iloc[0].volume*2)
    assert adjusted.iloc[20].close==d.iloc[20].close
    with pytest.raises(ValueError,match='double-adjust'):adjust_as_traded(d,[action],now,'provider_split_adjusted')
