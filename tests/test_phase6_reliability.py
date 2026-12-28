import pandas as pd
import pytest
from src.intelligence.reliability import canonical_candles, reconcile_prefix, incremental_merge, official_match, require_market_context


def candles(first='2026-11-23', n=5):
    return pd.DataFrame(dict(timestamp=pd.date_range(first, periods=n, tz='Asia/Kolkata'), open=100., high=102., low=98., close=101., volume=1000.))


def test_added_older_rows_preserve_entire_original_prefix():
    a=candles();b=candles('2026-11-20',8)
    p=reconcile_prefix(a,b,pd.Timestamp('2026-11-27 16:00',tz='Asia/Kolkata'))
    assert p['accepted'] and p['category']=='older_history_only' and p['added_older_sessions']==3
    assert p['original_prefix_digest']==p['surviving_prefix_digest']


def test_changed_price_inside_window_rejected():
    a=candles();b=a.copy();b.loc[3,'close']=100.5
    p=reconcile_prefix(a,b,pd.Timestamp('2026-11-27',tz='Asia/Kolkata'))
    assert not p['accepted'] and p['changed_columns']['close']==1 and p['changed_in_input_window']==1


def test_old_revision_is_not_hidden_by_window():
    a=candles(n=250);b=a.copy();b.loc[0,'close']=100.5
    p=reconcile_prefix(a,b,pd.Timestamp('2027-08-01',tz='Asia/Kolkata'),input_sessions=20)
    assert not p['accepted'] and p['changed_in_input_window']==0


def test_missing_and_inserted_historical_sessions_rejected():
    a=candles();b=a.drop(index=2)
    assert reconcile_prefix(a,b,pd.Timestamp('2026-11-27',tz='Asia/Kolkata'))['category']=='missing_sessions'
    assert reconcile_prefix(b,a,pd.Timestamp('2026-11-27',tz='Asia/Kolkata'))['category']=='inserted_sessions'


def test_split_is_detected_but_not_guessed_verified():
    a=candles();b=a.copy();b[['open','high','low','close']]/=2;b.volume*=2
    p=reconcile_prefix(a,b,pd.Timestamp('2026-11-27',tz='Asia/Kolkata'))
    assert not p['accepted'] and p['category']=='possible_corporate_action'
    assert p['suspected_price_factor']==.5 and not p['corporate_action_verified']


def test_equivalent_daily_timezone_encoding_is_canonical():
    a=candles();b=a.copy();b['timestamp']=pd.date_range('2026-11-23',periods=5,tz='UTC')
    p=reconcile_prefix(a,b,pd.Timestamp('2026-11-27 16:00',tz='Asia/Kolkata'))
    assert p['accepted'] and p['timestamp_representation_changes']==5


def test_wrong_timezone_session_shift_rejected():
    a=candles();b=a.copy();b.timestamp=b.timestamp-pd.Timedelta(days=1)
    assert not reconcile_prefix(a,b,pd.Timestamp('2026-11-27',tz='Asia/Kolkata'))['accepted']


def test_duplicate_session_even_with_distinct_timestamps_rejected():
    a=candles();b=pd.concat([a.iloc[:1],a.iloc[:1].assign(timestamp=a.timestamp.iloc[0]+pd.Timedelta(hours=2))])
    with pytest.raises(ValueError,match='Duplicate'):canonical_candles(b)


def test_naive_timestamp_rejected():
    a=candles();a.timestamp=a.timestamp.dt.tz_localize(None)
    with pytest.raises(ValueError,match='Naive'):canonical_candles(a)


def test_incremental_does_not_overwrite_old_candle():
    a=candles();b=candles('2026-11-27',2);merged,p=incremental_merge(a,b,'2026-11-28')
    pd.testing.assert_frame_equal(merged.iloc[:len(a)].reset_index(drop=True),a.assign(timestamp=pd.to_datetime(a.timestamp,utc=True)))
    assert p['appended']==1
    b.loc[0,'close']=100.5
    with pytest.raises(ValueError,match='quarantined'):incremental_merge(a,b,'2026-11-28')


def test_provider_failure_cannot_destroy_cache():
    a=candles();before=a.copy(deep=True)
    with pytest.raises(ValueError):incremental_merge(a,pd.DataFrame(),'2026-11-28')
    pd.testing.assert_frame_equal(a,before)


def test_official_disagreement_or_missing_day_blocks():
    a=candles();row=pd.DataFrame([dict(symbol='TEST',open=100.,high=102.,low=98.,close=101.,volume=1000.)]).set_index('symbol')
    item=dict(frame=row,record=dict(source='https://nsearchives.nseindia.com/test',sha256='known',first_observed_at='now'))
    assert official_match(a,'TEST',['2026-11-27'],{'2026-11-27':item})['accepted']
    assert not official_match(a,'TEST',['2026-11-27','2026-11-28'],{'2026-11-27':item})['accepted']
    row.loc['TEST','volume']=1001
    assert not official_match(a,'TEST',['2026-11-27'],{'2026-11-27':item})['accepted']


def test_missing_market_context_fails_closed():
    with pytest.raises(ValueError,match='market context'):require_market_context(pd.DataFrame({'market_ret1':[1.]}))


def test_raw_split_path_is_blocked_even_when_original_prefix_is_preserved():
    from src.intelligence.reliability import frozen_input_proof
    old=candles('2026-11-30',1);new=pd.concat([old,candles('2026-12-01',1)],ignore_index=True)
    new.loc[1,['open','high','low','close']]/=2
    official={}
    for i,session in enumerate(['2026-11-30','2026-12-01']):
        row=new.iloc[i][['open','high','low','close','volume']].to_dict();row.update(symbol='TEST',previous_close=101. if i==0 else 50.5)
        official[session]=dict(frame=pd.DataFrame([row]).set_index('symbol'),record=dict(source='NSE',sha256=session,first_observed_at='now'))
    origin=pd.Timestamp('2026-11-30T16:00:00+05:30');times=pd.DatetimeIndex([origin,origin+pd.Timedelta(days=1)])
    proof=frozen_input_proof(old,new,origin,'TEST',times,official,'as_traded','as_traded')
    assert not proof['accepted'] and 'discontinuity' in proof['reason'] and proof['reconciliation']['accepted']
