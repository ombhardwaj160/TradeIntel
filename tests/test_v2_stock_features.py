import numpy as np
import pandas as pd
import pytest

from src.intelligence.v2_stock_features import Panel,mean_leave_one,rolling_beta,signal_scores


def as_traded():
    days=pd.date_range('2022-01-03',periods=45,freq='B').strftime('%Y-%m-%d').tolist()
    rng=np.random.default_rng(10)
    market=rng.normal(.0001,.004,len(days))
    output=[]
    for s in range(24):
        close=np.round(70*np.cumprod(1+market*(.7+s/30)+rng.normal(.0006,.002,len(days))),2)
        for t,d in enumerate(days):
            output.append(dict(day=d,exchange='NSE',isin=f'INE000{s:03d}001',symbol=f'S{s:02}',series='EQ',
              close=close[t],open=close[t]-.20,volume=10000+500*t+s,
              official_previous_close=close[max(t-1,0)],price_basis='as_traded'))
    return pd.DataFrame(output),days


def test_future_quote_changes_label_only():
    data,days=as_traded()
    primary=Panel(data,days)
    features,ids,_=primary.features(32)
    changed=data.copy()
    sel=changed.day.eq(days[33])
    changed.loc[sel,'close']+=7
    secondary=Panel(changed,days)
    altered,alt_ids,_=secondary.features(32)
    pd.testing.assert_frame_equal(features,altered)
    assert np.array_equal(ids,alt_ids)
    y,*_=primary.label(32,ids,features.beta20)
    y2,*_=secondary.label(32,ids,features.beta20)
    assert np.all(y2>y)


def test_split_or_new_symbol_excludes_stock_at_origin():
    data,days=as_traded()
    first=data.symbol.eq('S00')&data.day.eq(days[10])
    data.loc[first,'official_previous_close']=11
    rename=data.symbol.eq('S01')&data.day.eq(days[12])
    data.loc[rename,'symbol']='OLD'
    result,_,population=Panel(data,days).features(31)
    assert population==24
    assert len(result)==22
    assert 'S00' not in result.index.get_level_values('symbol')
    assert 'S01' not in result.index.get_level_values('symbol')


def test_leave_one_out_and_beta_are_mathematically_known():
    values=np.array([[1.,2.,3.],[4.,5.,6.]])
    loo,average=mean_leave_one(values,np.full_like(values,True,dtype=bool))
    np.testing.assert_allclose(loo,[[2.5,2,1.5],[5.5,5,4.5]])
    np.testing.assert_allclose(average,[2,5])
    np.testing.assert_allclose(rolling_beta(2*values,values),np.repeat(2.,3))


def test_single_market_subtraction_preserves_stock_rank():
    data,days=as_traded()
    signals=signal_scores(Panel(data,days).features(32)[0],days[33],.03)
    np.testing.assert_array_equal(signals.market_relative_strength,signals.momentum5)


def test_special_session_bridges_only_both_verified_price_links():
    data,days=as_traded()
    before,special,after=days[9:12]
    slate=[d for d in days if d!=special]
    verified=data[data.day.eq(special)].copy()
    mask=verified.symbol.eq('S00')
    verified.loc[mask,'official_previous_close']+=100.
    panel=Panel(data[~data.day.eq(special)],slate,(before,special,after,verified))
    frame,_,population=panel.features(31)
    assert population==24 and len(frame)==23
    assert 'S00' not in frame.index.get_level_values('symbol')
    with pytest.raises(ValueError,match='calendar boundary'):
        Panel(data[~data.day.eq(special)],slate,(days[8],special,after,verified))


