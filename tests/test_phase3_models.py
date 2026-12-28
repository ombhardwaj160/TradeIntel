from datetime import datetime,timezone,timedelta
import numpy as np
import pandas as pd
import pytest
from src.intelligence.alpha_models import FeatureSchema,ProbabilityCalibration,honest_weights
from src.intelligence.output_health import check_outputs
from src.intelligence.alpha_features import enrich_stock
from tests.test_intelligence_integrity import candles


def test_schema_uses_training_imputation_and_preserves_named_order():
    train=pd.DataFrame(dict(a=[1.,2.,3.],b=[10.,20.,30.]))
    schema=FeatureSchema().fit(train,['a','b']);expected=schema.transform(train)
    np.testing.assert_allclose(schema.transform(train[['b','a']]),expected)
    with pytest.raises(ValueError,match='schema mismatch'):schema.transform(train[['a']])
    new=pd.DataFrame(dict(a=[np.nan],b=[20.]));assert schema.transform(new)[0,0]==0
    state=FeatureSchema.load(schema.state());np.testing.assert_allclose(state.transform(train),expected)


def test_collapsed_forecasts_are_unusable_even_when_positive():
    f=pd.DataFrame(dict(origin_time=pd.to_datetime(['2022-01-01T10:30Z']*100)))
    p=pd.DataFrame(dict(return_estimate=[1.97]*100,p_up=[.7]*100))
    assert not check_outputs(f,p)['usable']
    p.return_estimate=np.linspace(-1,1,100);assert check_outputs(f,p)['usable']
    assert not check_outputs(f,p,expected_asof='2022-01-02T10:30Z')['usable']
    mixed=f.copy();mixed.loc[0,'origin_time']=pd.Timestamp('2021-12-31T10:30Z')
    assert not check_outputs(mixed,p,expected_asof='2022-01-01T10:30Z')['usable']
    assert not check_outputs(f,p,reference_mae=2,baseline_mae=1)['usable']


def test_forward_label_columns_cannot_enter_feature_schema_by_default():
    from src.intelligence.alpha_features import FEATURES
    assert not any('label_' in f or f in ('target_before_stop','net_return_pct','event_end','exit_price') for f in FEATURES)
    from src.intelligence.alpha_models import AlphaForecaster
    with pytest.raises(ValueError,match='future outcome'):AlphaForecaster(features=['ret1','target_before_stop']).fit(pd.DataFrame())


def test_new_factors_do_not_change_when_future_prices_change():
    d=candles(500);before=enrich_stock(d);d.loc[400:,['open','high','low','close']]*=2;after=enrich_stock(d)
    pd.testing.assert_frame_equal(before.iloc[:400],after.iloc[:400])


def test_platt_calibration_has_intercept_and_rejects_no_outcomes():
    p=np.linspace(.3,.7,400);y=np.tile([0,1,1,1],100);cal=ProbabilityCalibration().fit(p,y)
    assert cal.predict([.5])[0]>.6
    with pytest.raises(ValueError):ProbabilityCalibration().fit([.5],[1])


def test_weight_caps_do_not_give_sparse_dates_hundredfold_influence():
    f=pd.DataFrame(dict(instrument=['NSE:A']*100,origin_time=pd.date_range('2020-01-01',periods=100,tz='UTC'),event_start_index=np.arange(100),event_end_index=np.arange(100)))
    weights=honest_weights(f);assert np.isfinite(weights).all() and weights.mean()==pytest.approx(1.) and weights.max()<6
