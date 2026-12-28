from datetime import date,datetime,timezone

import numpy as np
import pandas as pd
import pytest

from feature_study import evaluate_one, lagged_corr
from prospective_compare import admitted_clock,evaluation_mature,paired_scores,verify_plan


def test_cutoff_maturity_and_unsigned_draft():
    d=date(2026,12,7)
    stamp=lambda day,h,m:datetime(2026,12,day,h,m,tzinfo=timezone.utc)
    assert admitted_clock(stamp(7,3,0),stamp(7,3,29),d)
    assert not admitted_clock(stamp(7,3,29),stamp(7,3,30),d)
    assert not admitted_clock(stamp(7,3,4),stamp(7,3,1),d)
    assert not evaluation_mature(d,stamp(7,11,0),stamp(8,2,29))
    assert evaluation_mature(d,stamp(7,11,0),stamp(8,2,30))
    with pytest.raises(ValueError,match='approval|approved'):
        verify_plan({'status':'DRAFT_BLOCKED'},None,b'{}')


def test_same_universe_blend_and_ranked_missing_label_not_backfilled():
    keys=list(range(120))
    frame=pd.DataFrame({'v2_ranker':np.array(keys,dtype=float),'lowvol_liquidity':keys,'signal':keys,'actual_1':np.array(keys)-50.},index=keys)
    result=paired_scores(frame)
    assert result.blend.iloc[[0,-1]].to_list()==[0,1]
    frame.loc[119,'actual_1']=np.nan
    assert evaluate_one(frame,'signal',1)['top20']==pytest.approx(np.mean(np.arange(100,119)-50))
    assert evaluate_one(frame,'signal',1)['paired']==119
    with pytest.raises(ValueError):
        paired_scores(pd.concat([frame,frame.iloc[:1]]))
    frame.loc[0,'v2_ranker']=np.inf
    with pytest.raises(ValueError,match='Finite'):
        paired_scores(frame)


def test_gap_or_volume_correlation_undefined_for_constant_inputs():
    assert lagged_corr(np.array([1,2,3]),np.array([-1,-2,-3]))==pytest.approx(-1)
    assert np.isnan(lagged_corr(np.array([1,1,1]),np.array([1,2,3])))
