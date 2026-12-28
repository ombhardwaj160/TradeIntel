import numpy as np
import pandas as pd
import pytest
from src.intelligence.selective.costs import CashPolicy,fee_arrays,cash_fees,quantity_arrays

ENTRY='2026-11-27T09:15:00+05:30';CLOSE='2026-11-27T16:00:00+05:30';LATER='2026-11-30T16:00:00+05:30'

def test_same_session_is_intraday_even_for_cash_cnc_and_components_reconcile():
    r=cash_fees(100,102,10,ENTRY,CLOSE,.02,1000000)
    assert r['product']=='intraday' and r['dp']==0 and r['stt']==pytest.approx(1020*.00025)
    assert r['brokerage']==pytest.approx((1000+1020)*.0003)
    assert r['charges']==pytest.approx(sum(r[k] for k in ('brokerage','stt','exchange','sebi','stamp','gst','dp','spread','slippage','impact')))

def test_overnight_delivery_and_fee_change_use_actual_leg_dates():
    r=cash_fees(100,102,10,ENTRY,LATER,.02,1000000);assert r['product']=='delivery' and r['dp']==15.93 and r['brokerage']==0
    r=cash_fees(100,102,10,'2024-09-30T09:15:00+05:30','2024-10-01T16:00:00+05:30',.02,1000000)
    assert r['exchange']==pytest.approx(1000*.0000322+1020*.0000297)

def test_missing_risk_inputs_never_become_zero_costs():
    with pytest.raises(ValueError):cash_fees(100,101,10,ENTRY,CLOSE,np.nan,1000000)
    with pytest.raises(ValueError):cash_fees(100,101,.5,ENTRY,CLOSE,.02,1000000)
    with pytest.raises(ValueError):cash_fees(100,101,10,CLOSE,ENTRY,.02,1000000)

@pytest.mark.parametrize('capital',[500.,1000.,100000.])
def test_sizing_includes_stop_fees_and_never_uses_future_realized_exit(capital):
    policy=CashPolicy(capital=capital);q=quantity_arrays([50],[49],[.02],[1000000],[ENTRY],[LATER],policy)[0]
    if q:
        fee=cash_fees(50,49,int(q),ENTRY,LATER,.02,1000000,policy)['charges'];assert q+fee<=capital*.01+1e-8 and q*50+fee<=capital*.2+1e-8
    elif capital<=1000:assert q==0

def test_small_intraday_account_can_fit_without_inventing_delivery_dp():
    policy=CashPolicy(capital=500);q=quantity_arrays([50],[49],[.02],[1000000],[ENTRY],[CLOSE],policy)[0]
    assert q==1
