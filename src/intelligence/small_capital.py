"""Integer-share, fee-aware planning; never turns an unqualified model into a trade."""
import numpy as np
import pandas as pd
from src.intelligence.costs import labelled_costs,CostPolicy


def plan(price,stop,target,capital=500.,risk_pct=1.,average_volume=None,asof=None,qualified=False,expected_gross_pct=None):
    values=np.asarray([price,stop,target,capital,risk_pct],float)
    if not np.isfinite(values).all() or min(values)<=0 or not stop<price<target or capital<500 or risk_pct>2:raise ValueError('Valid long-equity levels, capital >=500 and risk <=2% required')
    if average_volume is None or asof is None or not np.isfinite(average_volume) or average_volume<=0:return dict(action='NO TRADE',quantity=0,reasons=['Observed liquidity and data timestamp required'])
    if pd.Timestamp(asof).tzinfo is None:raise ValueError('Timezone-aware price timestamp required')
    policy=CostPolicy(capital=capital,risk_pct=risk_pct);allocation=capital*policy.maximum_allocation_pct/100
    upper=int(np.floor(min(allocation/price,capital*risk_pct/100/(price-stop),average_volume*policy.maximum_participation)))
    reasons=[];qty=0;stop_fee=None;target_fee=None
    def fees(exit_price,q):
        r=pd.DataFrame([dict(entry_price=price,exit_price=exit_price,stop_price=stop,origin_time=asof,volatility=abs(price-stop)/price,gross_return_pct=100*(exit_price/price-1))])
        return float(labelled_costs(r,[average_volume],policy,quantity=[q]).estimated_charges.iloc[0])
    # Binary search because the fixed DP charge makes small accounts especially
    # sensitive to charges. Risk includes the entire round-trip stop scenario.
    lo,hi=1,upper
    while lo<=hi:
        mid=(lo+hi)//2;cost=fees(stop,mid)
        if mid*(price-stop)+cost<=capital*risk_pct/100 and mid*price+cost<=allocation:qty=mid;lo=mid+1
        else:hi=mid-1
    if qty:
        stop_fee=fees(stop,qty);target_fee=fees(target,qty)
    else:reasons.append('No whole-share position fits allocation, liquidity and risk after charges')
    gross=None if expected_gross_pct is None else price*qty*float(expected_gross_pct)/100
    expected_fee=fees(price*(1+float(expected_gross_pct)/100),qty) if gross is not None and qty else None
    net=gross-expected_fee if expected_fee is not None else None
    if net is None:reasons.append('Expected gross edge at this capital is unverified')
    elif net<=0:reasons.append('Estimated charges eliminate the expected edge')
    if not qualified:reasons.append('Model has not passed independent forward qualification')
    return dict(action='PAPER CANDIDATE' if not reasons else 'NO TRADE',quantity=qty,capital=capital,risk_budget_inr=capital*risk_pct/100,allocation_limit_inr=allocation,stop_risk_inr=(price-stop)*qty+stop_fee if qty else None,target_gross_inr=(target-price)*qty if qty else None,estimated_target_charges_inr=target_fee,expected_net_inr=net,reasons=reasons,cost_note='Configured Indian delivery fees, DP and assumed spread/slippage/impact; broker costs unverified. Long equity only, no leverage or fractional shares.')
