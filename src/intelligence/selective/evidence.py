"""Read saved trials and evaluate the declared family of accuracy hypotheses."""
from pathlib import Path
import json
from datetime import datetime,timezone
import numpy as np
import pandas as pd
from src.intelligence.selective.data import root
from src.intelligence.selective.engine import _curve
from src.intelligence.statistics import holm_adjust
from src.intelligence.engine import write_json


def summarize():
    folder=root();study=folder/'studies/phase4_v1';core=[];specialists=[]
    policy=json.loads((folder/'phase4_policy.json').read_text())
    for h in policy['horizons']:
        path=study/f'{h}d/report.json'
        if not path.exists():continue
        report=json.loads(path.read_text());f=pd.read_parquet(path.parent/'predictions.parquet',columns=['origin_time','fold','label_profit','p'])
        report['selective_curves']=_curve(f,f.p,f.label_profit,h,policy['confidence_thresholds']);core.append(report)
    specialist_root=study/'specialists'
    for task in ('close_direction','breakout_success','trend_continuation','pullback_recovery','mean_reversion','volatility_expansion','gap_continuation','gap_reversal','sector_outperformance','residual_return','relative_strength','target_before_stop'):
        path=specialist_root/(task+'.json')
        if not path.exists():continue
        report=json.loads(path.read_text());predictions=path.with_suffix('.parquet')
        if predictions.exists():
            f=pd.read_parquet(predictions);universe=next((r['metrics']['forecast_count'] for r in core if r['horizon']==5),len(f))
            report['selective_curves']=_curve(f,f.p,f.truth,5,policy['confidence_thresholds'],universe_count=universe)
        specialists.append(report)
    curves=[]
    for group,records in [('net_profit',core),('specialist',specialists)]:
        for report in records:
            for curve in report['selective_curves']:
                curves.append(dict(group=group,task=report.get('task','net_profit'),horizon=report['horizon'],**curve))
    # Missing trials count as null hypotheses, never disappear from correction.
    declared=72
    pvalues=[c['gain_pvalue'] if c['gain_pvalue'] is not None else 1. for c in curves]
    baseline_file=folder/'reports/VOLATILITY_NAIVE_CONTROLS.json'
    controls=json.loads(baseline_file.read_text())['records'] if baseline_file.exists() else []
    family_values=pvalues+[1.]*(declared-len(pvalues))+[b['gain_pvalue'] for b in controls]
    family_adjusted=holm_adjust(family_values);adjusted=family_adjusted[:len(curves)]
    for control,q in zip(controls,family_adjusted[declared:]):control['global_holm_pvalue']=float(q)
    for curve,q in zip(curves,adjusted):
        curve['global_holm_pvalue']=float(q)
        curve['qualified_statistical_subset']=bool(curve['meaningful_sample'] and curve.get('temporal_reproduction',False) and curve['accuracy_gain'].get('lower',-1)>0 and q<.05)
        curve['passes_unconditional_baseline']=curve['qualified_statistical_subset']
        if curve['task']=='volatility_expansion':
            curve['strong_naive_control_verified']=bool(controls and all(b['gain_interval']['lower']>0 and b['global_holm_pvalue']<.05 for b in controls))
            curve['qualified_statistical_subset']&=curve['strong_naive_control_verified']
    hypotheses=[]
    for goal in (.6,.7,.8,.9):
        passing=[c for c in curves if c['qualified_statistical_subset'] and c['accuracy_interval'].get('lower',-1)>=goal]
        hypotheses.append(dict(accuracy_goal=goal,statistically_supported_subsets=len(passing),profitable_trade_claims=0,qualified=False,reason='Accuracy must also survive portfolio costs, data verification and independent future evaluation'))
    meaningful=[c for c in curves if c['meaningful_sample'] and c.get('temporal_reproduction',False)]
    highest=max(meaningful,key=lambda c:c.get('accuracy') or -1) if meaningful else None
    result=dict(created_at=datetime.now(timezone.utc).isoformat(),core=core,specialists=specialists,curves=curves,hypotheses=hypotheses,highest_meaningful_reproduced_subset=highest,declared_hypotheses=declared,completed_horizons=len(core),completed_specialists=len(specialists),complete=len(core)==6 and len(specialists)==12,multiple_testing='Holm across 24 core and 48 specialist threshold hypotheses, including failed/empty trials',genuine_forward_matured_sessions=0,qualified=False,auto_promotion=False,note='Retrospective pre-final research, not untouched forward evidence. A model probability threshold is not achieved accuracy. Volatility/outperformance and target non-events are not profitable stock-direction claims.')
    result['strong_volatility_controls']=controls;result['total_corrected_comparisons']=declared+len(controls)
    result['multiple_testing']+='; post-result diagnostic controls are included conservatively and never used to select a new model'
    write_json(folder/'reports/SELECTIVE_EVIDENCE.json',result)
    return result


def load_evidence():
    path=root()/'reports/SELECTIVE_EVIDENCE.json'
    return json.loads(path.read_text()) if path.exists() else None
