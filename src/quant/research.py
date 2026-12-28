"""Local analyst roles, matured scorecards and controlled model monitoring."""
from dataclasses import dataclass,asdict
import numpy as np
from src.quant.validation import metrics,psi


@dataclass(frozen=True)
class AnalystReport:
    role: str
    status: str
    findings: tuple
    sources: tuple=()


def analyst_team(technical,regime,forecast,institutions=None,sentiment=None,options=None):
    """TradingAgents-inspired evidence debate, executed as deterministic roles.

    It is deliberately transparent that no LLM/API agent has been invoked.
    Text is displayed as evidence, never executed or interpreted as instructions.
    """
    reports=[AnalystReport('Technical analyst','available' if technical else 'missing',tuple([str(technical)] if technical else ['Price evidence missing'])),
             AnalystReport('Regime analyst','available' if regime and regime.get('state')!='Unavailable' else 'missing',tuple([str(regime)] if regime else ['Verified benchmark missing'])),
             AnalystReport('Quant analyst','available' if forecast else 'missing',tuple([f"Walk-forward validation: {bool(forecast.get('validated_oos'))}; probabilities require chronology and calibration"] if forecast else ['No trained model report'])),
             AnalystReport('Institutional analyst','available' if institutions and institutions.get('stock_evidence') else 'missing',tuple([str(institutions)] if institutions else ['Delivery and deal disclosures missing'])),
             AnalystReport('News analyst','available' if sentiment and sentiment.get('available') else 'missing',tuple([str(sentiment)] if sentiment else ['No sourced, timestamped FinBERT sentiment'])),
             AnalystReport('Options analyst','available' if options and options.get('available') else 'missing',tuple([str(options)] if options else ['No verified option-chain snapshot'])),
             AnalystReport('Bull researcher','conditional',('A confirmed breakout and positive, independently validated net edge would support a paper long.',)),
             AnalystReport('Bear researcher','conditional',('Stale data, failed breakouts, adjustment gaps, drift or weak calibration invalidate a new trade.',)),
             AnalystReport('Risk reviewer','veto',('Reject any new trade until required data, out-of-sample, confidence, cost and exposure gates pass.',))]
    return dict(engine='Local deterministic analyst roles; no external LLM calls',reports=[asdict(r) for r in reports])


def scorecard(predictions):
    resolved=[r for r in predictions if r.get('outcome') and r['payload'].get('probabilities') is not None]
    if not resolved: return dict(available=False,reason='No matured predictions have a sourced target close. No accuracy is reported.')
    p=[r['payload']['probabilities'] for r in resolved]
    y=np.array([r['outcome']['return_pct'] for r in resolved])
    estimates=[r['payload'].get('estimate_pct',0.) for r in resolved]
    # Uniform probability baseline is declared, not fitted to these outcomes.
    result=metrics(p,y,estimates,[1/3]*3)
    result.update(available=True,mode=resolved[0]['mode'],baseline='Uniform three-class probability and zero-return price estimate',
                  independent=False,note='Live horizons may overlap. These descriptive scores do not establish independent strategy performance.')
    return result


def drift(errors,reference_features=None,current_features=None):
    result=dict(available=len(errors)>=30,error_samples=len(errors),drift=False,feature_psi=None,action='Observe; no automatic retraining or promotion')
    if len(errors)<30: return dict(result,reason='At least 30 matured errors required')
    try:
        from river.drift import ADWIN
        detector=ADWIN(delta=.002)
        for value in errors:
            if not np.isfinite(value): raise ValueError('Non-finite prediction error')
            detector.update(float(value))
            if detector.drift_detected: result['drift']=True
        result['method']='River ADWIN on matured errors'
    except (ImportError,OSError) as exc:
        result.update(available=False,reason=f'ADWIN unavailable: {type(exc).__name__}: {str(exc)[:240]}')
    if reference_features is not None and current_features is not None:
        values=[psi(a,b) for a,b in zip(np.asarray(reference_features).T,np.asarray(current_features).T)]
        result['feature_psi']=values
        if any(v is not None and v>.25 for v in values): result['drift']=True
    if result['drift']: result['action']='Create a retraining proposal; test a challenger on a new future holdout before manual promotion'
    return result


def compare(champion,challenger):
    # Comparing different holdouts rewards cherry-picking and is disallowed.
    a=[r['origin'] for r in champion['rows']];b=[r['origin'] for r in challenger['rows']]
    if a!=b or champion['horizon']!=challenger['horizon'] or champion['instrument']!=challenger['instrument']:
        raise ValueError('Champion and challenger must use identical frozen origins, instrument and horizon')
    if [r['close_return_pct'] for r in champion['rows']] != [r['close_return_pct'] for r in challenger['rows']]: raise ValueError('Dataset/outcome versions differ')
    onehot=np.eye(3)[np.where(np.array([r['close_return_pct'] for r in champion['rows']])<-.25,0,np.where(np.array([r['close_return_pct'] for r in champion['rows']])>.25,2,1))]
    loss=lambda r:np.sum((np.array([p['probabilities'] for p in r['rows']])-onehot)**2,axis=1)
    improvement=loss(champion)-loss(challenger)
    enough=len(improvement)>=60
    # Conservative paired standard-error bound; exploratory comparison, no auto-promotion.
    lower=float(improvement.mean()-1.96*improvement.std(ddof=1)/np.sqrt(len(improvement))) if len(improvement)>1 else None
    return dict(paired_samples=len(improvement),brier_improvement=float(improvement.mean()),lower_95=lower,
                eligible=bool(enough and lower is not None and lower>0 and challenger.get('validated_oos')),auto_promote=False,
                note='Repeated selection needs a new untouched forward holdout; user approval is required to promote')
