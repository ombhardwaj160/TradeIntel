"""Fail-closed staged comparator. With the unsigned draft, never score observations."""
import hashlib
import math
from datetime import date,datetime,time,timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

IST=ZoneInfo('Asia/Kolkata')
HERE=Path(__file__).resolve().parent


def admitted_clock(publication,observed,session):
    if any(t.tzinfo is None for t in (publication,observed)):
        return False
    cutoff=datetime.combine(session,time(9),IST)
    return publication<=observed<cutoff


def verify_plan(plan,approval,payload):
    if plan.get('status')!='SEALED_APPROVED' or approval is None:
        raise ValueError('Prospective operation awaits a separately approved sealed slate')
    if approval.get('protocol_sha256')!=hashlib.sha256(payload).hexdigest():
        raise ValueError('Approval does not match the exact prospective protocol')
    dates=[date.fromisoformat(d) for d in plan['sessions']]
    if len(dates)!=80 or dates!=sorted(set(dates)):
        raise ValueError('Exactly 80 distinct verified sessions required')
    for name in ('calendar','universe','lineage','v2_ranker','v2_transform','feature_code','evaluator_code'):
        pin=plan['pins'][name]
        if hashlib.sha256(Path(pin['path']).read_bytes()).hexdigest()!=pin['sha256']:
            raise ValueError(f'Prospective hash mismatch for {name}')
    return dates


def paired_scores(rows):
    """Expected columns: verified same-cohort V2 score and Phase 11 factor."""
    values=rows[['v2_ranker','lowvol_liquidity']]
    if not rows.index.is_unique or not all(math.isfinite(x) for x in values.to_numpy().flat):
        raise ValueError('Finite paired rankings and a unique instrument key required')
    if len(rows)<20:
        raise ValueError('Too few paired securities')
    result=values.rank(method='average')
    result=(result-1)/(len(result)-1)
    return result.assign(blend=(result.v2_ranker+result.lowvol_liquidity)/2)


def evaluation_mature(exit_session,first_observed,as_of):
    if first_observed.tzinfo is None or as_of.tzinfo is None:
        return False
    return as_of>=max(first_observed,datetime.combine(exit_session+timedelta(days=1),time(8),IST))
