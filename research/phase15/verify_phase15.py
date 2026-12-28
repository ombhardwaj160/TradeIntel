"""Check final artifacts and scope. Production paths are read-only."""
import csv
import sqlite3
from pathlib import Path

from inputs import HERE,P11,PROTOCOL,ROOT,RUNTIME,WORK,check_time,digest,read,setup,verify,write


def table(name):
    with (HERE/name).open(newline='',encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def cohort_counts(path,query):
    with sqlite3.connect(path.as_uri()+'?mode=ro',uri=True) as database:
        return database.execute(query).fetchone()


def main():
    job=setup()
    protocol=read(PROTOCOL)
    check_time(protocol)
    initial=read(HERE/'INPUT_RECEIPT.json')
    final=read(HERE/'WEIGHT_AND_REPLAY_RECEIPT.json')
    scheduled=read(HERE/'SCHEDULER_READONLY.json')
    assert scheduled['Enabled'] and scheduled['XmlMatches']
    assert initial['protocol_sha256']==digest(PROTOCOL)
    assert initial['rows']==final['rows']==88522 and initial['labelled']==final['labelled']==88387
    assert final['verified_v3_reproductions']==7 and final['research_origins']==60
    assert final['fit_attempts']==final['calibration_fits']==final['downloads']==0
    verify(initial['path'],initial['sha256'])
    models=table('MODEL_COMPARISON.csv')
    ensembles=table('ENSEMBLE_COMPARISON.csv')
    correlations=table('MODEL_CORRELATION_MATRIX.csv')
    assert len(models)==18 and len(correlations)>20
    assert all(int(row['dates'])==60 and int(row['scored_rows'])==88387 for row in models)
    active=[row for row in ensembles if row['method']==row['candidate']]
    assert len(active)==12 and all(float(row['prediction_coverage'])<1 for row in active if row['method']=='selective')
    assert all(not row['executed'] and not row['net_realised'] and not row['charges'] and row['cash']==1000
               for row in final['portfolio'])
    assert not (HERE/'META_MODEL_PROTOCOL.json').exists()
    prior=read(WORK/'phase14'/'PRESERVATION_CHECK.json')
    assert prior['monday']['unique']==13566 and prior['frozen_artifacts_verified']==116
    direction=cohort_counts(RUNTIME/'phase6'/'shadow.sqlite3',
        "select count(*),count(distinct id) from predictions where entry_due like '2026-12-07%'")
    profit=cohort_counts(RUNTIME/'phase4'/'selective_forward.sqlite3',
        "select count(*),count(distinct id) from forecasts where data_asof like '2026-12-04%'")
    assert direction==(9582,9582) and profit==(3984,3984)
    prod=read(RUNTIME/'phase6'/'LATEST_RESEARCH.json')
    manifest=read(RUNTIME/'daily'/'frozen_evaluation.json')
    pins={path:pin for horizon in manifest['models'].values() for path,pin in horizon['native_files'].items()}
    pins.update({row['path']:row['sha256'] for row in [*prod['models'].values(),*prod['controls'].values()]})
    incumbent=RUNTIME/'phase3'/'challengers'/'alpha_1d_20261129T040637_29332d'
    pins.update({str(incumbent/name):pin for name,pin in read(incumbent/'integrity.json').items()})
    assert len(pins)==116
    for path,pin in pins.items():
        verify(path,pin)
    prospective=WORK/'phase12'/'PROSPECTIVE_VALIDATION_PROTOCOL.json'
    verify(prospective,prior['prospective']['plan_sha256'])
    verify(WORK/'phase12'/'prospective_compare.py',prior['prospective']['evaluator_sha256'])
    plan=read(prospective)
    assert plan['status']=='DRAFT_BLOCKED' and not plan['approval'] and not plan['sessions']
    verify(P11/'V3_MODEL_PROTOCOL.json',prior['v3_protocol_sha256'])
    latest=read(RUNTIME/'phase7'/'latest.json')
    state=read(verify(RUNTIME/'phase7'/latest['report'],latest['sha256']))
    config=read(RUNTIME/'daily'/'config.json')
    assert {key:config[key] for key in prior['adaptive']['config']}==prior['adaptive']['config']
    assert not state['training'] and not state['live_orders']
    registry=read(WORK/'phase14'/'EXPERIMENT_REGISTRY.json')
    assert registry['fit_attempts']==7 and registry['protected_december_selection'] is False
    registry['entries'].extend([
        dict(id='phase15-fixed-collaboration',status='complete_exploratory_unqualified',independent_dates=60,
             labelled_stock_dates=88387,registered_methods=5,fit_attempts=0,qualified=0),
        dict(id='phase15-reliability-weighting',status='equal_weight_fallback',verified_prior_origins=0),
        dict(id='phase15-stacking',status='not_justified',fit_authorized=False),
        dict(id='phase15-cash-replay',status='no_affordable_top1_proposals',executed=0,capital_inr=1000)])
    write(HERE/'EXPERIMENT_REGISTRY.json',registry)
    write(HERE/'MODEL_ARTIFACT_INVENTORY.json',initial['provenance'])
    names=['PHASE15_RESEARCH_REPORT.md','MODEL_COMPARISON.csv','ENSEMBLE_COMPARISON.csv',
           'MODEL_CORRELATION_MATRIX.csv','MODEL_COLLABORATION_PROTOCOL.json','EXPERIMENT_REGISTRY.json',
           'MODEL_ARTIFACT_INVENTORY.json','REGIME_STABILITY.csv']
    assert all((HERE/name).stat().st_size>0 for name in names)
    write(HERE/'VERIFICATION_RECEIPT.json',dict(deliverables={name:digest(HERE/name) for name in names},
         outputs={name:digest(ROOT/name) for name in ('daily_comparison.parquet','daily_correlations.parquet',
                                                      'stock_collaboration.parquet')},
         monday_unique=direction[0]+profit[0],frozen_artifacts_verified=len(pins),v3_reproduced=7,
         scheduled_task=scheduled,adaptive_gate=state['research_eligibility'],protected_outcomes_used=0,
         new_fits=0,new_calibration=0,new_downloads=0,job=job.status()))
    print(f'Verified {len(models)} model and baseline rows, {len(active)} ensemble and target pairs, '
          f'{len(correlations)} correlations, 13,566 forecasts and 116 files.')


if __name__=='__main__':
    main()
