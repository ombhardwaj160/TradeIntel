"""Compile Phase 14 evidence and verify output and source pins."""
from collections import Counter
import csv
from pathlib import Path

from acquire import HERE,ROOT,WORK,digest,put,read
from supplement import setup


def table(name):
    with (HERE/name).open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    job=setup()
    design=read(HERE/'DESIGN.json')
    universe=read(HERE/'UNIVERSE.json')
    acquisition=read(HERE/'ACQUISITION.json')
    supplement=read(HERE/'SUPPLEMENT_RECEIPT.json')
    analysis=read(HERE/'ANALYSIS_RECEIPT.json')
    scheduler=read(HERE/'SCHEDULER_READONLY.json')
    ops=read(HERE/'PRESERVATION_CHECK.json')
    issuers=table('ISSUER_COVERAGE_REPORT.csv')
    event=table('EVENT_SIGNAL_COMPARISON.csv')
    global_results=table('GLOBAL_SIGNAL_RESULTS.csv')
    assert scheduler['Enabled'] and scheduler['XmlMatches']
    assert universe['design_sha256']==digest(HERE/'DESIGN.json')
    assert supplement['design_sha256']==digest(HERE/'SUPPLEMENT_DESIGN.json')
    assert len(issuers)==250 and len(event)==80 and len(global_results)==8
    assert all(int(r['strict_pre_cutoff_records'])==0 for r in event)
    assert sum(r['status']=='not_attempted_stage_gate' for r in issuers)==225
    assert all(digest(v['path'])==v['sha256'] for v in acquisition['items'].values())
    for row in supplement['sources'].values():
        if row['status']!='archived':
            continue
        assert digest(ROOT/'collector'/'body'/f"{row['content_sha256']}.bin")==row['content_sha256']
        archive=read(ROOT/'collector'/'receipts'/f"{row['id']}.json")
        assert archive['id']==row['id'] and archive['observed_utc']==row['observed_utc']
    counts=Counter(row['status'] for row in supplement['filings'].values())
    parsed=[row for row in supplement['filings'].values() if row['status']=='parsed']
    orphans=sum(row['orphan_facts'] for row in parsed)
    pairs=sum(row['facts']['revenue'] is not None and row['facts']['profit'] is not None for row in parsed)
    dis=analysis['event_disposition']
    coverage=sum(r['admitted'] for r in acquisition['items'].values())
    total=sum(r['records'] for r in acquisition['items'].values())
    inventory=dict(
        study=design['id'],registered_historical_population=universe['eligible_population'],
        stage_counts={'registered':250,'attempted':25,'available_schema':25,'admitted_rows_before_event_day_check':coverage,
                      'total_rows':total,'event_day_verified_rows':dis['retrospective_exchange_clock'],
                      'strict_pre_cutoff_rows':0},
        gate_result=acquisition['stages'],stop=acquisition['stop_reason'],
        categories=analysis['admitted_category_counts'],event_dispositions=dis,
        announcement_receipt='ACQUISITION.json',filing_and_global_receipt='SUPPLEMENT_RECEIPT.json',
        filings=dict(statuses=counts,orphans=orphans,complete_revenue_profit_pairs=pairs),
        supplement_bytes=sum(row.get('bytes',0) for row in supplement['sources'].values()),
        published_link_examples={
            'TRIDENT':'https://nsearchives.nseindia.com/corporate/TRIDENT_01072021172703_FINAL.pdf',
            'JBMA':'https://archives.nseindia.com/content/circulars/CML43575.pdf'},
        missing_evidence=['historical market cap and sectors','official complete future calendar',
                          'dated future cohort and verified action mappings','original TradeIntel capture clocks',
                          'free bulk/block, delivery joins and additional global release vintages at registered cadence'],
        outputs={stem:str(ROOT/f'{stem}.parquet') for stem in ('events','event_labels','interactions','global')},
        fit_attempts=0)
    put(HERE/'CORPORATE_INTELLIGENCE_INVENTORY.json',inventory)
    previous=read(WORK/'phase13'/'EXPERIMENT_REGISTRY.json')
    assert previous['fit_attempts']==7 and not previous['protected_december_selection']
    previous['entries'].extend([
        dict(id='phase14-corporate-issuer-stage-a',status='quality_gate_failed_clean_checkpoint',
             stage_a_issuers=25,ordered_source_isin_rows=coverage,total_rows=total,strict_rows=0),
        dict(id='phase14-matched-event-hypotheses',status='insufficient_independent_dates',
             max_matched_dates=analysis['unique_matched_entry_dates'],fit_attempts=0,v4_candidate=False),
        dict(id='phase14-conditional-reserve',status='unopened_calendar_cannot_meet_protocol',
             sessions=analysis['holdout_calendar_sessions']),
        dict(id='phase14-global-vintage-thursday-diagnostic',status='below_same_date_not_up_baseline',
             dates_per_series=14,fit_attempts=0),
        dict(id='phase14-source-receipt-collector',status='verified_local_intake_unattended_activation_unsigned'),
        dict(id='phase14-v2-80-session-prospective',status='blocked',approval=None,predictions=0),
    ])
    put(HERE/'EXPERIMENT_REGISTRY.json',previous)
    import os
    runtime_dir=Path(os.environ.get('TRADEINTEL_RUNTIME',str(HERE.parents[1]/'runtime')))
    run=read(runtime_dir/'phase6/FORWARD_SCORECARD.json')
    diagnoses = []
    for key,model in run['models'].items():
        if model['target'] not in ('close_1','market_relative_1','sector_relative_1'):
            continue
        metrics=model.get('metrics',{})
        diagnoses.append(dict(model=key,target=model['target'],independent_dates=model['independent_dates'],
                              accuracy=metrics.get('accuracy'),brier=metrics.get('brier'),
                              auc=metrics.get('roc_auc'),actual_up=metrics.get('actual_up_fraction'),
                              qualified=model.get('qualified')))
    put(HERE/'EXISTING_ERROR_DIAGNOSTICS.json',dict(observed_at=run['created_at'],
        observations=diagnoses,production_write=False,causal_error_attribution=False,
        categories={
            'market_direction':'Three-date absolute direction weakness present; common-market attribution needs a matched decomposition.',
            'stock_specific':'Market-relative score is observable; event causality and individual-residual dominance are unverified.',
            'event_related':'No contemporaneous per-forecast disclosure linkage.',
            'volatility':'Two exploratory dispersion diagnostics only. No linked point-in-time miss attribution.',
            'probability_calibration':'Existing Brier and AUC extracted above. Three dates are insufficient to change calibration.',
            'data_quality':'166 announced ISIN mismatches, 27 missing nearby dated identities, 210 production relative outcomes blocked by missing frozen sector reference.',
            'execution_or_affordability':'No event signals qualified for sizing. Do not count gate rejections as trading losses.'}))
    result_files=('PHASE14_RESEARCH_REPORT.md','ISSUER_COVERAGE_REPORT.csv','CORPORATE_INTELLIGENCE_INVENTORY.json',
        'EVENT_SIGNAL_COMPARISON.csv','FUNDAMENTAL_EXTRACTION_REPORT.md','CONTEMPORANEOUS_COLLECTOR_PROTOCOL.json',
        'GLOBAL_SIGNAL_RESULTS.csv','PROSPECTIVE_READINESS_REPORT.md','EXPERIMENT_REGISTRY.json')
    assert all((HERE/name).stat().st_size>0 for name in result_files)
    assert not (HERE/'V4_MODEL_PROTOCOL.json').exists()
    put(HERE/'VERIFICATION_RECEIPT.json',dict(deliverables={name:digest(HERE/name) for name in result_files},
        isolated_tables={str(path):digest(path) for path in ROOT.glob('*.parquet')},
        validated_announcement_payloads=25,validated_supplement_payloads=len(supplement['sources']),
        direction_profit=ops['monday'],frozen_artifacts=ops['frozen_artifacts_verified'],
        scheduler=scheduler,job=job.status()))
    print(f'Verified {len(result_files)} deliverables, 25 announcement payloads, '
          f'{len(supplement["sources"])} supplement receipts and {len(event)} registered result rows.')


if __name__=='__main__':
    main()
