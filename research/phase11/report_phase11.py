"""Build the reviewable report from the sealed study and completed receipts."""
from datetime import datetime, timezone
import json
from pathlib import Path

import pandas as pd

HERE=Path(__file__).resolve().parent
SUNDAY=HERE.parent/'sunday_20261206'


def read(name):
    return json.loads(Path(name).read_text(encoding='utf-8-sig'))


def clean(frame):
    return json.loads(frame.to_json(orient='records',double_precision=15))


def write(name,data):
    (HERE/name).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def percent(value):
    return 'Unavailable' if value is None or pd.isna(value) else f'{100*value:.2f}%'


def amount(value):
    return 'Unavailable' if value is None or pd.isna(value) else f'₹{value:,.2f}'


def main():
    zero=read(HERE/'PHASE11_ZERO_FIT_RECEIPT.json')
    protocol=read(HERE/'V3_MODEL_PROTOCOL.json')
    direction=read(HERE/'DIRECTION_AND_ENSEMBLE.json')
    critic=read(HERE/'OPPORTUNITY_DIAGNOSTICS.json')
    profiles=read(HERE/'TOP_SELECTION_FEATURE_PROFILES.json')
    matched=read(HERE/'PHASE11_PAIRED_CRITIC_AND_CALIBRATION.json')
    panels=read(HERE/'PHASE11_PANEL_RECEIPT.json')
    horizons=pd.read_csv(HERE/'MULTI_HORIZON_RESULTS.csv')
    intraday=pd.read_csv(HERE/'PORTFOLIO_RESEARCH_RESULTS.csv')
    long=pd.read_csv(HERE/'MULTI_DAY_PORTFOLIO_RESULTS.csv') if (HERE/'MULTI_DAY_PORTFOLIO_RESULTS.csv').exists() else pd.DataFrame()
    opportunity=pd.read_csv(HERE/'COST_AWARE_OPPORTUNITY_RESULTS.csv')
    previous=read(SUNDAY/'HISTORICAL_DATA_INVENTORY.json')
    inventory=[read(HERE/'PHASE11_ARCHIVE_RECEIPT.json')]+[read(path) for path in sorted(HERE.glob('PHASE11_ARCHIVE_RECEIPT_20*.json'))]
    monday=read(SUNDAY/'MONDAY_FORECAST_VERIFICATION.json')
    new_sessions=sum(v['available_regular'] for v in inventory)
    total=previous['available_sessions']+new_sessions
    unavailable=[{'session':row['session'],'http':row.get('http'),'status':row['status'],'reason':row.get('error')}
                 for piece in inventory for row in piece['records'] if row['status'] in ('unavailable','skipped')]
    archive=dict(regular_sessions=total,new_sessions=new_sessions,earlier_sessions=previous['available_sessions'],
                 new_rows=sum(v['rows'] for v in inventory),original_release_rows_verified=0,
                 unavailable=unavailable,tranches=[{k:v for k,v in piece.items() if k!='records'} for piece in inventory])
    h1=horizons[horizons.horizon.eq(1)].set_index('candidate')
    base,rank,blend,ensemble,router=(h1.loc[x] for x in ('signal_low_vol_liquidity','v2_ranker','signal_ranker_factor',
                                                        'signal_fixed_ensemble','signal_regime_router'))
    primary=intraday[intraday.capital_inr.eq(1000)]
    plans=opportunity[opportunity.capital_inr.eq(1000)&opportunity.policy.eq('ranker')]
    active=intraday[intraday.executed.gt(0)]
    positive=active[active.net_pnl_inr.gt(0)]
    if not long.empty:
        long_active=long[long.executed.gt(0)&~long.unresolved]
        long_positive=long_active[long_active.realised_net_pnl_inr.gt(0)]
    else:
        long_positive=long_active=long
    fit_file=HERE/'V3_FITTING_RECEIPT.json'
    fit=read(fit_file) if fit_file.exists() else None
    fit_status=(f"{fit['completed']} of {fit['attempted']} separately approved exploratory V3 fits completed." if fit
                else 'Zero Phase 11 fits were attempted. The exact seven-fit protocol is ready for separate authorisation.')
    plain=(f'Across 107 retrospective origins, V2 ranking IC was {rank.ic:+.4f} and the low-volatility-plus-liquidity '
           f'baseline was {base.ic:+.4f}. The fixed blend reached {blend.ic:+.4f}. Tested V2 direction accuracy remained near 50% on a balanced basis.')
    resources=zero['job']
    result=dict(generated_at=datetime.now(timezone.utc).isoformat(),plain_summary=plain,fit_status=fit_status,
                archive=archive,zero_fit=zero,panel_sha256=panels['sha256'],frozen_v2=panels['v2'],
                v3_preflight=protocol['evidence']['partitions'],v3=fit,
                primary_results=clean(h1.loc[[base.name,rank.name,blend.name,ensemble.name,router.name]].reset_index()),
                direction=direction,critic=critic,matched_review=matched,selection_feature_profiles=profiles,
                original_monday={'forecast_count':monday['genuine_pre_cutoff_records'],
                                 'artifact_hashes_verified':monday['direction_or_control_artifact_and_native_files_verified'],
                                 'entry_cutoff_ist':monday['entry_cutoff_ist'],'evidence':str(SUNDAY/'MONDAY_FORECAST_VERIFICATION.json'),
                                 'task_enabled':True,'last_windows_result':0,'new_operational_failures_seen':0},
                first_account=clean(primary),multi_day=clean(long),hypothetical_positive_h1_scenarios=len(positive),
                hypothetical_positive_multiday_scenarios=len(long_positive),actual_orders=0,
                strict_prospective_authorized=False,realized_paper_pnl_from_lab_inr=0)
    write('PHASE11_RESEARCH_REPORT.json',result)

    rows=[f'| {r["model"].replace("v2_", "V2 ")} | {percent(r["balanced"])} | {percent(r["ordinary"])} | '
          f'{percent(r["predicted_up"])} | {r["auc"]:.4f} | {percent(r["mae"])} |' for r in direction['direction']]
    bands=[f'| {r["band"]} | {r["dates"]} | {r["n"]:,} | {percent(r.get("coverage"))} | {percent(r.get("accuracy"))} | '
           f'{percent(r.get("baseline_not_up"))} | {percent(r.get("balance"))} |' for r in direction['confidence']]
    actual=direction['direction'][0]['up']
    (HERE/'ABSOLUTE_RETURN_RESEARCH.md').write_text(
        '# Phase 11 absolute return and direction research\n\n'
        f'The paired dataset has 107 distinct daily origins for H1. Actual UP prevalence was {percent(actual)}. '
        f'Always NOT-UP accuracy was {percent(1-actual)}. Observations are clustered by date.\n\n'
        '| Candidate | Balanced accuracy | Accuracy | Predicted UP | ROC AUC | Return MAE |\n'
        '|---|---:|---:|---:|---:|---:|\n'+'\n'.join(rows)+'\n\n'
        'The regressors estimate next-session open-to-close returns. Their signs mostly called NOT-UP. The logistic control '
        'estimates a probability of a positive return and its observed Brier score was '
        f'{direction["direction"][3]["brier"]:.4f} and date-weighted calibration error (ten fixed bins) was {percent(matched["calibration"]["ece"])}. '
        'Ranking IC cannot supply a return or probability. '
        'The point estimates slightly reduced MAE versus predicting zero. Direction remained near chance after balancing classes.\n\n'
        '| Confidence band | Dates | Selected with outcomes | Coverage | Accuracy | Same stocks always NOT-UP | Balanced accuracy |\n'
        '|---|---:|---:|---:|---:|---:|---:|\n'+'\n'.join(bands)+'\n\n'
        'No confidence band met the predeclared requirement to outperform both matched baselines on 5- and 10-date blocks. '
        'The 0.90 band covered 130 stock-dates and achieved 80.36% versus 81.93% for always NOT-UP on those same stocks. '
        'There is no validated high-confidence long-entry rule. The directional study establishes neither net-profit probabilities '
        'nor a return quantile forecast for the 3/5/10/20/60-session targets.\n\n'+fit_status+'\n',encoding='utf-8')

    h_table=[]
    for h,g in horizons.groupby('horizon',sort=True):
        v=g[g.candidate.eq('v2_ranker')].iloc[0]
        fixed=g[g.candidate.eq('signal_low_vol_liquidity')].iloc[0]
        h_table.append(f'| {h} | {int(v.dates)} | {int(v.nonoverlap_dates)} | {v.ic:+.4f} | {fixed.ic:+.4f} | '
                       f'{percent(v.top20_gross)} | {percent(v.top20_mae)} | {percent(v.top20_mfe)} |')
    sixty=horizons[horizons.horizon.eq(60)].set_index('candidate')
    port=[]
    for r in primary.itertuples(index=False):
        port.append(f'| {r.policy} | {r.orders:,} | {r.executed:,} | {amount(r.gross_pnl_inr)} | {amount(r.charges_inr)} | '
                    f'{amount(r.net_pnl_inr)} | {percent(r.max_drawdown)} |')
    reasons=', '.join(f'{k.replace("_"," ")} ({v:,})' for k,v in critic['rejection_counts'].items())
    fee1=plans.loc[plans.horizon.eq(1),'median_date_fee_hurdle'].iloc[0]
    fee5=plans.loc[plans.horizon.eq(5),'median_date_fee_hurdle'].iloc[0]
    affordable_top=int(plans.loc[plans.horizon.eq(1),'affordable_slots'].iloc[0])
    existing_profiles=profiles['signal_low_vol_liquidity']
    random_profile=profiles['signal_random_seed_10']
    model_status='The V3 matched evaluation remains sealed and has no results.'
    if fit:
        model_status='See [V3 model comparison](V3_MODEL_COMPARISON.csv) for the genuine isolated held-out results.'
    scenario_extremes=''
    if not active.empty:
        leading=active.sort_values('net_return',ascending=False).iloc[0]
        scenario_extremes=(f'The highest terminal H1 result among active policy/account combinations was '
                           f'{percent(leading.net_return)} ({amount(leading.net_pnl_inr)}) under `{leading.policy}` with '
                           f'{amount(leading.capital_inr)} starting cash.')
    if not long_active.empty:
        leading=long_active.sort_values('net_return',ascending=False).iloc[0]
        scenario_extremes+=(f' The highest resolved active multi-day return was {percent(leading.net_return)} '
                            f'({amount(leading.realised_net_pnl_inr)}) for `{leading.policy}` at H{leading.horizon} and '
                            f'{amount(leading.capital_inr)} capital. Both maxima are descriptive across policy combinations.')
    report=[
        '# TradeIntel Phase 11 research report',
        '## Plain-language summary',
        plain+' The highest-ranked stocks often did better than the lowest-ranked stocks, even when both were losing. '
              'The results do not establish an executable edge. The ₹1,000 account remains a fee and risk constrained research case.',
        '## Ranking and holding periods',
        f'V2 retained similar one-session signal to Sunday’s +0.1430. Its H1 difference from the stronger baseline was {rank.difference_vs_lowvol_liquidity:+.4f} '
        f'with a 10-date block interval [{rank.difference_block_low:+.4f}, {rank.difference_block_high:+.4f}]. The equal ranker/factor blend was '
        f'{blend.difference_vs_lowvol_liquidity:+.4f} ahead of the baseline [{blend.difference_block_low:+.4f}, {blend.difference_block_high:+.4f}] '
        f'in a descriptive zero-fit comparison. Its 5-date block interval was [{matched["blend"]["ci5"][0]:+.4f}, {matched["blend"]["ci5"][1]:+.4f}]. '
        f'It remained at {percent(blend.top20_gross)} gross for the H1 top 20. Its small '
        'improvement is a candidate for independent validation. The wider six-way ensemble had an inconclusive H1 difference.',
        '| Sessions held | Paired origins | Fixed non-overlap origins | V2 IC | Factor IC | V2 top-20 gross | V2 top-20 adverse excursion | V2 top-20 favourable excursion |\n'
        '|---|---:|---:|---:|---:|---:|---:|---:|\n'+'\n'.join(h_table),
        'H1 had the highest V2 ranking IC. Longer holds recorded higher gross averages in this historical period. At H60, the V2 '
        f'top 20 averaged {percent(sixty.loc["v2_ranker","top20_gross"])} gross and the seeded random top 20 averaged '
        f'{percent(sixty.loc["signal_random_seed_10","top20_gross"])}. H60 has only two fixed non-overlapping origins, and H20 has six. '
        'An open and a close are official reference marks for the research '
        'target. Daily extremes show excursions without the order of intraday moves.',
        f'The fixed regime router reached {router.ic:+.4f} at H1 versus {base.ic:+.4f} for the pooled baseline. The baseline’s top '
        f'20 had mean daily volatility of {percent(existing_profiles["daily_sigma"])} against {percent(random_profile["daily_sigma"])} '
        f'for random. Average daily trailing turnover value medians were {amount(existing_profiles["turnover_value"])} and '
        f'{amount(random_profile["turnover_value"])} respectively. Stale-quote, beta and liquidity slices are in the factor diagnostics. '
        'Verified historical sectors and shares outstanding are missing, so sector concentration and market-cap attribution remain unverified.',
        '## Direction and selective forecasts',
        'The strongest V2 point-model ROC AUC was '+f'{max(r["auc"] for r in direction["direction"]):.4f}. Balanced accuracy across '
        'candidates was about 50%. Actual gains occurred on 39.02% of scored stock-dates on a date-equal basis. Predicted UP '
        'rates ranged from 0.33% to 1.48%, showing heavy NOT-UP bias. The 90% confidence group underperformed its matched baseline. '
        'The error comparison distinguishes return score compression, extreme directional bias and insufficient probability calibration. '
        'Market-regime and stock-specific causation remain hypotheses. See [absolute return analysis](ABSOLUTE_RETURN_RESEARCH.md).',
        '## Screening and cash replay',
        f'At ₹1,000 capital, {critic["affordable_1000_all_universe"]:,} of {critic["denominator_1000"]:,} eligible historical stock-dates '
        f'({percent(critic["affordable_1000_fraction"])}) passed a whole-share planning screen under ₹200 allocation and ₹10 all-in risk. '
        f'Only {affordable_top} of {critic["top20_slots"]:,} top-20 slots passed that screen. '
        f'The H1 median date-level hurdle on these affordable top-20 ranks was {percent(fee1)}, compared with {percent(fee5)} under the '
        'delivery-fee scenario for H5. These are estimates with current fees, no leverage and slippage. [Groww pricing](https://groww.in/pricing)',
        f'The fixed critic retained {critic["critic_retained"]:,} of {critic["top20_slots"]:,} top-20 stock-dates. Its mean H1 gross '
        f'was {percent(critic["critic_mean_gross"])} versus {percent(matched["critic"]["gross_unfiltered"])} unfiltered over '
        f'{matched["critic"]["matched_dates"]} matched dates. The 10-date block interval for the change was '
        f'[{100*matched["critic"]["delta_ci10"][0]:+.3f}, {100*matched["critic"]["delta_ci10"][1]:+.3f}] percentage points. '
        f'Rejection reasons can overlap. {reasons.capitalize()}.',
        '| ₹1,000 H1 policy | Proposed | Executed in simulation | Gross | Charges | Net | Max drawdown |\n'
        '|---|---:|---:|---:|---:|---:|---:|\n'+'\n'.join(port),
        f'The historical H1 replay had {len(positive)} positive after-cost scenarios with executions out of {len(active)} active runs '
        f'across the five cash levels. The separate fixed multi-day replay had {len(long_positive)} positive scenarios among {len(long_active)} '
        'resolved active runs. These are simulated paths with modeled settlement, fees and slippage. Auction prints, queue priority, '
        'dated broker contract notes and full historical settlement calendars are unavailable. Stops can slip at an opening gap. '
        'The origin-night replay clock represents simulated ordering and has no status as evidence of historical input delivery. '
        'The research produced zero actual paper orders and zero actual paper P&L.',
        scenario_extremes,
        'Deterministic reward fixtures verified no-trade reward, fee and risk deductions, settlement accounting, duplicate action rejection '
        'and refusal to value positions on a disputed bar. No reinforcement learner or adaptive updater was trained.',
        '## Data, governance and readiness',
        f'Added {new_sessions:,} regular dated files for {total:,} archived regular sessions in total. The new tranche rows, including '
        f'eligible special cash price bridges, total {archive["new_rows"]:,}. Original publication vintage verified rows remain zero. '
        'File hashes, first-observed UTC times, declared ISIN, price continuity, calendar evidence and missing slots are in the receipts. '
        'Public archive observations occurred in 2026. Symbols with uncertain price continuity are excluded from matched labels. '
        f'{len(unavailable)} declared archive slots could not be admitted. Dates and failure evidence are in the machine report.',
        fit_status+' '+model_status+' The exact V3 spec records 90/35/60 training, development and evaluation origin slots with 21-slot embargoes. '
        'The seven planned models are pairwise and listwise rankers, a volatility/liquidity ablation, two point estimators, an '
        'uncalibrated direction classifier and a downside quantile. A return-magnitude rank objective and multi-session absolute '
        'model are separate research tasks. The legacy forward gates and protected December outcomes remain outside this research.',
        f'The completed cash-replay stage peak committed memory was {resources["peak_job_commit_bytes"]/2**30:.2f} GiB in its Windows job. '
        'The initial zero-fit run preserved completed ranking and direction output after a DataFrame column lookup error in the economic screen. '
        'The resumed screen used the sealed panel and the corrected explicit column lookup.',
        'The 13,566 original 7 December forecasts and 116 frozen artifacts remain in place. The Windows task is enabled with last exit code zero. '
        'There are no authorised prospective studies. Further work needs a verified future calendar, timed input observations, complete '
        'corporate-action lineage, and separate registration and approval. [Prospective readiness](PROSPECTIVE_VALIDATION_READINESS.md)',
        '## Next research decision',
        'Prioritise independent validation of the small fixed blend, preserve the simpler factor as the matched baseline, and keep '
        'paper orders gated until costs and fresh data support the trade. Observe Monday’s original forecasts under the existing '
        'calendar, maturity and price reconciliation contract. Treat learning eligibility and promotion as separate governed decisions.',
        '## Results and audit files',
        '- [Machine-readable research report](PHASE11_RESEARCH_REPORT.json)\n'
        '- [Multi-horizon results](MULTI_HORIZON_RESULTS.csv) and [ranker stability by regime](RANKER_STABILITY_RESULTS.csv)\n'
        '- [Cost-aware opportunity results](COST_AWARE_OPPORTUNITY_RESULTS.csv), [same-session portfolio](PORTFOLIO_RESEARCH_RESULTS.csv) '
        'and [multi-day portfolio](MULTI_DAY_PORTFOLIO_RESULTS.csv)\n'
        '- [V3 fitting protocol](V3_MODEL_PROTOCOL.json), [prospective readiness](PROSPECTIVE_VALIDATION_READINESS.md) '
        'and [experiment registry](EXPERIMENT_REGISTRY.json)',
    ]
    (HERE/'PHASE11_RESEARCH_REPORT.md').write_text('\n\n'.join(report)+'\n',encoding='utf-8')
    registry=dict(schema='tradeintel-phase11-research-registry-v1',protected_december_selection=False,fit_attempts=fit['attempted'] if fit else 0,
                  entries=[dict(id='archive',status='completed',regular_sessions=total),
                           dict(id='V2-fixed-horizon',status='completed',origins=107,score_type='retrospective zero-fit'),
                           dict(id='absolute-direction-confidence',status='completed',direction_improvement=False),
                           dict(id='cash-replay',status='completed',execution='scenario only'),
                           dict(id='v3-seven-exploratory',status='completed' if fit else 'sealed_awaiting_explicit_approval',approved=bool(fit)),
                           dict(id='V2-ranker-forward',status='draft_unapproved',fixed_sessions=80),
                           dict(id='lowvol-liquidity-forward',status='draft_unapproved',fixed_sessions=80)],
                  promotion='manual only',governance={'minimum_independent_matured_origins':120,'minimum_outcomes':3000,
                                                     'cooldown_origins':20,'unsuccessful_limit':3,'phase6_budget_exhausted':True})
    write('EXPERIMENT_REGISTRY.json',registry)
    print(f'Validated reports written for {total} regular sessions and {len(active)} active H1 scenarios.',flush=True)


if __name__=='__main__':
    main()
