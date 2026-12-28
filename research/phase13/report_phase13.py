"""Phase 13 handoff, built only from archived evidence and completed calculations."""
import csv
from hashlib import file_digest
from pathlib import Path

from probe import APP,HERE,P11,put,read

P12=HERE.parent/'phase12'


def sha(path):
    with Path(path).open('rb') as handle:
        return file_digest(handle,'sha256').hexdigest()


def text(name,content):
    (HERE/name).write_text(content.strip()+'\n',encoding='utf-8')


def pct(value):
    return f'{100*float(value):+.3f}%' if value not in ('',None) else 'Unavailable'


def main():
    initial=read(HERE/'PROBE_RECEIPT.json')['sources']
    alternate=read(HERE/'ALTERNATE_PROBE_RECEIPT.json')['sources']
    filing=read(HERE/'FILING_PROBE_RECEIPT.json')['records']
    study=read(HERE/'EVENT_STUDY_RECEIPT.json')
    vix=read(HERE/'GLOBAL_STATS.json')
    finance=read(HERE/'FUNDAMENTAL_FACTS.json')
    ops=read(HERE/'PRESERVATION_CHECK.json')
    assert study['additional_fits']==finance['strict_rows']==study['strict_events']==0
    assert study['design_sha256']==sha(HERE/'DESIGN.json')
    for pin in study['files'].values():
        assert sha(pin['path'])==pin['sha256']
    for probe in (initial,alternate):
        assert all(sha(r['path'])==r['hash'] for r in probe.values() if 'path' in r)
    archived=[r for r in filing.values() if r.get('path')]
    assert all(sha(r['path'])==r['sha256'] for r in archived)
    outcome=read(P12/'PROSPECTIVE_VALIDATION_PROTOCOL.json')
    code=P12/'prospective_compare.py'
    prospective_hash=sha(P12/'PROSPECTIVE_VALIDATION_PROTOCOL.json')
    assert outcome['status']=='DRAFT_BLOCKED' and not outcome['sessions']
    registry=read(P12/'EXPERIMENT_REGISTRY.json')
    assert registry['fit_attempts']==7
    v2=read(P11.parent/'sunday_20261206/PROSPECTIVE_V2_RANKER_DRAFT.json')['code_and_artifact']
    v2_path=Path(v2['artifact'])
    assert sha(v2_path)==outcome['frozen_artifact_sha256']['v2_ranker']
    assert sha(v2_path.with_name('transform.json'))==outcome['frozen_artifact_sha256']['v2_transform']
    with (HERE/'EVENT_INTELLIGENCE_RESULTS.csv').open(encoding='utf-8',newline='') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==25
    all_h=[r for r in rows if r['bucket']=='all']
    h1=all_h[0]
    h20=all_h[-1]
    assert [r['horizon'] for r in all_h]==['1','3','5','10','20']
    assert int(h1['candidate_events'])*5==study['event_rows']
    assert ops['forecast_receipt_count']==13566 and ops['frozen_verified']==116
    portfolio=study['portfolio']
    xbrl_orphans=sum(r['unbound_references'] for r in finance['xbrl'])
    xbrl_complete=sum(r['revenue'] is not None and r['profit'] is not None for r in finance['xbrl'])
    matched_bse=finance['source_match_nse_bse']
    put(HERE/'CORPORATE_EVENT_SOURCE_INVENTORY.json',dict(
        study_id=read(HERE/'DESIGN.json')['id'],scope='TCS, INFY and RELIANCE, 19 April to 30 July 2021',
        initial_sources=initial,official_redirect_and_fallback=alternate,filing_records=filing,
        source_reliability=dict(nse_dissemination_and_dated_identity=study['identity_clock_matches'],
            strict_contemporaneous_observations=0,matched_nse_bse_attachment=matched_bse,
            bse_batch_api='403; stopped',bulk_block='503; no usable batch',actions='two action records without dissemination clocks',
            xbrl_missing_context_references=xbrl_orphans,xbrl_revenue_and_profit_ready=xbrl_complete),
        budget_inr=0,storage='D: raw, hashes and receipts; internal research only',fitted_models=0))
    f=finance['curated'][-1]
    text('FUNDAMENTAL_FEATURE_REPORT.md',f"""
# Phase 13 fundamental features

Twelve consolidated non-cumulative quarterly XBRL links were acquired after checking the NSE results metadata. The numeric parser rejected facts without a declared matching context, period, issuer, consolidation and INR unit. There were **{xbrl_orphans} unbound references** among the inspected facts and **{xbrl_complete} complete machine-admitted revenue/profit pairs**. Disclosed amounts were not inferred from orphan tags, nor were fiscal-year cash flows treated as comparable quarterly flows.

For TCS, verified source PDFs support a small manually extracted, separately identified example. The June 2021 attachment served by NSE and BSE was byte-identical. Its results metadata records **{f['published_ist']}** as the NSE dissemination time. This is the result metadata clock. The archived bytes were acquired in 2026, so the observations are retrospective. The full June 2020 exchange PDF exceeded the probe’s download bound. The issuer’s smaller original INR release supplied the year-earlier figures and was checked against the exchange’s published copy.

| TCS, quarter ended June 2021 | Change |
|---|---:|
| Revenue versus June 2020 | {pct(f['revenue_yoy'])} |
| Attributable profit versus June 2020 | {pct(f['profit_yoy'])} |
| Revenue versus March 2021 | {pct(f['revenue_qoq'])} |
| Attributable profit versus March 2021 | {pct(f['profit_qoq'])} |
| Reported operating margin versus June 2020 | {f['margin_yoy_pp']:+.2f} pp |
| Reported operating cash versus June 2020 | {pct(f['operating_cash_yoy'])} |
| Earnings growth acceleration versus March 2021 reported YoY | {f['earnings_acceleration_pp']:+.2f} pp |

Prior comparisons use earlier published records for the same ISIN and accounting scope. Later filings cannot overwrite earlier feature availability. Comparable debt changes and earnings expectations remain unavailable. There is no earnings-surprise value and no inference from this example about forecast quality. [June 2021 NSE filing](https://nsearchives.nseindia.com/corporate/TCS_08072021184708_SEFiling.pdf#page=16) · [March 2021 NSE filing](https://nsearchives.nseindia.com/corporate/TCS_12042021184708_SEfilingPg1and2.pdf#page=35) · [June 2020 issuer original](https://www.tcs.com/content/dam/tcs/investor-relations/financial-statements/2020-21/q1/IND%20AS/Press%20Release%20-%20INR.pdf)
""")
    text('GLOBAL_INTELLIGENCE_REPORT.md',f"""
# Phase 13 global intelligence

The initial ALFRED probe captured NASDAQCOM, VIXCLS, DEXINUS and DCOILBRENTEU history in an August 2021 vintage. The SP500 query returned HTTP 404. A dated NSE daily index file contained India VIX for 9 July 2021. It supplied descriptive coverage for one date without an original publication clock. The broad US, FX, oil and India VIX samples cannot be used as independently timed historical predictors from these receipts.

For CBOE VIX only, each weekly Indian anchor had a separate ALFRED vintage ending two calendar days earlier. The lag avoids overnight cutoff and same-day holiday ambiguities. Missing U.S. observations were skipped, and the next official Indian session was used where an anchor fell on a closure. The benchmark is the date-matched mean return of eligible NSE cash stocks, with volatility represented by cross-sectional return dispersion. It is a descriptive reconstructed test. Date-level ALFRED history does not verify a contemporaneous TradeIntel observation.

Over **{vix['dates']} date clusters**, the rule that a VIX rise points to a weaker Indian session was correct **{vix['direction_accuracy']:.2%}** of the time. Always NOT-UP was **{vix['always_not_up']:.2%}** and always UP was **{1-vix['always_not_up']:.2%}** on those same directional dates. VIX-change rank correlation with Indian return dispersion was **{vix['volatility_spearman']:+.4f}**. The pilot did not establish additional market-direction or volatility information. The small sample also fell below the registered 30-date inference floor.

The source ledger records sampled URLs, verified snapshots and actual receipt times. Before adding other global features, capture provider-specific released-at time, effective market close, holiday calendar, rights and exact series/contract. Avoid substituting stale futures with spot or dated reference fixings. [ALFRED real-time periods](https://fred.stlouisfed.org/docs/api/fred/realtime_period.html) · [VIX series](https://fred.stlouisfed.org/series/VIXCLS) · [NSE historical reports](https://www.nseindia.in/resources/historical-reports-capital-market-daily-monthly-archives)
""")
    text('PROSPECTIVE_READINESS_REPORT.md',f"""
# Phase 13 prospective readiness

**Blocked for activation.** The earlier fixed 80-session draft retains SHA-256 `{prospective_hash}`. The three-way evaluator has SHA-256 `{sha(code)}`. This phase independently verified the V2 Ranker and transformation hashes against the earlier contract.

| Requirement | Verified state |
|---|---|
| Calendar | The official equity holidays page still gives 2026. The exchange's surveillance calendar marks 2027 dates as subject to its holiday calendar. A full 80-session slate spanning 2027 could not be frozen. |
| Dated instrument identity | The three historical issuer ISINs were paired with dated EQ cash records. A fixed universe for the future start still needs the verified security master, cohort and historical action lineage. |
| Corporate actions | The two TCS action metadata records supply dated action fields but lack dissemination time. The public security master catalogue is a source route and does not prove event availability. |
| Immutable vintages | This phase’s archives have source hashes, observed times and publication fields where available. Their collection dates leave zero strict contemporaneous historical joins. |
| Evaluator and baselines | Frozen V2 artifact and transform and the existing evaluator bytes were rehashed. Factor and fixed blend definitions are unchanged. |
| Maturity and close | Apply the existing later-of final archive availability and next-day 08:00 IST rule. For CAS from 7 December, use dated applicability and final close evidence. No simulated closing auction fill is inferred. |
| Approval | Separate exact prospective approval remains outstanding. Nothing was published. |

Monday’s original **{ops['forecast_receipt_count']:,} forecasts** remain in the verified cohort. **{ops['frozen_verified']} frozen hashes** matched in this phase and the scheduler remains enabled. The evidence-only premarket plan continues to require the actual 08:45–08:55 IST window. [NSE trading holidays](https://www.nseindia.in/resources/exchange-communication-holidays) · [NSE security lists](https://www.nseindia.in/static/market-data/securities-available-for-trading) · [NSE CAS notice](https://nsearchives.nseindia.com/content/circulars/CMTR77754.pdf)
""")
    timing={r['bucket']:r for r in rows if r['horizon']=='1' and r['bucket']!='all'}
    horizon=['| Sessions | Bundles | Date clusters | Issuer nonoverlap bundles | Gross | Relative to broad market | Excess over factor-matched controls |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for r in all_h:
        horizon.append(f"| {r['horizon']} | {r['matched_events']} | {r['independent_date_clusters']} | {r['issuer_nonoverlap_bundles']} | {pct(r['mean_gross'])} | {pct(r['mean_market_relative'])} | {pct(r['mean_factor_matched_excess'])} |")
    text('PHASE13_RESEARCH_REPORT.md',f"""
# TradeIntel Phase 13 · Corporate and event intelligence

**No event or external-market signal qualified for V4.** The timestamped NSE feed was useful for research, but the sample has too few independent dates and zero historical contemporaneous observations. No model or calibrator was fitted.

## Evidence acquired

- Retrieved **{study['events']} exchange disclosures** for TCS, Infosys and Reliance in the fixed window. **{study['identity_clock_matches']}** had admissible reconstructed clocks and a dated EQ ISIN match. Raw replies, separately recorded actual acquisition times, text classification fields, origin clocks and revision markers are hashed and isolated on D:.
- The initially used NSE host returned HTTP 301. The independently verified official `.in` host supplied all three archived issuer result and announcement sets. The BSE API returned 403 on the initial probe and was not retried. Its standalone TCS attachment agreed byte-for-byte with NSE. The draft BSE TCS code was corrected before any scoring and yielded no records from the denied call. Bulk and block historical probes returned 503. The TCS action feed returned two records without the necessary dissemination clocks.
- The event rules assigned {study['category_counts'].get('results',0)} results labels, {study['category_counts'].get('actions',0)} action labels, {study['category_counts'].get('insider_promoter',0)} insider/promoter labels, {study['category_counts'].get('acquisition_merger',0)} acquisition/merger labels and {study['category_counts'].get('management',0)} management labels. Counts can overlap. Standalone verified rating, major-order and regulatory cases were not sufficient here. Titles and available summary fields carry hypotheses only. {study['possible_amendment_rows']} title-based amendment flags and {study['revisions']} source revision links were retained. Zero revision links do not establish an exhaustive correction history.
- Twelve financial attachments exposed a missing-context limitation in the original XBRL facts. The authenticated signed-source comparison recovered a small TCS example for revenue, attributable profit, margin, cash flow and earnings acceleration. Comparable debt data and genuine prior earnings expectations remained unavailable.

## Retrospective event study

Timing rules were fixed before scoring. A disclosure before 09:00 IST can use the same registered open. A later publication waits for the next verified regular session. The comparable return window uses official as-traded marks with continuous identity and the same dates for five matched factor controls. Market-relative figures use the eligible NSE cash cross-section. Same-issuer same-entry notices are bundled and all results are date-equal. These are historical market marks with cutoff reconstruction.

{chr(10).join(horizon)}

At H1, **{timing['after_market']['matched_events']} after-market bundles** averaged **{pct(timing['after_market']['mean_factor_matched_excess'])}** versus matched controls. There were **{timing['premarket']['matched_events']} premarket bundles** and {timing['after_cutoff_before_close']['matched_events']} after-cutoff intraday bundles. No timing bucket or horizon reached the 30-date inference floor, so confidence intervals were withheld. There was insufficient non-ambiguous directional evidence for event ROC-AUC or rank IC. H20’s positive matched difference comes from a small overlapping sample. Its broad-market-relative return was negative. The CSV records downside excursion and the change from the prior window’s intraday RMS.

The separate VIX vintage pilot covered {vix['dates']} dates. Its direction rule scored {vix['direction_accuracy']:.2%} versus {1-vix['always_not_up']:.2%} for always UP. No additional global signal qualified.

## Opportunity and next phase

The ₹1,000 shared-cash scenario retained ₹200 allocation, ₹10 all-in risk, whole shares and no leverage. It received **{portfolio['proposed']} qualifying long proposals**, executed **{portfolio['executed']} trades** and finished at ₹{portfolio['net_pnl_inr']:.2f} P&L, equal to no trade. The sample gave no evidence for an after-cost advantage. The historical prices are scenario inputs and no actual paper or live trade occurred.

Expand the issuer set before expanding the date range. Prioritize timestamped filing categories that can be checked against attachments and use stratification fixed before scoring. Re-test the route when there are enough independent event dates and contemporaneous first-observation receipts. Existing adaptive requirements remain 120 independent matured origins, 3,000 outcomes, the same cooldown and failure caps, frozen snapshots and separate challenger review. The 80-session draft remains blocked on the official calendar, future universe and dated lineage, current input clocks and explicit approval.

## Skill evidence

The user-selected instructions were supplied in full at `.agents/skills/<name>/SKILL.md` in the local workspace. Quant research, risk, test and review instructions were read from that directory for the matching workflows.

| Skill | Applied instruction and observed evidence |
|---|---|
| tradeintel-credit-optimizer | Reused the Phase 12 checkpoint and archived prices. `probe.py` and `filing_probe.py` used resumable bounded receipts, no new paid source and no agent delegation. |
| tradeintel-market-intelligence | Verified exchange-host and index-source facts. `event_study.py` treats announcements and VIX observations as hypotheses, with separate real acquisition and exchange clocks. |
| tradeintel-data-integrity | Checked source hashes, official dissemination order, dated ISIN, price continuity, XBRL contexts and cross-exchange attachment identity. |
| tradeintel-quant-research | Registered targets, scope and matched-control rules in `DESIGN.json` before scoring and retained negative results and insufficient-evidence intervals. |
| tradeintel-prediction-diagnostics | Reported directional denominators and rejected claims beyond event, regime and archived-cohort coverage. No exposed prediction was tuned. |
| tradeintel-backtesting and tradeintel-risk-engine | Preserved the native replay assumptions, no-trade control, whole shares and existing account limits. No fills were manufactured. |
| tradeintel-adaptive-learning | Kept the Phase 12 registry gates and V3 artifact fingerprints. No model authorization, promotion or adaptive activation. |
| tradeintel-test-engineer and tradeintel-code-review | Scoped tests covered cutoff, weekend clocks, missing or mismatched XML contexts, chronological comparison and native replay. Reviewed fallback and terminal conditions before the fresh run. |
| verification-before-completion | Rehashed acquisition evidence, D: Parquet, frozen models and prior evaluator, checked CSV rows and read the scheduler status. |

**23 targeted tests passed.** The event job’s Windows commit peak was {study['job']['peak_job_commit_bytes']/2**30:.2f} GiB under a 4 GiB limit. Bounded research processes used two logical CPUs. The full filing fallback initially halted because the bounded download yielded no file. The original issuer INR release then supplied the needed figures without changing the cap or scoring rules.

[Source inventory](CORPORATE_EVENT_SOURCE_INVENTORY.json) · [Event results](EVENT_INTELLIGENCE_RESULTS.csv) · [Fundamental features](FUNDAMENTAL_FEATURE_REPORT.md) · [Global intelligence](GLOBAL_INTELLIGENCE_REPORT.md) · [Prospective readiness](PROSPECTIVE_READINESS_REPORT.md)
""")
    registry['phase13']=dict(fits_attempted=0,eligible_v4=False,prospective_activated=False,strict_events=0)
    registry['entries'].extend([
        dict(id='phase13-corporate-event-pilot',status='completed_descriptive_no_candidate',design_sha256=study['design_sha256']),
        dict(id='phase13-financial-vintage-probe',status='completed_limited',complete_xbrl_revenue_profit=xbrl_complete),
        dict(id='phase13-global-vix-pilot',status='completed_no_edge',dates=vix['dates']),
        dict(id='phase13-prospective-recheck',status='draft_blocked',previous_draft_sha256=prospective_hash),
    ])
    put(HERE/'EXPERIMENT_REGISTRY.json',registry)


if __name__=='__main__':
    main()
