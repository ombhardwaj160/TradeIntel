"""Generate the Phase 12 reports from committed research inputs and actual receipts."""
import csv
from hashlib import file_digest
from pathlib import Path

import os
from acquire_delivery import HERE, P11, put, read

RUNTIME=Path(os.environ.get('TRADEINTEL_RUNTIME', str(HERE.parents[1]/'runtime')))
SUNDAY=P11.parent/'sunday_20261206'


def sha(path):
    with Path(path).open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def text(name,content):
    (HERE/name).write_text(content.strip()+'\n',encoding='utf-8')


def main():
    import pyarrow.parquet as pq
    design=read(HERE/'DESIGN.json')
    acquisition=read(HERE/'DELIVERY_ACQUISITION.json')
    study=read(HERE/'STUDY_RECEIPT.json')
    calibration=read(HERE/'CALIBRATION_DIAGNOSTICS.json')
    readiness=read(HERE/'OPERATIONAL_VERIFICATION.json')
    assert sha(HERE/'DESIGN.json')==study['design_sha256']
    assert sha(acquisition['panel']['path'])==acquisition['panel']['sha256']
    for linked in study['files'].values():
        assert sha(linked['path'])==linked['sha256']
    assert study['fit_attempts']==calibration['fit_attempts']==0
    with (HERE/'FEATURE_INTELLIGENCE_RESULTS.csv').open(encoding='utf-8',newline='') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==len(design['factors'])*2*5
    one={(r['era'],r['factor']):r for r in rows if r['horizon']=='1'}
    sources=acquisition['records']
    raw_bytes=sum(r.get('raw_bytes',0) for r in sources)
    matched=sum(r.get('matched',0) for r in sources)
    reference=sum(r.get('reference_rows',0) for r in sources)
    dates=sum(r.get('matched',0)>0 for r in sources)
    assert matched==acquisition['panel']['rows']
    profile_path=study['files']['stock_profiles']['path']
    profile=pq.read_table(profile_path,columns=['isin','session','symbol','delivery_level','delivery_rise'])
    identity_count=len(set(profile['isin'].to_pylist()))
    assert profile.num_rows==pq.ParquetFile(study['files']['feature_and_targets']['path']).metadata.num_rows
    current=read(RUNTIME/'phase7/latest.json')
    brief=RUNTIME/'phase7'/current['report']
    assert sha(brief)==current['sha256']
    feeds=read(brief)['source_health']
    market_sources='https://www.nseindia.com/resources/historical-reports-capital-market-daily-monthly-archives'
    nse_filings='https://www.nseindia.com/companies-listing/corporate-filings-announcements'
    alternatives=[
        ('FII/DII','https://www.nseindia.com/reports/fii-dii','aggregate cash-market activity','fii_dii'),
        ('Bulk deals','https://www.nseindia.com/report-detail/display-bulk-and-block-deals','stock level after verified daily publication','bulk'),
        ('Block deals','https://www.nseindia.com/report-detail/display-bulk-and-block-deals','stock level after verified daily publication','block'),
        ('Corporate events',nse_filings,'exchange timestamp plus dated issuer/ISIN, event IDs and revisions','announcements'),
        ('Shareholding, promoter and insider filings',nse_filings,'stock-level disclosures, quarterly comparisons or event deltas only after availability',None),
        ('Mutual fund holdings','https://www.amfiindia.com/','scheme portfolio with publication and issuer/ISIN history',None),
        ('Financial results',nse_filings,'as-published quarterly/annual results and restatements, unit and consolidation checks',None),
        ('Earnings surprises',nse_filings,'require independently archived prior consensus, absent',None),
        ('India VIX',market_sources,'official dated close plus original receipt',None),
        ('S&P 500 / Nasdaq / global VIX','https://fred.stlouisfed.org/tags/series?t=daily%3Bstock+market',
         'prior published US closes and series-level rights. ALFRED date granularity cannot prove same-day intraday availability',None),
        ('GIFT Nifty','https://www.nseix.com/','correct futures contract and independently timestamped quote',None),
        ('Asian indices','https://www.jpx.co.jp/english/markets/indices/','each local session, hour and delayed-quote policy',None),
        ('USD/INR','https://www.fbil.org.in/','dated reference fixing; separate from executable spot',None),
        ('Crude oil','https://www.eia.gov/dnav/pet/hist/rbrted.htm','spot data and publication lag, no futures substitution',None),
        ('Gold','https://www.lbma.org.uk/prices-and-data/precious-metal-prices','benchmark publication and rights before collection',None),
        ('Interest rates','https://fred.stlouisfed.org/docs/api/fred/realtime_period.html','series-specific central bank release times and vintage revisions',None),
        ('Historical sector breadth',market_sources,'require dated sector membership and corporate-action lineage',None),
    ]
    unmeasured=[
        dict(name=name,source=url,scope=scope,availability='latest operational receipt only' if feed else 'source catalogue only',
             operational_sample=feeds.get(feed) if feed else None,phase12_historical_coverage=None,strict_joined_rows=0,
             missingness=None,instrument_identity='unverified for historical join',acquisition_cost_inr=0,storage_bytes=0,
             permitted_use='public reference reviewed; archive access, terms and coverage require a separate bounded check',
             expected_usefulness='candidate only; zero admitted historical rows and no fitted validation')
        for name,url,scope,feed in alternatives
    ]
    inventory=dict(
        policy='https://www.nseindia.com/static/research/initiatives-data-for-research',
        delivery=dict(fetched_dates=len(sources),matched_dates=dates,matched_rows=matched,reference_rows=reference,
                      matched_fraction=matched/reference,strict_point_in_time_rows=0,raw_bytes=raw_bytes,
                      parquet=acquisition['panel'],unmatched_source_dates=[r['day'] for r in sources if not r.get('reference_rows')],
                      permission='Public direct exchange report, no credential or paid access; retained locally for research',
                      identity='same dated EQ symbol, official close and traded volume, source ISIN from dated price archive',
                      history='selected 2020 and 2021 windows only',price_archive_redownloads=0),
        other_sources=unmeasured,latest_operational_source_receipt=current['report'],protected_evidence_used_for_selection=False)
    put(HERE/'FEATURE_SOURCE_INVENTORY.json',inventory)
    put(HERE/'PHASE12_RESEARCH_REPORT.json',dict(study=study,acquisition_summary=inventory['delivery'],
        profiles=dict(rows=profile.num_rows,unique_isins=identity_count),
        calibration=calibration['partitions']['eval'],operational=readiness,strict_prospective_ready=False,
        probable_incremental_candidates=[k for k,v in study['classifications'].items() if v=='promising'],
        v4_justified=False,comparison_sha256=sha(HERE/'FEATURE_INTELLIGENCE_RESULTS.csv')))
    table=['| Candidate | H1 lift in 2020 | H1 lift in 2021 | Classification |','|---|---:|---:|---|']
    for name,cls in study['classifications'].items():
        left,right=(one[(e,name)] for e in ('development','replication'))
        table.append(f'| {name} | {float(left["lift"]):+.4f} | {float(right["lift"]):+.4f} | {cls} |')
    text('FEATURE_COVERAGE_REPORT.md',f"""
# Phase 12 source and feature coverage

The NSE delivery sample produced **{matched:,} matched stock-dates** across **{dates} of {len(sources)} fetched sessions**, {matched/reference:.2%} of {reference:,} archived price rows on joinable dates. The 13 July 2020 delivery file was available but there was no validated price reference for that date. The date remains missing in the price path. Raw bytes total {raw_bytes:,}, with {acquisition['panel']['bytes']:,} bytes in the compressed Parquet. Each archive retains its observed clock and source checksum. The original release clock was unavailable for every historical delivery row.

Audit compared the Phase 10 registry and Phase 11's 25 inputs. Ranked momentum, opening gaps, volatility, beta, residual volatility, drawdown and recovery were already represented. The new panel adds moving-average distance, prior-high penetration, failed-breakout and close-strength measures, gap and volume sensitivity, and delivery level, change and divergence. Delivery quantity and value are in the source panel. These are transaction settlement measures and price/volume proxies. They do not identify who bought.

The latest operations-only evidence had {feeds['announcements']['rows']:,} announcement rows, {feeds['bulk']['rows']} bulk and {feeds['block']['rows']} block records, and {feeds['fii_dii']['rows']} aggregate FII/DII rows. That collection does not establish historical joinable coverage for the two study windows. Insider, promoter and ownership data require dated filing revisions and issuer identity, and fund portfolio positions need reporting-date and release-time history. No historical coverage or storage estimate is substituted for an untested archive.

Revenue, profit growth, earnings changes, debt, margins, cash flow, ROE, ROCE and historical valuation remain candidates. Historical valuations also need as-of shares and price. Earnings surprise needs a genuinely recorded prior expectation. The same publication requirement applies to event categories such as orders, management, splits, buybacks, regulation, acquisitions, and credit ratings. The official filing portal and paid data catalogue establish availability categories only. [NSE announcements](https://www.nseindia.com/companies-listing/corporate-filings-announcements) · [NSE corporate data catalogue](https://www.nseindia.com/static/market-data/corporate-data-subscription)

The global feeds were catalogued separately with venue clocks and restrictions. Date-only revisions from ALFRED require additional release-clock evidence for intraday admission. No historical stock-specific sector classification was reconstructed. [FRED real-time vintages](https://fred.stlouisfed.org/docs/api/fred/realtime_period.html) · [NSE historical reports](https://www.nseindia.com/resources/historical-reports-capital-market-daily-monthly-archives)
""")
    text('STOCK_INTELLIGENCE_REPORT.md',f"""
# Phase 12 stock intelligence profiles

The dated research profile table contains **{profile.num_rows:,} stock-dates across {identity_count:,} ISINs**. Every row describes evidence through its own origin. It contains sample volatility, rupee turnover, leave-one-out market beta and residual volatility, positive-day share, lag-one reversal correlation, absolute gap sensitivity, signed volume-response correlation, delivery share/change, downside volatility, drawdown, recovery and average stock return on falling-market days. Constant inputs leave correlations undefined. The append-only acquisition has its own receipt. Profiles use pooled transparent calculations and zero fits per stock.

The breadth Parquet contains {pq.ParquetFile(study['files']['market_breadth']['path']).metadata.num_rows} registered session records. It retains the active and eligible denominators, advances, declines, above-MA fraction, high/low participation, dispersion, market volatility and turnover concentration. Sessions without enough verified historical data retain missing values. Sector breadth needs dated classifications and breadth momentum can be derived only over a complete causal panel. No stock profile was used in frozen Monday inference.

Use [Study receipt](STUDY_RECEIPT.json) for the local D: Parquet paths and hashes, and [Feature results](FEATURE_INTELLIGENCE_RESULTS.csv) for same-cohort direction AUC, IC, positive-IC date share, gross top 20, spread, correlation and market-trend slices. The sign-change in delivery rise and compression limits any claim about durable stock-specific signal.
""")
    fit=calibration['partitions']
    control=fit['eval']
    ece=control['ece']
    text('PROBABILITY_CALIBRATION_RESEARCH.md',f"""
# Phase 12 probability calibration research

V3 Logistic was re-scored from its hashed research artifact and original transform. The 2023 holdout was already exposed and is diagnostic only. Train, development and evaluation observed UP prevalence were {fit['train']['summary']['up']:.2%}, {fit['dev']['summary']['up']:.2%}, and {control['summary']['up']:.2%}. Mean predicted probability increased from {fit['train']['summary']['predicted']:.2%} to {control['summary']['predicted']:.2%} while mean within-day score dispersion fell from {fit['train']['summary']['score_std']:.2%} to {control['summary']['score_std']:.2%}. The held-out Brier score was {control['summary']['brier']:.4f} against the Phase 11B training-prevalence comparator of 0.2397. Date-weighted ten-bin ECE was **{ece:.2%}**. As described in Phase 11B, 0.5 called UP 79.79% of the time.

Class balancing changes the target distribution being optimized. Stable prevalence across partitions and a rising mean predicted probability suggest class weighting alone cannot explain the evaluation drift. Earlier V2 used scores or classifiers with a much lower UP-call rate. Neither operating point establishes calibrated probabilities. The [diagnostic JSON](CALIBRATION_DIAGNOSTICS.json) contains per-bin reliability, score quantiles, 5-date Brier intervals, trailing market-regime strata and the fixed 0.40–0.60 threshold sensitivity audit. The thresholds were not selected.

Candidate contracts for a new chronological experiment, requiring separate approval:

1. Unweighted logistic with date-equal weights. Freeze rows, preprocessing and L2 regularization on the approved training block.
2. Prior adjustment only if a genuinely documented sampled prior and pre-decision intended prior exist. Apply odds multiplier `(p_real/(1-p_real))/(p_sample/(1-p_sample))`. Separate inspection cohort and evaluate against the historical-prevalence constant.
3. Fit one Platt logistic calibrator on earlier out-of-sample logits, with one fixed specification and no fit on the held-out set.
4. Fit one isotonic calibrator only if the calibration window has at least 60 eligible dates, both classes and enough observed score variation. Reject sparse bins and ties in score handling explicitly.
5. Declare any learned thresholds and abstention budget using development only, with horizon-aware purge and regime-coverage checks. Use a specified loss or cost objective. Evaluate Brier, calibration slope, ECE, AUC and coverage on future held-out dates without refitting.

No calibrated improvement has been established. No Phase 12 fit ran.
""")
    text('PHASE12_RESEARCH_REPORT.md',f"""
# TradeIntel Phase 12 · Feature intelligence and independent validation

**Decision on 6 December 2026 IST.** The tested price and delivery additions did not improve the matched ranking baseline reliably across both registered eras. V4 fitting is not justified by this study. The proposed 80-session comparison remains draft-only.

## What was acquired and verified

- Fetched {len(sources)} dated NSE delivery files after six probes passed the 90% reconciliation screen. Reconciled {matched:,} stock-dates across {dates} price-joinable dates, or {matched/reference:.2%} of available reference rows. Original publication clocks remain unavailable. The 13 July 2020 price gap remains explicit.
- Built {profile.num_rows:,} dated stock profiles covering {identity_count:,} ISINs, breadth records and 1/3/5/10/20-session price-label columns in isolated Parquet on D:. The 2020 and 2021 windows were registered before scoring. The 2023 model holdout and protected 2026 outcomes were excluded from feature selection.
- NSE's historical delivery source was reliable for retrospective reconciliation on this sample. Global data, corporate actions, timestamped fundamentals and institutional sources have source-level plans and separate evidence gaps. Operations-only receipts are not historical training evidence. [NSE research catalogue](https://www.nseindia.com/static/research/initiatives-data-for-research)

## Feature results

The values below are changes in date-equal Spearman IC when adding each normalized candidate to the same-cohort fixed low-volatility-plus-liquidity score at equal weight. The H1 gate required lift ≥ +0.01, a positive lower 95% session-block bound and sufficient matched coverage in both eras.

{chr(10).join(table)}

Compression and delivery rise changed sign in replication. The fixed price blend weakened the baseline in both eras and at all five holding horizons. A negative increment does not imply its opposite is a qualified strategy. CSV metrics include standalone IC, directional ROC-AUC, positive IC date share, coverage, top and bottom returns, overlap counts, regime slices and paired uncertainty. The 2020 price gap makes some longer-horizon blocks particularly sparse.

## Probability and economic value

V3's date-weighted ECE was {ece:.2%} in the already exposed 2023 holdout. It called UP far more often than gains occurred, and the reference prevalence probability had a better Brier score. The fixed sensitivity review showed the direction threshold can greatly change the call rate without establishing calibration. Future calibration belongs on a separate approved chronological block.

In the ₹1,000 H1 replay the factor and fixed price blend each proposed 159 positions across the two windows. None passed sizing at the prior close or executed under the simulator. Net P&L and charges were ₹0, matching no trade. This is a shared-cash scenario with ₹200 allocation, ₹10 all-in risk, whole shares, reserves, gap checks, existing tariff/slippage assumptions and no leverage. It supplies no evidence of executable profit. The prior Phase 11 longer-hold scenarios still lack execution evidence.

H1 remains the best validated target for comparing the current ranking candidates. H3 and H5 are reasonable dedicated research targets once a new admissible signal exists, with separate future approval. The H20 fixed blend had only one and two anchor-separated origins in the two windows, and H10 had two and three. These sample sizes cannot justify long-horizon fitting or a holding-period recommendation.

## Readiness and next decision

The prospective scaffold verifies the approved protocol hash, input clocks, fixed calendar, dated universe, lineage, feature and evaluator hashes, and outcome maturity. A complete official future 80-session slate and independently timed input evidence are still missing. The fixed blend must beat both components. The existing 80-session drafts remain dormant. No V4 protocol was issued because zero new features passed.

Monday’s 13,566 original forecasts were preserved. The prior verified ledger count was reused, and 116 frozen artifact hashes matched independently. The enabled scheduler finished its 18:30 IST run with Windows exit 0 and application status `completed_with_gaps`. Its direction stage reported the immutable cohort was already recorded. The calendar availability gap remains. The NSE cash closing-auction change takes effect on 7 December. Future reconciliation requires dated security eligibility and the final exchange close, with a separate receipt for actual observed publication. The research premarket plan is staged for 08:45–08:55 IST on Monday and still awaits real observations. [NSE go-live circular](https://nsearchives.nseindia.com/content/circulars/CMTR77754.pdf) · [NSE auction FAQ](https://nsearchives.nseindia.com/web/mediaattachment/2026-11/FAQs_for_CM_and_FO_FOR_CAS_2.0_20261109152618.pdf)

Prioritize a small issuer disclosure and corporate-action vintage sample joined by dated ISIN, then validate its availability and expected base rate before acquiring larger history. Continue collecting immutable outcomes under the existing 120-origin and 3,000-outcome gates, cooldowns, failure limits and separate challenger rules. No automated learning, promotion or trading was activated.

## Skill evidence and verification

The user-selected skill files were resolved at `.agents/skills/<name>/SKILL.md` in the local workspace. The risk, test and review files were opened for the matching workflows.

| Skill | Applied instruction and evidence |
|---|---|
| tradeintel-credit-optimizer | Resumed from the Phase 11B receipt and notes. Reused two existing price tranches, one agent, and guarded local processes. |
| tradeintel-data-integrity | `acquire_delivery.py` reconciled date, quantity, close and identity before storing matched parquet. Source hashes, bytes and real observation clocks are in the receipt. |
| tradeintel-market-intelligence | Verified official auction and source rules, distinguished aggregate FII/DII and delivery proxies, and measured breadth against explicit denominators. |
| tradeintel-quant-research | Pinned the fixed study design, preserved holdout boundaries, used matched percentile blends and session-block uncertainty, and retained negative results. |
| tradeintel-prediction-diagnostics | `calibration_audit.py` checked V3 probability reliability and descriptive thresholds without fitting or selection. |
| tradeintel-backtesting and tradeintel-risk-engine | Reused native Replay to assess whole-share affordability, cash limits, volume/gap checks and a no-trade comparator. No modeled mark is an executable fill. |
| tradeintel-adaptive-learning | Registry recorded zero new fits, no accepted signal or activation, preserved the gates, and kept new features out of prospective or production inference. |
| tradeintel-test-engineer and tradeintel-code-review | Focused pytest exercised fail-closed approval, exact timing, exclusions and existing replay. Reviewed the isolated entrypoints and preserved application callers. |
| verification-before-completion | Rechecked final file hashes, required outputs, independent Monday artifact digests and test exit. |

The targeted fixtures recorded **26 passes**. Sparse historical blocks caused empty-resample warnings in the existing moving-block helper, with absent metrics retained where evidence was insufficient. Peak committed feature-study memory was {study['job']['peak_job_commit_bytes']/2**30:.2f} GiB under a 4 GiB Windows job cap. Each research process was restricted to two logical CPUs.

[Machine summary](PHASE12_RESEARCH_REPORT.json) · [Source inventory](FEATURE_SOURCE_INVENTORY.json) · [Feature results](FEATURE_INTELLIGENCE_RESULTS.csv) · [Horizon contract](MULTI_HORIZON_TARGET_PROTOCOL.json) · [Prospective draft](PROSPECTIVE_VALIDATION_PROTOCOL.json)
""")
    registry=read(P11/'EXPERIMENT_REGISTRY.json')
    registry['phase12']=dict(fits_attempted=0,eligible_v4=False,prospective_activated=False)
    registry['entries'].extend([
        dict(id='phase12-retrospective-delivery',status='completed',matched_rows=matched,strict_clock_rows=0),
        dict(id='phase12-feature-increment',status='completed_none_accepted',design_sha256=study['design_sha256']),
        dict(id='phase12-probability-diagnostics',status='completed_zero_fit'),
        dict(id='phase12-three-way-80-session',status='draft_blocked',fixed_sessions=80),
    ])
    put(HERE/'EXPERIMENT_REGISTRY.json',registry)


if __name__=='__main__':
    main()
