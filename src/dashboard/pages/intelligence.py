"""Beginner-friendly view of actual shared research, evidence and abstentions."""
from datetime import datetime
from pathlib import Path
import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from config.settings import BASE_DIR
from src.operations.calendar import IST
from src.intelligence.data import MarketArchive
from src.intelligence.paths import ResearchPaths
from src.intelligence.service import latest_forward,study,reports
from src.intelligence.production import opportunity
from src.intelligence.governance import ResearchLedger
from src.intelligence.quality import health_report
from src.intelligence.market import market_snapshot,analogues,event_reactions
from src.quant.control import start_job,job_status,runtime


@st.cache_data(ttl=45)
def _snapshot(horizon):return latest_forward(horizon)


def _ist(value):return pd.Timestamp(value).tz_convert(IST).strftime('%d %b %Y %H:%M IST')


def _job(action,**kwargs):
    try:st.session_state.intelligence_job=start_job(dict(action=action,**kwargs))
    except Exception as exc:st.error(str(exc))


def _status():
    ident=st.session_state.get('intelligence_job')
    if not ident:return
    status=job_status(ident)
    if status.get('running'):st.info('Local research job is running. Market pages and paper trading remain available.')
    elif status.get('ok'):
        st.success('Research job completed. Refresh the saved results below.');st.json(status.get('result',{}),expanded=False)
    else:st.error(status.get('error','Research worker failed'))
    if st.button('Refresh research status'):_snapshot.clear();st.rerun()


def render_intelligence(discovery,registry,journal,paper_page=None,detail_page=None):
    st.title('Market intelligence')
    st.caption('Shared Indian equity research · INR · IST · Paper mode · Live execution disabled')
    section=st.selectbox('Workspace',['Market briefing','Today','Direction research','Evidence','Frozen forecasts','Market','Institutions','Models','Forward scorecard','Data health','Research'],key='intelligence_section')
    if section=='Market briefing':
        from src.dashboard.pages.market_briefing import render
        render()
        return
    advanced=st.toggle('Advanced mode',value=False)
    horizon=st.selectbox('Holding period',[1,3,5,10,20,60],format_func=lambda h:f'{h} trading session'+('s' if h>1 else ''),key='intelligence_horizon')
    latest,report=_snapshot(horizon if horizon in (1,5,20) else 1);archive=MarketArchive();ledger=ResearchLedger(archive)
    _status()
    if section=='Direction research':
        from src.dashboard.pages.direction_research import render
        render()
    elif section=='Today':
        from src.dashboard.pages.selective_research import today
        today(horizon,archive,discovery,registry,paper_page,detail_page,_job,advanced)
    elif section=='Evidence':
        from src.dashboard.pages.selective_research import evidence
        evidence(horizon,advanced)
    elif section=='Frozen forecasts':
        st.caption('Legacy frozen model view · 1, 5 and 20-session forecasts remain preserved.')
        if horizon in (1,5,20):_today(latest,report,archive,discovery,registry,paper_page,detail_page,advanced)
        else:st.info('Choose 1, 5 or 20 sessions to inspect the legacy frozen forecasts.')
    elif section=='Market':
        from src.intelligence.phase3 import latest as challenger_latest
        expanded,_=challenger_latest(horizon if horizon in (1,5,20) else 1)
        _market(expanded if not expanded.empty else latest,archive,advanced)
    elif section=='Institutions':_institutions(archive)
    elif section=='Models':_models(horizon,advanced)
    elif section=='Forward scorecard':_forward(ledger,advanced)
    elif section=='Data health':_data(archive,discovery)
    elif section=='Research':_research(ledger,horizon,advanced)


def _today(latest,report,archive,discovery,registry,paper_page,detail_page,advanced):
    catalog=discovery.list_equities();by_id={f"{r['exchange']}:{r['symbol']}":r for r in catalog}
    a,b,c=st.columns(3);a.metric('Qualified opportunities',0);b.metric('Stocks with saved shared forecasts',len(latest));c.metric('Searchable NSE / BSE listings',f'{len(catalog):,}')
    st.info('NO TRADE · No model has passed untouched-forward qualification. Estimates below are research results. You can inspect a plan or practise with virtual money.')
    selected=st.selectbox('Search any stock by symbol or company',list(by_id),index=None,placeholder='Search NSE or BSE…',format_func=lambda k:f"{k} · {by_id[k]['name']}",key='intelligence_stock')
    if selected:
        from src.dashboard.market_workspace import RecentStocks
        if st.session_state.get('intelligence_last_viewed')!=selected:
            item=by_id[selected];RecentStocks().record(item['exchange'],item['symbol'],item['name']);st.session_state.intelligence_last_viewed=selected
        matching=latest[latest.instrument==selected] if not latest.empty else pd.DataFrame()
        if matching.empty:
            frame,version=archive.load(selected)
            st.warning('No shared-model forecast is saved for this stock. Missing predictions are not treated as negative forecasts.')
            if not frame.empty:st.caption(f'{len(frame):,} downloaded daily bars · {frame.iloc[-1].timestamp} · {version["provider"]}')
            if st.button('Download this stock’s history'):_job('download_symbol',instrument=selected)
            if detail_page and st.button('Open stock chart'):
                r=by_id[selected];st.session_state.stock_handoff=(r['exchange'],r['symbol'],r['name']);st.switch_page(detail_page)
        else:_inspect(matching.iloc[0],archive,registry,by_id[selected],paper_page,advanced)
    if latest.empty:
        st.warning('No shared forward snapshot is available for this holding period. Complete its study and forward refit in Research.');return
    if not latest.direction_available.any():st.warning('The closing-price model currently gives the same shared baseline estimate across stocks. Stock-specific UP/DOWN direction is unavailable. Target-before-stop probabilities still vary, but no forecast is qualified for trading.')
    a,b,c=st.columns(3)
    query=a.text_input('Filter saved forecasts').strip().upper();sector=b.selectbox('Sector',['All']+sorted(latest.sector.unique()));scope=c.selectbox('Eligibility',['All equities','F&O eligible','Primary setup','No setup'])
    rows=latest.copy()
    if query:rows=rows[rows.instrument.str.contains(query,regex=False)|rows.name.str.upper().str.contains(query,regex=False)]
    if sector!='All':rows=rows[rows.sector==sector]
    if scope=='F&O eligible':rows=rows[rows.instrument.map(lambda k:by_id.get(k,{}).get('is_fno',False))]
    elif scope=='Primary setup':rows=rows[rows.primary_signal]
    elif scope=='No setup':rows=rows[~rows.primary_signal]
    rows=rows.sort_values(['expected_net','log_turnover'],ascending=[False,False]);rows['Decision']='NO TRADE';rows['Setup']=np.where(rows.primary_signal,'Conditional setup','No setup')
    size=st.selectbox('Rows per page',[25,50,100],key='intelligence_page_size');pages=max(1,(len(rows)+size-1)//size)
    page=int(st.number_input('Forecast page',1,pages,key=f'intelligence_page_{query}_{sector}_{scope}_{size}'));shown=rows.iloc[(page-1)*size:page*size]
    cols=['instrument','name','close','expected_close_return','p_target','expected_net','Setup','Decision']
    names={'instrument':'Stock','name':'Company','close':'EOD close ₹','expected_close_return':'Estimated change %','p_target':'Target-before-stop probability','expected_net':'Estimated net event return %'}
    st.caption(f'{len(rows):,} matching · {len(latest):,} forecasted · Data cutoff {_ist(report["data_asof"])} · Created {_ist(report["created_at"])}. Target probability is for the main 2:1 volatility barrier, not simply “price goes up”.')
    st.dataframe(shown[cols].rename(columns=names),hide_index=True,width='stretch',column_config={'Target-before-stop probability':st.column_config.NumberColumn(format='percent'),'EOD close ₹':st.column_config.NumberColumn(format='₹%.2f')})
    st.download_button('Export filtered research forecasts',rows[cols].to_csv(index=False),'tradeintel_research_forecasts.csv','text/csv')
    if advanced:st.caption('Ordering uses the robust net-return point estimate and liquidity. Both learned rankers are evaluated in Models; their rank IC intervals did not establish a robust ranking edge.')


def _inspect(row,archive,registry,metadata,paper_page,advanced):
    a,b=st.columns(2);capital=a.number_input('Virtual capital (₹)',min_value=1000.,max_value=10000000.,value=100000.,step=1000.);risk=b.select_slider('Risk per paper trade',options=[.25,.5,1.,1.5,2.],value=1.,format_func=lambda n:f'{n}%')
    p=opportunity(row,archive,capital,risk);st.subheader(f"{p['instrument']} · {p['setup']}")
    from src.paper_trading.watchlist import WatchlistManager
    from src.data.schemas import Exchange
    watch=WatchlistManager();saved=any(r.symbol==metadata['symbol'] and r.exchange.value==metadata['exchange'] for r in watch.get_watchlist())
    if st.button('Remove from watchlist' if saved else 'Add to watchlist',key='intelligence_watch'):
        if saved:watch.remove_symbol(metadata['symbol'],Exchange(metadata['exchange']))
        else:watch.add_symbol(metadata['symbol'],Exchange(metadata['exchange']),description=metadata['name'])
        st.rerun()
    st.caption(f"{p['quote_status']} · ₹{p['price']:,.2f} · Data cutoff {_ist(row['origin_time'])} · {p['holding_sessions']} sessions · Model {p['model_timestamp']}")
    a,b,c=st.columns(3);a.metric('Estimated direction',p['direction'] if p['direction']=='Unavailable' else f"{p['direction']} {p['estimate_pct']:+.2f}%",None if p['direction']=='Unavailable' else f"₹{p['estimated_change_inr']:+.2f}");b.metric('Main target before stop',f"{p['p_target']:.1%}");c.metric('Decision',p['action'])
    if p['direction']=='Unavailable':st.caption(f"Shared baseline forecast {p['estimate_pct']:+.2f}% is shown for transparency. It does not distinguish this stock's future direction.")
    st.caption('The change is a model point estimate. Target probability measures a different event: the volatility-adjusted main target being reached before the stop within the holding period.')
    st.warning(p['instruction']);st.caption(p['cancels'])
    a,b,c,d=st.columns(4);a.metric('Reference stop',f"₹{p['stop']:,.2f}");b.metric('Reference targets',f"₹{p['target_1']:,.2f} / ₹{p['target_2']:,.2f}");c.metric('Reference shares',p['quantity']);d.metric('Reference reward / risk','2 : 1')
    if p['estimated_statutory_charges'] is not None:st.caption(f"Estimated round-trip charges at the main target: ₹{p['estimated_statutory_charges']:,.2f} under the configured fee/DP/slippage assumptions. Quantity includes a conservative cost buffer; confirm risk again at the actual simulated fill.")
    st.caption(f"Estimated net event return {p['estimated_net_pct']:+.2f}% · Nominal 80% calibrated net-event range {p['uncertainty_low_pct']:+.2f}% to {p['uncertainty_high_pct']:+.2f}%. This range concerns the barrier trade, not the future closing price.")
    st.caption('Model net-return estimates use the frozen ₹100,000 research cost scenario; changing virtual capital resizes the practice order, not the saved model forecast.')
    st.progress(float(np.clip(p['p_target'],0,1)),text='Fitted target-before-stop probability · research estimate')
    with st.expander('Why wait?',expanded=True):
        for reason in p['reasons_against']:st.write('• '+reason)
        st.caption(p['cost_note'])
    with st.expander('Supporting observations'):
        for reason in p['reasons_for']:st.write('• '+reason)
    frame,_=archive.load(row.instrument)
    if not frame.empty:
        chart=frame.tail(150).copy();chart['timestamp']=pd.to_datetime(chart.timestamp,utc=True).dt.tz_convert(IST).dt.tz_localize(None)
        fig=go.Figure(go.Candlestick(x=chart.timestamp,open=chart.open,high=chart.high,low=chart.low,close=chart.close,name='Observed daily OHLC · IST'))
        fig.update_layout(height=330,xaxis_rangeslider_visible=False,margin=dict(l=5,r=5,t=5,b=5),yaxis_title='INR',template='plotly_white');st.plotly_chart(fig,width='stretch')
        if advanced:
            from src.intelligence.regimes import structural_change
            st.json(structural_change(frame),expanded=False);st.json(analogues(frame),expanded=False);st.json(event_reactions(archive,row.instrument),expanded=False)
            file=ResearchPaths.default().root/'artifacts'/row.model_id/'explanations.json'
            if file.exists():
                explanation=json.loads(file.read_text(encoding='utf-8')).get(row.instrument)
                if explanation:st.subheader('What drove the estimate?');st.dataframe(pd.DataFrame(explanation['top_features']),hide_index=True,width='stretch');st.caption(explanation['note'])
            intraday,version=archive.load(row.instrument,'5m')
            if not intraday.empty:
                from src.intelligence.intraday import checks
                st.subheader('15-minute and hourly chart checks');st.json(checks(intraday),expanded=False)
    if paper_page:
        practice=st.checkbox('I understand this is an unqualified research estimate and want to practise with virtual money',key='intelligence_practice')
        if st.button('Load paper practice order',disabled=not practice or p['quantity']<1):
            from src.data.schemas import InstrumentMetadata,Exchange,AssetClass
            if registry.get_instrument(row.instrument) is None:
                registry.register_instrument(InstrumentMetadata(symbol=metadata['symbol'],name=metadata['name'],exchange=Exchange(metadata['exchange']),asset_class=AssetClass.EQUITY,sector=metadata.get('sector')))
            st.session_state.paper_draft=dict(symbol=metadata['symbol'],exchange=metadata['exchange'],entry=p['price'],stop=p['stop'],target=p['target_2'],quantity=p['quantity'],quote_asof=p['price_timestamp'],source='Unqualified shared-model research; manual paper practice',research_instruction=p['instruction'],research=True)
            st.switch_page(paper_page)


def _market(latest,archive,advanced):
    snapshot=market_snapshot(latest)
    if not snapshot['available']:st.info(snapshot['reason']);return
    a,b,c=st.columns(3);a.metric('Above 20-session average',f"{snapshot['above20']:.0%}");b.metric('Advancing in last session',f"{snapshot['advancing']:.0%}");c.metric('Observed stocks',snapshot['coverage'])
    st.caption(snapshot['caveat']);st.subheader('Sector rotation');sectors=pd.DataFrame(snapshot['sectors']);st.bar_chart(sectors.set_index('sector').relative_20,height=320,horizontal=True)
    st.dataframe(sectors,hide_index=True,width='stretch');st.subheader('Market regime')
    available={k.replace('hmm_','').replace('_',' ').title():v for k,v in snapshot['regime'].items() if v is not None}
    if available:st.bar_chart(pd.Series(available,name='Filtered regime probability'))
    else:st.info('HMM state data unavailable')
    st.subheader('Volume and breakout checks');st.dataframe(latest[['instrument','ret20','rvol20','volume_price_divergence','failed_breakout','ewma_vol','illiquidity']].sort_values('rvol20',ascending=False).head(30),hide_index=True,width='stretch')
    st.caption('Volume and delivery are observations, not proof of institutional accumulation. Illiquidity is a trailing turnover proxy; actual bid-ask spreads and order books are unavailable.')
    global_file=ResearchPaths.default().root/'reports/GLOBAL_CONTEXT.json'
    if global_file.exists():st.subheader('Global context');st.json(json.loads(global_file.read_text(encoding='utf-8')),expanded=advanced)


def _institutions(archive):
    from src.quant.core import EvidenceStore
    from src.quant.market import institutional
    evidence=EvidenceStore(runtime()/'quant_evidence.sqlite3');now=datetime.now(IST)
    symbol=st.text_input('NSE symbol for disclosed activity','RELIANCE').strip().upper();instrument='NSE:'+symbol
    delivery=evidence.events('delivery',instrument,now);deals=evidence.events('bulk',instrument,now)+evidence.events('block',instrument,now);flows=evidence.events('fii_dii','MARKET',now)
    st.info('FII/DII flows describe the market as a whole. Delivery alone does not identify institutional buyers. Deal disclosures are shown with their published participant information.')
    st.json(institutional(delivery,deals,flows),expanded=True)
    for title,rows in [('Delivery reports',delivery[-10:]),('Disclosed bulk / block deals',deals[-15:]),('Market-wide FII/DII',flows[-10:])]:
        st.subheader(title)
        if rows:st.dataframe(pd.DataFrame([dict(asof=r['asof'],known=r['known'],source=r['source'],**r['payload']) for r in rows]),hide_index=True,width='stretch')
        else:st.caption('No sourced records are available. Use Quant Lab → Data & scanner to refresh exchange reports.')


def _models(horizon,advanced):
    from src.intelligence.phase3 import root
    paired=root()/'research_data/paired_final/paired_report.json'
    if paired.exists():
        result=json.loads(paired.read_text());st.subheader('Phase 3 paired one-day comparison')
        st.dataframe(pd.DataFrame([dict(version='Frozen Phase 2' if k=='before' else 'Phase 3 challenger',direction=v['point_direction_accuracy'],mae_pct=v['mae_pct'],rank_ic=v['rank_ic'].get('mean'),balanced_accuracy=v.get('balanced_accuracy')) for k,v in [('before',result['before']),('after',result['after'])]]),hide_index=True,width='stretch')
        st.caption('Same paired stock/date population; previously observed historical period, not independent forward qualification. Failed experiments remain in the research report.')
        if advanced:st.json(result,expanded=False)
    report=study(horizon)
    if not report:st.info('No completed shared study for this horizon yet.');return
    m=report['metrics'];a,b,c=st.columns(3);a.metric('Brier error · lower is better',f"{m['brier']:.4f}",f"Baseline {m['baseline_brier']:.4f}");b.metric('Closing-price direction accuracy',f"{m['close_direction_accuracy']:.1%}");c.metric('Return forecast MAE',f"{m['close_return_mae']:.2f}%",f"Zero forecast {m['zero_forecast_mae']:.2f}%")
    if 'close_baseline_accuracy' in m:st.caption(f"Training-frequency closing-direction baseline: {m['close_baseline_accuracy']:.1%}.")
    st.caption(f"{report['development_stocks']} stocks · {m['n']:,} held-out stock events on {m['independent_dates']} decision dates. All development outcomes precede the quarantined old test period. Current-universe membership limits these to retrospective research.")
    st.warning('The previous RELIANCE direction model failed: 40.83% versus 45.83%. These shared-stock results use a different population, event definition and earlier period; they are not a direct accuracy improvement claim.')
    st.subheader('Calibration');st.dataframe(pd.DataFrame(m['calibration_bins']),hide_index=True,width='stretch');st.subheader('Confidence versus coverage');st.dataframe(pd.DataFrame(m['selective_risk']),hide_index=True,width='stretch')
    st.subheader('Capital-constrained research portfolios');st.dataframe(pd.DataFrame([dict(strategy=k,**{key:value for key,value in v.items() if key!='confidence_interval'}) for k,v in report['portfolios'].items()]),hide_index=True,width='stretch')
    st.caption('Indian fees plus declared spread/slippage/impact assumptions. NO TRADE means no model-qualified execution. A zero-trade strategy has no win rate, profit factor or meaningful Sharpe.')
    if advanced:st.json(dict(rank_ic=m['rank_ic'],brier_interval=m['brier_advantage_interval'],selection=report['selection_diagnostics'],qualification_failures=report['qualification_failures']),expanded=True)
    file=ResearchPaths.default().root/'reports/DEEP_CHALLENGERS.json'
    if file.exists():st.subheader('Advanced model challengers');st.json(json.loads(file.read_text(encoding='utf-8')),expanded=advanced)


def _forward(ledger,advanced):
    from src.intelligence.selective.ledger import scorecard as selective_card
    st.subheader('Phase 4 profit forecasts')
    new=selective_card();a,b,c=st.columns(3);a.metric('Recorded profit forecasts',new['predictions']);b.metric('Matured profit outcomes',new['matured']);c.metric('Independent sessions',new['independent_sessions'])
    st.caption('Separate immutable profit-target ledger. The preserved legacy forecasts below predict a different target. Counts are not accuracy evidence.')
    if st.button('Resolve Phase 4 outcomes and analyse errors'):_job('selective_cycle',operation='analyse')
    st.subheader('Preserved legacy target forecasts')
    card=ledger.scorecard();a,b,c=st.columns(3);a.metric('Timestamped forecasts',card['predictions']);b.metric('Matured outcomes',card['matured']);c.metric('Independent outcome sessions',card['independent_sessions'])
    st.caption(card['note'])
    if not card['matured']:st.info('Future outcomes have not arrived. Accuracy and profitability are unavailable; no historical result is substituted.')
    else:st.metric('Forward target-event Brier error',f"{card['brier']:.4f}")
    if st.button('Resolve outcomes from newly downloaded data'):_job('resolve_forward')
    rows=ledger.predictions();st.dataframe(pd.DataFrame([dict(stock=r['instrument'],created_at=r['created_at'],data_asof=r['data_asof'],entry_due=r['entry_due'],horizon=r['horizon'],model=r['model_id'],probability=r['body']['p_target'],state=r['outcome']['status'] if r['outcome'] else 'Waiting for future data') for r in rows]),hide_index=True,width='stretch')
    if advanced:
        st.json(ledger.research_suggestions(),expanded=True)
        model_ids=list(dict.fromkeys(r['model_id'] for r in rows))
        if model_ids:st.json(ledger.qualification(model_ids[0]),expanded=False)


def _data(archive,discovery):
    health=health_report(archive);catalog=discovery.list_equities();a,b,c=st.columns(3);a.metric('Catalog listings',f'{len(catalog):,}');b.metric('Daily datasets',len(health));c.metric('Latest closes reconciled',int((health.reconciliation=='MATCH').sum()) if len(health) else 0)
    from src.intelligence.phase3 import root
    coverage=root()/'reports/PHASE3_DATA_HEALTH.csv'
    if coverage.exists() and not health.empty:
        detail=pd.read_csv(coverage);extra=['missing_observed_benchmark_sessions','recent_20_missing','operational_quality_score','historical_point_in_time','delisted_coverage_verified'];extra=[k for k in extra if k in detail and k not in health]
        health=health.merge(detail[['instrument','source_version']+extra],on=['instrument','source_version'],how='left',validate='one_to_one')
        st.caption('Session coverage compares actual observed benchmark sessions. Quality scores describe operational checks, not a probability or model qualification. Blank coverage means the source version needs a new audit.')
    st.caption('A catalog listing is searchable even when history or model output is missing. Historical point-in-time membership and complete action reconciliation remain qualification gates.')
    if len(health):
        query=st.text_input('Filter data-health stocks').upper();state=st.selectbox('Data health filter',['All','Needs attention','750+ bars'])
        rows=health[health.instrument.str.contains(query,regex=False)]
        if state=='Needs attention':rows=rows[(rows.reconciliation!='MATCH')|~rows.fresh|(rows.missing_gap_flags>0)|(rows.suspicious_jumps>0)]
        elif state=='750+ bars':rows=rows[rows.bars>=750]
        st.dataframe(rows,hide_index=True,width='stretch');st.download_button('Download data-health report',rows.to_csv(index=False),'tradeintel_data_health.csv','text/csv')
    if st.button('Refresh free research data & reconcile closes'):_job('refresh_research_data')
    st.caption('Free public history is not a guaranteed real-time feed. Read-only broker adapters need an authorised account token; no broker connection or subscription is required for existing paper features.')
    instructions=root()/'reports/BROKER_DATA_CONNECTIONS.md'
    if instructions.exists():st.download_button('Read-only broker connection instructions',instructions.read_text(encoding='utf-8'),'TradeIntel_broker_data_connections.md','text/markdown')


def _research(ledger,horizon,advanced):
    from src.dashboard.pages.selective_research import controls
    controls(_job)
    st.subheader('Controlled research')
    from src.intelligence.phase3 import root
    a,b,c=st.columns(3)
    if a.button('Run one Phase 3 research cycle'):_job('alpha_cycle',cycles=1,refresh=True,train=True)
    if b.button('Run two cycles, 15 minutes apart'):_job('alpha_cycle',cycles=2,interval_seconds=900,refresh=True,train=True)
    if c.button('Stop after current safe step'):
        from src.intelligence.research_cycle import stop
        st.info('Stop requested.' if stop() else 'No cycle has been started.')
    st.caption('Each cycle refreshes a bounded batch, validates data, resolves genuine outcomes and refits a separate fixed-recipe challenger. No generated code or automatic promotion. Maximum worker time: 45 minutes.')
    summary=root()/'reports/LATEST_RESEARCH_CYCLE.json'
    if summary.exists():st.json(json.loads(summary.read_text()),expanded=advanced)
    st.write('Studies use the frozen pre-quarantine development policy. Forward refits use the same fixed specification on observed history and never turn those dates into new test results.')
    a,b=st.columns(2)
    if a.button('Run shared development study'):_job('shared_study',horizon=horizon)
    if b.button('Refit frozen model for forward collection'):_job('forward_refit',horizon=horizon)
    st.dataframe(pd.DataFrame([dict(id=r['id'],horizon=r.get('horizon'),created=r.get('created_at'),qualified=r.get('qualified',False),kind=r.get('method',r.get('model'))) for r in reports()]),hide_index=True,width='stretch')
    file=ResearchPaths.default().root/'reports/FACTOR_DISCOVERY.json'
    if file.exists():
        factors=json.loads(file.read_text(encoding='utf-8'));st.subheader('Factor discovery');st.write(f"{factors['candidates']} candidates evaluated · {factors['retained']} retained")
        st.caption('Training-only factors are rejected. Symbolic expressions are interpreted from a small allowlist; generated Python and unrestricted RD-Agent code are never executed.')
        if advanced:st.json(factors,expanded=False)
    st.json(ledger.research_suggestions(),expanded=advanced)
    st.caption('Automatic promotion and live orders are disabled. A new champion needs verified data, sufficient independent forward outcomes, a significant net edge and explicit approval. Rollback can only target a previously approved champion.')
