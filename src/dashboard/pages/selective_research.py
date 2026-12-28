"""Selective research with explicit abstention, evidence, costs and source age."""
from datetime import datetime
import json
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from src.intelligence.selective.data import root
from src.intelligence.selective.production import latest,plan
from src.intelligence.selective.evidence import load_evidence
from src.intelligence.quality import reconciliation_status
from src.quant.market import daily_freshness
from src.operations.calendar import IST


@st.cache_data(ttl=30)
def snapshot(horizon):return latest(horizon)


def today(horizon,archive,discovery,registry,paper_page,detail_page,job,advanced):
    rows,report=snapshot(horizon);catalog=discovery.list_equities();metadata={r['exchange']+':'+r['symbol']:r for r in catalog}
    a,b,c=st.columns(3);a.metric('Qualified trades',0);b.metric('Stocks scored',f'{len(rows):,}');c.metric('Searchable listings',f'{len(metadata):,}')
    st.info('NO TRADE · No model has passed independent forward qualification. Research probabilities below are estimates, not advice to invest now.')
    st.caption(f'{horizon}-session horizon · Daily decisions before the next session · Long cash equities · INR / IST')
    if report:
        st.caption(f"Observed data: {pd.Timestamp(report['data_asof']).tz_convert(IST):%d %b %Y %H:%M IST} · Forecast recorded: {pd.Timestamp(report['created_at']).tz_convert(IST):%d %b %Y %H:%M IST}")
    else:st.warning('This horizon has no completed current shadow-model snapshot yet. Missing output is not a DOWN forecast.')
    selected=st.selectbox('Search all NSE / BSE stocks',list(metadata),index=None,placeholder='Search symbol or company…',format_func=lambda key:key+' · '+metadata[key]['name'],key='selective_stock')
    if selected:
        item=metadata[selected]
        from src.dashboard.market_workspace import RecentStocks
        if st.session_state.get('selective_recent')!=selected:RecentStocks().record(item['exchange'],item['symbol'],item['name']);st.session_state.selective_recent=selected
        match=rows[rows.instrument==selected] if not rows.empty else pd.DataFrame()
        if match.empty:
            frame,_=archive.load(selected);st.warning('No Phase 4 prediction for this listing. Downloaded history alone does not establish a validated model.')
            if len(frame):st.caption(f'{len(frame):,} observed daily bars')
            if st.button('Download or refresh history',key='selective_download'):job('download_symbol',instrument=selected,horizon=horizon if horizon in (1,5,20) else 1)
        else:inspect(match.iloc[0],report,archive,item,registry,paper_page,advanced)
        if detail_page and st.button('Open full stock chart',key='selective_full_chart'):
            st.session_state.stock_handoff=(item['exchange'],item['symbol'],item['name']);st.switch_page(detail_page)
    if rows.empty:return
    a,b,c=st.columns(3);query=a.text_input('Filter scored stocks',key='selective_query').strip().upper();sector=b.selectbox('Sector',['All']+sorted(rows.sector.dropna().astype(str).unique()),key='selective_sector');state=c.selectbox('Research filter',['All stocks','Earlier-policy candidates','Outside training distribution'],key='selective_state')
    filtered=rows.copy()
    if query:filtered=filtered[filtered.instrument.astype(str).str.contains(query,regex=False)|filtered.name.astype(str).str.upper().str.contains(query,regex=False)]
    if sector!='All':filtered=filtered[filtered.sector==sector]
    if state=='Earlier-policy candidates':filtered=filtered[filtered.research_candidate]
    if state=='Outside training distribution':filtered=filtered[filtered.ood]
    filtered=filtered.sort_values(['p','instrument'],ascending=[False,True]);size=st.selectbox('Rows per page',[25,50,100],key='selective_size');pages=max(1,(len(filtered)+size-1)//size);page=int(st.number_input('Page',1,pages,key=f'selective_page_{query}_{sector}_{state}_{size}_{horizon}'))
    st.caption(f'{len(filtered):,} matching stocks · Every row remains NO TRADE. P(profit) means an after-cost stop-or-time trade outcome; it does not mean P(price goes up).')
    columns=['instrument','name','close','p','expected_net','net_low','net_high','ood','decision'];display=filtered.iloc[(page-1)*size:page*size][columns].rename(columns={'instrument':'Stock','name':'Company','close':'Last close ₹','p':'P(profit)','expected_net':'Expected net %','net_low':'Net lower %','net_high':'Net upper %','ood':'Outside training data','decision':'Decision'})
    st.dataframe(display,hide_index=True,width='stretch',column_config={'P(profit)':st.column_config.NumberColumn(format='percent')})
    st.download_button('Export scored stocks',filtered[columns].to_csv(index=False),'TradeIntel_selective_research.csv','text/csv')
    if advanced:st.json(report,expanded=False)


def inspect(row,report,archive,metadata,registry,paper_page,advanced):
    st.subheader(str(row.instrument)+' · NO TRADE')
    check=reconciliation_status(archive).get(str(row.instrument),{});reconciled=check.get('status')=='MATCH' and check.get('source_version')==str(row.source_version);fresh=daily_freshness(row.timestamp,datetime.now(IST))['fresh'];current,version=archive.load(str(row.instrument));same_version=bool(version and version['id']==str(row.source_version))
    if not fresh or not reconciled or not same_version:st.error('Stale, changed or unreconciled data. Refresh and validate before using a paper reference.')
    st.caption(f"Daily timeframe · Source close {pd.Timestamp(row.origin_time).tz_convert(IST):%d %b %Y %H:%M IST} · {'Exchange close matched' if reconciled else 'Exchange close unverified'}")
    a,b,c=st.columns(3);a.metric('After-cost profit probability',f'{row.p:.1%}');b.metric('Expected net event return',f'{row.expected_net:+.2f}%');c.metric('Nominal 80% net range',f'{row.net_low:+.2f}% to {row.net_high:+.2f}%')
    st.caption('These are research estimates for the frozen ₹100,000 cost scenario. The primary model holds until a stop or the selected horizon. Its profit probability cannot be read as UP/DOWN probability, and its return is not a closing-price forecast. Temporal dependence can invalidate nominal interval coverage.')
    reasons=['No independently validated forward edge; historical membership and corporate-action checks are incomplete.']
    if report['frozen_threshold'] is None:reasons.append('No confidence threshold passed the earlier accuracy, baseline and net-profit requirements.')
    if row.ood:reasons.append('This observation is outside the fitted training distribution.')
    if row.expected_net<=0:reasons.append('The fitted expected return after charges is not positive.')
    for reason in reasons:st.write('• '+reason)
    capital=st.select_slider('Virtual capital',options=[500,1000,5000,10000,100000],value=1000,key='selective_capital');reference=plan(row,capital)
    st.write(reference.get('instruction',reference['reason']))
    if reference['available']:
        st.write(f"Reference entry ₹{reference['reference_price']:,.2f} · Stop ₹{reference['reference_stop']:,.2f} · Illustrative 2R level ₹{reference['illustrative_target_2r']:,.2f}")
        st.caption(reference['note']);st.write(f"Fee-aware size: **{reference['quantity']} whole shares**")
        if reference['reference_roundtrip_cost'] is not None:st.caption(f"Flat-price round-trip scenario ₹{reference['reference_roundtrip_cost']:.2f} · {reference['product']} · Current tariff is a declared estimate, not a verified contract note.")
    from src.paper_trading.watchlist import WatchlistManager
    from src.data.schemas import Exchange,InstrumentMetadata,AssetClass
    watch=WatchlistManager();saved=any(r.symbol==metadata['symbol'] and r.exchange.value==metadata['exchange'] for r in watch.get_watchlist())
    if st.button('Remove from watchlist' if saved else 'Add to watchlist',key='selective_watch'):
        if saved:watch.remove_symbol(metadata['symbol'],Exchange(metadata['exchange']))
        else:watch.add_symbol(metadata['symbol'],Exchange(metadata['exchange']),description=metadata['name'])
        st.rerun()
    if len(current):
        d=current.tail(180).copy();d['timestamp']=pd.to_datetime(d.timestamp,utc=True).dt.tz_convert(IST).dt.tz_localize(None);fig=go.Figure(go.Candlestick(x=d.timestamp,open=d.open,high=d.high,low=d.low,close=d.close,name='Observed OHLC'))
        fig.update_layout(height=340,xaxis_rangeslider_visible=False,yaxis_title='INR',template='plotly_white',margin=dict(l=5,r=5,t=5,b=5));st.plotly_chart(fig,width='stretch')
    st.caption('Observed daily candles. Streaming prices require an authorised live feed.')
    if paper_page:
        practice=st.checkbox('Practise this unqualified reference with virtual money',key='selective_practice')
        enabled=practice and reference.get('quantity',0)>0 and fresh and reconciled and same_version
        if st.button('Load paper practice order',key='selective_paper',disabled=not enabled):
            if registry.get_instrument(str(row.instrument)) is None:registry.register_instrument(InstrumentMetadata(symbol=metadata['symbol'],name=metadata['name'],exchange=Exchange(metadata['exchange']),asset_class=AssetClass.EQUITY,sector=metadata.get('sector')))
            st.session_state.paper_draft=dict(symbol=metadata['symbol'],exchange=metadata['exchange'],entry=reference['reference_price'],stop=reference['reference_stop'],target=reference['illustrative_target_2r'],quantity=reference['quantity'],quote_asof=str(row.timestamp),source='Phase 4 unqualified reference; manual paper practice',research_instruction=reference['instruction'],research=True);st.switch_page(paper_page)
    if advanced:st.json(dict(model=report['id'],source_version=str(row.source_version),ood_distance=float(row.ood_distance),disagreement=float(row.disagreement),positive_conformal_set=bool(row.positive_set),negative_conformal_set=bool(row.negative_set)),expanded=False)


def evidence(horizon,advanced):
    result=load_evidence()
    if result is None:st.info('The declared research batch is still running. Completed results will appear after evidence analysis.');return
    st.subheader('Accuracy versus coverage')
    best=result.get('highest_meaningful_reproduced_subset')
    if best:
        st.info(f"Best meaningful observed subset: {best['task'].replace('_',' ')} · {best['accuracy']:.1%} success · {best.get('universe_coverage',best['coverage']):.2%} coverage · {best['independent_dates']} dates. This predicts volatility, not UP/DOWN or profitable trades; stronger-baseline and future qualification remain separate gates.")
    st.caption('300 retrospective decision dates before the old final period. Probability thresholds are not achieved success rates. All results remain unqualified.')
    selected=next((r for r in result['core'] if r['horizon']==horizon),None)
    if selected:
        m=selected['metrics'];a,b,c=st.columns(3);a.metric('Profit-outcome AUC',f"{m['auc']:.3f}");b.metric('Balanced accuracy',f"{m['balanced_accuracy']:.1%}");c.metric('Brier error',f"{m['brier']:.4f}",f"Prior {m['baseline_brier']:.4f}")
        st.caption(f"Ordinary accuracy {m['accuracy']:.1%}; always-NO-PROFIT baseline {m['always_negative_accuracy']:.1%}. Majority accuracy does not establish a trade edge.")
        st.dataframe(pd.DataFrame(m['calibration_bins']),hide_index=True,width='stretch')
    curves=[dict(task=r['task'],threshold=r['threshold'],selected=r['selected'],coverage=r.get('universe_coverage',r['coverage']),accuracy=r['accuracy'],dates=r['independent_dates'],missing=r['missing_selected'],lower=r['accuracy_interval'].get('lower'),upper=r['accuracy_interval'].get('upper'),reproduced=r.get('temporal_reproduction'),holm_p=r['global_holm_pvalue'],supported=r['qualified_statistical_subset']) for r in result['curves'] if r['horizon']==horizon]
    st.dataframe(pd.DataFrame(curves),hide_index=True,width='stretch')
    st.dataframe(pd.DataFrame(result['hypotheses']),hide_index=True,width='stretch')
    if horizon==5 and result.get('strong_volatility_controls'):
        st.subheader('Volatility baseline checks')
        st.dataframe(pd.DataFrame([dict(baseline=b['baseline'],accuracy=b['accuracy'],model_accuracy=b['model_accuracy'],holm_p=b['global_holm_pvalue']) for b in result['strong_volatility_controls']]),hide_index=True,width='stretch')
        st.caption('Post-result diagnostics. The model exceeds the EWMA control by about five percentage points, but that comparison does not survive the conservative correction across all 75 comparisons. No new threshold was selected.')
    if selected:
        st.subheader('Capital-constrained portfolios')
        st.dataframe(pd.DataFrame([dict(strategy=name,**{k:v for k,v in values.items() if k!='confidence_interval'}) for name,values in selected['portfolios'].items()]),hide_index=True,width='stretch')
        st.caption('Missing selected outcomes or marks make the whole portfolio unavailable. Zero trades means cash, with no meaningful win rate or profit factor. Gross and net cash are reconciled independently.')
    if advanced:st.json(result,expanded=False)


def controls(job):
    from src.intelligence.daily.state import home
    daily=home()/'latest_report.json'
    if daily.exists():
        status=json.loads(daily.read_text());st.subheader('Automatic daily research');st.caption(f"Windows Task Scheduler · {status['status']} · Last completed market session {status.get('session','Unavailable')}")
        report_path=__import__('pathlib').Path(status['path'])
        if report_path.is_file():st.download_button('Download daily performance report',report_path.read_text(encoding='utf-8'),'TradeIntel_daily_research.md','text/markdown')
    st.subheader('Bounded Phase 4 research')
    a,b,c=st.columns(3)
    if a.button('Analyse saved trials'):job('selective_cycle',operation='analyse')
    if b.button('Collect free public snapshots'):job('selective_cycle',operation='intake')
    if c.button('Stop at safe boundary'):
        from src.intelligence.selective.worker import stop
        stop();st.info('Stop requested; completed trials are retained.')
    h=st.selectbox('Research horizon',[1,3,5,10,20,60],key='selective_worker_horizon')
    a,b=st.columns(2)
    if a.button('Resume declared horizon'):
        from src.intelligence.selective.worker import resume
        resume();job('selective_cycle',operation='resume_horizon',horizon=h)
    if b.button('Refit fixed-recipe shadow'):
        from src.intelligence.selective.worker import resume
        resume();job('selective_cycle',operation='snapshot',horizon=h)
    st.caption('One worker job at a time, two CPU threads, 45-minute cap. No generated code, paid services, automatic extensions, promotion or live orders. The fixed batch retains failed trials; new protocols require review.')
    path=root()/'reports/LAST_CONTROLLED_CYCLE.json'
    if path.exists():st.json(json.loads(path.read_text()),expanded=False)
