"""Readable challengers and evidence; no qualification shortcuts."""
from datetime import datetime
import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from src.intelligence.phase3 import latest,root
from src.intelligence.small_capital import plan
from src.intelligence.quality import reconciliation_status
from src.quant.market import daily_freshness
from src.operations.calendar import IST


def render(horizon,archive,discovery,registry,paper_page,detail_page,job,advanced):
    rows,report=latest(horizon)
    if rows.empty:return False
    st.subheader(f'{horizon}-session stock-specific research')
    from src.intelligence.governance import ResearchLedger
    card=ResearchLedger(archive).scorecard(report['id'])
    a,b,c=st.columns(3);a.metric('Stocks with new forecasts',len(rows));b.metric('Qualified opportunities',0);c.metric('Independent matured sessions',card['independent_sessions'])
    st.info('NO TRADE · These are separately versioned challengers. They have not passed independent forward qualification. A direction estimate is not a recommendation to invest now.')
    if horizon==1:st.warning('Historical check: the new direction forecast trails the always-up baseline, and P(up) calibration did not beat the training prior. Confidence remains unvalidated.')
    else:st.warning('These forecasts now differ by stock, but improved multi-day accuracy has not been established. Multi-day trade probabilities are unavailable.')
    st.caption(f"Data: {pd.Timestamp(report['data_asof']).tz_convert(IST):%d %b %Y %H:%M IST} · Created: {pd.Timestamp(report['created_at']).tz_convert(IST):%d %b %Y %H:%M IST} · {report['id']}")
    if not report['health']['usable']:st.error('Forecast output health failed: '+', '.join(report['health']['issues']))
    catalog=discovery.list_equities();by_id={r['exchange']+':'+r['symbol']:r for r in catalog}
    selected=st.selectbox('Search all NSE / BSE stocks',list(by_id),index=None,placeholder='Symbol or company name…',format_func=lambda k:k+' · '+by_id[k]['name'],key='alpha_stock')
    if selected:
        from src.dashboard.market_workspace import RecentStocks
        item=by_id[selected]
        if st.session_state.get('alpha_recent')!=selected:RecentStocks().record(item['exchange'],item['symbol'],item['name']);st.session_state.alpha_recent=selected
        match=rows[rows.instrument==selected]
        if match.empty:
            frame,_=archive.load(selected);st.warning('No validated challenger snapshot for this stock. Missing output is not a DOWN prediction.')
            if not frame.empty:st.caption(f'{len(frame):,} observed daily bars')
            if st.button('Download or refresh this stock'):job('download_symbol',instrument=selected,horizon=horizon)
            if detail_page and st.button('Open stock chart'):st.session_state.stock_handoff=(item['exchange'],item['symbol'],item['name']);st.switch_page(detail_page)
        else:inspect(match.iloc[0],report,archive,item,registry,paper_page,advanced)
    a,b=st.columns(2);query=a.text_input('Filter forecasts',key='alpha_filter').strip().upper();sector=b.selectbox('Industry',['All']+sorted(rows.sector.unique()),key='alpha_sector');filtered=rows.copy()
    if query:filtered=filtered[filtered.instrument.str.contains(query,regex=False)|filtered.name.str.upper().str.contains(query,regex=False)]
    if sector!='All':filtered=filtered[filtered.sector==sector]
    filtered=filtered.sort_values('return_estimate',ascending=False);size=st.selectbox('Rows per page',[25,50,100],key='alpha_size');pages=max(1,(len(filtered)+size-1)//size);page=int(st.number_input('Page',1,pages,key=f'alpha_page_{query}_{sector}_{size}'))
    columns=['instrument','name','close','return_estimate','return_low','return_high','p_up','ood','decision']
    st.caption(f'{len(filtered):,} matching stocks · Nominal 80% return intervals. P(up) concerns the closing price; target-before-stop is a separate event.')
    st.dataframe(filtered.iloc[(page-1)*size:page*size][columns].rename(columns={'instrument':'Stock','name':'Company','close':'EOD close ₹','return_estimate':'Expected change %','return_low':'Lower %','return_high':'Upper %','p_up':'P(up)','ood':'Outside training distribution','decision':'Decision'}),hide_index=True,width='stretch',column_config={'P(up)':st.column_config.NumberColumn(format='percent')})
    st.download_button('Export new research forecasts',filtered[columns].to_csv(index=False),'tradeintel_challengers.csv','text/csv')
    if advanced:st.json(dict(health=report['health'],weights=report['weights'],qualification_failures=report['qualification_failures']),expanded=False)
    return True


def inspect(row,report,archive,metadata,registry,paper_page,advanced):
    h=int(row.horizon);price=float(row.close);sigma=max(float(row.vol20)/100,.002)*np.sqrt(h);stop=price*(1-sigma);target=price*(1+2*sigma)
    check=reconciliation_status(archive).get(row.instrument,{});verified=check.get('status')=='MATCH' and check.get('source_version')==row.source_version;fresh=daily_freshness(row.timestamp,datetime.now(IST))['fresh']
    st.subheader(row.instrument+' · '+('Conditional setup' if row.primary_signal else 'No setup'))
    st.caption(f'Observed close ₹{price:,.2f} · {pd.Timestamp(row.origin_time).tz_convert(IST):%d %b %Y %H:%M IST} · Latest exchange close '+('reconciled' if verified else 'unverified / conflicting'))
    if not fresh or not verified:st.error('Stale or conflicting data. Refresh and reconcile before relying on these research estimates.')
    a,b,c=st.columns(3);a.metric('Expected closing change',f'{row.return_estimate:+.2f}%',f'₹{price*row.return_estimate/100:+.2f}');b.metric('Experimental P(up)',f'{row.p_up:.1%}');c.metric('Decision','NO TRADE')
    st.caption(f'Nominal 80% closing-return range: {row.return_low:+.2f}% to {row.return_high:+.2f}% over {h} session(s). Both price directions may be inside the interval.')
    if h==1:st.caption(f'Target before stop: {row.p_target:.1%} · Profitable after model-scenario charges: {row.p_profit:.1%} · Return-model disagreement: {row.disagreement:.3f}. Event estimates use a ₹100,000 scenario.')
    else:st.caption('A separately calibrated multi-day barrier/net-return head is unavailable for this challenger. No one-day probability is reused here.')
    if row.primary_signal:st.warning(f'Paper reference only: wait for the next regular session to open; confirm the fill near ₹{price:,.2f}, then recalculate the stop and 2:1 target from that actual fill. There is no intraday trigger without intraday data.')
    else:st.info('No setup · The rule-based primary setup is absent. A positive return forecast alone does not create an entry.')
    st.caption(f'Cancel if the next opening gap exceeds {1.5*max(float(row.vol20)/100,.002):.1%}, data is stale/conflicting, liquidity fails, or costs exceed the edge. Reference stop ₹{stop:,.2f}; target ₹{target:,.2f}. No qualified entry zone exists yet.')
    capital=st.number_input('Virtual capital ₹',min_value=500.,max_value=10000000.,value=1000.,step=500.,key='alpha_capital')
    p=plan(price,stop,target,capital,average_volume=float(row.average_volume),asof=row.origin_time,qualified=False,expected_gross_pct=float(row.return_estimate))
    st.write(f"Fee-aware reference size: **{p['quantity']} whole shares** · Risk budget ₹{p['risk_budget_inr']:,.2f}")
    for reason in p['reasons']:st.caption('• '+reason)
    if p['expected_net_inr'] is not None:st.caption(f"Closing-return scenario after estimated charges: ₹{p['expected_net_inr']:+.2f}. This is not the barrier-trade model's expected profit.")
    st.caption(p['cost_note'])
    from src.paper_trading.watchlist import WatchlistManager
    from src.data.schemas import Exchange,InstrumentMetadata,AssetClass
    watch=WatchlistManager();saved=any(r.symbol==metadata['symbol'] and r.exchange.value==metadata['exchange'] for r in watch.get_watchlist())
    if st.button('Remove from watchlist' if saved else 'Add to watchlist',key='alpha_watch'):
        if saved:watch.remove_symbol(metadata['symbol'],Exchange(metadata['exchange']))
        else:watch.add_symbol(metadata['symbol'],Exchange(metadata['exchange']),description=metadata['name'])
        st.rerun()
    frame,_=archive.load(row.instrument)
    if not frame.empty:
        d=frame.tail(150).copy();d['timestamp']=pd.to_datetime(d.timestamp,utc=True).dt.tz_convert(IST).dt.tz_localize(None);fig=go.Figure(go.Candlestick(x=d.timestamp,open=d.open,high=d.high,low=d.low,close=d.close,name='Observed daily OHLC'))
        fig.update_layout(height=340,xaxis_rangeslider_visible=False,yaxis_title='INR',template='plotly_white',margin=dict(l=5,r=5,t=5,b=5));st.plotly_chart(fig,width='stretch')
    st.caption('Daily observed candles. A live streaming chart remains unavailable until an authorised feed is connected.')
    if paper_page:
        practice=st.checkbox('Practise this unqualified idea with virtual money',key='alpha_practice')
        if st.button('Load paper practice order',disabled=not practice or not row.primary_signal or p['quantity']<1 or not fresh or not verified,key='alpha_paper'):
            if registry.get_instrument(row.instrument) is None:registry.register_instrument(InstrumentMetadata(symbol=metadata['symbol'],name=metadata['name'],exchange=Exchange(metadata['exchange']),asset_class=AssetClass.EQUITY,sector=metadata.get('sector')))
            st.session_state.paper_draft=dict(symbol=metadata['symbol'],exchange=metadata['exchange'],entry=price,stop=stop,target=target,quantity=p['quantity'],quote_asof=str(row.timestamp),source='Phase 3 unqualified research; manual virtual practice',research_instruction='Wait for confirmed regular-session fill; reprice levels and charges',research=True);st.switch_page(paper_page)
