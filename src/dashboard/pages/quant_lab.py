"""Quantitative tools integrated with the existing TradeIntel workspace."""
from datetime import datetime,timedelta,time
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from config.settings import BASE_DIR,PROCESSED_DATA_DIR
from src.operations.calendar import IST,NSEMarketCalendar
from src.quant.core import EvidenceStore,decide,instant
from src.quant.universe import Universe,coverage
from src.quant.market import breakout,plan,regime,anomalies,institutional,daily_freshness
from src.quant.research import analyst_team,scorecard,compare
from src.quant.control import runtime,start_job,job_status,reports,worker_python


def _provenance(manifests,instrument):
    values=manifests.list_manifests(instrument_id=instrument,timeframe='1d')
    latest=values[0] if values else None
    import hashlib
    exchange=instrument.split(':')[0]
    path=PROCESSED_DATA_DIR/exchange/'1d'/(instrument.replace(':','_')+'.parquet')
    checksum=hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    match=bool(latest and checksum and checksum==latest.checksum_sha256)
    return dict(verified=bool(latest and match and not latest.is_synthetic and latest.source_provider not in ('SYNTHETIC','SAMPLE') and latest.validation_summary.get('historical_provenance_verified',True)),
                provider=latest.source_provider if latest else 'Missing provenance',manifest=latest.dataset_id if latest else None,
                source_checksum_match=match,source_sha256=checksum,
                adjustments_verified=False,point_in_time_universe=False,
                note='Corporate-action factors and historical universe membership are not independently verified')


def _frame(store,symbol,exchange='NSE'):
    data=store.load_candles(f'{exchange}:{symbol}','1d',exchange)
    return data.sort_values('timestamp').reset_index(drop=True) if data is not None and not data.empty else pd.DataFrame()


def render_quant_lab(discovery,store,manifests,registry,paper_page=None,detail_page=None):
    st.title('Quant Lab')
    st.caption('Indian market research · INR · IST · Paper trading · Live order execution disabled')
    st.info('Start with Data & scanner, select a stock, then train and inspect its evidence. A prediction is an estimate; NO TRADE means the evidence did not pass the required checks.')
    catalog=discovery.list_equities()
    symbols={f"{r['exchange']}:{r['symbol']}":r for r in catalog}
    selected=f"{st.session_state.get('selected_exchange','NSE')}:{st.session_state.get('selected_symbol','RELIANCE')}"
    keys=list(symbols)
    if not keys: st.warning('No symbol master available. Import an exchange master.');return
    if st.session_state.get('quant_external_stock')!=selected and selected in keys:
        st.session_state.quant_stock=selected
    selected=st.selectbox('Stock for research',keys,index=None if 'quant_stock' in st.session_state else (keys.index(selected) if selected in keys else 0),
                          format_func=lambda k:f"{k} · {symbols[k]['name']}",key='quant_stock')
    if selected is None:
        st.info('Choose a stock to open its research workspace.')
        return
    exchange,symbol=selected.split(':',1)
    st.session_state.selected_exchange=exchange;st.session_state.selected_symbol=symbol
    st.session_state.quant_external_stock=selected
    data=_frame(store,symbol,exchange)
    provenance=_provenance(manifests,selected)
    db=EvidenceStore(runtime()/'quant_evidence.sqlite3')
    tabs=st.tabs(['Data & scanner','Prediction & evidence','Options tools','Market replay','Scorecards & models'])
    with tabs[0]: _data_tab(discovery,store,catalog,selected,detail_page,db,manifests,registry)
    with tabs[1]: _prediction_tab(data,selected,provenance,db,store,paper_page,manifests,symbols[selected])
    with tabs[2]:
        from src.dashboard.pages.quant_options import render_quant_options
        render_quant_options(db,selected,registry,paper_page)
    with tabs[3]: _replay_tab(data,selected)
    with tabs[4]: _scorecards(db,selected,data,provenance)


def _data_tab(discovery,store,catalog,selected,detail_page,db,manifests,registry):
    a,b,c=st.columns(3)
    a.metric('NSE listings',sum(r['exchange']=='NSE' for r in catalog))
    b.metric('BSE listings',sum(r['exchange']=='BSE' for r in catalog))
    inventory=discovery.get_cached_inventory()
    c.metric('Downloaded daily histories',len(inventory))
    universe=Universe(BASE_DIR/'data/master/universe')
    with st.expander('Refresh exchange catalogs or import an official master'):
        exchange=st.selectbox('Exchange to refresh',['NSE','BSE'])
        latest=universe.latest(exchange)
        if latest: st.caption(f"Catalog observed {latest['observed_at']} · {len(latest['rows']):,} listings · {latest['source']}")
        if st.button('Discover current listings'):
            try:
                result=universe.refresh(exchange)
                discovery._load_master()
                st.success(f"Imported {len(result['rows']):,} {exchange} listings. Historical membership was not backfilled.")
                st.rerun()
            except Exception as exc: st.error(f'Exchange refresh unavailable: {exc}. The existing catalog was retained.')
        upload=st.file_uploader('Official NSE/BSE master CSV or JSON',type=['csv','json'],key='quant_master')
        source=st.text_input('Master source URL or official filename')
        if st.button('Import master',disabled=upload is None or not source):
            try:
                result=universe.import_master(upload.getvalue().decode('utf-8-sig'),exchange,source)
                discovery._load_master();st.success(f"Imported {len(result['rows'])} sourced listings.");st.rerun()
            except Exception as exc: st.error(str(exc))
        if st.button('Refresh NSE F&O eligibility from official lot file'):
            try:
                fno=universe.refresh_fno();discovery._load_master()
                st.success(f"Loaded {len(fno['symbols'])} derivative underlyings. Exact contracts still require verified specs.");st.rerun()
            except Exception as exc: st.error(str(exc))
    a,b,c=st.columns(3)
    query=a.text_input('Find any stock by symbol, name, ISIN or BSE code',key='quant_query').strip().upper()
    exchange=b.selectbox('Exchange filter',['Both','NSE','BSE'])
    scope=c.selectbox('Universe filter',['All equities','F&O eligible in local registry','Downloaded histories','Missing history'])
    rows=[r for r in catalog if (exchange=='Both' or r['exchange']==exchange) and (not query or query in ' '.join(str(r.get(k,'')) for k in ('symbol','name','isin','trading_symbol')).upper())]
    if scope=='F&O eligible in local registry': rows=[r for r in rows if r.get('is_fno')]
    elif scope=='Downloaded histories': rows=[r for r in rows if f"{r['exchange']}:{r['symbol']}" in inventory]
    elif scope=='Missing history': rows=[r for r in rows if f"{r['exchange']}:{r['symbol']}" not in inventory]
    enriched=coverage(rows,inventory,datetime.now(IST).date())
    st.caption(f'{len(rows):,} matching listings · Prices downloaded only on demand · F&O eligibility requires a current instrument master')
    size=st.selectbox('Rows per page',[25,50,100],key='quant_page_size')
    pages=max(1,(len(enriched)+size-1)//size)
    page=int(st.number_input('Page',1,pages,key=f'quant_page_{query}_{exchange}_{scope}'))
    st.dataframe(pd.DataFrame(enriched[(page-1)*size:page*size]),hide_index=True,width='stretch')
    st.download_button('Export filtered universe',pd.DataFrame(enriched).to_csv(index=False),'indian_universe.csv','text/csv')
    if detail_page and st.button('Open selected stock chart & download history'):
        exch,symbol=selected.split(':',1)
        st.session_state.stock_handoff=(exch,symbol,symbol)
        st.session_state.selected_exchange=exch;st.session_state.selected_symbol=symbol
        st.switch_page(detail_page)
    if st.button('Scan all downloaded histories'):
        results=[];missing=len(catalog)-sum(f"{r['exchange']}:{r['symbol']}" in inventory for r in catalog);failures=[]
        with st.spinner('Checking completed candles and breakout rules…'):
            for row in catalog:
                key=f"{row['exchange']}:{row['symbol']}"
                if key not in inventory: continue
                try:
                    candles=_frame(store,row['symbol'],row['exchange'])
                    setup=breakout(candles)
                    results.append(dict(instrument=key,state=setup['state'],trigger=setup.get('trigger'),timestamp=setup.get('asof'),bars=len(candles)))
                except Exception as exc: failures.append(dict(instrument=key,error=str(exc)))
        st.session_state.quant_scan=dict(results=results,missing=missing,failures=failures,total=len(catalog),at=datetime.now(IST).isoformat())
    scan=st.session_state.get('quant_scan')
    if scan:
        st.caption(f"Scanned {len(scan['results'])} / {scan['total']:,} listings · Missing history {scan['missing']:,} · Failed {len(scan['failures'])} · {scan['at']}")
        state=st.selectbox('Setup filter',['All','Confirmed breakout','Waiting for trigger','Failed breakout','No setup'])
        results=[r for r in scan['results'] if state=='All' or r['state']==state]
        st.dataframe(pd.DataFrame(results),hide_index=True)
        if scan['failures']: st.warning(scan['failures'])
    with st.expander('Download official NSE prices and institutional reports'):
        expected=daily_freshness(datetime.now(IST),datetime.now(IST))['expected_session']
        session=st.date_input('Completed NSE report session',value=datetime.fromisoformat(expected).date())
        scope=st.radio('Price download scope',['Selected stock','All EQ listings in report'],horizontal=True)
        if st.button('Download & merge official daily prices'):
            try:
                from src.quant.exchange_reports import refresh_nse_prices
                if selected.startswith('BSE:') and scope=='Selected stock': raise ValueError('NSE report does not contain BSE prices')
                with st.spinner('Merging sourced EOD bars; new listings still need longer history for predictions…'):
                    result=refresh_nse_prices(store,manifests,registry,session,None if scope.startswith('All') else {selected.split(':')[1]})
                st.success(f"Updated {result['updated']} stocks. Conflicts/errors: {len(result['failed'])}.")
                if result['failed']: st.dataframe(pd.DataFrame(result['failed']))
            except Exception as exc: st.error(str(exc))
        if st.button('Download delivery, FII/DII and disclosed deals'):
            try:
                from src.quant.exchange_reports import refresh_institutional
                with st.spinner('Reading public exchange reports…'): result=refresh_institutional(db,session)
                st.write(result)
                st.caption('FII/DII is market-wide and provisional. Participant identities and delivery figures are reported as published; no stock-level institutional classification is inferred.')
            except Exception as exc: st.error(str(exc))
    with st.expander('Import timestamped delivery, institutional, deal or news evidence'):
        st.caption('CSV columns: kind, instrument, asof, published_at, source, payload_json. Kinds: delivery, bulk, block, fii_dii, news. FII/DII instrument must be MARKET. Values are retained as supplied and never attributed to a stock without a disclosure.')
        file=st.file_uploader('Evidence CSV',type=['csv'],key='quant_events')
        if st.button('Import sourced evidence',disabled=file is None):
            try:
                from src.quant.ingestion import import_evidence
                count=import_evidence(db,file.getvalue().decode('utf-8-sig'))
                st.success(f'Imported {count} records with current availability timestamps.')
            except Exception as exc: st.error(str(exc))


def _prediction_tab(data,instrument,provenance,db,store,paper_page,manifests,metadata):
    if data.empty:
        st.warning('No downloaded price history. Use the chart & download action in Data & scanner.');return
    st.caption(f"{instrument} · Daily candles through {pd.Timestamp(data.iloc[-1].timestamp).tz_convert(IST)} · {len(data):,} bars · {provenance['provider']}")
    st.line_chart(data.set_index('timestamp')[['close']].tail(180),height=260)
    latest_date=pd.Timestamp(data.iloc[-1].timestamp).tz_convert(IST).date()
    freshness=daily_freshness(data.iloc[-1].timestamp,datetime.now(IST))
    fresh=freshness['fresh']
    if not fresh: st.warning(f"Stale daily data: expected completed session {freshness['expected_session']}; have {latest_date}. New trade decisions and live forecast recording are blocked.")
    if not provenance['verified']: st.warning('A verified, non-synthetic data manifest is missing. Model training is blocked.')
    horizon=st.selectbox('Forecast horizon (trading sessions)',[5,1,20],key='quant_horizon')
    st.caption('DOWN below −0.25%, FLAT within ±0.25%, UP above +0.25%. Tree model probabilities are calibrated on a separate chronological partition; validation may still fail.')
    a,b=st.columns(2)
    if a.button('Train & validate 3-model ensemble',disabled=not provenance['verified'] or len(data)<750):
        try:
            path=runtime()/'inputs';path.mkdir(exist_ok=True)
            filename=path/f"{instrument.replace(':','_')}.parquet";data.to_parquet(filename,index=False)
            st.session_state.quant_job=start_job(dict(instrument=instrument,candles=str(filename),horizon=horizon,provenance=provenance))
        except Exception as exc: st.error(str(exc))
    if b.button('Refresh job status'): st.rerun()
    ident=st.session_state.get('quant_job')
    if ident:
        status=job_status(ident)
        if status.get('running'): st.info('Training locally with two CPU threads. Refresh job status in a moment.')
        elif not status.get('ok'): st.error(status.get('error','Worker failed'))
        else:
            st.success('Research job completed. Results are saved below.')
            result=status.get('result',{})
            if 'run_id' not in result:
                st.write({k:v for k,v in result.items() if k not in ('rows','model_folder','headlines')})
                if result.get('headlines'): st.dataframe(pd.DataFrame(result['headlines']),hide_index=True)
    choices=[r for r in reports(instrument) if r['horizon']==horizon]
    report=choices[0] if choices else None
    setup=plan(data,lot_size=int(metadata.get('lot_size') or 1))
    evidence=dict(fresh=fresh,verified_data=provenance['verified'],adjustments_verified=provenance['adjustments_verified'],
                  calibrated=bool(report),validated_oos=bool(report and report['validated_oos']),costs_verified=False,
                  trigger_confirmed=setup.get('confirmed',False),risk_reward=setup.get('risk_reward',0))
    if report:
        if not report['validated_oos']:
            st.warning('NO TRADE · This model has not established a validated trading edge. The numbers below are research estimates.')
        evidence.update(probabilities=report['probabilities'],independent_samples=report['metrics']['samples'],
                        expected_net_pct=report['strategy'].get('net_mean_pct') or -1,net_edge_lower_pct=report['strategy'].get('net_edge_lower_pct') or -1)
        stale_model=pd.Timestamp(report['data_asof']).tz_convert('UTC')!=pd.Timestamp(data.iloc[-1].timestamp).tz_convert('UTC')
        if stale_model: evidence['fresh']=False;st.warning('Saved model used an older dataset. Retrain before recording a new live forecast.')
        p=report['probabilities'];a,b,c=st.columns(3)
        a.metric('Estimated change',f"{report['estimate_pct']:+.2f}%",f"₹{report['reference_price']*report['estimate_pct']/100:+.2f}")
        b.metric('Estimated 80% range',f"{report['low_pct']:+.2f}% to {report['high_pct']:+.2f}%")
        from src.analysis.stock_outlook import rounded_probabilities
        rounded=rounded_probabilities(p)
        c.metric('UP / FLAT / DOWN',f'{rounded[2]}% / {rounded[1]}% / {rounded[0]}%')
        asof_ist=pd.Timestamp(report['data_asof']).tz_convert(IST).strftime('%d %b %Y %H:%M IST')
        created_ist=pd.Timestamp(report['created_at']).tz_convert(IST).strftime('%d %b %Y %H:%M IST')
        st.caption(f"Research forecast · {report['timeframe']} · Data {asof_ist} · Created {created_ist} · {horizon} sessions · {report['calibration']}")
        with st.expander('Validation, costs and model explanations',expanded=False):
            m=report['metrics'];a,b,c=st.columns(3)
            a.metric('Direction accuracy',f"{m['accuracy']:.1%}");a.caption(f"Baseline {m['baseline_accuracy']:.1%} · {m['samples']} independent test origins")
            b.metric('Probability error',f"{m['brier']:.4f}");b.caption(f"Baseline {m['baseline_brier']:.4f} · Lower is better")
            c.metric('Price error',f"{m['mae_pct']:.2f}%");c.caption(f"Zero-return baseline {m['flat_mae_pct']:.2f}% · Lower is better")
            st.caption(report['strategy'].get('reason','Net paper strategy statistics use the configured fee assumptions.'))
            st.caption('Strategy fills at next open. Net results use configured charges and slippage. Historical fees before October 2024 are unavailable. No universe-wide performance claim is made.')
            for family,value in report['explanations'].items():
                st.write(family)
                if value.get('feature_contributions_pct'):
                    st.bar_chart(pd.Series(value['feature_contributions_pct'],name='Contribution to return estimate (percentage points)'))
                else: st.caption(value.get('reason','SHAP unavailable'))
            st.download_button('Download reproducible model report',json.dumps(report,indent=2),'quant_report.json','application/json')
        if st.button('Record this forecast in the live scorecard',disabled=not fresh or stale_model):
            try:
                origin=datetime.combine(latest_date,time(15,30),tzinfo=IST)
                due_date=latest_date;remaining=horizon
                while remaining:
                    due_date+=timedelta(days=1)
                    if NSEMarketCalendar.is_trading_session(due_date): remaining-=1
                due=datetime.combine(due_date,time(15,30),tzinfo=IST)
                payload={k:report[k] for k in ('probabilities','estimate_pct','reference_price','low_pct','high_pct','horizon','validated_oos')}
                payload.update(data_asof=report['data_asof'],model_run=report['run_id'],calendar='Bundled NSE calendar; target session must be checked against current exchange notices')
                db.record_prediction(instrument,report['run_id'],origin,due,payload)
                st.success('Forecast recorded with an immutable database creation timestamp. It will be scored only at its exact target close.')
            except Exception as exc: st.error(str(exc))
    else: st.info('No trained ensemble report for this stock/horizon. Train with at least 750 downloaded daily candles. No probability or price target is invented.')
    decision=decide(evidence)
    st.subheader(decision['decision'])
    for reason in decision['reasons']: st.caption('• '+reason)
    if setup['available']:
        st.write(setup['instruction'])
        st.write(f"Entry zone ₹{setup['entry_zone'][0]:,.2f}–₹{setup['entry_zone'][1]:,.2f} · Stop ₹{setup['stop']:,.2f} · Target ₹{setup['target']:,.2f} · R:R {setup['risk_reward']:.1f} · {setup['quantity']} shares")
        st.caption(setup['cancels']+f" Estimated net P&L at target ₹{setup['net_target_pnl']:,.2f}. Conditional paper scenario, not a recommendation.")
        if paper_page and st.button('Practice this conditional setup in Paper Trading',disabled=not fresh or not provenance['verified']):
            exchange,symbol=instrument.split(':',1)
            if exchange!='NSE': st.warning('The current manual paper equity form supports NSE. Use market replay for BSE until exchange-specific paper fees are configured.')
            else:
                st.session_state.paper_draft=dict(symbol=symbol,trigger=setup['entry_zone'][0]/1.001,entry=setup['entry_zone'][1],stop=setup['stop'],target=setup['target'],timestamp=setup['asof'])
                st.switch_page(paper_page)
    else: st.info(setup['reason'])
    with st.expander('Chart checks, analyst evidence and missing inputs'):
        benchmark=_frame(store,'NIFTY50')
        technical=breakout(data)
        market=regime(benchmark) if not benchmark.empty and _provenance(manifests,'NSE:NIFTY50')['verified'] else None
        now=datetime.now(IST)
        inst=institutional(db.events('delivery',instrument,now),db.events('bulk',instrument,now)+db.events('block',instrument,now),db.events('fii_dii','MARKET',now))
        st.write({'technical':technical,'anomaly_check':anomalies(data),'benchmark_regime':market,'institutional':inst})
        from src.quant.market import sector_rotation
        sectors={}
        for name,ticker in [('Banking','BANKNIFTY'),('IT','NIFTYIT'),('Auto','NIFTYAUTO'),('FMCG','NIFTYFMCG'),('Pharma','NIFTYPHARMA'),('Energy','NIFTYENERGY'),('Metal','NIFTYMETAL'),('Realty','NIFTYREALTY')]:
            candles=_frame(store,ticker)
            if not candles.empty and _provenance(manifests,'NSE:'+ticker)['verified']: sectors[name]=candles
        if not benchmark.empty and market:
            st.write('Sector rotation relative to Nifty 50')
            st.dataframe(pd.DataFrame(sector_rotation(sectors,benchmark)),hide_index=True)
        from src.quant.control import optional_reports
        sentiment=next((r for r in optional_reports(instrument) if r['model']=='FinBERT'),None)
        if sentiment and (datetime.now(IST)-instant(sentiment['data_asof'])).days>7:
            sentiment=dict(available=False,reason='Latest sentiment input is older than seven days; historical evidence only')
        st.json(analyst_team(technical,market,report,inst,sentiment=sentiment))
        from src.analysis.stock_outlook import chart_patterns
        st.write(chart_patterns(data))
        st.caption('Intraday multi-timeframe agreement requires complete sourced 5-minute bars. News and option evidence remain missing until imported or connected.')
        if st.button('Download recent NSE company disclosures',disabled=not instrument.startswith('NSE:')):
            try:
                from src.quant.exchange_reports import refresh_announcements
                st.write(refresh_announcements(db,instrument))
            except Exception as exc: st.error(str(exc))
        news=db.events('news',instrument,datetime.now(IST))
        if news:
            st.caption(f"{len(news)} sourced disclosures/headlines · Latest publication {news[-1]['published']} · Sentiment is not a stock-return probability")
            if (datetime.now(IST)-instant(news[-1]['published'])).days>7: st.warning('Latest imported headline is older than seven days. Its sentiment is historical, not live news evidence.')
        noncommercial=st.checkbox('Use FinBERT only for personal noncommercial research (CC-BY-NC-SA-4.0)',key='quant_finbert_licence')
        model_folder=runtime()/'models/finbert'
        if st.button('Analyse imported headlines with local FinBERT',disabled=not news or not noncommercial or not (model_folder/'config.json').is_file()):
            try:
                headlines=[dict(text=r['payload']['headline'],source=r['source'],published_at=r['published'],known_at=r['known']) for r in news[-32:]]
                st.session_state.quant_job=start_job(dict(action='finbert',instrument=instrument,headlines=headlines,at=datetime.now(IST).isoformat(),noncommercial=True,model_folder=str(model_folder)))
                st.info('Local sentiment job started. Use Refresh job status above. No headline text is sent to an external LLM.')
            except Exception as exc: st.error(str(exc))
        if st.button('Check stored 15-minute / 60-minute alignment'):
            try:
                from src.quant.market import multi_timeframe
                exchange=instrument.split(':')[0]
                intraday=store.load_candles(instrument,'5m',exchange)
                if intraday is None or intraday.empty: st.info('No stored five-minute history for this stock. Intraday confirmation is unavailable.')
                else:
                    st.caption(f"Source candles through {pd.Timestamp(intraday.iloc[-1].timestamp).tz_convert(IST)}; incomplete candles are excluded.")
                    st.write(multi_timeframe(intraday,datetime.now(IST)))
            except Exception as exc: st.error(str(exc))


def _replay_tab(data,instrument):
    st.subheader('Market replay')
    st.caption('A separate virtual account. Advance recorded candles one at a time; pending orders fill at the next open. Stop wins when a candle touches both stop and target. Your normal paper journal is preserved.')
    if data.empty or len(data)<26: st.info('Download at least 26 daily candles first.');return
    start=st.date_input('Replay starting session',value=pd.Timestamp(data.iloc[max(24,len(data)-100)].timestamp).date(),key='quant_replay_start')
    if st.button('Start / reset this replay'):
        from src.quant.replay import Replay
        dates=pd.to_datetime(data.timestamp,utc=True).dt.tz_convert(IST).dt.date
        eligible=data.index[dates<=start]
        try:
            cursor=int(eligible[-1]) if len(eligible) else 24
            st.session_state.quant_replay=Replay(data,cursor=max(24,cursor))
            st.session_state.quant_replay_instrument=instrument
        except Exception as exc: st.error(str(exc))
    replay=st.session_state.get('quant_replay')
    if replay is None or st.session_state.get('quant_replay_instrument')!=instrument: return
    snap=replay.snapshot();a,b,c=st.columns(3)
    a.metric('Replay cash',f"₹{snap['cash']:,.2f}");b.metric('Equity before open-exit costs',f"₹{snap['equity_before_open_exit_costs']:,.2f}");c.write(snap['asof'])
    st.line_chart(replay.visible.set_index('timestamp')[['close']].tail(60),height=230)
    if st.button('Next recorded candle'):
        try: replay.step();st.rerun()
        except Exception as exc: st.error(str(exc))
    setup=plan(replay.visible,capital=max(1,replay.cash))
    if replay.position:
        st.write({'open_position':replay.position})
        if st.button('Close replay position at next open'): replay.request_close();st.success('Exit queued. Advance one candle to execute.')
    elif not replay.pending and setup['available']:
        st.write(setup['instruction']);st.caption(setup['cancels'])
        with st.form('replay_order'):
            a,b=st.columns(2)
            low=a.number_input('Replay entry zone low (₹)',min_value=.01,value=float(setup['entry_zone'][0]),key=f'replay_low_{replay.cursor}')
            high=b.number_input('Replay entry zone high (₹)',min_value=.01,value=float(setup['entry_zone'][1]),key=f'replay_high_{replay.cursor}')
            stop=a.number_input('Replay stop (₹)',min_value=.01,value=float(setup['stop']),key=f'replay_stop_{replay.cursor}')
            target=b.number_input('Replay target (₹)',min_value=.01,value=float(setup['target']),key=f'replay_target_{replay.cursor}')
            qty=int(a.number_input('Replay shares',1,value=max(1,setup['quantity']),key=f'replay_qty_{replay.cursor}'))
            if st.form_submit_button('Queue simulated replay order'):
                try: replay.queue(low,high,stop,target,qty);st.success('Order queued for next open; it cancels if the open is outside the zone.')
                except Exception as exc: st.error(str(exc))
    else: st.caption('Pending order: '+str(replay.pending))
    st.subheader('Replay journal')
    st.dataframe(pd.DataFrame(replay.journal),hide_index=True)
    st.download_button('Export replay account',json.dumps(replay.snapshot(),indent=2),'replay_account.json','application/json')


def _scorecards(db,instrument,data,provenance):
    st.subheader('Prediction accountability')
    mode=st.radio('Scorecard source',['live','replay'],horizontal=True)
    rows=db.predictions(mode)
    result=scorecard(rows)
    if result['available']: st.write(result)
    else: st.info(result['reason'])
    st.caption('Creation timestamps come from SQLite. Prediction and outcome rows are append-only. Local database administrators can still replace files; this is not an external tamper-proof service.')
    st.dataframe(pd.DataFrame([dict(id=r['id'][:16],instrument=r['instrument'],created=r['created'],origin=r['origin'],target=r['due'],model=r['model'],resolved=bool(r['outcome'])) for r in rows]),hide_index=True)
    if st.button('Resolve matured forecasts using exact downloaded target closes',disabled=data.empty or not provenance['verified']):
        resolved=0;missing=0
        for row in rows:
            if row['instrument']!=instrument or row['outcome'] or instant(row['due'])>datetime.now(IST): continue
            target=instant(row['due']).astimezone(IST).date()
            dates=pd.to_datetime(data.timestamp,utc=True).dt.tz_convert(IST).dt.date
            matching=data[dates==target]
            if len(matching)!=1: missing+=1;continue
            try: db.resolve(row['id'],row['due'],float(matching.iloc[0].close),provenance['provider']);resolved+=1
            except Exception as exc: st.error(str(exc))
        st.success(f'Resolved {resolved}. Missing exact target candles: {missing}.');st.rerun()
    with st.expander('Controlled research, drift and model comparisons',expanded=True):
        st.caption('Optuna runs a maximum of 10 trials, uses the development partition only, and produces a challenger proposal. Training never promotes a model automatically.')
        trials=st.number_input('Development trials',1,10,5)
        if st.button('Run bounded Optuna research',disabled=data.empty or not provenance['verified'] or len(data)<750):
            try:
                folder=runtime()/'inputs';folder.mkdir(exist_ok=True);p=folder/f"{instrument.replace(':','_')}.parquet";data.to_parquet(p,index=False)
                st.session_state.quant_job=start_job(dict(action='research',instrument=instrument,candles=str(p),trials=int(trials),horizon=5))
                st.info('Research started. Use Refresh job status in Prediction & evidence.')
            except Exception as exc: st.error(str(exc))
        ident=st.session_state.get('quant_job')
        if ident:
            status=job_status(ident)
            if status.get('ok') and 'best_development_brier' in status.get('result',{}): st.write(status['result'])
        matured=[r for r in rows if r['outcome'] and r['payload'].get('estimate_pct') is not None]
        if st.button('Check drift on matured forecast errors'):
            from src.quant.research import drift
            errors=[abs(r['outcome']['return_pct']-r['payload']['estimate_pct']) for r in reversed(matured)]
            st.write(drift(errors))
        models=reports(instrument)
        if len(models)>=2:
            ids=[r['run_id'] for r in models]
            a=st.selectbox('Champion candidate',ids,index=1);b=st.selectbox('Challenger',ids,index=0)
            if st.button('Compare frozen out-of-sample results'):
                try: st.write(compare(next(r for r in models if r['run_id']==a),next(r for r in models if r['run_id']==b)))
                except Exception as exc: st.error(str(exc))
        if st.button('Record a retraining proposal'):
            db.govern('retrain_proposal',instrument,dict(reason='User-requested research',auto_promote=False));st.success('Proposal recorded. No model or live account was changed.')
    with st.expander('Qlib, optional models and RD-Agent'):
        st.caption(f'Isolated worker: {worker_python()} · CPU budget: 2 threads · No broker credentials or paid provider calls')
        if st.button('Evaluate small LSTM challenger',disabled=data.empty or not provenance['verified'] or len(data)<750):
            try:
                folder=runtime()/'inputs';folder.mkdir(exist_ok=True);p=folder/f"{instrument.replace(':','_')}.parquet";data.to_parquet(p,index=False)
                st.session_state.quant_job=start_job(dict(action='lstm',instrument=instrument,candles=str(p),horizon=5,provenance=provenance))
                st.info('LSTM job requested. Check job status for runtime availability and results.')
            except Exception as exc: st.error(str(exc))
        chronos_folder=runtime()/'models/chronos-bolt-tiny'
        if st.button('Run local Chronos research forecast',disabled=data.empty or not provenance['verified'] or not (chronos_folder/'config.json').is_file()):
            try:
                folder=runtime()/'inputs';folder.mkdir(exist_ok=True);p=folder/f"{instrument.replace(':','_')}.parquet";data.to_parquet(p,index=False)
                st.session_state.quant_job=start_job(dict(action='chronos',instrument=instrument,candles=str(p),model_folder=str(chronos_folder),horizon=5,provenance=provenance))
            except Exception as exc: st.error(str(exc))
        st.caption('LSTM is a small local challenger. Chronos needs a pinned local safetensors model and remains research-only until pretraining overlap and probability calibration are checked. Worker failures are shown explicitly.')
        from src.quant.control import optional_reports
        latest={}
        for item in optional_reports(instrument): latest.setdefault(item['model'],item)
        for model,item in latest.items():
            st.write(f'{model} · Research only · NO TRADE')
            st.write({k:item[k] for k in ('created_at','data_asof','estimate_pct','metrics','reason') if k in item})
        if st.button('Export this history for Qlib',disabled=data.empty or not provenance['verified']):
            try:
                from src.quant.adapters import export_qlib
                from uuid import uuid4
                folder=runtime()/'qlib_exports'/uuid4().hex
                result=export_qlib(data,instrument,folder)
                st.session_state.quant_qlib_export=str(folder)
                st.write(result)
            except Exception as exc: st.error(str(exc))
        if st.button('Verify exported features with Microsoft Qlib',disabled=not st.session_state.get('quant_qlib_export')):
            try:
                st.session_state.quant_job=start_job(dict(action='qlib',instrument=instrument,qlib_folder=st.session_state.quant_qlib_export))
                st.info('Qlib readback started in its separate environment. Check job status above.')
            except Exception as exc: st.error(str(exc))
        from src.quant.adapters import rd_agent_task
        from src.quant.core import digest
        task=rd_agent_task(instrument,digest(dict(provenance=provenance,bars=len(data))))
        st.download_button('Export isolated RD-Agent research task',json.dumps(task,indent=2),'rd_agent_task.json','application/json')
        st.caption('RD-Agent execution requires a separately reviewed WSL2/container and LLM configuration. Qlib readback uses a separate environment. FinBERT requires local noncommercial weights. Optional models are shown as available only after a worker succeeds.')
