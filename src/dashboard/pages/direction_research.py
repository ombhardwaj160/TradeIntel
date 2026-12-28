"""Direction and data-reliability evidence inside the existing market workspace."""
from pathlib import Path
import json,sqlite3
import pandas as pd
import streamlit as st
from src.quant.control import runtime

LABELS={'close_1':'Next-session close → close','open_1':'Next-session open → close','close_3':'Three-session direction','close_5':'Five-session direction','close_10':'Ten-session direction','close_20':'Twenty-session direction','market_relative_1':'Relative to Nifty 50','sector_relative_1':'Relative to the declared sector basket','friction_1':'Movement beyond estimated charges'}


def render():
    root=runtime()/'phase6';st.subheader('Direction research and data reliability')
    st.info('Paper research · No direction challenger is qualified yet. Development accuracy and future accuracy are shown separately. Live orders remain disabled.')
    mode=st.segmented_control('Direction evidence',['Forward forecasts','Development results','Data reliability'],default='Forward forecasts',key='phase6_mode')
    if mode=='Data reliability':
        path=root/'reliability/RECOVERY.json'
        if not path.exists():st.info('No verified recovery report is available.');return
        d=json.loads(path.read_text());a,b,c=st.columns(3);a.metric('Previously blocked',d['audited']);b.metric('Safely recovered',d['new_outcomes_appended']);c.metric('Still blocked',d['remaining'])
        st.write('Older additions are accepted only when every original candle survives unchanged and the signal/outcome candles independently match official NSE OHLCV. Changed inputs remain blocked.')
        independent=root/'reliability/INDEPENDENT_DATA_QUALITY.json'
        if independent.exists():
            quality=json.loads(independent.read_text());flagged=[r['instrument'] for r in quality['old_outcome_checks'] if not r['accepted']]
            st.caption(f"Legacy outcome audit: {quality['old_outcomes_independently_ohlcv_matched']} / {quality['old_accepted_outcomes']} match complete NSE OHLCV. All995 origin/outcome prices match. Original labels are retained.")
            if flagged:st.warning('Outcome-day volume discrepancies remain flagged for '+', '.join(flagged)+'. Outcome-day volume is not an input to these frozen exit/charge calculations.')
        repairs=sorted((root/'reliability').glob('DATA_REPAIR_*.json'))
        if repairs:
            repaired=json.loads(repairs[-1].read_text());a,b,c=st.columns(3);a.metric('New preserved data versions',repaired['new_immutable_versions']);b.metric('Current NSE-verified histories',repaired['independently_current_verified']);c.metric('Repair conflicts',repaired['unresolved'])
            st.caption('Official volumes replace discrepant volumes only in new snapshots after all four prices match. Price changes and unverified corporate-action boundaries remain quarantined. Missing official listings are outside this verified count.')
        rows=[dict(Stock=r['instrument'],Cause=r['proof']['reconciliation']['category'],Verified=r['proof']['accepted'],Changed_candles=r['proof']['reconciliation'].get('changed_rows',0)) for r in d['rows']]
        st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch');st.download_button('Download the candle-level audit',path.read_bytes(),'phase6_verified_recovery.json','application/json');return
    marker=root/'LATEST_RESEARCH.json'
    if not marker.exists():st.info('No registered direction experiment has completed.');return
    latest=json.loads(marker.read_text());report=json.loads(Path(latest['report']).read_text())
    if mode=='Development results':
        st.caption('Repeated chronological development periods before2023. The previously observed final and forward periods were excluded from model selection.')
        replay_path=root/'evaluation_replay/RESULTS.json';replay=json.loads(replay_path.read_text()) if replay_path.exists() else None;rows=[]
        for recipe,folds in report['core_results'].items():
            for fold in folds:
                m=fold['metrics'];base=fold['baselines'];dated=next((x['metrics']['decision_date_brier'] for x in replay['results'][recipe] if x['year']==fold['validation_year']),None) if replay else None;rows.append(dict(Recipe=recipe,Year=fold['validation_year'],Accuracy_pct=100*m['accuracy'],Always_UP_pct=100*base['always_up']['accuracy'],Always_DOWN_pct=100*base['always_down']['accuracy'],Balanced_accuracy_pct=100*m['balanced_accuracy'],AUC=m['roc_auc'],Row_Brier=m['brier'],Decision_date_Brier=dated,Historical_frequency_Brier=base['historical_frequency']['brier'],Dates=m['independent_dates']))
        st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')
        if replay:
            st.write('Lowest equal-decision-date development Brier: **'+replay['development_lowest']+'**. No recipe is qualified for trading.')
            st.caption('A fixed replay reproduced all original row-wise scores and corrected the primary date-weighted comparison. Earlier XGBoost shadow forecasts and artifacts are preserved; no automatic model switch occurred.')
        else:st.write('Lowest row-wise development Brier recipe: **'+report['selected_development_recipe']+'**. This does not qualify the model for trading.')
        for control,item in latest.get('controls',{}).items():
            path=Path(item.get('report_path',''))
            if path.is_file():
                control_report=json.loads(path.read_text());st.caption('Price/volume baseline control: advanced feature families remain unpromoted pending replication.')
                st.dataframe(pd.DataFrame([dict(Year=f['validation_year'],Accuracy=f['metrics']['accuracy'],Balanced_accuracy=f['metrics']['balanced_accuracy'],AUC=f['metrics']['roc_auc'],Brier=f['metrics']['brier']) for f in control_report['results']]),hide_index=True,width='stretch')
        target=st.selectbox('Separate target evidence',list(LABELS),format_func=lambda t:LABELS[t],key='phase6_evidence_target')
        if target=='close_1':st.json({k:[f['selective'] for f in v] for k,v in report['core_results'].items()},expanded=False)
        else:st.json(report['target_reports'].get(target,{'status':'Unavailable'}),expanded=False)
        st.caption('Coverage is shown alongside selective accuracy. Abstained errors remain in full-population raw accuracy. No80–90% result is implied by a probability threshold.')
        st.download_button('Download the full registered development results',Path(latest['report']).read_bytes(),'phase6_direction_development.json','application/json');return
    score=root/'FORWARD_SCORECARD.json'
    if score.exists():
        card=json.loads(score.read_text());a,b,c=st.columns(3);a.metric('Recorded research forecasts',card['predictions']);b.metric('Matured outcomes',card['matured']);c.metric('Independent matured dates',card['independent_dates'])
        quality=card.get('latest_quality',{})
        if quality:st.caption(f"Independent NSE OHLCV coverage: {quality['verified_stocks']} / {quality['candidate_stocks']} stocks. {quality['rejected_before_forecasting']} stocks have no valid current forecast. This is data eligibility, separate from model abstention.")
    path=root/'shadow.sqlite3'
    if not path.exists():st.info('No pre-entry direction shadows have been recorded yet.');return
    with sqlite3.connect('file:'+path.as_posix()+'?mode=ro',uri=True) as con:
        con.row_factory=sqlite3.Row;rows=[dict(r) for r in con.execute('SELECT id,model_id,target,instrument,data_asof,entry_due,created_at,body FROM predictions WHERE data_asof=(SELECT max(data_asof) FROM predictions)')]
        exists=con.execute("SELECT 1 FROM sqlite_master WHERE name='prediction_flags'").fetchone();flags={r[0] for r in con.execute('SELECT prediction_id FROM prediction_flags')} if exists else set()
    target=st.selectbox('Forecast target',list(LABELS),format_func=lambda t:LABELS[t],key='phase6_forward_target');models=sorted({r['model_id'] for r in rows if r['target']==target})
    if not models:st.info('This target has no valid current forward snapshot.');return
    model=st.selectbox('Shadow model',models,key='phase6_forward_model');query=st.text_input('Find a stock',key='phase6_stock_filter').strip().upper();table=[]
    for r in rows:
        if r['target']!=target or r['model_id']!=model or query not in r['instrument']:continue
        b=json.loads(r['body']);invalid=r['id'] in flags;table.append({'Stock':r['instrument'],'P(UP)':None if invalid else b['p_up'],'Illustrative target change %':None if invalid else b.get('expected_target_return_pct'),'Decision':'Unavailable sector reference' if invalid else b['decision'],'Data as of IST':str(pd.Timestamp(r['data_asof']).tz_convert('Asia/Kolkata')),'Recorded IST':str(pd.Timestamp(r['created_at']).tz_convert('Asia/Kolkata')),'Entry session IST':str(pd.Timestamp(r['entry_due']).tz_convert('Asia/Kolkata'))})
    st.caption('These are immutable forecasts recorded before entry. UNCERTAIN means the evidence does not support a qualified directional decision. A stock-price direction probability is not a probability of making money after charges.')
    page=st.number_input('Forecast page',min_value=1,max_value=max(1,(len(table)+49)//50),step=1,key=f'phase6_page_{target}_{model}_{query}');st.dataframe(pd.DataFrame(table[(page-1)*50:page*50]),hide_index=True,width='stretch')
    if score.exists():
        with st.expander('Forward accuracy, baselines and coverage'):st.json(card,expanded=False)
