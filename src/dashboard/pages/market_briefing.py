"""Read-only market brief and evidence explorer inside TradeIntel's Intelligence page."""
from contextlib import closing
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

import pandas as pd
import streamlit as st

from src.quant.control import runtime
from src.intelligence.p7_daily import read_observation


def pct(value):
    return 'Unavailable' if value is None else f'{value:.1%}'


def ist(value):
    return pd.Timestamp(value).tz_convert('Asia/Kolkata').strftime('%d %b %Y, %H:%M IST')


@st.cache_data(ttl=120,max_entries=6,show_spinner=False)
def _load(root,session,report,checksum):
    folder=(Path(root)/'phase7').resolve()
    target=(folder/report).resolve()
    if not target.is_relative_to(folder/'reports') or target.stat().st_size>1_000_000:
        raise ValueError('Invalid briefing reference')
    raw=target.read_bytes()
    if sha256(raw).hexdigest()!=checksum:
        raise ValueError('Daily report failed its checksum check')
    result=json.loads(raw)
    if result['session']!=session:
        raise ValueError('Daily report date mismatch')
    contents={k:read_observation(root,ref) for k,ref in result['observations'].items()}
    return result,contents


def table(records, columns):
    if not records:
        st.info('No matching observations.')
        return
    df=pd.DataFrame(records)
    st.dataframe(df.reindex(columns=list(columns)).rename(columns=columns),hide_index=True,width='stretch')


def market(info):
    m=info['market']
    a,b,c,d=st.columns(4)
    a.metric('Market regime',m['regime'].replace('_',' ').title())
    b.metric('Advanced',f"{m['advance']:,}")
    c.metric('Declined',f"{m['decline']:,}")
    d.metric('Unchanged',f"{m['unchanged']:,}")
    st.caption(f"{m['return_coverage']:,} stocks have a comparable previous close. The regime combines market trend, participation and volatility.")
    a,b,c=st.columns(3)
    a.metric('Above 20-session average',pct(m.get('above_ma20_share')),help=f"{m.get('above_ma20_coverage',0)} stocks with sufficient history")
    b.metric('Nifty 50 change',pct(m['indices'].get('NSE:NIFTY50',{}).get('return_1d')))
    c.metric('India VIX',str(m['stress'].get('india_vix') or 'Unavailable'))
    st.subheader('Sector strength')
    rows=[dict(sector=k,n=v['count'],ret=pct(v.get('equal_weight_return_1d')),
               rel=pct(v.get('relative_to_nifty_20d'))) for k,v in sorted(info['sectors'].items(),
               key=lambda pair:pair[1].get('relative_to_nifty_20d') if pair[1].get('relative_to_nifty_20d') is not None else -100,reverse=True)]
    table(rows,dict(sector='Sector',n='Stocks',ret='Session change',rel='20-session excess vs Nifty'))
    with st.expander('Global indicators and when they were available'):
        table([dict(indicator=k,change=pct(v.get('return_1d')),**v) for k,v in info['global'].items()],
              dict(indicator='Indicator',status='Data status',value='Last value',change='Daily change',available_at='Available at (UTC)',source='Source'))
    with st.expander('Benchmark verification and regime diagnostics'):
        window=m.get('official_benchmark_window',{})
        st.write(f"Official Nifty history · {window.get('verified',0)} / {window.get('expected',21)} sessions verified")
        st.json(dict(official_window=window,experimental_hmm=m.get('frozen_hmm',{})),expanded=False)


def events(info,run):
    st.subheader('News and exchange announcements')
    rows=info['events']
    a,b=st.columns(2)
    query=a.text_input('Find a company, ticker or headline',key='p7_event_search').strip().casefold()
    label=b.selectbox('Event type',['All']+sorted({tag for r in rows for tag in r['categories']}))
    filtered=[r for r in rows if query in ' '.join(str(r.get(k) or '') for k in ('instrument','headline','company_name')).casefold() and (label=='All' or label in r['categories'])]
    st.caption(f'{len(filtered):,} matching observations. Publication and first observation can occur at different times.')
    page=st.number_input('Event page',1,max(1,(len(filtered)+29)//30),key=f'p7_event_page_{query}_{label}')
    table([dict(r,published=ist(r['publication_at']),observed=ist(r['observed_at']),tags=', '.join(r['categories'])) for r in filtered[(page-1)*30:page*30]],
          dict(instrument='Stock',tags='Type',headline='Announcement',published='Published',observed='First observed',source_credibility='Source type',source='Source',uncertainty='Impact uncertainty'))
    cohort=run.get('event_study',{})
    st.write(f"Prospective event study · {cohort.get('total_registered',0):,} registered events · {cohort.get('total_resolved',0):,} observed reactions · {cohort.get('independent_reaction_dates',0)} independent reaction dates.")
    st.caption('Impact direction and earnings surprise remain unavailable without verified evidence. Reactions use the next session’s open and close.')


def institutions(info):
    rows=info['institutional']
    st.subheader('Institutional activity')
    days=sorted({r['session'] for r in rows}, reverse=True)
    chosen=st.selectbox('Disclosure session',days,index=0) if days else None
    selected=[r for r in rows if r['session']==chosen]
    totals=next((r for r in selected if r['kind']=='fii_dii'),{})
    a,b=st.columns(2)
    for col,key,name in [(a,'fii_fpi_net_crore','FII/FPI net'),(b,'dii_net_crore','DII net')]:
        v=totals.get(key)
        col.metric(name,'Unavailable' if v is None else f'₹{v:,.2f} cr')
    st.caption('These provisional totals cover the market. The exchange separately discloses participants in bulk and block transactions.')
    query=st.text_input('Filter disclosed trades by stock').strip().upper()
    deals=[r for r in selected if r['kind'] in ('bulk','block') and query in r['instrument']]
    st.caption(f'{len(deals):,} matching trades.')
    page=st.number_input('Trade page',1,max(1,(len(deals)+49)//50),key=f'p7_deal_page_{chosen}_{query}')
    table(deals[(page-1)*50:page*50],dict(instrument='Stock',kind='Disclosure',participant='Participant',side='Side',quantity='Shares',price='Price ₹',source='Exchange source'))
    with st.expander('Delivery and unusual volume'):
        stock=st.selectbox('Stock for delivery data',sorted(info['stocks']),index=None)
        if stock:
            row=info['stocks'][stock]
            st.write(dict(delivery_percent=row.get('delivery_pct'),delivery_shares=row.get('delivery_quantity'),relative_volume_vs_prior_20=row.get('relative_volume_20')))
            st.caption('Relative volume measures activity. The identity of a buyer requires a transaction disclosure.')


def forecasts(root,info):
    st.subheader('What did the models predict?')
    db=Path(root)/'phase6/shadow.sqlite3'
    if not db.is_file():
        st.info('The direction ledger is unavailable.')
        return
    with closing(sqlite3.connect(db.as_uri()+'?mode=ro',uri=True)) as c:
        c.row_factory=sqlite3.Row
        symbols=[r[0] for r in c.execute("SELECT DISTINCT instrument FROM predictions WHERE substr(data_asof,1,10)=? AND target='close_1' ORDER BY instrument",(info['session'],))]
        if not symbols:
            st.info('No one-session forecast was recorded for this origin.')
            return
        stock=st.selectbox('Stock to inspect',symbols,key='p7_prediction_stock')
        rows=c.execute("SELECT * FROM predictions WHERE instrument=? AND substr(data_asof,1,10)=? AND target='close_1' ORDER BY model_id",(stock,info['session'])).fetchall()
    out=[]
    for row in rows:
        if sha256(row['body'].encode()).hexdigest()!=row['sha256']:
            raise ValueError('A forecast record failed integrity verification')
        b=json.loads(row['body'])
        out.append(dict(model=row['model_id'],direction='Up' if b['p_up']>=.5 else 'Flat or down',p=pct(b['p_up']),
                        move='Unavailable' if b.get('expected_target_return_pct') is None else f"{b['expected_target_return_pct']:+.2f}%",
                        decision=b.get('decision'),origin=ist(row['data_asof']),recorded=ist(row['created_at']),entry=ist(row['entry_due'])))
    table(out,dict(model='Frozen model',direction='Raw direction',p='Probability of rise',move='Estimated close change',decision='Qualified decision',origin='Last input close',recorded='Forecast recorded',entry='Next session'))
    if all(r['decision']=='UNCERTAIN' for r in out):
        st.info('No qualified trade. These estimates concern the next close. Their forward results do not support an entry, stop or target.')
    actual=info['stocks'].get(stock,{})
    if actual:
        st.write(f"Observed context · stock {pct(actual.get('return_1d'))} · excess over Nifty {pct(actual.get('relative_to_nifty_1d'))} · excess over sector peers {pct(actual.get('relative_to_sector_1d'))}.")
        st.caption(f"Price quality · {actual.get('source_quality','unavailable')}. These observations are context, not calibrated contributions to the forecast.")
        from src.intelligence.p7_hierarchy import stock_view
        with st.expander('Market, sector, stock and event evidence'):
            st.json(stock_view(info,stock),expanded=False)


def research(run,learning):
    m=run.get('memory',{});elig=run.get('research_eligibility',{})
    a,b,c=st.columns(3)
    a.metric('Matured records inspected',f"{m.get('matured_in_scope',0):,}")
    b.metric('Eligible training origins',f"{elig.get('independent_origins',0)} / {elig.get('required_origins',120)}")
    c.metric('Direction fits remaining',str(elig.get('phase6_remaining_fits','Unavailable')))
    st.caption(elig.get('reason') or 'See registered eligibility.')
    st.subheader('Frozen scorecards')
    table(run.get('performance',[]),dict(model='Model',target='Outcome being scored',evaluated_dates='Matured dates',latest_window_accuracy='Latest accuracy',always_positive_accuracy='Always positive',brier='Brier loss',ranking_spearman='Rank correlation'))
    alerts=learning.get('monitoring',{}).get('alerts',[])
    if alerts:
        st.write('Drift alerts');st.dataframe(pd.DataFrame(alerts),hide_index=True)
    else:
        st.info('No drift alert meets the monitoring window requirements.')
    with st.expander('Queued feature-ablation studies'):
        table(run.get('ablation_proposals',[]),dict(family='Feature family',target='Evaluation target',status='Research status',eligibility='Eligibility'))
    with st.expander('Evidence limits, paired comparisons and source status'):
        st.json(dict(maturity=learning.get('sources'),paired=learning.get('monitoring',{}).get('paired_close_1'),
                     eligibility=elig,source_health=run.get('source_health'),errors=run.get('stage_errors')),expanded=False)


def render(root=None):
    root=Path(root or runtime())
    marker=root/'phase7/latest.json'
    st.subheader('Market briefing')
    if not marker.is_file():
        st.info('The first market briefing will appear after a completed research run.')
        return
    try:
        ptr=json.loads(marker.read_text(encoding='utf-8'))
        run,data=_load(str(root),ptr['session'],ptr['report'],ptr['sha256'])
        st.caption(f"Session {run['session']} · Observed {ist(run['observed_at'])} · End-of-day research")
        if pd.Timestamp.now(tz='Asia/Kolkata').date()>pd.Timestamp(run['session']).date():
            st.caption('Historical session. Check the session date before interpreting a figure as current.')
        if run['stage_errors']:st.warning('Some observations are unavailable. Open Research for source details.')
        view=st.radio('View',['Market','News and events','Institutions','Stock predictions','Research'],horizontal=True,key='p7_view')
        if view=='Research':research(run,data.get('learning',{}))
        elif 'information' not in data:st.warning('Market sources were unavailable for this report.')
        elif view=='Market':market(data['information'])
        elif view=='News and events':events(data['information'],run)
        elif view=='Institutions':institutions(data['information'])
        else:forecasts(root,data['information'])
    except (KeyError,TypeError,ValueError,OSError,sqlite3.Error) as exc:
        st.error(f'Briefing unavailable. {exc}')
