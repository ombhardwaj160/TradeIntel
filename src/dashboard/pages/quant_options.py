"""Actual snapshot imports and clearly labelled option scenario calculations."""
from datetime import datetime
from io import StringIO
import json
import math
import pandas as pd
import streamlit as st
from src.operations.calendar import IST
from src.quant.core import instant
from src.quant.market import bs,implied_vol,option_chain,payoff,charges


def parse_chain(text):
    frame=pd.read_csv(StringIO(text))
    columns={'expiry','strike','right','lot_size','premium','oi','underlying_price','asof','source'}
    if not columns.issubset(frame): raise ValueError('Required chain columns: '+', '.join(sorted(columns)))
    records=[]
    for r in frame.to_dict('records'):
        for key in ('strike','premium','oi','underlying_price','lot_size'):
            if not math.isfinite(float(r[key])) or float(r[key])<0: raise ValueError('Invalid numeric option value')
        if not r['source'] or instant(r['asof'])>datetime.now(IST): raise ValueError('Source and past timezone-aware snapshot time required')
        if r['lot_size']<1 or int(r['lot_size'])!=r['lot_size'] or r['strike']<=0 or r['underlying_price']<=0: raise ValueError('Positive contract values and whole lot size required')
        expiry=datetime.fromisoformat(str(r['expiry'])[:10]).replace(hour=15,minute=30,tzinfo=IST)
        if expiry<=instant(r['asof']): raise ValueError('Contract expired at snapshot time')
        r['expiry']=expiry.isoformat();r['lot_size']=int(r['lot_size']);records.append(r)
    if not records: raise ValueError('Empty option chain')
    times={instant(r['asof']) for r in records}
    if len(times)!=1 or len({r['underlying_price'] for r in records})!=1: raise ValueError('Use one consistent underlying/snapshot; do not mix timestamps')
    option_chain(records)
    return records


def render_quant_options(db,instrument,registry=None,paper_page=None):
    st.subheader('Options analysis')
    st.caption('Import a supported instrument/chain snapshot with actual premiums, OI and lot sizes. The bundled generated specifications are not treated as live market data.')
    with st.expander('Import option chain',expanded=True):
        st.caption('CSV: expiry, strike, right (CE/PE), lot_size, premium, oi, underlying_price, asof (timezone-aware), source. Add tick_size from the instrument master to enable paper handoff. One underlying and one observation time per file.')
        file=st.file_uploader('Sourced options CSV',type=['csv'],key='quant_chain')
        if st.button('Load options snapshot',disabled=file is None):
            try:
                rows=parse_chain(file.getvalue().decode('utf-8-sig'))
                st.session_state.quant_chain=rows;st.session_state.quant_chain_instrument=instrument
                st.success(f'Loaded {len(rows)} observed contracts.')
            except Exception as exc: st.error(str(exc))
    rows=st.session_state.get('quant_chain',[]) if st.session_state.get('quant_chain_instrument')==instrument else []
    if rows:
        expiry=st.selectbox('Chain expiry',sorted({r['expiry'] for r in rows}))
        subset=[r for r in rows if r['expiry']==expiry]
        chain=option_chain(subset)
        a,b,c=st.columns(3);a.metric('Call OI',f"{chain['call_oi']:,.0f}");b.metric('Put OI',f"{chain['put_oi']:,.0f}");c.metric('PCR',f"{chain['pcr']:.2f}" if chain['pcr'] is not None else 'Unavailable')
        st.caption(f"Observed {subset[0]['asof']} · {subset[0]['source']} · OI units as supplied by source")
        age=(datetime.now(IST)-instant(subset[0]['asof'])).total_seconds()/60
        if age>5: st.warning(f'Snapshot is {age:,.0f} minutes old. It is not a live options chain.')
        st.dataframe(pd.DataFrame(subset),hide_index=True)
        right=st.selectbox('CE / PE',sorted({r['right'] for r in subset}),key='chain_right')
        strikes=sorted({r['strike'] for r in subset if r['right']==right})
        strike=st.selectbox('Chain strike',strikes)
        chosen=next(r for r in subset if r['strike']==strike and r['right']==right)
        spot=float(chosen['underlying_price']);premium=float(chosen['premium']);asof=instant(chosen['asof'])
        years=(instant(chosen['expiry'])-asof).total_seconds()/(365*86400)
        rate=st.number_input('Assumed annual risk-free rate (%)',0.,20.,6.5,key='chain_rate')/100
        iv=implied_vol(premium,spot,strike,years,rate,right)
        if iv is None: st.error('No implied volatility solution within 0.01%–500%; check snapshot values and no-arbitrage bounds.')
        else:
            st.write({'implied_vol_pct':iv*100,**bs(spot,strike,years,rate,iv,right)})
        lots=int(st.number_input(f"Lots ({chosen['lot_size']} units per lot)",1,value=1,key='chain_lots'))
        tick=float(chosen.get('tick_size',0.))
        can_handoff=bool(registry is not None and paper_page is not None and math.isfinite(tick) and tick>0 and instant(chosen['expiry'])>datetime.now(IST))
        if st.button('Load selected option in Paper Trading',disabled=not can_handoff):
            from src.data.schemas import InstrumentMetadata
            exchange,underlying=instrument.split(':',1)
            if exchange!='NSE': st.error('BSE derivative fees are not configured for paper handoff.')
            else:
                metadata=InstrumentMetadata(symbol=underlying,name=f'{underlying} {expiry[:10]} {strike} {right}',exchange='NSE',asset_class='OPTIONS',
                                            underlying=underlying,expiry_date=instant(chosen['expiry']).astimezone(IST).date(),strike_price=float(strike),option_type=right,
                                            lot_size=int(chosen['lot_size']),tick_size=tick,is_fno=True)
                registry.register_instrument(metadata)
                st.session_state.paper_draft=dict(instrument_id=metadata.instrument_id,symbol=underlying,lots=lots,entry=premium,source=chosen['source'],quote_asof=chosen['asof'])
                st.switch_page(paper_page)
        if not can_handoff: st.caption('Paper handoff needs an unexpired, sourced contract with tick_size. Enter your own premium stop and target in the simulated order form.')
        spots=pd.Series([spot*(.7+i*.006) for i in range(101)],name='Spot at expiry (₹)')
        values=payoff([dict(right=right,side='BUY',strike=strike,premium=premium,lots=lots,lot_size=chosen['lot_size'])],spots)
        st.line_chart(pd.DataFrame({'Gross expiry payoff (₹)':values},index=spots))
        st.caption(f"Long option max premium loss ₹{premium*lots*chosen['lot_size']:,.2f} before charges. Expiry payoff excludes assignment/exercise STT and physical settlement obligations. Close-before-expiry paper scenarios only.")
        hypothetical_exit=st.number_input('Hypothetical close-before-expiry premium (₹)',min_value=.01,value=max(.01,premium),key='chain_exit')
        cost=charges(premium,hypothetical_exit,lots*chosen['lot_size'],'options')
        st.write({'estimated_round_trip_charges':cost['total'],'net_scenario_pnl':(hypothetical_exit-premium)*lots*chosen['lot_size']-cost['total']})
    else: st.info('Option-chain data unavailable. No IV, OI, PCR or institutional option positioning is invented.')
    with st.expander('Educational Greeks calculator (manual assumptions)'):
        a,b,c=st.columns(3)
        spot=a.number_input('Assumed spot (₹)',.01,value=100.,key='manual_spot')
        strike=b.number_input('Assumed strike (₹)',.01,value=100.,key='manual_strike')
        days=c.number_input('Calendar days to expiry',1,3650,30)
        iv=a.number_input('Assumed IV (%)',.01,500.,20.)/100
        rate=b.number_input('Assumed rate (%)',0.,20.,6.5,key='manual_rate')/100
        right=c.selectbox('Option right',['CE','PE'],key='manual_right')
        st.write(bs(spot,strike,days/365,rate,iv,right))
