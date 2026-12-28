"""Browse locally supported NSE derivative specifications."""

from datetime import datetime

import streamlit as st

from src.data.schemas import AssetClass
from src.operations.calendar import IST


def render_fno_page(registry, paper_page=None):
    st.title("F&O")
    st.caption("Local contract specifications · Live contract prices, open interest and implied volatility unavailable")
    today = datetime.now(IST).date()
    kind = st.radio("Contract type", [AssetClass.OPTIONS, AssetClass.FUTURES],
                    format_func=lambda value: value.value.title(), horizontal=True)
    contracts = [
        inst for inst in registry.list_instruments(exchange="NSE", asset_class=kind, is_active=True)
        if inst.expiry_date and inst.expiry_date >= today and inst.lot_size > 0
    ]
    if kind == AssetClass.OPTIONS:
        contracts = [inst for inst in contracts if inst.strike_price and inst.option_type]
    if not contracts:
        st.info("No unexpired local specifications for this contract type. Import an updated instrument master.")
        return
    underlying = st.selectbox("Underlying", sorted({inst.underlying or inst.symbol for inst in contracts}))
    contracts = [inst for inst in contracts if (inst.underlying or inst.symbol) == underlying]
    expiry = st.selectbox("Expiry", sorted({inst.expiry_date for inst in contracts}),
                          format_func=lambda value: value.strftime("%d %b %Y"))
    contracts = [inst for inst in contracts if inst.expiry_date == expiry]
    if kind == AssetClass.OPTIONS:
        right = st.selectbox("CE / PE", sorted({inst.option_type.value for inst in contracts}))
        contracts = [inst for inst in contracts if inst.option_type.value == right]
        strike = st.selectbox("Strike", sorted({inst.strike_price for inst in contracts}))
        contracts = [inst for inst in contracts if inst.strike_price == strike]
    by_id = {inst.instrument_id: inst for inst in contracts}
    instrument_id = st.selectbox("Contract", list(by_id))
    inst = by_id[instrument_id]
    lots = st.number_input(f"Lots ({inst.lot_size} units per lot)", min_value=1, step=1)
    st.write(f"Order quantity {lots * inst.lot_size:,} units · Tick size ₹{inst.tick_size:g}")
    st.info("Bundled specifications include locally generated contracts. Paper fills require a manually entered contract price.")
    if paper_page and st.button("Load contract in Paper Trading"):
        st.session_state.paper_draft = {"symbol": inst.symbol, "instrument_id": instrument_id, "lots": lots}
        st.switch_page(paper_page)
