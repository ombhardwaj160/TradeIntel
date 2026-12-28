"""Manual paper fills, open positions, and closed-trade journal."""

from datetime import datetime, timezone
from uuid import uuid4

import pandas as pd
import streamlit as st

from config.settings import DEFAULT_ACCOUNT_CAPITAL
from src.backtesting.execution import ExitReason
from src.data.schemas import AssetClass
from src.operations.calendar import IST
from src.paper_trading.models import PaperPosition
from src.risk.costs import calculate_indian_transaction_costs
from src.risk.limits import PortfolioRiskState, check_portfolio_risk_allowance
from src.risk.models import ProductType, RiskBudgetConfig, TradeDirection


def product_for(position, registry):
    if position.signal_id.startswith("dashboard:"):
        return ProductType(position.signal_id.split(":")[1])
    instrument = registry.get_instrument(position.instrument_id)
    if instrument and instrument.asset_class in (AssetClass.OPTIONS, AssetClass.FUTURES):
        return ProductType(instrument.asset_class.value)
    return ProductType.EQUITY_DELIVERY


def paper_cost(entry, exit_price, quantity, product, direction):
    buy, sell = (entry, exit_price) if direction == TradeDirection.LONG else (exit_price, entry)
    if product in (ProductType.FUTURES, ProductType.OPTIONS):
        # Current paper orders use the dated 2026 schedule. The frozen forward
        # experiment's source/cost fingerprint is intentionally preserved.
        from src.quant.market import charges
        return charges(buy, sell, quantity, 'futures' if product == ProductType.FUTURES else 'options')['total']
    base=calculate_indian_transaction_costs(buy, sell, quantity, product).total_estimated_costs
    return base+(15.93 if product==ProductType.EQUITY_DELIVERY else 0.)


def net_at(position, mark, product):
    charges = paper_cost(position.entry_price, mark, position.quantity, product, position.direction)
    direction = 1 if position.direction == TradeDirection.LONG else -1
    return round((mark - position.entry_price) * position.quantity * direction - charges, 2), charges


def render_portfolio_page(journal, candle_store, registry):
    st.title("Paper Trading")
    st.caption("Manual simulated fills · Charges use the app’s configured cost model")
    st.caption('Delivery simulations include an assumed ₹15.93 DP charge per closed position. Brokerage and actual broker tariffs are unverified; this is a paper cost scenario.')
    positions = journal.get_positions()
    opened = [pos for pos in positions if pos.is_open]
    closed = [pos for pos in positions if not pos.is_open]
    invested = sum(pos.cost_basis for pos in opened)
    realized = sum(pos.realized_pnl for pos in closed)
    capital = DEFAULT_ACCOUNT_CAPITAL + realized
    a, b, c = st.columns(3)
    a.metric("Available virtual cash", f"₹{capital - invested:,.2f}")
    b.metric("Open positions", len(opened))
    c.metric("Realized net P&L", f"₹{realized:+,.2f}")

    if "paper_draft" in st.session_state:
        st.session_state.paper_order = st.session_state.pop("paper_draft")
        st.session_state.paper_form_id = uuid4().hex
    draft = st.session_state.get("paper_order", {})
    if draft.get('quote_asof'):
        stamp=pd.Timestamp(draft['quote_asof']).tz_convert(IST).strftime('%d %b %Y %H:%M IST')
        st.caption(f"Imported price reference {stamp} · {draft.get('source','Sourced snapshot')}. Fill prices below are manual simulations, not live quotes.")
    if draft.get('research_instruction'):
        st.warning(draft['research_instruction'])
        st.caption('Unqualified research practice. This paper fill is not an approved recommendation.')
    key = st.session_state.get("paper_form_id", "manual")
    order_tab, position_tab, journal_tab = st.tabs(["Simulated order", "Positions", "Journal"])
    with order_tab:
        if draft and st.button("Clear loaded order"):
            st.session_state.pop("paper_order", None)
            st.session_state.paper_form_id = uuid4().hex
            st.rerun()
        inst_id = draft.get("instrument_id")
        contract = registry.get_instrument(inst_id) if inst_id else None
        a, b, c = st.columns(3)
        if inst_id:
            if not contract or not contract.is_active or not contract.expiry_date or contract.expiry_date < datetime.now(IST).date():
                a.error("The loaded contract is unavailable or expired.")
                return
            symbol = contract.symbol
            product = ProductType(contract.asset_class.value)
            a.write(inst_id)
            qty = int(b.number_input(f"Lots ({contract.lot_size} units each)", 1,
                                     value=draft.get("lots", 1), key=f"{key}_lots")) * contract.lot_size
            if product == ProductType.FUTURES:
                a.caption("Fully collateralized simulation. Broker margin data is unavailable.")
        else:
            symbol = a.text_input("NSE equity symbol", draft.get("symbol", "INFY"), key=f"{key}_sym").strip().upper()
            inst_id = f"NSE:{symbol}"
            product = a.selectbox("Product", [ProductType.EQUITY_DELIVERY, ProductType.EQUITY_INTRADAY],
                                  format_func=lambda value: value.value.replace("_", " ").title(), key=f"{key}_product")
            qty = int(b.number_input("Shares", 1, value=int(draft.get('quantity',1)), key=f"{key}_qty"))

        side = (TradeDirection.LONG if draft.get("trigger") or product == ProductType.EQUITY_DELIVERY
                else a.selectbox("Side", [TradeDirection.LONG, TradeDirection.SHORT],
                                 format_func=lambda value: value.value, key=f"{key}_side"))
        entry = b.number_input("Simulated entry fill (₹)", min_value=0.01, value=draft.get("entry"),
                               step=0.05, format="%.2f", key=f"{key}_entry")
        stop = c.number_input("Stop-loss (₹)", min_value=0.01, value=draft.get("stop"),
                              step=0.05, format="%.2f", key=f"{key}_stop")
        target = c.number_input("Target (₹)", min_value=0.01, value=draft.get("target"),
                                step=0.05, format="%.2f", key=f"{key}_target")

        trigger_ok = st.checkbox('Confirm a manual practice fill for this unqualified research plan',key=f'{key}_research_confirm') if draft.get('research') else True
        if draft.get("trigger"):
            trigger = draft["trigger"]
            st.info(f"{symbol} · Daily candle {draft['timestamp']} IST. "
                    f"Wait for a daily close above ₹{trigger:,.2f}, within the entry zone.")
            trigger_ok = st.checkbox("Simulate a confirmed daily close within the entry zone", key=f"{key}_confirm")
            trigger_ok = trigger_ok and entry is not None and trigger < entry <= draft["entry"]
        values_ready = all(value is not None for value in (entry, stop, target))
        levels_ok = values_ready and (
            stop < entry < target if side == TradeDirection.LONG else target < entry < stop
        )
        equity = registry.get_instrument(inst_id)
        symbol_ok = bool(contract or (equity and equity.is_active and equity.asset_class == AssetClass.EQUITY)
                         or (draft.get("trigger") and symbol == draft.get("symbol")))
        allowed = False
        if values_ready and not levels_ok:
            st.warning("Enter a stop and target on opposite sides of the fill, in the correct order for the trade side.")
        if levels_ok:
            risk = abs(entry - stop) * qty + paper_cost(entry, stop, qty, product, side)
            value = entry * qty
            costs = paper_cost(entry, target, qty, product, side)
            st.caption(f"{qty:,} units · Exposure ₹{value:,.2f} · Risk incl. charges ₹{risk:,.2f} · "
                       f"Estimated charges at target ₹{costs:,.2f}")
            today = datetime.now(IST).date()
            daily_pnl = sum(pos.realized_pnl for pos in closed if pos.exit_timestamp
                            and pd.to_datetime(pos.exit_timestamp, utc=True).tz_convert(IST).date() == today)
            state = PortfolioRiskState(
                current_capital=max(1, capital), starting_day_capital=max(1, capital - daily_pnl),
                total_open_position_value=invested, open_positions_count=len(opened),
                total_planned_risk_inr=sum(abs(pos.entry_price - pos.stop_loss) * pos.quantity for pos in opened),
                realized_daily_pnl=daily_pnl,
            )
            config = RiskBudgetConfig(account_equity=max(1, capital))
            allowed, reasons = check_portfolio_risk_allowance(state, config, risk, value)
            if risk > config.risk_pct_per_trade / 100 * capital:
                allowed = False
                reasons.append("Reduce the quantity or use a setup within the per-trade risk budget.")
            for reason in reasons:
                st.warning(reason)

        if st.button("Place simulated order", disabled=not (symbol_ok and trigger_ok and levels_ok and allowed)):
            position_id = f"pos_{uuid4().hex}"
            source = "scanner" if draft.get("trigger") else "manual"
            journal.record_position(PaperPosition(
                position_id=position_id, signal_id=f"dashboard:{product.value}:{source}",
                instrument_id=inst_id, symbol=symbol, direction=side, quantity=qty,
                entry_price=entry, entry_timestamp=datetime.now(timezone.utc).isoformat(),
                stop_loss=stop, target=target, current_price=entry, cost_basis=entry * qty,
                total_costs_paid=0.0,
            ))
            st.session_state.pop("paper_order", None)
            st.session_state.paper_form_id = uuid4().hex
            st.session_state.paper_notice = f"Simulated fill recorded for {symbol}. View it in Positions."
            st.rerun()
        if notice := st.session_state.pop("paper_notice", None):
            st.success(notice)

    with position_tab:
        if not opened:
            st.info("No open paper positions.")
        for pos in opened:
            st.subheader(f"{pos.instrument_id} · {pos.direction.value} · {pos.quantity:,} units")
            product = product_for(pos, registry)
            st.caption(f"Entry ₹{pos.entry_price:,.2f} · Stop ₹{pos.stop_loss:,.2f} · "
                       f"Target {f'₹{pos.target:,.2f}' if pos.target is not None else 'Unavailable'}")
            try:
                candles = candle_store.load_candles(pos.instrument_id, "1d", "NSE")
            except (ValueError, OSError):
                candles = pd.DataFrame()
            if not candles.empty:
                last = candles.iloc[-1]
                mark_pnl, _ = net_at(pos, float(last["close"]), product)
                st.caption(f"Net P&L at cached mark {mark_pnl:+,.2f} INR")
                st.caption(f"Cached daily mark ₹{last['close']:,.2f} · {last['timestamp']:%d %b %Y %H:%M} IST")
                from src.quant.market import daily_freshness
                if not daily_freshness(last['timestamp'],datetime.now(IST))['fresh']:st.warning('This cached mark is stale. Its P&L is not a current market valuation.')
            else:
                st.caption("Market mark unavailable. Enter a simulated exit fill.")
            exit_price = st.number_input("Simulated exit fill (₹)", min_value=0.01, value=None,
                                         step=0.05, format="%.2f", key=f"exit_{pos.position_id}")
            if exit_price is not None:
                net, charges = net_at(pos, exit_price, product)
                st.caption(f"Net P&L ₹{net:+,.2f} · Modeled charges ₹{charges:,.2f}")
            if st.button("Close position", key=f"close_{pos.position_id}", disabled=exit_price is None):
                closed_position = pos.model_copy(update={
                    "exit_price": exit_price, "current_price": exit_price, "realized_pnl": net,
                    "exit_timestamp": datetime.now(timezone.utc).isoformat(), "unrealized_pnl": 0.0,
                    "total_costs_paid": charges, "is_open": False, "exit_reason": ExitReason.MANUAL,
                })
                journal.close_dashboard_position(closed_position)
                st.rerun()

    with journal_tab:
        if not closed:
            st.info("No closed paper trades.")
        else:
            st.dataframe(pd.DataFrame([
                {"Instrument": pos.instrument_id, "Side": pos.direction.value, "Quantity": pos.quantity,
                 "Entry (₹)": pos.entry_price, "Exit (₹)": pos.exit_price,
                 "Charges (₹)": pos.total_costs_paid, "Net P&L (₹)": pos.realized_pnl,
                 "Closed": pos.exit_timestamp, "Reason": pos.exit_reason.value if pos.exit_reason else ""}
                for pos in closed
            ]), hide_index=True)
