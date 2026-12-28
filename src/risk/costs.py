"""Transaction cost models for Indian equities and derivatives (NSE/BSE).

Covers:
- Brokerage (discount broker flat ₹20 or 0.03% whichever is lower)
- STT (Securities Transaction Tax)
- Exchange turnover fees
- GST (18% on Brokerage + Exchange fees)
- SEBI turnover charges
- Stamp duty (on buy side)
- Slippage allowance
"""

from src.risk.models import CostBreakdown, ProductType, TradeDirection


def calculate_indian_transaction_costs(
    entry_price: float,
    exit_price: float,
    quantity: int,
    product_type: ProductType = ProductType.EQUITY_INTRADAY,
    slippage_pct: float = 0.05,
    custom_brokerage_flat: float = 20.0,
) -> CostBreakdown:
    """Calculate comprehensive round-trip transaction costs for Indian market instruments.
    
    Parameters
    ----------
    entry_price : float
        Planned execution price at entry (>0)
    exit_price : float
        Planned exit price (>0)
    quantity : int
        Number of units / shares (>0)
    product_type : ProductType
        Product segment: EQUITY_DELIVERY, EQUITY_INTRADAY, FUTURES, OPTIONS
    slippage_pct : float
        Estimated slippage percentage per side (e.g. 0.05 = 0.05%)
    custom_brokerage_flat : float
        Discount broker cap per executed order (e.g. ₹20)
    """
    if entry_price <= 0 or exit_price <= 0 or quantity <= 0:
        return CostBreakdown()

    buy_val = entry_price * quantity
    sell_val = exit_price * quantity
    turnover = buy_val + sell_val

    # 1. Brokerage (e.g. Zerodha/Groww structure: ₹20 or 0.03% whichever is lower per order)
    if product_type == ProductType.EQUITY_DELIVERY:
        # Zero brokerage on delivery for discount brokers
        brokerage = 0.0
    else:
        # Intraday / F&O: min(20, 0.03% * order_val) per order
        b_entry = min(custom_brokerage_flat, 0.0003 * buy_val)
        b_exit = min(custom_brokerage_flat, 0.0003 * sell_val)
        brokerage = round(b_entry + b_exit, 2)

    # 2. STT / CTT
    # Delivery: 0.1% on buy and sell
    # Intraday: 0.025% on sell side only
    # Futures: 0.02% on sell side (revised budget 2024)
    # Options: 0.1% on sell side premium (or 0.0625% on turnover)
    if product_type == ProductType.EQUITY_DELIVERY:
        stt = 0.001 * buy_val + 0.001 * sell_val
    elif product_type == ProductType.EQUITY_INTRADAY:
        stt = 0.00025 * sell_val
    elif product_type == ProductType.FUTURES:
        stt = 0.0002 * sell_val
    elif product_type == ProductType.OPTIONS:
        stt = 0.001 * sell_val
    else:
        stt = 0.00025 * sell_val
    stt = round(stt, 2)

    # 3. Exchange Turnover Charges (NSE: ~0.00297% for cash, 0.00173% for fut, 0.03503% for opt)
    if product_type in (ProductType.EQUITY_DELIVERY, ProductType.EQUITY_INTRADAY):
        exch_rate = 0.0000297
    elif product_type == ProductType.FUTURES:
        exch_rate = 0.0000173
    else:
        exch_rate = 0.0003503
    exch_charges = round(turnover * exch_rate, 2)

    # 4. GST: 18% on (Brokerage + Exchange turnover charges + SEBI charges)
    sebi_rate = 0.000001  # ₹10 per crore (0.0001%)
    sebi_charges = round(turnover * sebi_rate, 2)
    gst = round(0.18 * (brokerage + exch_charges + sebi_charges), 2)

    # 5. Stamp Duty (State stamp duty levied on BUY side only):
    # Delivery: 0.015% (₹1500 per crore)
    # Intraday: 0.003% (₹300 per crore)
    # Futures: 0.002% (₹200 per crore)
    # Options: 0.003% (₹300 per crore)
    if product_type == ProductType.EQUITY_DELIVERY:
        stamp_rate = 0.00015
    elif product_type == ProductType.EQUITY_INTRADAY:
        stamp_rate = 0.00003
    elif product_type == ProductType.FUTURES:
        stamp_rate = 0.00002
    else:
        stamp_rate = 0.00003
    stamp_duty = round(buy_val * stamp_rate, 2)

    # 6. Slippage allowance (e.g. 0.05% of turnover)
    slippage = round(turnover * (slippage_pct / 100.0), 2)

    total_costs = round(
        brokerage + stt + exch_charges + gst + sebi_charges + stamp_duty + slippage,
        2
    )

    return CostBreakdown(
        brokerage=brokerage,
        stt_ctt=stt,
        exchange_turnover_charges=exch_charges,
        gst=gst,
        sebi_charges=sebi_charges,
        stamp_duty=stamp_duty,
        estimated_slippage=slippage,
        total_estimated_costs=total_costs,
    )
