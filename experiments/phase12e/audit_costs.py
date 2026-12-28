"""
Forensic Cost Audit Script for Phase 12E.
Audits individual trade-level Indian regulatory transaction costs, brokerage structures,
statutory taxes, slippage assumptions, and compares independent reference models
against the existing src/risk/costs.py calculator.
"""

import os
import sys
import pandas as pd
import numpy as np

# Ensure project root is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.risk.costs import calculate_indian_transaction_costs
from src.risk.models import ProductType, CostBreakdown


def independent_cost_calc(
    entry_price: float,
    exit_price: float,
    quantity: int,
    product_type: ProductType,
    slippage_pct: float = 0.05,
    include_dp: bool = True,
):
    buy_val = entry_price * quantity
    sell_val = exit_price * quantity
    turnover = buy_val + sell_val

    # 1. Brokerage: Discount broker model (Zerodha/Groww)
    # Delivery: Zero brokerage.
    # Intraday: min(Rs 20, 0.03% * order_value) per executed order
    if product_type == ProductType.EQUITY_DELIVERY:
        b_entry = 0.0
        b_exit = 0.0
    else:
        b_entry = min(20.0, 0.0003 * buy_val)
        b_exit = min(20.0, 0.0003 * sell_val)
    brokerage = round(b_entry + b_exit, 2)

    # 2. STT (Securities Transaction Tax)
    # Delivery: 0.1% on buy and 0.1% on sell (total 0.2% on turnover)
    # Intraday: 0.025% on sell side only
    if product_type == ProductType.EQUITY_DELIVERY:
        stt = round((0.001 * buy_val) + (0.001 * sell_val), 2)
    elif product_type == ProductType.EQUITY_INTRADAY:
        stt = round(0.00025 * sell_val, 2)
    elif product_type == ProductType.FUTURES:
        stt = round(0.0002 * sell_val, 2)
    elif product_type == ProductType.OPTIONS:
        stt = round(0.001 * sell_val, 2)
    else:
        stt = round(0.00025 * sell_val, 2)

    # 3. Exchange Turnover Charges (NSE Cash: 0.00297% effective Oct 2024 uniform circular)
    if product_type in (ProductType.EQUITY_DELIVERY, ProductType.EQUITY_INTRADAY):
        exch_rate = 0.0000297
    elif product_type == ProductType.FUTURES:
        exch_rate = 0.0000173
    else:
        exch_rate = 0.0003503
    exch_charges = round(turnover * exch_rate, 2)

    # 4. SEBI Turnover Charges: Rs 10 per crore = 0.0001% of turnover
    sebi_rate = 0.000001
    sebi_charges = round(turnover * sebi_rate, 2)

    # 5. GST: 18% on (Brokerage + Exchange turnover charges + SEBI charges)
    gst = round(0.18 * (brokerage + exch_charges + sebi_charges), 2)

    # 6. Stamp Duty (Indian Stamp Act, levied on BUY side only):
    # Delivery: 0.015% (Rs 1500/crore)
    # Intraday: 0.003% (Rs 300/crore)
    # Futures: 0.002% (Rs 200/crore)
    # Options: 0.003% (Rs 300/crore)
    if product_type == ProductType.EQUITY_DELIVERY:
        stamp_rate = 0.00015
    elif product_type == ProductType.EQUITY_INTRADAY:
        stamp_rate = 0.00003
    elif product_type == ProductType.FUTURES:
        stamp_rate = 0.00002
    else:
        stamp_rate = 0.00003
    stamp_duty = round(buy_val * stamp_rate, 2)

    # 7. Depository Participant (DP) Charge:
    # Levied by depository (CDSL/NSDL) and DP on delivery sell transactions per ISIN per day:
    # Standard discount broker fee: Rs 13.50 + 18% GST = Rs 15.93 flat.
    dp_charges = 15.93 if (product_type == ProductType.EQUITY_DELIVERY and include_dp) else 0.0

    # 8. Slippage Allowance: 0.05% per side on turnover
    slippage = round(turnover * (slippage_pct / 100.0), 2)

    total = round(
        brokerage + stt + exch_charges + sebi_charges + gst + stamp_duty + dp_charges + slippage,
        2,
    )

    return {
        "buy_val": buy_val,
        "sell_val": sell_val,
        "turnover": turnover,
        "brokerage": brokerage,
        "stt": stt,
        "exch": exch_charges,
        "sebi": sebi_charges,
        "gst": gst,
        "stamp": stamp_duty,
        "dp_charges": dp_charges,
        "slippage": slippage,
        "total": total,
        "drag_pct_of_capital": round((total / buy_val) * 100.0, 3) if buy_val > 0 else 0.0,
    }


def run_cost_audit():
    print("=" * 80)
    print("PHASE 12E: INDEPENDENT FORENSIC TRANSACTION COST AUDIT")
    print("=" * 80)

    scenarios = [
        ("Small Intraday Equity", 500.0, 505.0, 50, ProductType.EQUITY_INTRADAY),
        ("Larger Intraday Equity", 2500.0, 2520.0, 1000, ProductType.EQUITY_INTRADAY),
        ("Standard Delivery Equity (5-Day Swing)", 1500.0, 1550.0, 100, ProductType.EQUITY_DELIVERY),
        ("Higher Turnover Delivery Equity", 3000.0, 3100.0, 500, ProductType.EQUITY_DELIVERY),
    ]

    results = []
    for label, entry, exit_p, qty, ptype in scenarios:
        indep_with_dp = independent_cost_calc(entry, exit_p, qty, ptype, include_dp=True)
        indep_no_dp = independent_cost_calc(entry, exit_p, qty, ptype, include_dp=False)
        existing = calculate_indian_transaction_costs(entry, exit_p, qty, ptype)

        diff_with_dp = round(indep_with_dp["total"] - existing.total_estimated_costs, 2)
        diff_no_dp = round(indep_no_dp["total"] - existing.total_estimated_costs, 2)

        results.append({
            "Scenario": label,
            "Capital (Buy Val)": indep_with_dp["buy_val"],
            "Turnover": indep_with_dp["turnover"],
            "Existing Engine (Rs)": existing.total_estimated_costs,
            "Independent No DP (Rs)": indep_no_dp["total"],
            "Independent With DP (Rs)": indep_with_dp["total"],
            "Diff vs Existing (With DP)": diff_with_dp,
            "Capital Drag %": indep_with_dp["drag_pct_of_capital"],
            "Existing Breakdown": f"Brk={existing.brokerage}, STT={existing.stt_ctt}, Exch={existing.exchange_turnover_charges}, GST={existing.gst}, SEBI={existing.sebi_charges}, Stamp={existing.stamp_duty}, Slip={existing.estimated_slippage}",
            "Independent Breakdown": f"Brk={indep_with_dp['brokerage']}, STT={indep_with_dp['stt']}, Exch={indep_with_dp['exch']}, GST={indep_with_dp['gst']}, SEBI={indep_with_dp['sebi']}, Stamp={indep_with_dp['stamp']}, DP={indep_with_dp['dp_charges']}, Slip={indep_with_dp['slippage']}",
        })

    df_res = pd.DataFrame(results)
    for r in results:
        print(f"\nScenario: {r['Scenario']}")
        print(f"  Capital: Rs {r['Capital (Buy Val)']:,} | Turnover: Rs {r['Turnover']:,}")
        print(f"  Existing Engine Total:      Rs {r['Existing Engine (Rs)']:.2f}")
        print(f"  Independent Model (No DP):  Rs {r['Independent No DP (Rs)']:.2f}")
        print(f"  Independent Model (With DP):Rs {r['Independent With DP (Rs)']:.2f}")
        print(f"  Net Discrepancy (With DP):  Rs {r['Diff vs Existing (With DP)']:.2f} (Total drag: {r['Capital Drag %']}%)")
        print(f"  Existing items:    {r['Existing Breakdown']}")
        print(f"  Independent items: {r['Independent Breakdown']}")

    return results


if __name__ == "__main__":
    run_cost_audit()
