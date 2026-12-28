"""Daily and weekly paper-trading audit and performance reporting."""

from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime, timezone
from pathlib import Path
import json
import pandas as pd

from src.paper_trading.journal import PaperJournal
from src.paper_trading.models import (
    SignalRecord,
    SignalAction,
    PaperPosition,
    PortfolioSnapshot,
    PaperIncident,
)


def generate_paper_trading_report(
    journal: PaperJournal,
    period_label: str = "Daily Summary",
) -> Dict[str, Any]:
    """Generate structured and markdown performance summary of the paper portfolio."""
    signals: List[SignalRecord] = journal.get_signals(limit=500)
    all_positions: List[PaperPosition] = journal.get_positions(open_only=False)
    open_positions: List[PaperPosition] = [p for p in all_positions if p.is_open]
    closed_positions: List[PaperPosition] = [p for p in all_positions if not p.is_open]
    snapshots: List[PortfolioSnapshot] = journal.get_snapshots()

    # Signals breakdown
    total_signals = len(signals)
    buy_signals = sum(1 for s in signals if s.action == SignalAction.BUY_CANDIDATE)
    sell_signals = sum(1 for s in signals if s.action == SignalAction.SELL_CANDIDATE)
    no_trade_signals = sum(1 for s in signals if s.action == SignalAction.NO_TRADE)

    rejection_reasons_freq: Dict[str, int] = {}
    for s in signals:
        for r in s.rejection_reasons:
            rejection_reasons_freq[r] = rejection_reasons_freq.get(r, 0) + 1

    # Trading metrics
    total_closed = len(closed_positions)
    winning_trades = sum(1 for p in closed_positions if p.realized_pnl > 0)
    losing_trades = sum(1 for p in closed_positions if p.realized_pnl < 0)
    win_rate = (winning_trades / total_closed * 100.0) if total_closed > 0 else 0.0

    gross_realized = sum((p.exit_price - p.entry_price) * p.quantity for p in closed_positions if p.exit_price) if closed_positions else 0.0
    net_realized = sum(p.realized_pnl for p in closed_positions)
    total_costs = sum(p.total_costs_paid for p in all_positions)
    unrealized = sum(p.unrealized_pnl for p in open_positions)

    # Latest portfolio snapshot
    latest_snap = snapshots[-1] if snapshots else None
    current_equity = latest_snap.total_equity if latest_snap else 10000.0
    virtual_capital = latest_snap.virtual_capital if latest_snap else 10000.0
    drawdown_pct = latest_snap.current_drawdown_pct if latest_snap else 0.0

    # Prediction outcome tracking on closed trades
    correct_directional_calls = 0
    for p in closed_positions:
        if p.exit_price and p.entry_price:
            price_moved_up = p.exit_price > p.entry_price
            if price_moved_up:
                correct_directional_calls += 1
    pred_accuracy = (correct_directional_calls / total_closed * 100.0) if total_closed > 0 else 0.0

    # Format Markdown Report
    lines = [
        f"# 📋 Paper Trading Research Report ({period_label})",
        f"*Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')} | Strictly Analysis-Only*",
        "",
        "## 1. Portfolio Financial Summary",
        f"- **Virtual Starting Capital**: ₹{virtual_capital:,.2f}",
        f"- **Current Portfolio Equity**: ₹{current_equity:,.2f}",
        f"- **Realized Net P&L**: ₹{net_realized:+,.2f}",
        f"- **Unrealized Mark-to-Market P&L**: ₹{unrealized:+,.2f}",
        f"- **Total Statutory Fees & Slippage Paid**: ₹{total_costs:,.2f}",
        f"- **Current Peak Drawdown**: {drawdown_pct:.2f}%",
        f"- **Open Positions**: {len(open_positions)} active",
        "",
        "## 2. Signal Generation & Abstention Governance",
        f"- **Total Evaluated Signals**: {total_signals}",
        f"- **BUY CANDIDATE Signals**: {buy_signals}",
        f"- **SELL CANDIDATE Signals**: {sell_signals}",
        f"- **NO TRADE Abstentions**: {no_trade_signals} ({(no_trade_signals/total_signals*100.0 if total_signals else 0.0):.1f}% abstention rate)",
        "",
        "### Top Rejection & Abstention Reasons:",
    ]
    if rejection_reasons_freq:
        for r, cnt in sorted(rejection_reasons_freq.items(), key=lambda x: x[1], reverse=True)[:5]:
            lines.append(f"- **({cnt}x)** {r}")
    else:
        lines.append("- None recorded.")

    lines.extend([
        "",
        "## 3. Trade Lifecycle & Execution",
        f"- **Closed Paper Trades**: {total_closed}",
        f"- **Win Rate**: {win_rate:.1f}% ({winning_trades}W / {losing_trades}L)",
        f"- **Gross P&L**: ₹{gross_realized:+,.2f}",
        f"- **Net P&L (after Indian fees)**: ₹{net_realized:+,.2f}",
        f"- **Prediction Directional Hit Rate**: {pred_accuracy:.1f}%",
        "",
        "## 4. Methodological & Governance Disclosures",
        "- **Zero Live Capital**: All trades, cash balances, and fills are simulated.",
        "- **Next-Bar Execution Rule**: Signals are evaluated at bar $t$ close and filled at bar $t+1$ Open.",
        "- **Sample Size Disclosure**: Performance on small trade counts carries high statistical uncertainty and does not guarantee future profitability.",
    ])

    report_md = "\n".join(lines)

    return {
        "period_label": period_label,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_signals": total_signals,
        "buy_signals": buy_signals,
        "sell_signals": sell_signals,
        "no_trade_signals": no_trade_signals,
        "closed_trades": total_closed,
        "win_rate_pct": win_rate,
        "realized_pnl": net_realized,
        "unrealized_pnl": unrealized,
        "total_costs": total_costs,
        "total_equity": current_equity,
        "current_drawdown_pct": drawdown_pct,
        "open_positions_count": len(open_positions),
        "report_markdown": report_md,
    }


def save_report_locally(report_data: Dict[str, Any], output_dir: Path) -> Tuple[Path, Path]:
    """Save both Markdown and JSON format reports to disk."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ts_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    md_path = output_dir / f"paper_report_{ts_str}.md"
    json_path = output_dir / f"paper_report_{ts_str}.json"

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(report_data["report_markdown"])

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)

    return md_path, json_path
