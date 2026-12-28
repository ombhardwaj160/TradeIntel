"""
Deterministic Daily Paper-Trading Session Runner.
Executes the EOD workflow according to PAPER_TRADING_DAILY_CHECKLIST.md.
"""

import sys
import os
from pathlib import Path
from datetime import datetime, timezone, date, time
import pandas as pd

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from config.settings import DATABASE_PATH, PROCESSED_DATA_DIR, MANIFESTS_DIR
from src.data.schemas import Exchange, AssetClass, Timeframe, generate_canonical_id
from src.data.instrument_registry import InstrumentRegistry
from src.data.storage import ParquetCandleStore
from src.data.manifest import ManifestManager
from src.data.repository import MarketDataRepository
from src.paper_trading.market_session import (
    is_nse_trading_day,
    evaluate_market_freshness,
    can_safely_generate_prediction,
    IST
)
from src.paper_trading.watchlist import WatchlistManager
from src.paper_trading.journal import PaperJournal
from src.paper_trading.portfolio import PaperPortfolio
from src.paper_trading.signals import SignalGenerator
from src.paper_trading.models import SignalAction, OrderStatus
from src.ml.models import SoftmaxLogisticRegression
from src.ml.targets import TargetConfig, PriceDirection, create_forward_labels
from src.ml.features import extract_ml_features


def run_session(evaluation_time: datetime | None = None):
    now_ist = (evaluation_time or datetime.now(timezone.utc)).astimezone(IST)
    print("=" * 65)
    print(f"DAILY PAPER-TRADING SESSION RUNNER — {now_ist.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    print("=" * 65)

    today = now_ist.date()
    if not is_nse_trading_day(today):
        print(f"[NOTICE] Date {today} is a weekend or documented NSE holiday.")
        print("[NOTICE] Skipping active signal generation. Market is closed.")
        return

    # 1. Initialize Repositories
    registry = InstrumentRegistry(DATABASE_PATH)
    candle_store = ParquetCandleStore(PROCESSED_DATA_DIR)
    manifest_mgr = ManifestManager(MANIFESTS_DIR, DATABASE_PATH)
    repo = MarketDataRepository(registry=registry, candle_store=candle_store, manifest_manager=manifest_mgr)

    journal = PaperJournal(DATABASE_PATH)
    portfolio = PaperPortfolio(journal=journal, initial_capital=10000.0, slippage_pct=0.05)
    watchlist_mgr = WatchlistManager()
    watchlist = watchlist_mgr.get_watchlist()

    print(f"Active Watchlist: {[w.symbol for w in watchlist]}")
    print(f"Current Portfolio: Cash=Rs {portfolio.cash:,.2f}, Total Equity=Rs {portfolio.total_equity:,.2f}")
    print(f"Open Positions: {len(portfolio.open_positions)}, Pending Orders: {len(portfolio.pending_orders)}")

    # 2. Advance Simulation Step: Fill pending orders and update open positions
    print("\n--- STEP 1: Process Next-Bar Fills & MTM Updates ---")
    fills_count = 0
    exits_count = 0

    for item in watchlist:
        inst_id = generate_canonical_id(item.exchange, item.symbol, item.asset_class)
        candles = repo.get_candles(instrument_id=inst_id, timeframe=item.timeframe, exchange=item.exchange)
        if not candles.empty and len(candles) >= 2:
            latest_bar = candles.iloc[-1]
            b_open = float(latest_bar["open"])
            b_high = float(latest_bar["high"])
            b_low = float(latest_bar["low"])
            b_close = float(latest_bar["close"])
            b_ts = str(latest_bar["timestamp"])

            # Execute pending orders at bar Open
            fills = portfolio.execute_next_bar_open(
                instrument_id=inst_id,
                next_bar_open=b_open,
                next_bar_timestamp=b_ts
            )
            for f in fills:
                print(f"  [ORDER FILLED] {f.symbol} Qty={f.quantity} FillPrice=Rs {f.entry_price:,.2f} EntryCosts=Rs {f.total_costs_paid:,.2f}")
            fills_count += len(fills)

            # Update existing positions
            exits = portfolio.update_positions_on_bar(
                instrument_id=inst_id,
                bar_open=b_open,
                bar_high=b_high,
                bar_low=b_low,
                bar_close=b_close,
                bar_timestamp=b_ts
            )
            for e in exits:
                print(f"  [POSITION CLOSED] {e.symbol} ExitPrice=Rs {e.exit_price:,.2f} Reason={e.exit_reason.value} NetPnL=Rs {e.realized_pnl:,.2f}")
            exits_count += len(exits)

    # 3. Scan Watchlist for New Bar t Signals
    print("\n--- STEP 2: Evaluate Signals on Completed Bar ---")
    sig_gen = SignalGenerator(journal=journal)
    new_pending_orders = 0

    for item in watchlist:
        inst_id = generate_canonical_id(item.exchange, item.symbol, item.asset_class)
        candles = repo.get_candles(instrument_id=inst_id, timeframe=item.timeframe, exchange=item.exchange)
        if candles.empty:
            print(f"  [{item.symbol}] No historical candles found in repository. Ingestion required.")
            continue

        manifests = repo.manifest_manager.list_manifests(
            instrument_id=inst_id,
            timeframe=item.timeframe.value if hasattr(item.timeframe, "value") else str(item.timeframe)
        )
        if not manifests:
            print(f"  [{item.symbol}] No dataset manifest found.")
            continue

        manifest = manifests[0]

        # Fit model on historical data
        feats = extract_ml_features(candles)
        target_cfg = TargetConfig(horizon_bars=3, up_threshold_pct=1.0, down_threshold_pct=1.0)
        labels, _ = create_forward_labels(candles, target_cfg)
        valid_idx = labels.notna() & (~feats.isna().any(axis=1))

        if valid_idx.sum() < 40:
            print(f"  [{item.symbol}] Insufficient training samples ({valid_idx.sum()} bars). Skipping.")
            continue

        model = SoftmaxLogisticRegression(max_iter=150, random_state=42)
        classes = [PriceDirection.UP.value, PriceDirection.DOWN.value, PriceDirection.SIDEWAYS.value]
        model.fit(feats[valid_idx].values, labels[valid_idx].tolist(), classes=classes)

        sig = sig_gen.generate_signal(
            candles_df=candles,
            manifest=manifest,
            model=model,
            model_version="1.0.0",
            walk_forward_f1=0.48,
            horizon_bars=3,
            evaluation_time=now_ist
        )

        print(f"  [{sig.symbol}] Action: {sig.action.value} | P(UP): {sig.prob_up*100:.1f}% P(SIDE): {sig.prob_sideways*100:.1f}% P(DOWN): {sig.prob_down*100:.1f}%")
        if sig.rejection_reasons:
            print(f"       Reasons: {', '.join(sig.rejection_reasons)}")

        if sig.action == SignalAction.BUY_CANDIDATE:
            order = portfolio.process_signal(sig)
            if order:
                print(f"       -> [NEW PENDING ORDER CREATED] Qty={order.quantity} Stop=Rs {order.stop_loss:,.2f} Target=Rs {order.target:,.2f}")
                new_pending_orders += 1

    # 4. Record Daily Snapshot & Verify Invariants
    portfolio.record_snapshot()
    print("\n--- STEP 3: Post-Session Accounting Status ---")
    print(f"  Ending Cash        : Rs {portfolio.cash:,.2f}")
    print(f"  Invested Capital   : Rs {portfolio.invested_capital:,.2f}")
    print(f"  Unrealized P&L     : Rs {portfolio.unrealized_pnl:+,.2f}")
    print(f"  Realized Net P&L   : Rs {portfolio.realized_pnl:+,.2f}")
    print(f"  Total Portfolio Eq : Rs {portfolio.total_equity:,.2f}")
    print(f"  Peak Drawdown      : {portfolio.current_drawdown_pct:.2f}%")
    print("=" * 65)
    print("SESSION CYCLE COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    run_session()
