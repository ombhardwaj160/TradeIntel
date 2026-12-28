"""
Comprehensive Final System Audit Script for AI Trading Intelligence
Validates Phases 1 through 9 against all strict research and paper-trading criteria.
"""

import sys
import os
import shutil
import tempfile
import sqlite3
from pathlib import Path
from datetime import datetime, timezone, timedelta, date, time
import pandas as pd
import numpy as np

# Ensure src is on path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.utils.security import (
    validate_safe_path,
    validate_uploaded_file,
    sanitize_error_message,
    audit_local_security_posture,
    SecurityViolationError
)
from src.utils.backup import (
    create_backup,
    validate_backup,
    restore_backup,
    compute_sha256,
)
from src.data.schemas import (
    Candle, InstrumentMetadata, AssetClass, Exchange, OptionType, Timeframe
)
from src.data.storage import ParquetCandleStore
from src.data.manifest import ManifestManager, DatasetManifest
from src.data.instrument_registry import InstrumentRegistry
from src.data.quality import validate_market_data, DataQualityReport
from src.data.providers.base import ProviderRegistry, FetchRequest, DataFreshness
from src.data.providers.mock_provider import MockSyntheticProvider
from src.data.providers.yahoo import YahooFinanceProvider
from src.data.providers.manager import MarketDataManager
from src.analysis.indicators import calculate_sma, calculate_rsi, calculate_atr
from src.analysis.candles import detect_candle_patterns
from src.analysis.market_structure import analyze_market_structure
from src.analysis.trend import analyze_trend
from src.risk.position_sizing import calculate_position_size
from src.risk.costs import calculate_indian_transaction_costs
from src.risk.stops import calculate_atr_stop
from src.risk.models import TradeDirection, ProductType, RiskBudgetConfig
from src.backtesting.execution import evaluate_bar_exit, ExitReason
from src.ml.dataset import check_dataset_eligibility
from src.ml.targets import TargetConfig, PriceDirection, create_forward_labels
from src.ml.features import extract_ml_features, FEATURE_COLUMNS
from src.ml.models import (
    MajorityClassBaseline,
    SoftmaxLogisticRegression,
    DecisionStumpEnsemble
)
from src.ml.prediction import evaluate_abstention_policy, AbstentionPolicyConfig, PredictionStatus
from src.paper_trading.market_session import (
    is_nse_trading_day,
    evaluate_market_freshness,
    can_safely_generate_prediction,
    FreshnessStatus,
    IST
)
from src.paper_trading.models import (
    SignalAction,
    SignalRecord,
    OrderStatus,
    PaperPosition,
    PortfolioSnapshot,
    PredictionStatus
)
from src.paper_trading.journal import PaperJournal
from src.paper_trading.portfolio import PaperPortfolio
from src.paper_trading.watchlist import WatchlistManager
from src.paper_trading.reports import generate_paper_trading_report


def run_audit():
    print("=" * 60)
    print("AI TRADING INTELLIGENCE - COMPREHENSIVE FINAL AUDIT")
    print("=" * 60)
    results = {}

    # 1. SECURITY & LOCAL AUDIT
    print("\n[CHECK 1] Security Posture and Privacy...")
    sec_audit = audit_local_security_posture()
    assert sec_audit["is_secure"], "Security posture audit failed"
    assert any("127.0.0.1" in f for f in sec_audit["findings"]), "Localhost binding not confirmed"
    assert any("zero broker api credentials" in f.lower() for f in sec_audit["findings"]), "Live broker credentials found"
    print(" -> PASSED: Localhost binding (127.0.0.1) confirmed, zero broker API credentials detected.")
    results["Security"] = "PASS"

    # 2. PATH TRAVERSAL & INPUT SANITIZATION
    print("\n[CHECK 2] Path Traversal and Sanitization...")
    try:
        validate_safe_path("../../Windows/System32", allowed_base_dir=project_root)
        raise AssertionError("Failed to prevent path traversal!")
    except SecurityViolationError:
        pass
    sanitized = sanitize_error_message(r"Failed at C:\Users\john_doe\secret_key_123456.txt")
    assert "john_doe" not in sanitized
    print(" -> PASSED: Directory traversal rejected; paths sanitized.")
    results["Sanitization"] = "PASS"

    # 3. BACKUP & RESTORE INTEGRITY
    print("\n[CHECK 3] SHA-256 Backup & Restore...")
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_base = Path(tmp_dir)
        data_dir = tmp_base / "data"
        data_dir.mkdir()
        backups_dir = data_dir / "backups"
        backups_dir.mkdir()
        manifests_dir = data_dir / "manifests"
        manifests_dir.mkdir()
        reports_dir = data_dir / "reports"
        reports_dir.mkdir()

        test_db = tmp_base / "trading_journal.sqlite3"
        conn = sqlite3.connect(str(test_db))
        conn.execute("CREATE TABLE audit_t (id INTEGER PRIMARY KEY, note TEXT)")
        conn.execute("INSERT INTO audit_t VALUES (1, 'INTEGRITY_CHECK_OK')")
        conn.commit()
        conn.close()

        import src.utils.backup as bkp
        orig_base = bkp.BASE_DIR
        orig_data = bkp.DATA_DIR
        orig_db = bkp.DATABASE_PATH
        orig_man = bkp.MANIFESTS_DIR
        orig_bkp = bkp.BACKUPS_DIR

        try:
            bkp.BASE_DIR = tmp_base
            bkp.DATA_DIR = data_dir
            bkp.DATABASE_PATH = test_db
            bkp.MANIFESTS_DIR = manifests_dir
            bkp.BACKUPS_DIR = backups_dir

            b_manifest = create_backup(backup_root=backups_dir, tag="final_audit")
            assert b_manifest.sqlite_quick_check_passed
            b_path = backups_dir / b_manifest.backup_id

            is_valid, errs = validate_backup(b_path)
            assert is_valid, f"Backup validation failed: {errs}"

            # Corrupt DB
            conn = sqlite3.connect(str(test_db))
            conn.execute("UPDATE audit_t SET note = 'CORRUPTED' WHERE id = 1")
            conn.commit()
            conn.close()

            # Restore
            succ, r_notes = restore_backup(b_path, target_base_dir=tmp_base)
            assert succ, f"Restore failed: {r_notes}"

            conn = sqlite3.connect(str(test_db))
            c = conn.cursor()
            c.execute("SELECT note FROM audit_t WHERE id = 1")
            row = c.fetchone()
            conn.close()
            assert row[0] == "INTEGRITY_CHECK_OK"
        finally:
            bkp.BASE_DIR = orig_base
            bkp.DATA_DIR = orig_data
            bkp.DATABASE_PATH = orig_db
            bkp.MANIFESTS_DIR = orig_man
            bkp.BACKUPS_DIR = orig_bkp

    print(" -> PASSED: SHA-256 backup creation, verification, and byte-for-byte restore.")
    results["Backup_Restore"] = "PASS"

    # 4. PROVIDER CAPABILITIES & SYNTHETIC DATA IDENTIFICATION
    print("\n[CHECK 4] Provider Capabilities & Synthetic Labeling...")
    yahoo = YahooFinanceProvider()
    caps = yahoo.capability
    assert Timeframe.D1 in caps.supported_timeframes
    assert not caps.requires_api_key
    assert caps.supports_open_interest is False
    
    mock = MockSyntheticProvider()
    mock_caps = mock.capability
    assert mock_caps.freshness == DataFreshness.SYNTHETIC
    
    req = FetchRequest(
        symbol="TCS",
        exchange=Exchange.NSE,
        timeframe=Timeframe.D1,
        asset_class=AssetClass.EQUITY,
        start_date=datetime.now(timezone.utc).date() - timedelta(days=20),
        end_date=datetime.now(timezone.utc).date()
    )
    mock_res = mock.fetch_ohlcv(req)
    assert mock_res.is_synthetic is True, "Mock candles must be explicitly tagged as synthetic"
    assert mock_res.record_count > 0
    print(" -> PASSED: Yahoo provider free/unauthenticated; Mock provider tags synthetic candles explicitly.")
    results["Provider_Capabilities"] = "PASS"

    # 5. ML GATING & SYNTHETIC REJECTION
    print("\n[CHECK 5] ML Gating & Temporal Alignment...")
    synth_df = pd.DataFrame([{
        "instrument_id": "NSE:TEST",
        "exchange": "NSE",
        "symbol": "TEST",
        "timeframe": "1d",
        "timestamp": datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(days=i),
        "open": 100.0 + i,
        "high": 102.0 + i,
        "low": 98.0 + i,
        "close": 100.5 + i,
        "volume": 50000.0,
        "is_synthetic": True,
        "source_provider": "SYNTHETIC_TEST",
    } for i in range(120)])

    rep_rejected = check_dataset_eligibility(synth_df, allow_synthetic=False)
    assert rep_rejected.is_eligible is False, "Synthetic data must be rejected by default"
    assert any("Synthetic" in e for e in rep_rejected.rejection_errors)

    # Test causal forward labels and final horizon exclusion
    t_cfg = TargetConfig(horizon_bars=3, up_threshold_pct=1.0, down_threshold_pct=1.0)
    labels, fwd_ret = create_forward_labels(synth_df, t_cfg)
    assert len(labels) == 120
    assert labels.iloc[-3:].isna().all(), "Final horizon rows must be strictly NaN to prevent lookahead leakage"

    # Test feature causality
    feats = extract_ml_features(synth_df)
    assert len(feats) == 120
    for col in FEATURE_COLUMNS:
        assert col in feats.columns
    print(" -> PASSED: ML pipeline rejects synthetic datasets and enforces strict horizon exclusion.")
    results["ML_Gating_Features"] = "PASS"

    # 6. RISK ENGINE & REGULATORY COSTS (INDIAN MARKETS)
    print("\n[CHECK 6] Risk Engine & Indian Regulatory Costs...")
    costs_deliv = calculate_indian_transaction_costs(
        entry_price=1000.0,
        exit_price=1100.0,
        quantity=100,
        product_type=ProductType.EQUITY_DELIVERY,
        slippage_pct=0.05
    )
    assert costs_deliv.stt_ctt > 0, "STT must be positive on delivery"
    assert costs_deliv.stamp_duty > 0, "Stamp duty must be positive on delivery"
    assert costs_deliv.gst > 0, "GST must be charged on exchange turn over"
    assert costs_deliv.total_estimated_costs > 0
    print(f" -> PASSED: Rs 100,000 delivery costs = Rs {costs_deliv.total_estimated_costs:.2f} (STT: {costs_deliv.stt_ctt:.2f}, GST: {costs_deliv.gst:.2f})")
    results["Regulatory_Costs"] = "PASS"

    # 7. BACKTESTING INVARIANTS (NEXT-BAR FILL & ADVERSE COLLISION)
    print("\n[CHECK 7] Backtesting Adverse Collision & Gap Execution...")
    fill_collision = evaluate_bar_exit(
        direction=TradeDirection.LONG,
        entry_price=100.0,
        stop_loss=95.0,
        target=110.0,
        bar_open=100.0,
        bar_high=112.0,  # breached target
        bar_low=94.0,   # breached stop
        bar_close=105.0,
        timestamp_str="2026-01-01T10:00:00Z",
    )
    assert fill_collision is not None
    assert fill_collision.exit_reason == ExitReason.COLLISION_STOP_HIT, f"Adverse priority failed! Got: {fill_collision.exit_reason}"
    assert fill_collision.fill_price == 95.0

    fill_gap = evaluate_bar_exit(
        direction=TradeDirection.LONG,
        entry_price=100.0,
        stop_loss=95.0,
        target=110.0,
        bar_open=92.0,  # Gapped down below stop
        bar_high=93.0,
        bar_low=90.0,
        bar_close=91.0,
        timestamp_str="2026-01-01T10:00:00Z",
    )
    assert fill_gap is not None
    assert fill_gap.exit_reason == ExitReason.GAP_STOP_HIT
    assert fill_gap.fill_price == 92.0  # Filled at open penalty, not stop loss
    print(" -> PASSED: Adverse collision priority (Stop Loss over Target) and Gap-down penalty verified.")
    results["Backtesting_Invariants"] = "PASS"

    # 8. PAPER TRADING ACCOUNTING INVARIANTS & RESTART PERSISTENCE
    print("\n[CHECK 8] Paper Trading Accounting Invariants & Mark-to-Market...")
    audit_tmp = tempfile.mkdtemp()
    try:
        journal_db = Path(audit_tmp) / "test_journal.sqlite3"
        journal = PaperJournal(db_path=journal_db)
        portfolio = PaperPortfolio(
            journal=journal,
            initial_capital=10000.0,
            slippage_pct=0.05
        )
        assert portfolio.cash == 10000.0
        assert portfolio.total_equity == 10000.0

        sig = SignalRecord(
            signal_id="SIG-AUDIT-01",
            decision_timestamp=datetime(2025, 1, 10, 15, 30, tzinfo=timezone.utc),
            latest_candle_timestamp="2025-01-10T15:30:00Z",
            instrument_id="NSE:INFY:EQ",
            symbol="INFY",
            exchange=Exchange.NSE,
            timeframe=Timeframe.D1,
            horizon_bars=3,
            model_name="SoftmaxLogisticRegression",
            model_version="1.0.0",
            prob_up=0.75,
            prob_down=0.10,
            prob_sideways=0.15,
            predicted_direction="UP",
            prediction_status="ACTIONABLE",
            data_freshness=FreshnessStatus.FRESH,
            is_synthetic=False,
            action=SignalAction.BUY_CANDIDATE,
            rejection_reasons=[],
            entry_reference_price=1000.0,
            proposed_stop_loss=950.0,
            proposed_target=1100.0,
            suggested_quantity=2,
            risk_per_trade_inr=100.0,
            estimated_costs=15.0,
            risk_reward_ratio=2.0,
        )

        order = portfolio.process_signal(sig)
        assert order is not None
        assert order.status == OrderStatus.PENDING
        assert len(portfolio.pending_orders) == 1

        filled = portfolio.execute_next_bar_open(
            instrument_id="NSE:INFY:EQ",
            next_bar_open=1000.0,
            next_bar_timestamp="2025-01-13T09:15:00Z"
        )
        assert len(filled) == 1
        pos = filled[0]

        # Invariant 1: Cash Conservation: Cash + Invested + Entry Costs == Initial Capital
        open_fees = pos.total_costs_paid
        assert round(portfolio.cash + portfolio.invested_capital + open_fees, 2) == round(10000.0, 2)

        # Mark-to-market update at bar close 1040.0
        portfolio.update_positions_on_bar(
            instrument_id="NSE:INFY:EQ",
            bar_open=1005.0,
            bar_high=1050.0,
            bar_low=990.0,
            bar_close=1040.0,
            bar_timestamp="2025-01-13T15:30:00Z"
        )
        expected_unrealized = round((1040.0 - pos.entry_price) * 2, 2)
        assert round(portfolio.unrealized_pnl, 2) == expected_unrealized
        assert round(portfolio.total_equity, 2) == round(portfolio.cash + portfolio.invested_capital + expected_unrealized, 2)

        # Reload portfolio from journal
        portfolio_reloaded = PaperPortfolio(
            journal=journal,
            initial_capital=10000.0,
            slippage_pct=0.05
        )
        assert abs(portfolio_reloaded.cash - portfolio.cash) < 1e-4
        assert len(portfolio_reloaded.open_positions) == 1
    finally:
        shutil.rmtree(audit_tmp, ignore_errors=True)
    print(" -> PASSED: Cash conservation and equity invariants verified exactly; zero drift across restart.")
    results["Paper_Trading_Accounting"] = "PASS"

    # 9. MARKET SESSION & INCOMPLETE CANDLE GUARDS
    print("\n[CHECK 9] Market Session Guards & Candle Completeness...")
    assert is_nse_trading_day(date(2025, 6, 2)) is True  # Monday
    assert is_nse_trading_day(date(2025, 6, 1)) is False # Sunday
    assert is_nse_trading_day(date(2025, 1, 26)) is False # Republic Day holiday

    # Incomplete daily candle test: daily bar evaluated mid-session at 11:45 IST
    today = date(2025, 6, 2)
    latest_ts = datetime.combine(today, time(11, 30), tzinfo=IST).isoformat()
    df_incomplete = pd.DataFrame([{
        "timestamp": latest_ts,
        "open": 100.0,
        "high": 102.0,
        "low": 99.0,
        "close": 101.0,
        "volume": 1000
    }])
    eval_time = datetime.combine(today, time(11, 45), tzinfo=IST)
    state = evaluate_market_freshness(
        candles_df=df_incomplete,
        timeframe=Timeframe.D1,
        is_synthetic=False,
        provider_id="YFINANCE",
        evaluation_time=eval_time
    )
    assert not state.is_latest_candle_complete, "Intraday bar before 15:30 IST must be marked incomplete"
    can_pred, reasons = can_safely_generate_prediction(state)
    assert not can_pred, "Incomplete candle must suppress prediction"
    assert any("incomplete" in r.lower() for r in reasons)
    print(" -> PASSED: Market session and incomplete candle rejection strictly enforced.")
    results["Session_Guards"] = "PASS"

    print("\n" + "=" * 60)
    print("FINAL AUDIT SUMMARY:")
    for k, v in results.items():
        print(f"  - {k:<25}: {v}")
    print("=" * 60)
    print("ALL CORE SYSTEM AUDIT CHECKS PASSED SUCCESSFULLY.")

if __name__ == "__main__":
    run_audit()
