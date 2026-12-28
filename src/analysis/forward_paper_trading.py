"""
Phase 12F Forward Paper-Trading Engine & Execution Simulator.
Implements:
- Strategy freeze verification via EXP_D_FROZEN_MANIFEST.json
- Data cutoff enforcement (> 2026-10-31) and EOD swing trading mode
- Pre-trade risk gating (max 15% position, max 2% risk, max 5 concurrent positions, no duplicates)
- Adverse execution simulator with gap-through-stop and MAE/MFE tracking
- Itemized Indian transaction costs including DP charges (₹15.93)
- Persistent immutable SQLite trade journal at data/phase12f/paper_trading_journal.db
- CSV export and idempotent daily evaluation workflow
"""

import os
import sys
import json
import sqlite3
import hashlib
from datetime import datetime, date
from typing import Dict, List, Any, Optional, Tuple
import pandas as pd
import numpy as np

# Ensure project root in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.data.storage import ParquetCandleStore
from src.analysis.indicators import calculate_sma, calculate_atr, calculate_rsi
from src.risk.costs import calculate_indian_transaction_costs
from src.risk.models import ProductType


MANIFEST_PATH = "experiments/phase12f/EXP_D_FROZEN_MANIFEST.json"
DB_PATH = "data/phase12f/paper_trading_journal.db"
CSV_TRADES_PATH = "data/phase12f/forward_trades.csv"
CSV_SIGNALS_PATH = "data/phase12f/forward_signals.csv"
DATA_CUTOFF_DATE = "2026-10-31"


class FrozenStrategyVerifier:
    """Verifies that the frozen ExpD strategy implementation and configuration have not been altered."""

    @staticmethod
    def verify_manifest() -> Tuple[bool, str]:
        if not os.path.exists(MANIFEST_PATH):
            return False, f"Manifest not found at {MANIFEST_PATH}"

        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        expected_cfg_hash = manifest.get("configuration_hash")
        # Temporarily pop hash to verify config integrity
        manifest_copy = dict(manifest)
        manifest_copy.pop("configuration_hash", None)
        computed_hash = hashlib.sha256(json.dumps(manifest_copy, sort_keys=True).encode("utf-8")).hexdigest()

        if computed_hash != expected_cfg_hash:
            return False, f"Configuration hash mismatch! Expected {expected_cfg_hash}, got {computed_hash}"

        # Verify source file hashes
        for name, info in manifest.get("source_file_hashes", {}).items():
            path = info.get("path")
            expected_h = info.get("sha256")
            if not os.path.exists(path):
                return False, f"Source file {path} missing"
            h = hashlib.sha256()
            with open(path, "rb") as sf:
                while chunk := sf.read(8192):
                    h.update(chunk)
            if h.hexdigest() != expected_h:
                return False, f"Source file {path} has been modified! Hash mismatch."

        return True, "Frozen ExpD manifest verified successfully"


class PaperTradingJournal:
    """Immutable persistent SQLite journal for signals, virtual executions, and audit events."""

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path if db_path is not None else DB_PATH
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            # 1. Signals table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    signal_date TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    company_name TEXT,
                    sector TEXT,
                    exchange TEXT NOT NULL,
                    regime TEXT NOT NULL,
                    score REAL NOT NULL,
                    rsi_14 REAL,
                    vol_ratio_20d REAL,
                    atr_pct REAL,
                    entry_price REAL NOT NULL,
                    stop_loss REAL NOT NULL,
                    target REAL NOT NULL,
                    suggested_qty INTEGER NOT NULL,
                    estimated_costs REAL NOT NULL,
                    max_risk_inr REAL NOT NULL,
                    status TEXT NOT NULL, -- PENDING, EXECUTED, REJECTED, EXPIRED, NO_TRADE
                    rejection_reason TEXT,
                    created_at TEXT NOT NULL,
                    UNIQUE(signal_date, symbol, exchange)
                )
            """)

            # 2. Trades table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    trade_id TEXT UNIQUE NOT NULL,
                    signal_id INTEGER,
                    symbol TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    entry_date TEXT NOT NULL,
                    exit_date TEXT,
                    entry_price REAL NOT NULL,
                    exit_price REAL,
                    quantity INTEGER NOT NULL,
                    stop_loss REAL NOT NULL,
                    target REAL NOT NULL,
                    gross_pnl REAL DEFAULT 0.0,
                    brokerage REAL DEFAULT 0.0,
                    stt REAL DEFAULT 0.0,
                    exchange_charges REAL DEFAULT 0.0,
                    gst REAL DEFAULT 0.0,
                    sebi_charges REAL DEFAULT 0.0,
                    stamp_duty REAL DEFAULT 0.0,
                    dp_charges REAL DEFAULT 0.0,
                    slippage REAL DEFAULT 0.0,
                    total_costs REAL DEFAULT 0.0,
                    net_pnl REAL DEFAULT 0.0,
                    exit_reason TEXT, -- TARGET_HIT, STOP_LOSS, STOP_LOSS (ADVERSE), GAP_THROUGH_STOP, HORIZON_EXPIRE
                    holding_period_days INTEGER DEFAULT 0,
                    mae_pct REAL DEFAULT 0.0, -- Maximum Adverse Excursion %
                    mfe_pct REAL DEFAULT 0.0, -- Maximum Favorable Excursion %
                    status TEXT NOT NULL, -- OPEN, CLOSED
                    created_at TEXT NOT NULL,
                    closed_at TEXT,
                    FOREIGN KEY(signal_id) REFERENCES signals(id)
                )
            """)

            # 3. Audit Log table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    entity_id TEXT,
                    description TEXT NOT NULL,
                    metadata_json TEXT,
                    timestamp TEXT NOT NULL
                )
            """)

            # 4. Account State table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS account_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    virtual_capital REAL NOT NULL,
                    cash_balance REAL NOT NULL,
                    realized_pnl REAL NOT NULL,
                    total_fees_paid REAL NOT NULL,
                    last_updated TEXT NOT NULL
                )
            """)
            cursor.execute("""
                INSERT OR IGNORE INTO account_state (id, virtual_capital, cash_balance, realized_pnl, total_fees_paid, last_updated)
                VALUES (1, 100000.0, 100000.0, 0.0, 0.0, datetime('now'))
            """)
            conn.commit()

    def record_signal(self, signal_data: Dict[str, Any]) -> Optional[int]:
        """Idempotently records a generated signal. Returns signal ID or None if already logged."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            try:
                cursor.execute("""
                    INSERT INTO signals (
                        signal_date, symbol, company_name, sector, exchange, regime,
                        score, rsi_14, vol_ratio_20d, atr_pct, entry_price, stop_loss,
                        target, suggested_qty, estimated_costs, max_risk_inr, status,
                        rejection_reason, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    signal_data["signal_date"], signal_data["symbol"], signal_data.get("company_name", ""),
                    signal_data.get("sector", ""), signal_data.get("exchange", "NSE"), signal_data["regime"],
                    signal_data["score"], signal_data.get("rsi_14", 50.0), signal_data.get("vol_ratio_20d", 1.0),
                    signal_data.get("atr_pct", 2.0), signal_data["entry_price"], signal_data["stop_loss"],
                    signal_data["target"], signal_data["suggested_qty"], signal_data["estimated_costs"],
                    signal_data["max_risk_inr"], signal_data["status"], signal_data.get("rejection_reason", ""),
                    datetime.now().isoformat()
                ))
                conn.commit()
                return cursor.lastrowid
            except sqlite3.IntegrityError:
                # Already logged for this date/symbol
                return None

    def get_open_trades(self) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM trades WHERE status = 'OPEN'")
            return [dict(row) for row in cursor.fetchall()]

    def get_completed_trades(self) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM trades WHERE status = 'CLOSED' ORDER BY exit_date DESC")
            return [dict(row) for row in cursor.fetchall()]

    def get_all_signals(self) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM signals ORDER BY signal_date DESC, id DESC")
            return [dict(row) for row in cursor.fetchall()]

    def record_open_trade(self, trade_data: Dict[str, Any]) -> str:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO trades (
                    trade_id, signal_id, symbol, direction, entry_date, entry_price,
                    quantity, stop_loss, target, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?)
            """, (
                trade_data["trade_id"], trade_data.get("signal_id"), trade_data["symbol"],
                trade_data.get("direction", "LONG"), trade_data["entry_date"], trade_data["entry_price"],
                trade_data["quantity"], trade_data["stop_loss"], trade_data["target"],
                datetime.now().isoformat()
            ))
            # Deduct cash for allocated position
            cost_allocation = trade_data["entry_price"] * trade_data["quantity"]
            cursor.execute("UPDATE account_state SET cash_balance = cash_balance - ? WHERE id = 1", (cost_allocation,))
            conn.commit()
            return trade_data["trade_id"]

    def close_trade(self, trade_id: str, close_data: Dict[str, Any]):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            # Fetch existing trade
            cursor.execute("SELECT * FROM trades WHERE trade_id = ? AND status = 'OPEN'", (trade_id,))
            row = cursor.fetchone()
            if not row:
                return

            cursor.execute("""
                UPDATE trades SET
                    exit_date = ?, exit_price = ?, gross_pnl = ?, brokerage = ?,
                    stt = ?, exchange_charges = ?, gst = ?, sebi_charges = ?,
                    stamp_duty = ?, dp_charges = ?, slippage = ?, total_costs = ?,
                    net_pnl = ?, exit_reason = ?, holding_period_days = ?,
                    mae_pct = ?, mfe_pct = ?, status = 'CLOSED', closed_at = ?
                WHERE trade_id = ?
            """, (
                close_data["exit_date"], close_data["exit_price"], close_data["gross_pnl"],
                close_data["brokerage"], close_data["stt"], close_data["exchange_charges"],
                close_data["gst"], close_data["sebi_charges"], close_data["stamp_duty"],
                close_data["dp_charges"], close_data["slippage"], close_data["total_costs"],
                close_data["net_pnl"], close_data["exit_reason"], close_data["holding_period_days"],
                close_data["mae_pct"], close_data["mfe_pct"], datetime.now().isoformat(), trade_id
            ))

            # Update account cash & realized P&L
            entry_val = row["entry_price"] * row["quantity"]
            cash_returned = entry_val + close_data["net_pnl"]
            cursor.execute("""
                UPDATE account_state SET
                    cash_balance = cash_balance + ?,
                    realized_pnl = realized_pnl + ?,
                    total_fees_paid = total_fees_paid + ?,
                    virtual_capital = virtual_capital + ?,
                    last_updated = ?
                WHERE id = 1
            """, (
                cash_returned, close_data["net_pnl"], close_data["total_costs"],
                close_data["net_pnl"], datetime.now().isoformat()
            ))

            # Log audit event
            cursor.execute("""
                INSERT INTO audit_log (event_type, entity_id, description, metadata_json, timestamp)
                VALUES ('TRADE_CLOSED', ?, ?, ?, ?)
            """, (
                trade_id, f"Trade closed with net PnL: Rs {close_data['net_pnl']:.2f} ({close_data['exit_reason']})",
                json.dumps(close_data), datetime.now().isoformat()
            ))
            conn.commit()

    def get_account_state(self) -> Dict[str, Any]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM account_state WHERE id = 1")
            row = cursor.fetchone()
            return dict(row) if row else {
                "virtual_capital": 100000.0, "cash_balance": 100000.0, "realized_pnl": 0.0, "total_fees_paid": 0.0
            }

    def export_to_csv(self):
        """Exports trades and signals tables to CSV for auditing and external review."""
        with self._get_connection() as conn:
            df_trades = pd.read_sql_query("SELECT * FROM trades ORDER BY id ASC", conn)
            df_signals = pd.read_sql_query("SELECT * FROM signals ORDER BY id ASC", conn)

            os.makedirs(os.path.dirname(CSV_TRADES_PATH), exist_ok=True)
            df_trades.to_csv(CSV_TRADES_PATH, index=False)
            df_signals.to_csv(CSV_SIGNALS_PATH, index=False)


class ForwardPaperTradingEngine:
    """Orchestrates daily signal generation, risk checks, and execution simulation for ExpD."""

    def __init__(
        self,
        journal: Optional[PaperTradingJournal] = None,
        store: Optional[ParquetCandleStore] = None,
    ):
        self.journal = journal or PaperTradingJournal()
        self.store = store or ParquetCandleStore()
        self.verified, self.verify_msg = FrozenStrategyVerifier.verify_manifest()
        if not self.verified:
            print(f"WARNING: {self.verify_msg}")

    def evaluate_forward_day(
        self,
        target_date_str: str,
        universe_symbols: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Executes daily forward paper trading evaluation on target_date_str.
        Enforces strict cutoff (> 2026-10-31), macro regime gating, and adverse execution.
        """
        if universe_symbols is None:
            universe_symbols = [
                "RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK", "SBIN", "BHARTIARTL",
                "ITC", "LT", "HINDUNILVR", "AXISBANK", "KOTAKBANK", "MARUTI", "BAJFINANCE",
                "M&M", "SUNPHARMA", "TATASTEEL", "NTPC", "POWERGRID", "ASIANPAINT"
            ]

        # 1. Check data cutoff enforcement
        if target_date_str <= DATA_CUTOFF_DATE:
            return {
                "status": "CUTOFF_VIOLATION",
                "message": f"Target date {target_date_str} is within historical holdout (Cutoff: {DATA_CUTOFF_DATE}). Forward evaluation requires strictly new dates.",
                "signals_generated": 0,
                "trades_opened": 0,
                "trades_closed": 0,
            }

        # 2. Benchmark data for macro regime
        nifty_df = self.store.load_candles("NSE:NIFTY50", "1d", "NSE")
        bank_df = self.store.load_candles("NSE:BANKNIFTY", "1d", "NSE")
        vix_df = self.store.load_candles("NSE:INDIAVIX", "1d", "NSE")

        if nifty_df is None or nifty_df.empty:
            return {"status": "WAITING_FOR_FRESH_DATA", "message": "NIFTY 50 data not available.", "signals_generated": 0}

        # Check if benchmark has reached target_date_str
        nifty_dates = [str(ts)[:10] for ts in nifty_df["timestamp"]]
        if target_date_str not in nifty_dates:
            return {
                "status": "WAITING_FOR_FRESH_DATA",
                "message": f"Fresh genuine market data for {target_date_str} not yet ingested into local Parquet store.",
                "signals_generated": 0,
                "trades_opened": 0,
                "trades_closed": 0,
            }

        n_idx = nifty_dates.index(target_date_str)
        n_slice = nifty_df.iloc[max(0, n_idx - 250) : n_idx + 1].copy()
        b_slice = bank_df.iloc[max(0, n_idx - 250) : n_idx + 1].copy() if bank_df is not None and len(bank_df) > n_idx else None
        v_slice = vix_df.iloc[max(0, n_idx - 250) : n_idx + 1].copy() if vix_df is not None and len(vix_df) > n_idx else None

        # 3. Macro Regime Determination
        regime = self._detect_macro_regime(n_slice, b_slice, v_slice)

        # 4. Process existing open trades against target_date_str candle
        closed_count = self._process_open_trades(target_date_str)

        # 5. Generate new candidate signals
        account = self.journal.get_account_state()
        open_trades = self.journal.get_open_trades()
        open_symbols = set(t["symbol"] for t in open_trades)

        signals_gen = 0
        trades_opened = 0

        # Hard Gate: Only trade when macro market regime is BULLISH or STRONG_BULLISH
        is_regime_favorable = regime in ("BULLISH", "STRONG_BULLISH")

        for sym in universe_symbols:
            s_df = self.store.load_candles(f"NSE:{sym}", "1d", "NSE")
            if s_df is None or len(s_df) < 55:
                continue

            s_dates = [str(ts)[:10] for ts in s_df["timestamp"]]
            if target_date_str not in s_dates:
                continue

            s_idx = s_dates.index(target_date_str)
            h_slice = s_df.iloc[max(0, s_idx - 250) : s_idx + 1].copy()

            # Generate ExpB setup
            should_enter, score, metrics = self._evaluate_exp_b_rules(h_slice)
            entry_p = float(h_slice["close"].iloc[-1])
            atr_val = metrics.get("atr", entry_p * 0.02)
            stop_loss = round(entry_p - (1.5 * atr_val), 2)
            target = round(entry_p + (2.25 * atr_val), 2)

            # Position sizing: 15% max capital, max 2% risk
            pos_capital = min(account["cash_balance"], account["virtual_capital"] * 0.15)
            risk_per_share = entry_p - stop_loss if entry_p > stop_loss else (entry_p * 0.01)
            qty_by_risk = int((account["virtual_capital"] * 0.02) / risk_per_share) if risk_per_share > 0 else 1
            qty_by_cap = int(pos_capital / entry_p) if entry_p > 0 else 0
            qty = max(0, min(qty_by_cap, qty_by_risk))

            # Costs
            costs = calculate_indian_transaction_costs(entry_p, target, max(1, qty), ProductType.EQUITY_DELIVERY)
            total_est_cost = costs.total_estimated_costs + 15.93  # + DP charge

            # Pre-trade Risk Controls
            status = "NO_TRADE"
            rejection_reason = ""

            if not is_regime_favorable:
                rejection_reason = f"Macro regime is {regime} (Requires BULLISH or STRONG_BULLISH)"
            elif not should_enter:
                rejection_reason = "ExpB technical criteria not met"
            elif sym in open_symbols:
                rejection_reason = f"Duplicate position in {sym} already open"
            elif len(open_trades) >= 5:
                rejection_reason = "Max concurrent positions limit (5) reached"
            elif qty <= 0 or account["cash_balance"] < (entry_p * qty):
                rejection_reason = "Insufficient cash balance"
            else:
                status = "ENTRY_SIGNAL"

            sig_id = self.journal.record_signal({
                "signal_date": target_date_str,
                "symbol": sym,
                "company_name": sym,
                "sector": "Equity",
                "exchange": "NSE",
                "regime": regime,
                "score": score,
                "rsi_14": metrics.get("rsi", 50.0),
                "vol_ratio_20d": metrics.get("vol_ratio", 1.0),
                "atr_pct": metrics.get("atr_pct", 2.0),
                "entry_price": entry_p,
                "stop_loss": stop_loss,
                "target": target,
                "suggested_qty": qty,
                "estimated_costs": total_est_cost,
                "max_risk_inr": round(risk_per_share * qty, 2),
                "status": status,
                "rejection_reason": rejection_reason,
            })

            signals_gen += 1

            # If entry signal passed all risk gates, open virtual paper trade
            if status == "ENTRY_SIGNAL" and sig_id is not None:
                trade_id = f"TRADE_{target_date_str}_{sym}_{sig_id}"
                self.journal.record_open_trade({
                    "trade_id": trade_id,
                    "signal_id": sig_id,
                    "symbol": sym,
                    "direction": "LONG",
                    "entry_date": target_date_str,
                    "entry_price": entry_p,
                    "quantity": qty,
                    "stop_loss": stop_loss,
                    "target": target,
                })
                open_symbols.add(sym)
                trades_opened += 1

        self.journal.export_to_csv()

        return {
            "status": "EVALUATED_SUCCESSFULLY",
            "evaluation_date": target_date_str,
            "regime": regime,
            "signals_generated": signals_gen,
            "trades_opened": trades_opened,
            "trades_closed": closed_count,
            "current_open_trades": len(self.journal.get_open_trades()),
        }

    def _process_open_trades(self, current_date_str: str) -> int:
        """Processes open trades against current candle. Enforces adverse execution and gap handling."""
        open_trades = self.journal.get_open_trades()
        closed_count = 0

        for trade in open_trades:
            sym = trade["symbol"]
            df = self.store.load_candles(f"NSE:{sym}", "1d", "NSE")
            if df is None:
                continue

            dates = [str(ts)[:10] for ts in df["timestamp"]]
            if current_date_str not in dates:
                continue

            cur_idx = dates.index(current_date_str)
            candle = df.iloc[cur_idx]

            entry_p = trade["entry_price"]
            stop_loss = trade["stop_loss"]
            target = trade["target"]
            qty = trade["quantity"]
            entry_date = trade["entry_date"]

            # Calculate holding days
            entry_idx = dates.index(entry_date) if entry_date in dates else max(0, cur_idx - 1)
            holding_days = cur_idx - entry_idx

            high_p = float(candle["high"])
            low_p = float(candle["low"])
            open_p = float(candle["open"])
            close_p = float(candle["close"])

            # Compute MAE & MFE up to current bar
            sub_candles = df.iloc[entry_idx : cur_idx + 1]
            min_low = float(sub_candles["low"].min())
            max_high = float(sub_candles["high"].max())
            mae_pct = round(((min_low - entry_p) / entry_p) * 100.0, 2)
            mfe_pct = round(((max_high - entry_p) / entry_p) * 100.0, 2)

            hit_target = high_p >= target
            hit_stop = low_p <= stop_loss

            should_close = False
            exit_price = close_p
            exit_reason = "HORIZON_EXPIRE"

            # 1. Gap-through-stop check: Open opened below stop loss
            if open_p < stop_loss:
                should_close = True
                exit_price = open_p  # Adverse gap execution
                exit_reason = "GAP_THROUGH_STOP"
            # 2. Adverse execution conflict: If both hit, assume stop loss hit first
            elif hit_stop and hit_target:
                should_close = True
                exit_price = stop_loss
                exit_reason = "STOP_LOSS (ADVERSE)"
            # 3. Stop loss hit
            elif hit_stop:
                should_close = True
                exit_price = stop_loss
                exit_reason = "STOP_LOSS"
            # 4. Target hit
            elif hit_target:
                should_close = True
                exit_price = target
                exit_reason = "TARGET_HIT"
            # 5. Horizon expiration (5 sessions)
            elif holding_days >= 5:
                should_close = True
                exit_price = close_p
                exit_reason = "HORIZON_EXPIRE"

            if should_close:
                gross_pnl = (exit_price - entry_p) * qty
                costs = calculate_indian_transaction_costs(entry_p, exit_price, qty, ProductType.EQUITY_DELIVERY)
                total_fees = costs.total_estimated_costs + 15.93  # DP charge
                net_pnl = gross_pnl - total_fees

                self.journal.close_trade(trade["trade_id"], {
                    "exit_date": current_date_str,
                    "exit_price": exit_price,
                    "gross_pnl": round(gross_pnl, 2),
                    "brokerage": costs.brokerage,
                    "stt": costs.stt_ctt,
                    "exchange_charges": costs.exchange_turnover_charges,
                    "gst": costs.gst,
                    "sebi_charges": costs.sebi_charges,
                    "stamp_duty": costs.stamp_duty,
                    "dp_charges": 15.93,
                    "slippage": costs.estimated_slippage,
                    "total_costs": round(total_fees, 2),
                    "net_pnl": round(net_pnl, 2),
                    "exit_reason": exit_reason,
                    "holding_period_days": holding_days,
                    "mae_pct": mae_pct,
                    "mfe_pct": mfe_pct,
                })
                closed_count += 1

        return closed_count

    def _evaluate_exp_b_rules(self, df: pd.DataFrame) -> Tuple[bool, float, Dict[str, Any]]:
        """Exact frozen rules for ExpB_MomentumConfirmation."""
        close = df["close"]
        vol = df["volume"]
        c = float(close.iloc[-1])

        sma20 = float(calculate_sma(close, 20).iloc[-1])
        sma50 = float(calculate_sma(close, 50).iloc[-1])

        rsi_series = calculate_rsi(close, 14)
        rsi = float(rsi_series.iloc[-1]) if not rsi_series.empty else 50.0

        vol_sma20 = float(calculate_sma(vol, 20).iloc[-1])
        vol_ratio = float(vol.iloc[-1] / vol_sma20) if vol_sma20 > 0 else 1.0

        atr_series = calculate_atr(df["high"], df["low"], df["close"], 14)
        atr = float(atr_series.iloc[-1]) if not atr_series.empty else (c * 0.02)
        atr_pct = (atr / c) * 100.0

        trend_ok = (c > sma20) and (sma20 > sma50)
        rsi_ok = (52.0 <= rsi <= 72.0)
        vol_ok = (vol_ratio >= 1.15)
        volat_ok = (0.8 <= atr_pct <= 3.8)

        should_enter = trend_ok and rsi_ok and vol_ok and volat_ok
        score = 50.0
        if trend_ok: score += 15.0
        if rsi_ok: score += 15.0
        if vol_ok: score += 10.0
        if volat_ok: score += 10.0

        return should_enter, score, {
            "rsi": round(rsi, 1),
            "vol_ratio": round(vol_ratio, 2),
            "atr_pct": round(atr_pct, 2),
            "atr": atr,
        }

    def _detect_macro_regime(self, n_slice, b_slice, v_slice) -> str:
        if n_slice is None or len(n_slice) < 50:
            return "HIGH_VOLATILITY_UNCERTAIN"
        last_c = float(n_slice["close"].iloc[-1])
        sma20 = float(calculate_sma(n_slice["close"], 20).iloc[-1])
        sma50 = float(calculate_sma(n_slice["close"], 50).iloc[-1])
        sma200 = float(calculate_sma(n_slice["close"], 200).iloc[-1]) if len(n_slice) >= 200 else sma50
        p_close = float(n_slice["close"].iloc[-21]) if len(n_slice) > 20 else last_c
        ret20 = ((last_c - p_close) / p_close) * 100.0

        vix_val = float(v_slice["close"].iloc[-1]) if v_slice is not None and not v_slice.empty else 15.0

        bank_bull = False
        if b_slice is not None and len(b_slice) >= 50:
            b_c = float(b_slice["close"].iloc[-1])
            b_sma = float(calculate_sma(b_slice["close"], 50).iloc[-1])
            bank_bull = b_c > b_sma

        atr14_s = calculate_atr(n_slice["high"], n_slice["low"], n_slice["close"], 14)
        atr14 = float(atr14_s.iloc[-1]) if not atr14_s.empty else (last_c * 0.01)
        atr_pct = (atr14 / last_c) * 100.0

        if vix_val >= 22.0 or atr_pct >= 2.2:
            return "HIGH_VOLATILITY_UNCERTAIN"
        elif last_c > sma20 > sma50 > sma200 and ret20 >= 2.0 and bank_bull:
            return "STRONG_BULLISH"
        elif last_c > sma50 and last_c > sma200 and ret20 > 0:
            return "BULLISH"
        elif last_c < sma20 < sma50 < sma200 and ret20 <= -2.5:
            return "STRONG_BEARISH"
        elif last_c < sma50 and last_c < sma200:
            return "BEARISH"
        else:
            return "SIDEWAYS"

    def get_performance_summary(self) -> Dict[str, Any]:
        """Calculates consolidated performance metrics from closed forward paper trades."""
        trades = self.journal.get_completed_trades()
        account = self.journal.get_account_state()

        if not trades:
            return {
                "total_trades": 0,
                "win_rate_pct": 0.0,
                "profit_factor": 0.0,
                "gross_pnl_inr": 0.0,
                "total_fees_inr": 0.0,
                "net_pnl_inr": 0.0,
                "avg_win_inr": 0.0,
                "avg_loss_inr": 0.0,
                "max_drawdown_pct": 0.0,
                "avg_holding_days": 0.0,
                "virtual_capital": account["virtual_capital"],
                "cash_balance": account["cash_balance"],
            }

        n = len(trades)
        wins = [t for t in trades if t["net_pnl"] > 0]
        losses = [t for t in trades if t["net_pnl"] <= 0]

        win_rate = (len(wins) / n) * 100.0
        tot_gross = sum(t["gross_pnl"] for t in trades)
        tot_fees = sum(t["total_costs"] for t in trades)
        tot_net = sum(t["net_pnl"] for t in trades)

        gross_wins = sum(t["gross_pnl"] for t in wins)
        gross_losses = abs(sum(t["gross_pnl"] for t in losses))
        pf = round(gross_wins / gross_losses, 2) if gross_losses > 0 else 1.0

        avg_win = float(np.mean([t["net_pnl"] for t in wins])) if wins else 0.0
        avg_loss = float(np.mean([t["net_pnl"] for t in losses])) if losses else 0.0
        avg_hold = float(np.mean([t["holding_period_days"] for t in trades]))

        cum_net = np.cumsum([t["net_pnl"] for t in reversed(trades)])
        peak = np.maximum.accumulate(cum_net)
        dd = peak - cum_net
        mdd_pct = round((np.max(dd) / account["virtual_capital"]) * 100.0, 2) if len(dd) > 0 else 0.0

        return {
            "total_trades": n,
            "win_rate_pct": round(win_rate, 2),
            "profit_factor": pf,
            "gross_pnl_inr": round(tot_gross, 2),
            "total_fees_inr": round(tot_fees, 2),
            "net_pnl_inr": round(tot_net, 2),
            "avg_win_inr": round(avg_win, 2),
            "avg_loss_inr": round(avg_loss, 2),
            "max_drawdown_pct": mdd_pct,
            "avg_holding_days": round(avg_hold, 1),
            "virtual_capital": round(account["virtual_capital"], 2),
            "cash_balance": round(account["cash_balance"], 2),
        }
