"""Persistent immutable journal and audit trail for Paper Trading in SQLite."""

import sqlite3
import json
from pathlib import Path
from typing import List, Optional, Dict, Any
from datetime import datetime, timezone
import pandas as pd
import numpy as np

import config.settings as _settings
from src.paper_trading.models import (
    SignalRecord,
    PaperOrder,
    PaperPosition,
    PortfolioSnapshot,
    PaperIncident,
    SignalAction,
    OrderStatus,
)
from src.data.schemas import Timeframe, Exchange
from src.risk.models import TradeDirection
from src.backtesting.execution import ExitReason
from src.ml.prediction import PredictionStatus
from src.ml.targets import PriceDirection
from src.paper_trading.market_session import FreshnessStatus


class PaperJournal:
    """SQLite-backed persistent store for paper signals, orders, positions, and snapshots."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = Path(db_path) if db_path is not None else Path(_settings.DATABASE_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        """Create paper trading schemas if they do not exist."""
        with self._get_connection() as conn:
            cursor = conn.cursor()

            # 1. Signals table
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS paper_signals (
                    signal_id TEXT PRIMARY KEY,
                    decision_timestamp TEXT NOT NULL,
                    latest_candle_timestamp TEXT NOT NULL,
                    instrument_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    exchange TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    horizon_bars INTEGER NOT NULL,
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    dataset_manifest_id TEXT,
                    is_experimental INTEGER NOT NULL,
                    prob_up REAL NOT NULL,
                    prob_down REAL NOT NULL,
                    prob_sideways REAL NOT NULL,
                    predicted_direction TEXT NOT NULL,
                    prediction_status TEXT NOT NULL,
                    data_freshness TEXT NOT NULL,
                    is_synthetic INTEGER NOT NULL,
                    action TEXT NOT NULL,
                    rejection_reasons TEXT NOT NULL,
                    entry_reference_price REAL NOT NULL,
                    proposed_stop_loss REAL,
                    proposed_target REAL,
                    suggested_quantity INTEGER NOT NULL,
                    risk_per_trade_inr REAL NOT NULL,
                    estimated_costs REAL NOT NULL,
                    risk_reward_ratio REAL NOT NULL,
                    trend_regime TEXT NOT NULL,
                    rsi_14 REAL,
                    atr_14 REAL,
                    support_zone REAL,
                    resistance_zone REAL,
                    UNIQUE(instrument_id, latest_candle_timestamp, model_name, model_version)
                )
                """
            )

            # 2. Orders table
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS paper_orders (
                    order_id TEXT PRIMARY KEY,
                    signal_id TEXT NOT NULL,
                    instrument_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    quantity INTEGER NOT NULL,
                    entry_reference_price REAL NOT NULL,
                    stop_loss REAL NOT NULL,
                    target REAL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    fill_timestamp TEXT,
                    fill_price REAL,
                    commission_paid REAL NOT NULL,
                    rejection_reason TEXT
                )
                """
            )

            # 3. Positions / Trades table
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS paper_trades (
                    position_id TEXT PRIMARY KEY,
                    signal_id TEXT NOT NULL,
                    instrument_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    quantity INTEGER NOT NULL,
                    entry_price REAL NOT NULL,
                    entry_timestamp TEXT NOT NULL,
                    stop_loss REAL NOT NULL,
                    target REAL,
                    current_price REAL NOT NULL,
                    cost_basis REAL NOT NULL,
                    total_costs_paid REAL NOT NULL,
                    unrealized_pnl REAL NOT NULL,
                    realized_pnl REAL NOT NULL,
                    is_open INTEGER NOT NULL,
                    exit_price REAL,
                    exit_timestamp TEXT,
                    exit_reason TEXT,
                    holding_bars INTEGER NOT NULL
                )
                """
            )

            # 4. Snapshots table
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS paper_snapshots (
                    snapshot_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    virtual_capital REAL NOT NULL,
                    cash_balance REAL NOT NULL,
                    invested_capital REAL NOT NULL,
                    unrealized_pnl REAL NOT NULL,
                    realized_pnl REAL NOT NULL,
                    total_equity REAL NOT NULL,
                    total_costs_paid REAL NOT NULL,
                    current_drawdown_pct REAL NOT NULL,
                    open_positions_count INTEGER NOT NULL
                )
                """
            )

            # 5. Incidents table
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS paper_incidents (
                    incident_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    instrument_id TEXT NOT NULL,
                    incident_type TEXT NOT NULL,
                    message TEXT NOT NULL
                )
                """
            )

            # 6. Shadow Forecasts table (Isolated from orders & experiment)
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS paper_forecasts (
                    forecast_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    latest_candle_timestamp TEXT,
                    instrument_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    horizon_bars INTEGER NOT NULL,
                    reference_price REAL NOT NULL,
                    predicted_return_pct REAL NOT NULL,
                    indicative_future_price REAL NOT NULL,
                    lower_bound REAL NOT NULL,
                    upper_bound REAL NOT NULL,
                    target_price REAL,
                    downside_threshold REAL,
                    prob_target_hit REAL,
                    prob_downside_hit REAL,
                    prob_target_before_downside REAL,
                    prob_neither_hit REAL,
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    is_evaluated INTEGER NOT NULL DEFAULT 0,
                    realized_return_pct REAL,
                    realized_price REAL,
                    target_reached INTEGER,
                    prediction_error REAL
                )
                """
            )
            conn.commit()

    # --- Signals ---

    def record_signal(self, signal: SignalRecord) -> bool:
        """Persist a signal record idempotently. Returns True if saved, False if duplicate."""
        query = """
        INSERT OR IGNORE INTO paper_signals (
            signal_id, decision_timestamp, latest_candle_timestamp, instrument_id,
            symbol, exchange, timeframe, horizon_bars, model_name, model_version,
            dataset_manifest_id, is_experimental, prob_up, prob_down, prob_sideways,
            predicted_direction, prediction_status, data_freshness, is_synthetic,
            action, rejection_reasons, entry_reference_price, proposed_stop_loss,
            proposed_target, suggested_quantity, risk_per_trade_inr, estimated_costs,
            risk_reward_ratio, trend_regime, rsi_14, atr_14, support_zone, resistance_zone
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                query,
                (
                    signal.signal_id,
                    signal.decision_timestamp.isoformat(),
                    signal.latest_candle_timestamp,
                    signal.instrument_id,
                    signal.symbol,
                    signal.exchange.value if hasattr(signal.exchange, "value") else str(signal.exchange),
                    signal.timeframe.value if hasattr(signal.timeframe, "value") else str(signal.timeframe),
                    signal.horizon_bars,
                    signal.model_name,
                    signal.model_version,
                    signal.dataset_manifest_id,
                    1 if signal.is_experimental else 0,
                    signal.prob_up,
                    signal.prob_down,
                    signal.prob_sideways,
                    signal.predicted_direction.value if hasattr(signal.predicted_direction, "value") else str(signal.predicted_direction),
                    signal.prediction_status.value if hasattr(signal.prediction_status, "value") else str(signal.prediction_status),
                    signal.data_freshness.value if hasattr(signal.data_freshness, "value") else str(signal.data_freshness),
                    1 if signal.is_synthetic else 0,
                    signal.action.value if hasattr(signal.action, "value") else str(signal.action),
                    json.dumps(signal.rejection_reasons),
                    signal.entry_reference_price,
                    signal.proposed_stop_loss,
                    signal.proposed_target,
                    signal.suggested_quantity,
                    signal.risk_per_trade_inr,
                    signal.estimated_costs,
                    signal.risk_reward_ratio,
                    signal.trend_regime,
                    signal.rsi_14,
                    signal.atr_14,
                    signal.support_zone,
                    signal.resistance_zone,
                ),
            )
            conn.commit()
            return cursor.rowcount > 0

    def get_signals(self, limit: int = 100) -> List[SignalRecord]:
        """Retrieve recent signals."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM paper_signals ORDER BY decision_timestamp DESC LIMIT ?", (limit,))
            rows = cursor.fetchall()

            res: List[SignalRecord] = []
            for r in rows:
                res.append(
                    SignalRecord(
                        signal_id=r["signal_id"],
                        decision_timestamp=datetime.fromisoformat(r["decision_timestamp"]),
                        latest_candle_timestamp=r["latest_candle_timestamp"],
                        instrument_id=r["instrument_id"],
                        symbol=r["symbol"],
                        exchange=Exchange(r["exchange"]),
                        timeframe=Timeframe(r["timeframe"]),
                        horizon_bars=r["horizon_bars"],
                        model_name=r["model_name"],
                        model_version=r["model_version"],
                        dataset_manifest_id=r["dataset_manifest_id"],
                        is_experimental=bool(r["is_experimental"]),
                        prob_up=r["prob_up"],
                        prob_down=r["prob_down"],
                        prob_sideways=r["prob_sideways"],
                        predicted_direction=PriceDirection(r["predicted_direction"]),
                        prediction_status=PredictionStatus(r["prediction_status"]),
                        data_freshness=FreshnessStatus(r["data_freshness"]),
                        is_synthetic=bool(r["is_synthetic"]),
                        action=SignalAction(r["action"]),
                        rejection_reasons=json.loads(r["rejection_reasons"]),
                        entry_reference_price=r["entry_reference_price"],
                        proposed_stop_loss=r["proposed_stop_loss"],
                        proposed_target=r["proposed_target"],
                        suggested_quantity=r["suggested_quantity"],
                        risk_per_trade_inr=r["risk_per_trade_inr"],
                        estimated_costs=r["estimated_costs"],
                        risk_reward_ratio=r["risk_reward_ratio"],
                        trend_regime=r["trend_regime"],
                        rsi_14=r["rsi_14"],
                        atr_14=r["atr_14"],
                        support_zone=r["support_zone"],
                        resistance_zone=r["resistance_zone"],
                    )
                )
            return res

    # --- Orders ---

    def record_order(self, order: PaperOrder) -> None:
        """Insert or replace an order record."""
        query = """
        INSERT OR REPLACE INTO paper_orders (
            order_id, signal_id, instrument_id, symbol, direction,
            quantity, entry_reference_price, stop_loss, target, status,
            created_at, fill_timestamp, fill_price, commission_paid, rejection_reason
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        with self._get_connection() as conn:
            conn.execute(
                query,
                (
                    order.order_id,
                    order.signal_id,
                    order.instrument_id,
                    order.symbol,
                    order.direction.value if hasattr(order.direction, "value") else str(order.direction),
                    order.quantity,
                    order.entry_reference_price,
                    order.stop_loss,
                    order.target,
                    order.status.value if hasattr(order.status, "value") else str(order.status),
                    order.created_at.isoformat(),
                    order.fill_timestamp,
                    order.fill_price,
                    order.commission_paid,
                    order.rejection_reason,
                ),
            )
            conn.commit()

    def get_pending_orders(self) -> List[PaperOrder]:
        """Fetch all orders currently in PENDING state."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM paper_orders WHERE status = 'PENDING'")
            rows = cursor.fetchall()
            return [
                PaperOrder(
                    order_id=r["order_id"],
                    signal_id=r["signal_id"],
                    instrument_id=r["instrument_id"],
                    symbol=r["symbol"],
                    direction=TradeDirection(r["direction"]),
                    quantity=r["quantity"],
                    entry_reference_price=r["entry_reference_price"],
                    stop_loss=r["stop_loss"],
                    target=r["target"],
                    status=OrderStatus(r["status"]),
                    created_at=datetime.fromisoformat(r["created_at"]),
                    fill_timestamp=r["fill_timestamp"],
                    fill_price=r["fill_price"],
                    commission_paid=r["commission_paid"],
                    rejection_reason=r["rejection_reason"],
                )
                for r in rows
            ]

    # --- Positions / Trades ---

    def record_position(self, pos: PaperPosition) -> None:
        """Insert or update a simulated position."""
        query = """
        INSERT OR REPLACE INTO paper_trades (
            position_id, signal_id, instrument_id, symbol, direction,
            quantity, entry_price, entry_timestamp, stop_loss, target,
            current_price, cost_basis, total_costs_paid, unrealized_pnl,
            realized_pnl, is_open, exit_price, exit_timestamp, exit_reason, holding_bars
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        with self._get_connection() as conn:
            conn.execute(
                query,
                (
                    pos.position_id,
                    pos.signal_id,
                    pos.instrument_id,
                    pos.symbol,
                    pos.direction.value if hasattr(pos.direction, "value") else str(pos.direction),
                    pos.quantity,
                    pos.entry_price,
                    pos.entry_timestamp,
                    pos.stop_loss,
                    pos.target,
                    pos.current_price,
                    pos.cost_basis,
                    pos.total_costs_paid,
                    pos.unrealized_pnl,
                    pos.realized_pnl,
                    1 if pos.is_open else 0,
                    pos.exit_price,
                    pos.exit_timestamp,
                    pos.exit_reason.value if (pos.exit_reason and hasattr(pos.exit_reason, "value")) else (str(pos.exit_reason) if pos.exit_reason else None),
                    pos.holding_bars,
                ),
            )
            conn.commit()

    def close_dashboard_position(self, position: PaperPosition) -> bool:
        """Apply a manual close once, even if two dashboard sessions submit it."""
        with self._get_connection() as conn:
            result = conn.execute(
                """
                UPDATE paper_trades
                SET current_price = ?, exit_price = ?, exit_timestamp = ?, exit_reason = ?,
                    realized_pnl = ?, unrealized_pnl = 0, total_costs_paid = ?, is_open = 0
                WHERE position_id = ? AND is_open = 1
                """,
                (position.current_price, position.exit_price, position.exit_timestamp,
                 position.exit_reason.value, position.realized_pnl, position.total_costs_paid,
                 position.position_id),
            )
            return result.rowcount == 1

    def get_positions(self, open_only: bool = False) -> List[PaperPosition]:
        """Fetch positions."""
        cond = "WHERE is_open = 1" if open_only else ""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(f"SELECT * FROM paper_trades {cond} ORDER BY entry_timestamp DESC")
            rows = cursor.fetchall()
            return [
                PaperPosition(
                    position_id=r["position_id"],
                    signal_id=r["signal_id"],
                    instrument_id=r["instrument_id"],
                    symbol=r["symbol"],
                    direction=TradeDirection(r["direction"]),
                    quantity=r["quantity"],
                    entry_price=r["entry_price"],
                    entry_timestamp=r["entry_timestamp"],
                    stop_loss=r["stop_loss"],
                    target=r["target"],
                    current_price=r["current_price"],
                    cost_basis=r["cost_basis"],
                    total_costs_paid=r["total_costs_paid"],
                    unrealized_pnl=r["unrealized_pnl"],
                    realized_pnl=r["realized_pnl"],
                    is_open=bool(r["is_open"]),
                    exit_price=r["exit_price"],
                    exit_timestamp=r["exit_timestamp"],
                    exit_reason=ExitReason(r["exit_reason"]) if r["exit_reason"] else None,
                    holding_bars=r["holding_bars"],
                )
                for r in rows
            ]

    # --- Snapshots ---

    def record_snapshot(self, snap: PortfolioSnapshot) -> None:
        """Insert a portfolio snapshot."""
        query = """
        INSERT OR REPLACE INTO paper_snapshots (
            snapshot_id, timestamp, virtual_capital, cash_balance,
            invested_capital, unrealized_pnl, realized_pnl, total_equity,
            total_costs_paid, current_drawdown_pct, open_positions_count
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        with self._get_connection() as conn:
            conn.execute(
                query,
                (
                    snap.snapshot_id,
                    snap.timestamp.isoformat(),
                    snap.virtual_capital,
                    snap.cash_balance,
                    snap.invested_capital,
                    snap.unrealized_pnl,
                    snap.realized_pnl,
                    snap.total_equity,
                    snap.total_costs_paid,
                    snap.current_drawdown_pct,
                    snap.open_positions_count,
                ),
            )
            conn.commit()

    def get_snapshots(self) -> List[PortfolioSnapshot]:
        """Fetch all portfolio snapshots chronologically."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM paper_snapshots ORDER BY timestamp ASC")
            rows = cursor.fetchall()
            return [
                PortfolioSnapshot(
                    snapshot_id=r["snapshot_id"],
                    timestamp=datetime.fromisoformat(r["timestamp"]),
                    virtual_capital=r["virtual_capital"],
                    cash_balance=r["cash_balance"],
                    invested_capital=r["invested_capital"],
                    unrealized_pnl=r["unrealized_pnl"],
                    realized_pnl=r["realized_pnl"],
                    total_equity=r["total_equity"],
                    total_costs_paid=r["total_costs_paid"],
                    current_drawdown_pct=r["current_drawdown_pct"],
                    open_positions_count=r["open_positions_count"],
                )
                for r in rows
            ]

    # --- Incidents ---

    def record_incident(self, incident: PaperIncident) -> None:
        """Insert an incident into the journal."""
        query = "INSERT INTO paper_incidents (incident_id, timestamp, instrument_id, incident_type, message) VALUES (?, ?, ?, ?, ?)"
        with self._get_connection() as conn:
            conn.execute(
                query,
                (
                    incident.incident_id,
                    incident.timestamp.isoformat(),
                    incident.instrument_id,
                    incident.incident_type,
                    incident.message,
                ),
            )
            conn.commit()

    # --- Export Utilities ---

    def export_to_csv(self, table_name: str, target_path: Path) -> Path:
        """Export any journal table directly to a local CSV file."""
        target_path = Path(target_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with self._get_connection() as conn:
            df = pd.read_sql_query(f"SELECT * FROM {table_name}", conn)
            df.to_csv(str(target_path), index=False)
        return target_path

    def export_to_json(self, table_name: str, target_path: Path) -> Path:
        """Export any journal table directly to a local JSON file."""
        target_path = Path(target_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with self._get_connection() as conn:
            df = pd.read_sql_query(f"SELECT * FROM {table_name}", conn)
            df.to_json(str(target_path), orient="records", indent=2)
        return target_path

    # --- Shadow-Mode Price Forecasts ---

    def record_forecast(self, forecast_dict: Dict[str, Any]) -> bool:
        """Persist a shadow-mode price forecast record. Returns True if recorded."""
        query = """
        INSERT OR IGNORE INTO paper_forecasts (
            forecast_id, created_at, latest_candle_timestamp, instrument_id, symbol, horizon_bars,
            reference_price, predicted_return_pct, indicative_future_price,
            lower_bound, upper_bound, target_price, downside_threshold,
            prob_target_hit, prob_downside_hit, prob_target_before_downside,
            prob_neither_hit, model_name, model_version, is_evaluated
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                query,
                (
                    forecast_dict["forecast_id"],
                    forecast_dict["created_at"],
                    forecast_dict.get("latest_candle_timestamp") or forecast_dict["created_at"],
                    forecast_dict["instrument_id"],
                    forecast_dict["symbol"],
                    int(forecast_dict["horizon_bars"]),
                    float(forecast_dict["reference_price"]),
                    float(forecast_dict["predicted_return_pct"]),
                    float(forecast_dict["indicative_future_price"]),
                    float(forecast_dict["lower_bound"]),
                    float(forecast_dict["upper_bound"]),
                    float(forecast_dict["target_price"]) if forecast_dict.get("target_price") is not None else None,
                    float(forecast_dict["downside_threshold"]) if forecast_dict.get("downside_threshold") is not None else None,
                    float(forecast_dict["prob_target_hit"]) if forecast_dict.get("prob_target_hit") is not None else None,
                    float(forecast_dict["prob_downside_hit"]) if forecast_dict.get("prob_downside_hit") is not None else None,
                    float(forecast_dict["prob_target_before_downside"]) if forecast_dict.get("prob_target_before_downside") is not None else None,
                    float(forecast_dict["prob_neither_hit"]) if forecast_dict.get("prob_neither_hit") is not None else None,
                    forecast_dict["model_name"],
                    forecast_dict["model_version"],
                    0,
                ),
            )
            saved = cursor.rowcount > 0
            conn.commit()
            return saved

    def get_forecasts(self, limit: int = 50, instrument_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Retrieve stored shadow forecasts ordered chronologically."""
        query = "SELECT * FROM paper_forecasts"
        params = []
        if instrument_id:
            query += " WHERE instrument_id = ?"
            params.append(instrument_id)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)

        with self._get_connection() as conn:
            cursor = conn.cursor()
            rows = cursor.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def evaluate_expired_forecasts(self, candles_by_instrument: Dict[str, pd.DataFrame]) -> int:
        """Evaluate pending shadow forecasts whose horizon has elapsed."""
        evaluated_count = 0
        with self._get_connection() as conn:
            cursor = conn.cursor()
            rows = cursor.execute("SELECT * FROM paper_forecasts WHERE is_evaluated = 0").fetchall()

            for row in rows:
                inst_id = row["instrument_id"]
                df = candles_by_instrument.get(inst_id)
                if df is None or df.empty:
                    continue

                h = row["horizon_bars"]
                ref_time = row["latest_candle_timestamp"] if row["latest_candle_timestamp"] else row["created_at"]
                ref_price = row["reference_price"]
                pred_ret = row["predicted_return_pct"]
                tgt_price = row["target_price"]

                # Find candles strictly after the reference candle
                ref_dt = pd.to_datetime(ref_time)
                ts_series = pd.to_datetime(df["timestamp"])
                df_after = df[ts_series > ref_dt]
                if len(df_after) >= h:
                    # Horizon has elapsed
                    target_bar = df_after.iloc[h - 1]
                    realized_p = float(target_bar["close"])
                    realized_ret = round(((realized_p - ref_price) / ref_price) * 100.0, 4)
                    pred_err = round(abs(realized_ret - pred_ret), 4)

                    target_hit = 0
                    if tgt_price is not None:
                        # Check if high breached target during the h bars
                        highs_in_window = df_after.iloc[:h]["high"].astype(float).values
                        target_hit = 1 if np.any(highs_in_window >= tgt_price) else 0

                    cursor.execute(
                        """
                        UPDATE paper_forecasts
                        SET is_evaluated = 1,
                            realized_price = ?,
                            realized_return_pct = ?,
                            target_reached = ?,
                            prediction_error = ?
                        WHERE forecast_id = ?
                        """,
                        (realized_p, realized_ret, target_hit, pred_err, row["forecast_id"]),
                    )
                    evaluated_count += 1

            conn.commit()
        return evaluated_count
