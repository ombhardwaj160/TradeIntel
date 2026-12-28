"""
Local Persistent Alert Engine.
Manages diagnostic alerts across 9 categories without external messaging dependencies:
- NEW SIGNAL
- POSITION RISK
- STOP-LOSS EVENT
- TARGET EVENT
- DATA UNAVAILABLE
- MARKET REGIME CHANGE
- STRATEGY DEGRADATION
- COST MODEL WARNING
- MANIFEST INTEGRITY WARNING
"""

import os
import sys
import sqlite3
from datetime import datetime
from typing import Dict, Any, List, Optional

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.analysis.forward_paper_trading import DB_PATH


class AlertEngine:
    """Manages persistent, deduplicated diagnostic alerts in SQLite."""

    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_alerts_table()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_alerts_table(self):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    category TEXT NOT NULL,
                    severity TEXT NOT NULL, -- INFO, WARNING, CRITICAL
                    title TEXT NOT NULL,
                    message TEXT NOT NULL,
                    entity_id TEXT,
                    is_acknowledged INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL,
                    UNIQUE(category, entity_id, title)
                )
            """)
            conn.commit()

    def post_alert(self, category: str, severity: str, title: str, message: str, entity_id: str = "") -> bool:
        """Idempotently posts an alert. Returns True if inserted, False if already exists (deduplicated)."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            try:
                cursor.execute("""
                    INSERT INTO alerts (category, severity, title, message, entity_id, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (category, severity, title, message, entity_id, datetime.now().isoformat()))
                conn.commit()
                return True
            except sqlite3.IntegrityError:
                # Deduplicated: already logged
                return False

    def get_recent_alerts(self, limit: int = 50, unacknowledged_only: bool = False) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            query = "SELECT * FROM alerts"
            if unacknowledged_only:
                query += " WHERE is_acknowledged = 0"
            query += " ORDER BY id DESC LIMIT ?"
            cursor.execute(query, (limit,))
            return [dict(r) for r in cursor.fetchall()]

    def acknowledge_alert(self, alert_id: int):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("UPDATE alerts SET is_acknowledged = 1 WHERE id = ?", (alert_id,))
            conn.commit()

    def clear_all_alerts(self):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM alerts")
            conn.commit()
