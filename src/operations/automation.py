"""
Scheduled EOD Automation Runner (Phase 12I).
Manages optional end-of-day scheduled execution after the official NSE closing session.
Confirms post-settlement timing (after 16:00 IST), checks exchange calendar,
prevents duplicate runs with execution locks, and records persistent automation logs.
"""

from typing import Dict, Any, Optional
import os
import json
from datetime import datetime, date
from zoneinfo import ZoneInfo

from src.operations.calendar import NSEMarketCalendar, IST, NSE_EOD_SETTLEMENT
from src.operations.workflow import DailyForwardOperationsWorkflow


class ScheduledEODRunner:
    """Manages scheduled daily forward operations after NSE market closure."""

    DEFAULT_LOG_PATH = "data/phase12i/automation_log.json"

    def __init__(
        self,
        log_path: str = DEFAULT_LOG_PATH,
        workflow: Optional[DailyForwardOperationsWorkflow] = None,
    ):
        self.log_path = log_path
        self.workflow = workflow or DailyForwardOperationsWorkflow()
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)

    def _load_run_history(self) -> Dict[str, Any]:
        if os.path.exists(self.log_path):
            try:
                with open(self.log_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}

    def _save_run_history(self, history: Dict[str, Any]):
        with open(self.log_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    def run_scheduled_eod(
        self,
        target_date_str: Optional[str] = None,
        check_time_of_day: bool = True,
        force_rerun: bool = False,
    ) -> Dict[str, Any]:
        """Executes automated scheduled EOD workflow with safety guards."""
        now_ist = datetime.now(IST)
        target_date = target_date_str or str(now_ist.date())
        history = self._load_run_history()

        # 1. Duplicate Run Prevention (Idempotency)
        if not force_rerun and target_date in history:
            prev_run = history[target_date]
            if prev_run.get("status") in ("SUCCESS_WITH_SIGNALS", "SUCCESS_NO_SIGNAL", "MARKET_CLOSED"):
                return {
                    "status": "SKIPPED_DUPLICATE",
                    "target_date": target_date,
                    "message": f"Session {target_date} was already executed at {prev_run.get('timestamp')}.",
                    "previous_status": prev_run.get("status"),
                }

        # 2. Market Calendar Verification
        if not NSEMarketCalendar.is_trading_session(target_date):
            desc = NSEMarketCalendar.get_session_description(target_date)
            res = {
                "status": "MARKET_CLOSED",
                "target_date": target_date,
                "timestamp": now_ist.isoformat(),
                "message": f"Market closed: {desc}. Automated EOD run skipped.",
            }
            history[target_date] = res
            self._save_run_history(history)
            return res

        # 3. Post-Settlement Time Check (Only if running for today)
        if check_time_of_day and target_date == str(now_ist.date()):
            if now_ist.time() < NSE_EOD_SETTLEMENT:
                return {
                    "status": "PRE_SETTLEMENT",
                    "target_date": target_date,
                    "timestamp": now_ist.isoformat(),
                    "message": f"Current time ({now_ist.strftime('%H:%M:%S')} IST) is before official EOD settlement (16:00:00 IST). Ingestion delayed.",
                }

        # 4. Trigger Daily Operational Workflow
        workflow_res = self.workflow.execute_daily_operations(target_date)

        # 5. Record Run in Persistent Automation Log
        log_entry = {
            "timestamp": now_ist.isoformat(),
            "target_date": target_date,
            "status": workflow_res.get("status"),
            "regime": workflow_res.get("regime"),
            "signals_generated": workflow_res.get("signals_generated", 0),
            "trades_opened": workflow_res.get("trades_opened", 0),
            "trades_closed": workflow_res.get("trades_closed", 0),
            "message": workflow_res.get("message", ""),
        }
        history[target_date] = log_entry
        self._save_run_history(history)

        return workflow_res
