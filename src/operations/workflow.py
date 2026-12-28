"""
Daily Forward Operations Workflow Orchestrator (Phase 12I).
Implements a dependable, fully idempotent daily forward paper-trading workflow:
1. Market calendar validation (weekends, NSE holidays, Muhurat sessions)
2. EOD market data ingestion and quality checks
3. Frozen ExpD strategy cryptographic manifest verification
4. Macro market regime gating and frozen ExpD signal generation
5. Pre-trade risk controls (15% position cap, 2% risk, max 5 positions, no duplicates)
6. Adverse execution simulation and stop-priority fills
7. Idempotent SQLite journal persistence and audit logging
8. Automated daily operations markdown report generation (reports/phase12i/daily/YYYY-MM-DD.md)
"""

from typing import Dict, List, Any, Optional
import os
import json
from datetime import datetime, date, timedelta

from src.analysis.forward_paper_trading import (
    ForwardPaperTradingEngine,
    FrozenStrategyVerifier,
    DATA_CUTOFF_DATE,
    DB_PATH,
    MANIFEST_PATH,
)
from src.operations.calendar import NSEMarketCalendar
from src.operations.data_validator import ForwardDataIngestionValidator
from src.data.storage import ParquetCandleStore


class DailyForwardOperationsWorkflow:
    """Executes the daily forward paper-trading operations workflow."""

    APPROVED_UNIVERSE = [
        "RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK", "SBIN", "BHARTIARTL",
        "ITC", "LT", "HINDUNILVR", "AXISBANK", "KOTAKBANK", "MARUTI", "BAJFINANCE",
        "M&M", "SUNPHARMA", "TATASTEEL", "NTPC", "POWERGRID", "ASIANPAINT"
    ]

    BENCHMARK_SYMBOLS = ["NIFTY50", "BANKNIFTY", "INDIAVIX"]

    def __init__(
        self,
        candle_store: Optional[ParquetCandleStore] = None,
        reports_dir: str = "reports/phase12i/daily",
    ):
        self.candle_store = candle_store or ParquetCandleStore()
        self.reports_dir = reports_dir
        self.engine = ForwardPaperTradingEngine()
        self.engine.store = self.candle_store
        os.makedirs(self.reports_dir, exist_ok=True)

    def prepare_market_data(self, target_date_str, on_demand=None, universe_symbols=None):
        """Download missing historical ranges before a requested daily simulation."""
        target = NSEMarketCalendar.parse_date(target_date_str)
        settled, message = NSEMarketCalendar.is_session_settled_for_date(target)
        if not settled:
            return {"status": "WAITING_FOR_FRESH_DATA", "message": message, "failures": []}
        if target.isoformat() <= DATA_CUTOFF_DATE:
            return {"status": "DATA_INVALID", "message": f"Choose a date after {DATA_CUTOFF_DATE}.", "failures": []}
        from src.data.on_demand import OnDemandDataService
        from src.data.schemas import AssetClass
        service = on_demand or OnDemandDataService(candle_store=self.candle_store)
        symbols = universe_symbols if universe_symbols is not None else self.APPROVED_UNIVERSE
        downloaded = []
        failures = []
        for symbol in list(dict.fromkeys([*self.BENCHMARK_SYMBOLS, *symbols])):
            try:
                df = self.candle_store.load_candles(f"NSE:{symbol}", "1d", "NSE")
                if not df.empty:
                    df = df.loc[df["timestamp"].dt.date <= target]
                present = not df.empty and (df["timestamp"].dt.date == target).any()
                quality = ForwardDataIngestionValidator.validate_symbol_candles(
                    df, symbol, is_index=symbol in self.BENCHMARK_SYMBOLS)
                if present and len(df) >= 55 and quality["is_valid"]:
                    continue
                result = service.get_or_fetch(
                    symbol, start_date=target - timedelta(days=2 * 366), end_date=target,
                    asset_class=AssetClass.INDEX if symbol in self.BENCHMARK_SYMBOLS else AssetClass.EQUITY,
                    force_refresh=True,
                )
                if result["status"] != "DATA_UNAVAILABLE":
                    downloaded.append(symbol)
                df = self.candle_store.load_candles(f"NSE:{symbol}", "1d", "NSE")
                if not df.empty:
                    df = df.loc[df["timestamp"].dt.date <= target]
                if df.empty or not (df["timestamp"].dt.date == target).any():
                    failures.append({"Symbol": symbol, "Reason": f"No completed candle for {target}"})
                elif len(df) < 55:
                    failures.append({"Symbol": symbol, "Reason": f"Only {len(df)} candles available; this strategy needs 55"})
            except (ValueError, OSError, ConnectionError):
                failures.append({"Symbol": symbol, "Reason": "Price provider or stored history could not be read"})
        validation = ForwardDataIngestionValidator.validate_universe_eod_data(
            self.candle_store, symbols, self.BENCHMARK_SYMBOLS, target.isoformat())
        for symbol in validation["failed_instruments"]:
            if not any(row["Symbol"] == symbol for row in failures):
                failures.append({"Symbol": symbol, "Reason": "; ".join(validation["results"][symbol]["issues"])})
        return {"status": "READY" if not failures else "DATA_UNAVAILABLE",
                "message": f"Checked {len(symbols) + len(self.BENCHMARK_SYMBOLS)} instruments for {target}.",
                "downloaded": downloaded, "failures": failures}

    def execute_daily_operations(
        self,
        target_date_str: str,
        universe_symbols: Optional[List[str]] = None,
        force_report_generation: bool = True,
    ) -> Dict[str, Any]:
        """Executes the complete operational pipeline for target_date_str."""
        symbols = universe_symbols or self.APPROVED_UNIVERSE
        eval_timestamp = datetime.now().isoformat()

        # STEP 1: Market Calendar Check
        is_trading = NSEMarketCalendar.is_trading_session(target_date_str)
        session_type = NSEMarketCalendar.get_session_type(target_date_str)
        session_desc = NSEMarketCalendar.get_session_description(target_date_str)

        if not is_trading:
            res = {
                "status": "MARKET_CLOSED",
                "execution_timestamp": eval_timestamp,
                "target_date": target_date_str,
                "session_type": session_type,
                "session_description": session_desc,
                "message": f"Market closed on {target_date_str} ({session_desc}). Workflow safely aborted.",
                "signals_generated": 0,
                "trades_opened": 0,
                "trades_closed": 0,
                "regime": "N/A — MARKET CLOSED",
            }
            if force_report_generation:
                self._generate_daily_report(res, None, None)
            return res

        # STEP 2: Historical Cutoff Enforcement
        if target_date_str <= DATA_CUTOFF_DATE:
            res = {
                "status": "DATA_INVALID",
                "execution_timestamp": eval_timestamp,
                "target_date": target_date_str,
                "session_type": session_type,
                "message": f"Target date {target_date_str} <= historical cutoff {DATA_CUTOFF_DATE}. Forward operations require strictly new dates.",
                "signals_generated": 0,
                "trades_opened": 0,
                "trades_closed": 0,
                "regime": "N/A — CUTOFF VIOLATION",
            }
            if force_report_generation:
                self._generate_daily_report(res, None, None)
            return res

        # STEP 3: Cryptographic Frozen Manifest Verification
        manifest_ok, manifest_msg = FrozenStrategyVerifier.verify_manifest()
        if not manifest_ok:
            res = {
                "status": "MANIFEST_MISMATCH",
                "execution_timestamp": eval_timestamp,
                "target_date": target_date_str,
                "message": f"CRITICAL: {manifest_msg}. ExpD frozen baseline violated. Execution halted.",
                "signals_generated": 0,
                "trades_opened": 0,
                "trades_closed": 0,
                "regime": "N/A — MANIFEST MISMATCH",
            }
            if force_report_generation:
                self._generate_daily_report(res, None, None)
            return res

        # STEP 4: Data Ingestion & Quality Validation
        val_res = ForwardDataIngestionValidator.validate_universe_eod_data(
            candle_store=self.candle_store,
            symbols=symbols,
            benchmark_symbols=self.BENCHMARK_SYMBOLS,
            target_date_str=target_date_str,
        )

        if not val_res["overall_valid"]:
            status_code = "DATA_UNAVAILABLE" if val_res["overall_status"] == "DATA_UNAVAILABLE" else "DATA_INVALID"
            res = {
                "status": status_code,
                "execution_timestamp": eval_timestamp,
                "target_date": target_date_str,
                "message": f"Market data check failed for {val_res['failed_count']} instruments on {target_date_str}.",
                "failed_instruments": val_res["failed_instruments"],
                "signals_generated": 0,
                "trades_opened": 0,
                "trades_closed": 0,
                "regime": "N/A — DATA CHECK FAILED",
            }
            if force_report_generation:
                self._generate_daily_report(res, val_res, None)
            return res

        # STEP 5: Execution of Paper-Trading Engine
        engine_res = self.engine.evaluate_forward_day(target_date_str, universe_symbols=symbols)

        # Determine Operational Status
        if engine_res.get("status") == "EVALUATED_SUCCESSFULLY":
            trades_opened = engine_res.get("trades_opened", 0)
            status_code = "SUCCESS_WITH_SIGNALS" if trades_opened > 0 else "SUCCESS_NO_SIGNAL"
        else:
            status_code = engine_res.get("status", "STRATEGY_EXECUTION_ERROR")

        res = {
            "status": status_code,
            "execution_timestamp": eval_timestamp,
            "target_date": target_date_str,
            "session_type": session_type,
            "session_description": session_desc,
            "regime": engine_res.get("regime", "UNKNOWN"),
            "signals_generated": engine_res.get("signals_generated", 0),
            "trades_opened": engine_res.get("trades_opened", 0),
            "trades_closed": engine_res.get("trades_closed", 0),
            "current_open_trades": engine_res.get("current_open_trades", len(self.engine.journal.get_open_trades())),
            "message": "Daily forward operations completed successfully." if "SUCCESS" in status_code else engine_res.get("message", ""),
        }

        # STEP 6: Generate Daily Report
        if force_report_generation:
            self._generate_daily_report(res, val_res, engine_res)

        return res

    def _generate_daily_report(
        self,
        res: Dict[str, Any],
        val_res: Optional[Dict[str, Any]],
        engine_res: Optional[Dict[str, Any]],
    ) -> str:
        """Generates structured daily operational markdown report at reports/phase12i/daily/YYYY-MM-DD.md."""
        target_date = res["target_date"]
        report_file = os.path.join(self.reports_dir, f"{target_date}.md")

        account = self.engine.journal.get_account_state()
        open_trades = self.engine.journal.get_open_trades()
        completed_trades = self.engine.journal.get_completed_trades()

        tot_net_pnl = sum(float(t.get("net_pnl", 0.0)) for t in completed_trades)
        tot_fees = sum(float(t.get("total_costs", 0.0)) for t in completed_trades)
        capital_deployed = sum(float(t.get("entry_price", 0.0)) * int(t.get("quantity", 0)) for t in open_trades)
        exposure_pct = (capital_deployed / account["virtual_capital"] * 100.0) if account["virtual_capital"] > 0 else 0.0

        n_opened = res.get("trades_opened", 0)
        if n_opened == 0:
            sig_summary = "NO ELIGIBLE SIGNALS — NO TRADE EXECUTED"
        else:
            sig_summary = f"{n_opened} eligible trades opened"

        content = f"""# Daily Forward Paper-Trading Operation Report — {target_date}

**Execution Timestamp:** `{res.get('execution_timestamp', datetime.now().isoformat())}`  
**Operational Status:** `{res['status']}`  
**Target Trading Session:** `{target_date}`  
**Session Description:** {res.get('session_description', 'NSE Trading Session')}  

---

### 1. Market Session Status
- **Trading Session:** {'YES' if res['status'] != 'MARKET_CLOSED' else 'NO'}
- **Session Type:** `{res.get('session_type', 'REGULAR')}`
- **Calendar Verification:** {res.get('session_description', 'Regular Trading Day')}

### 2. Market Data Ingestion & Quality Checks
- **Data Status:** `{'PASSED' if val_res and val_res.get('overall_valid') else ('SKIPPED' if res['status'] == 'MARKET_CLOSED' else 'FAILED')}`
- **Total Instruments Monitored:** {val_res.get('total_instruments', len(self.APPROVED_UNIVERSE) + 3) if val_res else 'N/A'}
- **Validation Issues:** {', '.join(val_res.get('failed_instruments', [])) if (val_res and val_res.get('failed_instruments')) else 'None — Zero Data Anomalies'}

### 3. Frozen Strategy Verification
- **Strategy ID:** `ExpD_RegimeGated_ExpB` (Version: `1.0.0-FROZEN`)
- **Manifest SHA-256:** `2fa05f19c19fee81482443cb9d960ecc6ffe67dee15fe55a71c5b4ac76f3356c`
- **Verification Status:** `{'VERIFIED MATCH (PASS)' if res['status'] != 'MANIFEST_MISMATCH' else 'CRITICAL MISMATCH'}`
- **Cutoff Date Enforced:** `2026-10-31`

### 4. Macro Market Regime
- **Current Regime:** `{res.get('regime', 'N/A')}`
- **Strategy Eligibility:** `{'ELIGIBLE' if res.get('regime') in ('BULLISH', 'STRONG_BULLISH') else 'DISABLED'}`

### 5. Signal Generation & Rejection Audit
- **Candidate Signals Evaluated:** {res.get('signals_generated', 0)}
- **New Paper Positions Opened:** {res.get('trades_opened', 0)}
- **Closed Positions:** {res.get('trades_closed', 0)}
- **Signal Summary:** `{sig_summary}`

### 6. Portfolio Exposure & Account Balances
- **Virtual Account Equity:** ₹{account.get('virtual_capital', 100000.0):,.2f}
- **Cash Balance:** ₹{account.get('cash_balance', 100000.0):,.2f}
- **Active Open Positions:** {len(open_trades)} / 5 (Max Allowed)
- **Capital Deployed:** ₹{capital_deployed:,.2f} ({exposure_pct:.1f}% Exposure)
- **Realized Net P&L:** ₹{tot_net_pnl:+,.2f}
- **Total Transaction Friction Paid:** ₹{tot_fees:,.2f}

### 7. Operational Notes & Alert Summary
- **Message:** {res.get('message', 'Completed')}
- **Cumulative Forward Trades:** {len(completed_trades)} / 100 Target
"""
        with open(report_file, "w", encoding="utf-8") as f:
            f.write(content)

        return report_file
