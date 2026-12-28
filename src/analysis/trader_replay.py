"""Read-only adapter around the vendored NSE Day Trader research skills."""
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json

import numpy as np
import pandas as pd

from src.analysis.stock_outlook import skill_module
from src.operations.calendar import IST, NSEMarketCalendar


def completed_intraday(candles, now):
    if candles.empty:
        return candles.copy()
    frame = candles.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce").dt.tz_convert(IST)
    values = frame[["open", "high", "low", "close", "volume"]].apply(pd.to_numeric, errors="coerce")
    frame[values.columns] = values
    valid = np.isfinite(values).all(axis=1) & frame["timestamp"].notna()
    valid &= (values[["open", "high", "low", "close"]] > 0).all(axis=1) & (values["volume"] >= 0)
    valid &= values["high"] >= values[["open", "low", "close"]].max(axis=1)
    valid &= values["low"] <= values[["open", "high", "close"]].min(axis=1)
    valid &= frame["timestamp"] + pd.Timedelta(minutes=5) <= now
    valid &= (frame["timestamp"].dt.minute % 5 == 0) & (frame["timestamp"].dt.second == 0)
    minutes = frame["timestamp"].dt.hour * 60 + frame["timestamp"].dt.minute
    valid &= minutes.between(9 * 60 + 15, 15 * 60 + 25)
    return frame.loc[valid].sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)


def yahoo_chart(candles, symbol):
    return {"chart": {"result": [{"meta": {"symbol": symbol + ".NS", "dataGranularity": "5m"},
            "timestamp": [int(stamp.timestamp()) for stamp in candles["timestamp"]],
            "indicators": {"quote": [{key: candles[key].astype(float).tolist()
                                         for key in ("open", "high", "low", "close", "volume")}]} }], "error": None}}


def opening_range_signal(candles, symbol, now):
    frame = completed_intraday(candles, now)
    today = frame.loc[frame["timestamp"].dt.date == now.date()] if not frame.empty else frame
    result = {"status": "no-data", "reason": "No completed five-minute candles for this session.",
              "fresh": False, "instruction": "Wait for current five-minute market data."}
    if today.empty:
        return result
    slots = ((today["timestamp"].dt.hour * 60 + today["timestamp"].dt.minute - 555) // 5).tolist()
    if slots != list(range(max(slots) + 1)):
        return dict(result, reason="The intraday feed has missing candles. A trigger cannot be verified.")
    if not NSEMarketCalendar.is_trading_session(now.date()):
        return dict(result, reason="The NSE is closed for this session.")
    if len(today) < 3:
        return dict(result, status="waiting", reason="The first 15-minute opening range is still forming.",
                    instruction="Wait for the 09:15–09:30 opening range to finish.")
    entry = skill_module("trader-in-entry", "entry.py")
    bars = [{"t": int(row.timestamp.timestamp()), "o": row.open, "h": row.high,
             "l": row.low, "c": row.close, "v": row.volume} for row in today.itertuples()]
    utc_now = now.astimezone(timezone.utc).replace(tzinfo=None)
    signal = entry.evaluate({"symbol": symbol, "bars": bars}, utc_now, interval="5m")
    signal.pop("_bars", None)
    signal["fresh"] = (now - today.iloc[-1].timestamp).total_seconds() <= 12 * 60
    signal["data_timestamp"] = today.iloc[-1].timestamp.isoformat()
    level = signal.get("level")
    signal["instruction"] = (f"Wait for a 5-minute candle to close above ₹{level:,.2f}."
                              if level else signal["reason"])
    if signal["status"] == "triggered":
        signal["instruction"] = (f"Trigger confirmed at {signal['trigger']['close_time']} IST, "
                                  f"₹{signal['trigger']['price']:,.2f}.")
        if signal["minutes_since"] > 5:
            signal["instruction"] += " The trigger is old; wait for a new setup."
    if not signal["fresh"]:
        signal["instruction"] = "Refresh the stale intraday feed before assessing an entry."
    return signal


def run_time_machine(candles, symbol, now, source="latest", replays=10000):
    """No network, orders or file writes. The caller supplies observed market bars."""
    frame = completed_intraday(candles, now)
    if frame.empty:
        raise ValueError("No completed five-minute market candles are available.")
    today = frame.loc[frame["timestamp"].dt.date == now.date()]
    if today.empty:
        raise ValueError("No candles for today's session. Refresh during market hours.")
    if (now - today.iloc[-1].timestamp).total_seconds() > 12 * 60:
        raise ValueError("The last completed candle is stale. Refresh before running a current scenario.")
    signal = opening_range_signal(frame, symbol, now)
    if source == "orb":
        if signal["status"] != "triggered":
            raise ValueError(signal["instruction"])
        entry_price, bar = signal["trigger"]["price"], signal["trigger"]["bar_index"]
        opening = signal["opening_range"]
        setup, stop_rule = "orb", "or_mid"
    else:
        row = today.iloc[-1]
        entry_price = float(row.close)
        bar = int((row.timestamp.hour * 60 + row.timestamp.minute - 555) // 5)
        opening, setup, stop_rule = {}, "level", "pct"
    if bar >= 70:
        raise ValueError("No replay window remains before the 15:10 IST exit time.")
    planner = skill_module("trader-in-exit", "exit.py")
    try:
        levels = planner.compute(entry_price, stop_rule, Decimal("1"), "r", Decimal("2"),
                                 or_high=opening.get("high"), or_low=opening.get("low"))
    except planner.PlanError as error:
        raise ValueError(str(error)) from error
    tm = skill_module("trader-in-timemachine", "timemachine.py")
    raw_plan = {"symbol": symbol, "date": now.date().isoformat(), "entry": float(levels["entry"]),
                "stop": float(levels["stop"]), "target": float(levels["target"]), "entry_bar": bar,
                "opening_range": opening, "setup": setup, "stop_rule": stop_rule, "flat_by": "15:10"}
    try:
        plan = tm.normalize_plan(raw_plan)
        result = tm.time_machine(json.dumps(yahoo_chart(frame, symbol)), plan,
                                 now.astimezone(timezone.utc).replace(tzinfo=None),
                                 replays=replays, seed=19, until="15:10", source="YFINANCE · observed 5m candles")
    except tm.TMError as error:
        raise ValueError(str(error)) from error
    # The upstream tool simulates from the plan time even if later bars have
    # already resolved it. Keep that replay, but explicitly expose known outcomes.
    observed_after_entry = today.loc[(today["timestamp"].dt.hour * 60 + today["timestamp"].dt.minute - 555) // 5 > bar]
    settled = None
    for row in observed_after_entry.itertuples():
        if row.low <= raw_plan["stop"]:
            settled = "Stop was already touched after this entry."
            break
        if row.high >= raw_plan["target"]:
            settled = "Target was already touched after this entry."
            break
    result.update(signal=signal, scenario_source=source, observed_outcome=settled,
                  historical_entry=(source == "orb" and signal.get("minutes_since", 0) > 5),
                  data_timestamp=frame.iloc[-1].timestamp.isoformat())
    return result
