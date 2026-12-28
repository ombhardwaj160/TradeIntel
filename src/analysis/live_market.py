"""Observed heatmap prices and causal intraday forecasts, kept separate."""
from datetime import datetime, timedelta, time

import numpy as np
import pandas as pd

from src.analysis.stock_outlook import FEATURES, _analog_prediction, outcome_class
from src.analysis.trader_replay import completed_intraday
from src.ml.features import extract_ml_features
from src.operations.calendar import IST, NSEMarketCalendar


def previous_session(day):
    day -= timedelta(days=1)
    while not NSEMarketCalendar.is_trading_session(day):
        day -= timedelta(days=1)
    return day


def session_open(now):
    return NSEMarketCalendar.is_trading_session(now.date()) and time(9, 15) <= now.time() < time(15, 30)


def quote_from_candles(candles, symbol, now):
    """Use completed five-minute bars, with an explicit comparable prior close."""
    empty = {"symbol": symbol, "price": None, "change_pct": None, "timestamp": None,
             "checked_at": now.isoformat(), "status": "Missing", "current": False,
             "reason": "No completed market candles returned."}
    frame = completed_intraday(candles, now)
    if frame.empty:
        return empty
    last = frame.iloc[-1]
    expected = now.date() if NSEMarketCalendar.is_trading_session(now.date()) and now.time() >= time(9, 20) else previous_session(now.date())
    dates = frame["timestamp"].dt.date
    older = frame.loc[dates < last.timestamp.date()]
    prior = older.iloc[-1] if not older.empty else None
    age = (now - last.timestamp - timedelta(minutes=5)).total_seconds()
    current = last.timestamp.date() == expected and (not session_open(now) or age <= 7 * 60)
    comparable = prior is not None and prior.timestamp.date() == previous_session(last.timestamp.date())
    change = float((last.close / prior.close - 1) * 100) if comparable else None
    return dict(empty, price=float(last.close), change_pct=change, timestamp=last.timestamp.isoformat(),
                status=("Recent" if session_open(now) else "Latest session") if current else "Stale",
                current=current, reason="" if comparable else "Previous session close is missing.",
                prior_timestamp=prior.timestamp.isoformat() if prior is not None else None)


def filter_catalog(catalog, query="", sector="All", fno_only=False, allowed=None):
    query = query.strip().casefold()
    return sorted([item for item in catalog
                   if (not query or query in f"{item['symbol']} {item['name']}".casefold())
                   and (sector == "All" or (item.get("sector") or "Unclassified") == sector)
                   and (not fno_only or item.get("is_fno", False))
                   and (allowed is None or item["symbol"] in allowed)], key=lambda row: row["symbol"])


def breadth(quotes):
    usable = [row for row in quotes if row.get("current") and row.get("change_pct") is not None]
    advances = sum(row["change_pct"] > 0.05 for row in usable)
    declines = sum(row["change_pct"] < -0.05 for row in usable)
    return {"coverage": len(quotes), "comparable": len(usable), "advances": advances,
            "declines": declines, "flat": len(usable) - advances - declines,
            "missing": sum(row.get("price") is None for row in quotes),
            "stale": sum(row.get("price") is not None and not row.get("current") for row in quotes)}


def _validation(tests):
    metrics = {"samples": len(tests), "passed": False}
    if not tests:
        return metrics
    observed = np.array([item["actual"] for item in tests])
    probabilities = np.array([item["probabilities"] for item in tests])
    baseline = np.array([item["baseline"] for item in tests])
    truth = np.eye(3)[outcome_class(observed)]
    metrics.update(mae=float(np.mean(np.abs(observed - [item["predicted"] for item in tests]))),
                   baseline_mae=float(np.mean(np.abs(observed))),
                   brier=float(np.mean(np.sum((probabilities - truth) ** 2, axis=1))),
                   baseline_brier=float(np.mean(np.sum((baseline - truth) ** 2, axis=1))),
                   direction_accuracy=float(np.mean(probabilities.argmax(axis=1) == truth.argmax(axis=1))),
                   baseline_accuracy=float(np.mean(baseline.argmax(axis=1) == truth.argmax(axis=1))),
                   coverage=float(np.mean([item["lower"] <= item["actual"] <= item["upper"] for item in tests])))
    metrics["passed"] = (len(tests) >= 30 and metrics["mae"] < metrics["baseline_mae"]
                          and metrics["brier"] < metrics["baseline_brier"]
                          and metrics["direction_accuracy"] > metrics["baseline_accuracy"]
                          and 0.70 <= metrics["coverage"] <= 0.90)
    return metrics


def build_intraday_outlook(candles, now, horizon=3, verified=False):
    """Predict the next 15/30/60 minutes from observed, completed 5m bars.

    Labels never bridge a missing bar, overnight break or the 15:10 exit time.
    Current-day bars cannot be used before their close. Models use earlier
    realised labels only, including scaling and the historical frequency baseline.
    """
    if horizon not in (3, 6, 12):
        raise ValueError("Choose 15, 30 or 60 minutes.")
    result = {"available": False, "validated": False, "horizon": horizon, "minutes": horizon * 5,
              "reason": "", "stale": False, "method": "Intraday chart analogs v1"}
    if not verified:
        return dict(result, reason="Observed market-data provenance is required.")
    frame = completed_intraday(candles, now)
    if frame.empty:
        return dict(result, reason="No completed five-minute candles are available.")
    frame = frame.loc[frame["timestamp"].dt.date.map(NSEMarketCalendar.is_trading_session)].reset_index(drop=True)
    today = frame.loc[frame["timestamp"].dt.date == now.date()]
    if today.empty or not session_open(now):
        return dict(result, reason="Intraday predictions are available during the NSE session, after a five-minute candle closes.")
    last = today.iloc[-1]
    if (now - last.timestamp - timedelta(minutes=5)).total_seconds() > 7 * 60:
        return dict(result, stale=True, reason="The last completed candle is stale. Refresh before forecasting.")
    slots = ((today["timestamp"].dt.hour * 60 + today["timestamp"].dt.minute - 555) // 5).tolist()
    if slots != list(range(max(slots) + 1)):
        return dict(result, reason="Today's feed has missing five-minute candles.")
    endpoint = last.timestamp + timedelta(minutes=5 * (horizon + 1))
    if endpoint.time() > time(15, 10):
        return dict(result, reason="This horizon extends beyond 15:10 IST. Select a shorter horizon or wait for the next session.")
    full_days = []
    for day, group in frame.groupby(frame["timestamp"].dt.date):
        slots_past = set((group["timestamp"].dt.hour * 60 + group["timestamp"].dt.minute - 555) // 5)
        if day < now.date() and set(range(72)).issubset(slots_past):
            full_days.append(day)
    if len(full_days) < 20:
        return dict(result, reason=f"Only {len(full_days)} complete past sessions; at least 20 are required.")
    frame = frame.loc[frame["timestamp"].dt.date.isin([*full_days, now.date()])].tail(2400).reset_index(drop=True)
    features = extract_ml_features(frame)[FEATURES].to_numpy(float)
    minute = (frame["timestamp"].dt.hour * 60 + frame["timestamp"].dt.minute).to_numpy()
    features = np.column_stack([features, (minute - 555) / 375])
    close = frame["close"].to_numpy(float)
    targets = np.full(len(frame), np.nan)
    stamps = frame["timestamp"]
    # Checking the endpoint elapsed time also rejects any missing middle bar:
    # timestamps are unique and every row is on the regular five-minute grid.
    continuous = (stamps.shift(-horizon) - stamps) == pd.Timedelta(minutes=5 * horizon)
    same_day = stamps.shift(-horizon).dt.date == stamps.dt.date
    before_exit = (stamps.shift(-horizon).dt.hour * 60 + stamps.shift(-horizon).dt.minute + 5) <= 910
    valid = (continuous & same_day & before_exit).to_numpy()
    raw = np.full(len(frame), np.nan)
    raw[:-horizon] = (close[horizon:] / close[:-horizon] - 1) * 100
    targets[valid] = raw[valid]
    forecast = _analog_prediction(features, targets, len(frame) - 1, horizon)
    if forecast is None:
        return dict(result, reason="Too few independent historical analogs are available.")
    tests = []
    for origin in range(max(300, int(len(frame) * 0.65)), len(frame) - horizon, horizon):
        if not np.isfinite(targets[origin]):
            continue
        past = _analog_prediction(features, targets, origin, horizon)
        if past is not None:
            tests.append({"date": stamps.iloc[origin].isoformat(), "actual": float(targets[origin]),
                          "predicted": past["estimate_pct"], "lower": past["low_pct"], "upper": past["high_pct"],
                          "probabilities": past["probabilities"], "baseline": past["baseline_probabilities"]})
    metrics = _validation(tests)
    estimate = forecast["estimate_pct"]
    return dict(result, **forecast, available=True, validated=metrics["passed"], validation=metrics,
                validation_predictions=tests, reference_price=float(last.close),
                estimated_price=float(last.close) * (1 + estimate / 100),
                expected_change_rupees=float(last.close) * estimate / 100,
                direction="UP" if estimate > 0.25 else "DOWN" if estimate < -0.25 else "SIDEWAYS",
                data_timestamp=last.timestamp.isoformat(), endpoint=endpoint.isoformat(), past_sessions=len(full_days))
