"""Causal chart analogs with explicit uncertainty and chronological evaluation.

All prices are observed closes. Probabilities describe a model, not known future
outcomes. The fixed rules below are never tuned against the displayed test set.
"""
from functools import lru_cache
import importlib.util
from pathlib import Path
import math

import numpy as np
import pandas as pd

from src.ml.features import extract_ml_features

FEATURES = ["ret_1", "ret_3", "ret_5", "sma_20_dist_pct", "sma_50_dist_pct",
            "rsi_14", "atr_14_pct", "bb_pct_b", "rvol_20", "body_to_range",
            "upper_wick_ratio", "lower_wick_ratio"]
FLAT_BAND_PCT = 0.25
MIN_BARS = 300
NEIGHBORS = 40


@lru_cache(maxsize=4)
def skill_module(folder, filename):
    path = Path(__file__).resolve().parents[2] / "third_party/trader_skills_india" / folder / filename
    spec = importlib.util.spec_from_file_location(folder.replace("-", "_") + "_" + path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Missing trader skill: {path.name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def clean_daily(candles, as_of=None):
    required = ["timestamp", "open", "high", "low", "close", "volume"]
    if candles.empty or not set(required).issubset(candles):
        return pd.DataFrame(columns=required)
    df = candles.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce").dt.tz_convert("Asia/Kolkata")
    values = df[required[1:]].apply(pd.to_numeric, errors="coerce")
    df[required[1:]] = values
    valid = np.isfinite(values).all(axis=1) & df["timestamp"].notna()
    valid &= (values[["open", "high", "low", "close"]] > 0).all(axis=1) & (values["volume"] >= 0)
    valid &= values["high"] >= values[["open", "low", "close"]].max(axis=1)
    valid &= values["low"] <= values[["open", "high", "close"]].min(axis=1)
    if as_of is not None:
        valid &= df["timestamp"].dt.date <= as_of
    return df.loc[valid].sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)


def chart_patterns(candles):
    """Use the NSE scanner's actual daily rules; add symmetric bearish checks."""
    df = clean_daily(candles)
    if len(df) < 30:
        return {"matches": [], "support": None, "resistance": None, "notes": "Needs 30 daily candles."}
    close = df["close"].to_numpy(float)
    scanner = skill_module("trader-in-scanner", "scan.py")
    tags, numbers = scanner.find_setups(close.tolist())
    labels = {"breakout_20d": ("20-session closing-high breakout", "Bullish"),
              "bull_flag": ("Bull flag", "Bullish"),
              "reclaim_ma20": ("Reclaimed 20-day average", "Bullish"),
              "oversold": ("RSI below 30", "Oversold; bounce unconfirmed"),
              "oversold_bounce": ("Oversold bounce", "Bullish")}
    matches = [{"pattern": labels[tag][0], "bias": labels[tag][1], "rule": tag} for tag in tags]
    if close[-1] < min(close[-21:-1]):
        matches.append({"pattern": "20-session closing-low breakdown", "bias": "Bearish", "rule": "breakdown_20d"})
    if close[-2] > close[-21:-1].mean() and close[-1] < close[-20:].mean():
        matches.append({"pattern": "Lost 20-day average", "bias": "Bearish", "rule": "lost_ma20"})
    if close[-6] / close[-16] - 1 < -0.10 and (max(close[-5:]) - min(close[-5:])) / close[-1] < 0.05:
        matches.append({"pattern": "Bear flag", "bias": "Bearish", "rule": "bear_flag"})
    previous, last = df.iloc[-2], df.iloc[-1]
    if previous.close < previous.open and last.close > last.open and last.open <= previous.close and last.close >= previous.open:
        matches.append({"pattern": "Bullish engulfing candle", "bias": "Bullish", "rule": "bullish_engulfing"})
    elif previous.close > previous.open and last.close < last.open and last.open >= previous.close and last.close <= previous.open:
        matches.append({"pattern": "Bearish engulfing candle", "bias": "Bearish", "rule": "bearish_engulfing"})
    return {"matches": matches, "support": float(df["low"].iloc[-21:-1].min()),
            "resistance": float(df["high"].iloc[-21:-1].max()), "rsi": numbers["rsi"],
            "notes": "Deterministic rules on completed daily candles; a pattern alone is not a forecast."}


def outcome_class(returns):
    values = np.asarray(returns)
    return np.where(values > FLAT_BAND_PCT, 0, np.where(values < -FLAT_BAND_PCT, 1, 2))


def wilson(successes, total):
    if total <= 0:
        return (0.0, 1.0)
    z, rate = 1.96, successes / total
    denominator = 1 + z * z / total
    center = (rate + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def rounded_probabilities(probabilities):
    """Whole percentages with controlled rounding so the three outcomes total 100."""
    exact = np.asarray(probabilities, dtype=float) * 100
    rounded = np.floor(exact).astype(int)
    for index in np.argsort(-(exact - rounded), kind="stable")[:100 - int(rounded.sum())]:
        rounded[index] += 1
    return rounded.tolist()


def _analog_prediction(features, targets, origin, horizon):
    # At this decision close, a label is available only if its horizon ended.
    pool = np.flatnonzero(np.isfinite(targets) & np.isfinite(features).all(axis=1)
                          & (np.arange(len(targets)) <= origin - horizon))
    if len(pool) < 100 or not np.isfinite(features[origin]).all():
        return None
    train = features[pool]
    center = np.median(train, axis=0)
    scale = np.quantile(train, 0.75, axis=0) - np.quantile(train, 0.25, axis=0)
    scale = np.where(scale > 1e-8, scale, 1.0)
    distance = np.mean(np.minimum(((train - features[origin]) / scale) ** 2, 25), axis=1)
    selected = []
    for candidate in pool[np.argsort(distance, kind="stable")]:
        if all(abs(int(candidate) - other) >= horizon for other in selected):
            selected.append(int(candidate))
            if len(selected) >= NEIGHBORS:
                break
    if len(selected) < 20:
        return None
    moves = targets[selected]
    counts = np.bincount(outcome_class(moves), minlength=3)
    probabilities = (counts + 0.5) / (len(moves) + 1.5)
    # An unconditional history baseline uses the same independent horizon spacing.
    baseline_pool = pool[::-horizon]
    baseline_counts = np.bincount(outcome_class(targets[baseline_pool]), minlength=3)
    baseline = (baseline_counts + 0.5) / (len(baseline_pool) + 1.5)
    low, estimate, high = np.quantile(moves, [0.10, 0.50, 0.90])
    return {"estimate_pct": float(estimate), "low_pct": float(low), "high_pct": float(high),
            "probabilities": probabilities.tolist(), "baseline_probabilities": baseline.tolist(),
            "sample_count": len(moves), "indices": selected, "counts": counts.tolist(),
            "up_interval": wilson(int(counts[0]), len(moves)),
            "down_interval": wilson(int(counts[1]), len(moves))}


def build_outlook(candles, horizon=5, as_of=None, verified=True):
    if horizon not in (1, 5, 20):
        raise ValueError("Choose 1, 5 or 20 trading sessions.")
    df = clean_daily(candles, as_of).tail(1800).reset_index(drop=True)
    result = {"available": False, "horizon": horizon, "bars": len(df), "validated": False,
              "reason": "", "patterns": chart_patterns(df), "method": "Chart analogs v1"}
    if df.empty:
        return dict(result, reason="No usable daily candles.")
    result.update(reference_price=float(df.iloc[-1].close), data_timestamp=df.iloc[-1].timestamp.isoformat(),
                  stale=as_of is not None and df.iloc[-1].timestamp.date() < as_of)
    if not verified:
        return dict(result, reason="Forecasts require market history with non-synthetic provenance.")
    if len(df) < MIN_BARS:
        return dict(result, reason=f"{len(df)} of {MIN_BARS} daily candles available; not enough history to estimate tested odds.")
    features = extract_ml_features(df)[FEATURES].to_numpy(float)
    close = df["close"].to_numpy(float)
    targets = np.full(len(df), np.nan)
    targets[:-horizon] = (close[horizon:] / close[:-horizon] - 1) * 100
    forecast = _analog_prediction(features, targets, len(df) - 1, horizon)
    if forecast is None:
        return dict(result, reason="Fewer than 20 independent comparable historical moves are usable.")
    tests = []
    # Origins and their future target windows do not overlap. Every fit uses
    # only information observable at its own origin, including scaling.
    start = max(200, int(len(df) * 0.65))
    for origin in range(start, len(df) - horizon, horizon):
        past = _analog_prediction(features, targets, origin, horizon)
        if past is None:
            continue
        actual = float(targets[origin])
        tests.append({"date": df.iloc[origin].timestamp.isoformat(), "actual": actual,
                      "predicted": past["estimate_pct"], "lower": past["low_pct"], "upper": past["high_pct"],
                      "probabilities": past["probabilities"], "baseline": past["baseline_probabilities"]})
    metrics = {"samples": len(tests), "passed": False}
    if tests:
        observed = np.array([row["actual"] for row in tests])
        predicted = np.array([row["predicted"] for row in tests])
        probabilities = np.array([row["probabilities"] for row in tests])
        baseline = np.array([row["baseline"] for row in tests])
        classes = outcome_class(observed)
        truth = np.eye(3)[classes]
        metrics.update(mae=float(np.abs(observed - predicted).mean()),
                       baseline_mae=float(np.abs(observed).mean()),
                       brier=float(np.mean(np.sum((probabilities - truth) ** 2, axis=1))),
                       baseline_brier=float(np.mean(np.sum((baseline - truth) ** 2, axis=1))),
                       direction_accuracy=float(np.mean(probabilities.argmax(axis=1) == classes)),
                       baseline_accuracy=float(np.mean(baseline.argmax(axis=1) == classes)),
                       coverage=float(np.mean([(row["lower"] <= row["actual"] <= row["upper"]) for row in tests])))
        metrics["passed"] = (len(tests) >= 30 and metrics["mae"] < metrics["baseline_mae"]
                             and metrics["brier"] < metrics["baseline_brier"]
                             and metrics["direction_accuracy"] > metrics["baseline_accuracy"]
                             and 0.70 <= metrics["coverage"] <= 0.90)
    estimate = forecast["estimate_pct"]
    result.update(forecast, available=True, validation=metrics, validation_predictions=tests,
                  validated=metrics["passed"], direction=("UP" if estimate > FLAT_BAND_PCT else
                                                         "DOWN" if estimate < -FLAT_BAND_PCT else "SIDEWAYS"))
    result["estimated_price"] = result["reference_price"] * (1 + estimate / 100)
    result["expected_change_rupees"] = result["estimated_price"] - result["reference_price"]
    return result


def entry_readiness(outlook):
    """Research decision, never an automatic real-money order or sizing rule."""
    if not outlook.get("available"):
        return "WAIT", outlook.get("reason", "More price history is needed.")
    if outlook.get("stale"):
        return "REFRESH DATA", "The daily prices are stale. Refresh before assessing an entry."
    if not outlook.get("validated"):
        if outlook.get("validation", {}).get("samples", 0) < 30:
            return "WAIT — TOO FEW TESTS", "At least 30 independent historical test forecasts are needed before an entry can qualify."
        return "WAIT — NO PROVEN EDGE", "The numerical estimate has not beaten the comparison models in its historical tests."
    if outlook["probabilities"][1] > 0.55:
        return "AVOID A NEW LONG", "The tested model currently leans downward. A short trade is a separate setup."
    if outlook["probabilities"][0] < 0.60 or outlook["up_interval"][0] <= 0.50:
        return "WAIT — MIXED ODDS", "The upside probability is too uncertain to support an entry."
    return "WAIT FOR THE TRIGGER", "The outlook passes its tests. Confirm a fresh completed-candle trigger and the stop/target before a paper trade."
