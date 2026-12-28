"""Isolated TradeIntel H1 inference and matched research evaluation."""
import numpy as np
import pandas as pd

from research.prediction_recovery.matched import assess

STOCK = ("ret1", "momentum5", "momentum20", "relative_volume", "negative_volatility20",
         "beta20", "residual1", "residual_momentum5", "residual_volatility20", "liq_quality",
         "drawdown20", "gap1", "vol_expansion", "vol_adjusted_reversion")
MARKET = ("market_ret1", "market_ret5", "market_ret20", "market_vol20", "breadth", "dispersion")
RESIDUAL = (*STOCK, *MARKET)
KEY = ["session", "exchange", "isin", "symbol", "series"]


def benchmark_window(closes, slate, origin, horizon):
    """Return a complete causal lookback over an explicit exchange slate."""
    end = slate.index(origin) + 1
    if end <= horizon:
        return np.nan
    window = closes.reindex(slate[end - horizon - 1:end]).to_numpy(float)
    if not (np.isfinite(window) & (window > 0)).all():
        return np.nan
    return window[-1] / window[0] - 1.


def chronological_mask(origin, label_end, slate, start, stop, embargo):
    """The earlier window ends before both embargo and the next window."""
    dates = np.asarray(slate)
    limit = np.searchsorted(dates, stop) - embargo
    return (origin.ge(start) & origin.lt(stop)
            & label_end.isin(dates[:max(0, limit)]) & origin.lt(label_end))


def select_fraction(frame, score, fraction):
    """Stable within-origin confidence selection against the full origin universe."""
    if not 0 < fraction <= 1:
        raise ValueError("Invalid coverage rule")
    selected = pd.Series(False, index=frame.index)
    for _, group in frame.groupby("session", sort=False):
        ordered = (group.loc[group.eligible & group[score].between(0, 1)]
                   .assign(confidence=lambda x: (x[score] - .5).abs())
                   .sort_values(["confidence", "isin"], ascending=[False, True], kind="stable"))
        selected.loc[ordered.head(int(np.ceil(len(group) * fraction))).index] = True
    return selected


def matched_curve(frame, score, fraction):
    selected = select_fraction(frame, score, fraction)
    resolved = selected & frame.actual.notna() & frame.control.notna()
    comparison = frame[["session", "actual", "control"]].assign(pred=frame[score].ge(.5))
    controls = {name: assess(comparison.assign(control=decision), resolved)
                for name, decision in (("always_up", True), ("always_not_up", False),
                                       ("price_volume", comparison.control))}
    decision = comparison.loc[resolved, "pred"].to_numpy(bool)
    label = comparison.loc[resolved, "actual"].to_numpy(bool)
    tp, tn = int((decision & label).sum()), int((~decision & ~label).sum())
    fp, fn = int((decision & ~label).sum()), int((~decision & label).sum())
    ratio = lambda a, b: a / b if b else None
    up_recall, down_recall = ratio(tp, tp + fn), ratio(tn, tn + fp)
    return dict(target=fraction, eligible_universe=len(frame), issued=int(selected.sum()),
                resolved_labels=int(frame.actual.notna().sum()), scored=int(resolved.sum()),
                issued_coverage=ratio(int(selected.sum()), len(frame)),
                resolved_coverage=ratio(int(resolved.sum()), len(frame)),
                issued_dates=int(frame.loc[selected, "session"].nunique()),
                up_dates=int(frame.loc[selected & frame[score].ge(.5), "session"].nunique()),
                not_up_dates=int(frame.loc[selected & frame[score].lt(.5), "session"].nunique()),
                confusion=dict(tp=tp, tn=tn, fp=fp, fn=fn),
                row_accuracy=ratio(tp + tn, tp + tn + fp + fn),
                balanced_accuracy=(up_recall + down_recall) / 2 if None not in (up_recall, down_recall) else None,
                up_precision=ratio(tp, tp + fp), up_recall=up_recall,
                not_up_precision=ratio(tn, tn + fn), not_up_recall=down_recall, controls=controls)


def matrix(bundle, name, frame):
    fit = bundle["transforms"][name]
    x = frame[fit["fields"]].to_numpy(dtype=np.float32, copy=True)
    missing = ~np.isfinite(x)
    x = np.where(missing, fit["median"], x)
    x = np.clip((x - fit["median"]) / fit["spread"], -8., 8.)
    return np.column_stack([x, missing]).astype(np.float32)


def domain(bundle, frame):
    fit = bundle["transforms"]["stock"]
    x = frame[fit["fields"]].to_numpy(dtype=np.float32)
    z = np.abs((x - fit["median"]) / fit["spread"])
    market = bundle["transforms"]["market"]
    m = frame[market["fields"]].to_numpy(dtype=np.float32)
    mz = np.abs((m - market["median"]) / market["spread"])
    return (np.isfinite(x).mean(axis=1) >= .9) & ((z > 8).mean(axis=1) <= .25) & (
        np.isfinite(m).all(axis=1) & (mz <= 8).all(axis=1))


def predict(bundle, frame):
    """Inputs are origin-only. Expected return and P(UP) use different estimators."""
    if frame.duplicated(KEY).any():
        raise ValueError("Duplicate forecast keys")
    models = bundle["models"]
    stock = matrix(bundle, "stock", frame)
    residual = matrix(bundle, "residual", frame)
    market = matrix(bundle, "market", frame)
    p_stock = models["direct"].predict_proba(stock)[:, 1]
    p_market = models["market"].predict(market)
    p_resid = models["residual_direction"].predict_proba(residual)[:, 1]
    # Center the two specialists around their training base rates before combining.
    raw = np.clip(.5 * p_stock + .5 * (p_market + p_resid - bundle["resid_prevalence"]), .001, .999)
    logits = np.log(raw / (1 - raw)).reshape(-1, 1)
    calibrated = models["calibration"].predict_proba(logits)[:, 1] if "calibration" in models else raw
    eligible = domain(bundle, frame)
    out = frame[KEY].copy()
    out["control_p"] = models["control"].predict_proba(matrix(bundle, "control", frame))[:, 1]
    out["stock_p"], out["market_p"], out["residual_p"] = p_stock, p_market, p_resid
    out["raw_p"], out["calibrated_p"] = raw, calibrated
    out["weighted_p"] = models["weighted"].predict_proba(stock)[:, 1] if "weighted" in models else p_stock
    used = bundle.get("direction_policy", "raw_p")
    out["p"] = out[used]
    out["expected_return"] = models["return"].predict(residual)
    out["downside_q10"] = models["downside"].predict(stock)
    out["eligible"] = eligible
    out["probability_disagreement"] = abs(p_stock - p_market)
    out["outside_training_support"] = ~eligible
    out["decision"] = np.where(eligible, np.where(out.p >= .5, "UP", "NOT-UP"), "ABSTAIN")
    return out

