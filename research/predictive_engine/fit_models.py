"""Fixed, logged research estimators with chronological non-overlapping evaluation."""
from datetime import datetime, timezone
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import HistGradientBoostingRegressor

from engine import MARKET, RESIDUAL, STOCK, chronological_mask, matrix, predict

CONTROL = ("ret1", "momentum5", "momentum20", "relative_volume", "negative_volatility20", "liq_quality")


class FitLedger:
    def __init__(self, out, limit, deadline):
        self.path = out / "fit_attempts.jsonl"
        self.limit = limit
        self.deadline = deadline
        self.attempted = 0
        if self.path.exists():
            raise FileExistsError("A fit ledger already exists for this protocol")

    def append(self, row):
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def fit(self, name, model, x, y, sample_weight=None):
        if datetime.now(timezone.utc) >= self.deadline or self.attempted >= self.limit:
            raise TimeoutError("Research execution cap reached")
        self.attempted += 1
        start = dict(attempt=self.attempted, name=name, rows=len(x),
                     started_at=datetime.now(timezone.utc).isoformat(), params=model.get_params())
        self.append(start | {"status": "attempt"})
        began = time.monotonic()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                model.fit(x, y, sample_weight=sample_weight)
        except Exception as exc:
            self.append(dict(attempt=self.attempted, name=name, status="failed", error=str(exc)))
            raise
        self.append(dict(attempt=self.attempted, name=name, status="fitted", seconds=time.monotonic()-began))
        return model


def transform(frame, fields):
    a = frame[list(fields)].to_numpy(dtype=np.float32, copy=True)
    a[~np.isfinite(a)] = np.nan
    q = np.nanquantile(a, [.25, .5, .75], axis=0)
    if not np.isfinite(q).all():
        raise ValueError("Training feature unavailable")
    return dict(fields=list(fields), median=q[1].astype(np.float32),
                spread=np.maximum(q[2] - q[0], 1e-7).astype(np.float32))


def weights(frame):
    count = frame.groupby("session").session.transform("size").to_numpy()
    return (len(frame) / frame.session.nunique() / count).astype(np.float64)


def training(frame):
    return frame.loc[frame.target.notna() & frame.residual_target.notna()
                     & frame[list(MARKET)].notna().all(axis=1)]


def by_date(series, frame):
    return float(series.groupby(frame.session).mean().mean())


def regimes(frame):
    return 2 * frame.relative_volume.gt(1.25).astype(int) + frame.negative_volatility20.lt(-.03)


def mistake_weights(train, slate, plan, ledger):
    pieces = []
    train_start = plan["windows"]["train"][0]
    embargo = plan["embargo_sessions"]
    for number, (start, stop) in enumerate(plan["windows"]["oof"], 1):
        earlier = train.loc[chronological_mask(train.session, train.label_end, slate, train_start, start, embargo)]
        later = train.loc[chronological_mask(train.session, train.label_end, slate, start, stop, embargo)]
        prep = {"transforms": {"stock": transform(earlier, STOCK)}}
        model = ledger.fit(f"oof_stock_{number}", LogisticRegression(**plan["estimators"]["logistic"]),
                           matrix(prep, "stock", earlier), earlier.target.gt(0), sample_weight=weights(earlier))
        probability = model.predict_proba(matrix(prep, "stock", later))[:, 1]
        pieces.append(pd.DataFrame(dict(session=later.session, cell=regimes(later),
                                        error=abs(probability - later.target.gt(0).to_numpy()))))
    oof = pd.concat(pieces)
    if oof.index.duplicated().any():
        raise ValueError("Overlapping OOF groups")
    date_cell = oof.groupby(["cell", "session"]).error.mean()
    overall = float(oof.groupby("session").error.mean().mean())
    grouped = date_cell.groupby(level=0).agg(["size", "sum", "mean"]).reindex(range(4), fill_value=0)
    multipliers = ((grouped["sum"] + 40 * overall) / (grouped["size"] + 40) / overall).clip(.8, 1.25)
    report = dict(rows=len(oof), dates=oof.session.nunique(), first=oof.session.min(), last=oof.session.max(),
                  date_equal_absolute_probability_error=overall,
                  cells=[dict(cell=int(i), dates=int(grouped.at[i, "size"]), mean_error=float(grouped.at[i, "mean"]),
                              multiplier=float(multipliers.at[i])) for i in range(4)])
    return regimes(train).map(multipliers).to_numpy(), report


def build(train, calibration, selection, slate, plan, ledger):
    frame = training(train)
    if frame.session.nunique() < 120:
        raise ValueError("Insufficient admitted historical training dates")
    est = plan["estimators"]
    prep = {name: transform(frame, fields) for name, fields in
            (("stock", STOCK), ("residual", RESIDUAL), ("control", CONTROL))}
    daily = frame.assign(up=frame.target.gt(0)).groupby("session", sort=True).agg(
        **({f: (f, "first") for f in MARKET} | {"prevalence": ("up", "mean")}))
    prep["market"] = transform(daily, MARKET)
    bundle = dict(transforms=prep, models={}, train_prevalence=float(daily.prevalence.mean()))
    model = bundle["models"]
    w = weights(frame)
    x_stock = matrix(bundle, "stock", frame)
    x_residual = matrix(bundle, "residual", frame)
    y = frame.target.gt(0)
    y_residual = frame.residual_target.gt(0)
    bundle["resid_prevalence"] = by_date(y_residual, frame)
    model["market"] = ledger.fit("date_prevalence", Ridge(**est["market_ridge"]), matrix(bundle, "market", daily), daily.prevalence)
    model["direct"] = ledger.fit("stock_direction", LogisticRegression(**est["logistic"]), x_stock, y, w)
    model["residual_direction"] = ledger.fit("residual_direction", LogisticRegression(**est["logistic"]), x_residual, y_residual, w)
    model["control"] = ledger.fit("price_volume_control", LogisticRegression(**est["logistic"]),
                                  matrix(bundle, "control", frame), y, w)
    model["return"] = ledger.fit("independent_return", Ridge(**est["ridge"]), x_residual, frame.target, w)
    model["downside"] = ledger.fit("downside_quantile", HistGradientBoostingRegressor(**est["downside"]),
                                   x_stock, frame.downside, w)
    multiplier, mistakes = mistake_weights(frame, slate, plan, ledger)
    model["weighted"] = ledger.fit("mistake_weighted", LogisticRegression(**est["logistic"]), x_stock, y, w * multiplier)
    del x_stock, x_residual
    cal = training(calibration)
    scores = predict(bundle, cal)
    eligible = scores.eligible.to_numpy()
    raw = scores.raw_p.to_numpy()[eligible]
    cal = cal.iloc[eligible]
    model["calibration"] = ledger.fit("platt", LogisticRegression(**est["calibration"]),
                                      np.log(raw / (1 - raw)).reshape(-1, 1), cal.target.gt(0), weights(cal))
    chosen = predict(bundle, selection).join(selection[["target"]])
    chosen = chosen.loc[chosen.eligible & chosen.target.notna()]
    truth = chosen.target.gt(0)
    columns = ["control_p", "stock_p", "market_p", "raw_p", "calibrated_p", "weighted_p"]
    briers = {name: by_date((chosen[name].clip(0, 1) - truth) ** 2, chosen) for name in columns}
    policy = "calibrated_p" if briers["raw_p"] - briers["calibrated_p"] >= .0001 else "raw_p"
    if min(briers[policy], briers["stock_p"]) - briers["weighted_p"] >= .0001:
        policy = "weighted_p"
    bundle["direction_policy"] = policy
    return bundle, dict(policy=policy, date_equal_brier=briers, rows=len(chosen), dates=chosen.session.nunique(),
                        train_labelled_rows=len(frame), train_dates=frame.session.nunique(),
                        calibration_rows=len(cal), calibration_dates=cal.session.nunique(), mistake_oof=mistakes)

