"""Pooled competing outcomes, fit-only preprocessing and conditional payoff inputs."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression, Ridge

from op_data import FEATURES, INTELLIGENCE, KEY, allowed_days
from op_replay import leg_cost

EVENTS = ["target", "stop", "expiry"]
EVENT_CODE = {name: i for i, name in enumerate(EVENTS)}
SETUPS = ["breakout", "pullback", "reversal", "consolidation", "neutral"]


def coherent(values, ordered_groups):
    p = np.asarray(values, dtype=float).copy()
    if p.ndim != 2 or p.shape[1] != 3 or not (np.isfinite(p) & (p >= 0)).all() or (p.sum(axis=1) <= 0).any():
        raise ValueError("Expected three valid competing-outcome scores")
    p /= p.sum(axis=1, keepdims=True)
    for group in ordered_groups:
        members = np.asarray(group)
        hit = np.minimum.accumulate(p[members, 0])
        rest = p[members, 1:]
        denom = rest.sum(axis=1, keepdims=True)
        proportions = np.divide(rest, denom, out=np.full_like(rest, .5), where=denom > 0)
        p[members, 0] = hit
        p[members, 1:] = proportions * (1 - hit[:, None])
    return p


def weighted_payoff(p, cash_returns):
    return (np.asarray(p) * np.asarray(cash_returns)).sum(axis=1)


class Temperature(BaseEstimator):
    def fit(self, probabilities, labels, sample_weight=None):
        y = np.asarray(labels)
        logp = np.log(np.clip(probabilities, 1e-8, 1))
        rows = np.arange(len(y))

        def loss(t):
            scaled = softmax(logp / t, axis=1)
            return np.average(-np.log(np.clip(scaled[rows, y], 1e-10, 1)), weights=sample_weight)

        result = minimize_scalar(loss, bounds=(.4, 3.), method="bounded")
        if not result.success:
            raise ValueError("Chronological temperature fit failed")
        self.value = float(result.x)
        return self

    def predict(self, probs):
        return softmax(np.log(np.clip(probs, 1e-8, 1)) / self.value, axis=1)


def transform(frame, *, extra=()):
    extra = tuple(extra)
    if len(set(extra)) != len(extra) or not set(extra).issubset(INTELLIGENCE):
        raise ValueError("Unknown or duplicate origin feature")
    x = numeric(frame, extra)
    q = np.nanquantile(x, [.25, .5, .75], axis=0)
    if not np.isfinite(q).all():
        raise ValueError("Missing training feature")
    spread = np.maximum(q[2] - q[0], np.maximum(abs(q[1]) * .05, .0001))
    fit = dict(median=q[1], spread=spread)
    if extra:
        fit["extra"] = extra
    return fit


def numeric(frame, extra=()):
    x = frame[[*FEATURES, *extra]].to_numpy(dtype=np.float32, copy=True)
    x[~np.isfinite(x)] = np.nan
    return x


def xmatrix(frame, fit):
    x = numeric(frame, fit.get("extra", ()))
    missing = ~np.isfinite(x)
    z = np.clip((np.where(missing, fit["median"], x)-fit["median"]) / fit["spread"], -8., 8.)
    setup_flags = frame.setup.to_numpy()[:, None] == np.array(SETUPS)
    return np.column_stack([z, missing, setup_flags]).astype(np.float32)


def date_weight(frame):
    counts = frame.groupby("session").session.transform("size").to_numpy()
    return len(frame) / frame.session.nunique() / counts


def base_rows(frame):
    return frame.loc[frame.event.isin(EVENTS) & frame.stop_pct.notna() & frame.target_pct.notna()]


def monotonic_probs(frame, model, prep, temp=None):
    out = model.predict_proba(xmatrix(frame, prep))
    if temp is not None:
        out = temp.predict(out)
    p = coherent(out, ())
    # The only registered repeated pair has identical horizon and stop distance.
    fixed = frame[KEY].assign(policy=frame.policy, row=np.arange(len(frame)))
    pair = fixed.loc[fixed.policy.isin(["h10_5_3", "h10_8_3"])]
    if len(pair):
        indices = pair.pivot(index=KEY, columns="policy", values="row")
        if set(indices.columns) == {"h10_5_3", "h10_8_3"}:
            known = indices.dropna().to_numpy(dtype=int)
            low, high = known.T
            violation = p[high, 0] > p[low, 0]
            selected = high[violation]
            limit = p[low[violation], 0]
            tail = p[selected, 1:]
            den = tail.sum(axis=1, keepdims=True)
            shares = np.divide(tail, den, out=np.full_like(tail, .5), where=den > 0)
            p[selected, 0], p[selected, 1:] = limit, shares * (1 - limit[:, None])
    return p


def stats(frame, p):
    mask = frame.event.isin(EVENTS).to_numpy()
    y = frame.loc[mask, "event"].map(EVENT_CODE).to_numpy()
    p = p[mask]
    prob = p[np.arange(len(y)), y]
    hit = y == 0
    values = pd.DataFrame(dict(session=frame.loc[mask, "session"].to_numpy(),
        logloss=-np.log(np.clip(prob, 1e-8, 1.)), brier=1 + (p ** 2).sum(axis=1) - 2 * prob,
        target_brier=(p[:, 0] - hit) ** 2))
    return dict(values.groupby("session")[["logloss", "brier", "target_brier"]].mean().mean().to_dict(),
                rows=len(y), dates=values.session.nunique())


def by_setup(data):
    # Conditional gross means retain gap loss at the stop. Training counts also
    # permit simple event-rate and setup-rate controls on the identical test keys.
    global_p, global_pay = {}, {}
    tables = {}
    for policy, rows in data.groupby("policy", sort=False):
        event = rows.event.value_counts().reindex(EVENTS, fill_value=0)
        global_p[policy] = ((event + 1) / (event.sum() + 3)).tolist()
        gross = rows.groupby("event").conservative_return.mean().reindex(EVENTS, fill_value=0)
        global_pay[policy] = gross.tolist()
        for setup, cell in rows.groupby("setup", sort=False):
            counts = cell.event.value_counts().reindex(EVENTS, fill_value=0)
            returns = cell.groupby("event").conservative_return.sum().reindex(EVENTS, fill_value=0.)
            tables[policy, setup] = dict(prob=((counts+100*np.array(global_p[policy]))/(counts.sum()+100)).tolist(),
                                        payoff=((returns+60*gross)/(counts+60)).tolist(), n=int(len(cell)))
    return global_p, global_pay, tables


def empirical_inputs(bundle, frame):
    defined = bundle["tables"]
    gp, gr = bundle["global_prob"], bundle["global_gross"]
    compact = {
        (policy, tag): defined.get((policy, tag), {"prob": gp[policy], "payoff": gr[policy]})
        for policy, tag in frame[["policy","setup"]].drop_duplicates().itertuples(index=False, name=None)
    }
    rows = [compact[key] for key in frame[["policy","setup"]].itertuples(index=False, name=None)]
    return (np.array([row["prob"] for row in rows]), np.array([row["payoff"] for row in rows]))


def scenario_net(frame, *, same_day_intraday=False, aggregate=False):
    entry, exit_price = frame.entry.to_numpy(float), frame.exit.to_numpy(float)
    adv, sigma = frame.adv20.to_numpy(float), -frame.negative_volatility20.to_numpy(float)
    fee = leg_cost(entry, 1, "buy", adv, sigma) + leg_cost(exit_price, 1, "sell", adv, sigma)
    if same_day_intraday:
        intraday = (leg_cost(entry, 1, "buy", adv, sigma, delivery=False)
                    + leg_cost(exit_price, 1, "sell", adv, sigma, delivery=False))
        fee = np.where(frame.event_day.eq(1), intraday, fee)
    if aggregate:
        valid = np.isfinite(entry+exit_price+fee) & (entry > 0)
        return ((exit_price-entry-fee)[valid].sum()/entry[valid].sum() if valid.any() else None)
    return (exit_price-entry-fee)/entry


def h5_sample(frame, regular, plan):
    """Spend the pooled variant budget on distinct H5 origins before resolving labels."""
    days = allowed_days(regular, plan["windows"]["train"],
                        max(p["horizon"] for p in plan["policies"]), plan["embargo_regular_sessions"])
    data = frame.loc[frame.session.isin(days) & frame.policy.eq("h5_3_2")]
    if data.empty or not (data.horizon.eq(5) & data.stop_pct.eq(.02) & data.target_pct.eq(.03)).all():
        raise ValueError("Expected fixed H5 3%/2% policy")
    if data.duplicated(KEY).any():
        raise ValueError("Duplicate H5 forecast keys")
    slots = pd.Index(regular).get_indexer(data.session)
    calendar = np.asarray(regular)
    if not (data.entry_session.eq(calendar[slots+1]) & data.planned_end.eq(calendar[slots+5])).all():
        raise ValueError("Invalid H5 label horizon")
    budget = plan["sample_stock_origins_per_date"] * len(plan["policies"])
    tie = pd.util.hash_pandas_object(data[["isin", "symbol"]], index=False)
    ordered = data.assign(_tie=tie).sort_values(["session", "_tie", "isin", "symbol"])
    sample = ordered.groupby("session").head(budget).drop(columns="_tie")
    if len(sample) > plan["training_variants_cap"]:
        raise ValueError("H5 training cap exceeded")
    return sample


def fit_h5(frame, regular, plan, ledger, *, extra=()):
    """Single research classifier on regenerated labels. No pooled calibrator or regressors."""
    sample = h5_sample(frame, regular, plan)
    raw = base_rows(sample)
    if raw.session.nunique() < 120 or set(raw.event) != set(EVENTS):
        raise ValueError("Insufficient H5 dates or classes")
    prep = transform(raw, extra=extra)
    estimator = ledger.fit("h5_3_2_logistic", LogisticRegression(**plan["fit_options"]["logistic"]),
                           xmatrix(raw, prep), raw.event.map(EVENT_CODE), date_weight(raw))
    if list(estimator.classes_) != [EVENT_CODE[event] for event in EVENTS]:
        raise ValueError("Unexpected H5 class order")
    prevalence, payoff, lookup = by_setup(raw)
    return dict(name="h5_logistic_raw", policy="h5_3_2", estimator=estimator, temperature=None,
                preprocessing=prep, global_prob=prevalence, global_gross=payoff, tables=lookup,
                independent={}, classified_outcomes=EVENTS, study=plan["study"],
                registered_policies=[p for p in plan["policies"] if p["id"] == "h5_3_2"])


def fit(train, early, oof, calibration, selection, plan, ledger):
    from lightgbm import LGBMClassifier

    raw = base_rows(train)
    if raw.session.nunique() < 120 or len(train) > plan["training_variants_cap"]:
        raise ValueError("Training evidence/row cap failure")
    calibration = calibration.loc[calibration.stop_pct.notna() & calibration.target_pct.notna()]
    selection = selection.loc[selection.stop_pct.notna() & selection.target_pct.notna()]
    prep = transform(raw)
    x = xmatrix(raw, prep)
    y = raw.event.map(EVENT_CODE)
    w = date_weight(raw)
    options = plan["fit_options"]
    estimators = {
        "logistic": ledger.fit("multinomial_logistic", LogisticRegression(**options["logistic"]), x, y, w),
        "tree": ledger.fit("lightgbm", LGBMClassifier(**options["tree"]), x, y, w)
    }
    early = base_rows(early)
    earlier_prep = transform(early)
    earlier = ledger.fit("earlier_oof_logistic", LogisticRegression(**options["logistic"]),
                        xmatrix(early, earlier_prep), early.event.map(EVENT_CODE), date_weight(early))
    later = base_rows(oof)
    oof_eval = stats(later, earlier.predict_proba(xmatrix(later, earlier_prep)))
    oof_eval["error_by_setup"] = {
        tag: stats(g, earlier.predict_proba(xmatrix(g, earlier_prep)))
        for tag, g in later.groupby("setup", sort=True)
    }
    review, temp, sel_p = {}, {}, {}
    observed = calibration.event.isin(EVENTS)
    actual = calibration.loc[observed]
    for name, estimator in estimators.items():
        cal = monotonic_probs(calibration, estimator, prep)
        temp[name] = ledger.fit(f"temperature_{name}", Temperature(), cal[observed.to_numpy()],
                                actual.event.map(EVENT_CODE), date_weight(actual))
        for mode in ("raw", "calibrated"):
            key = f"{name}_{mode}"
            scores = monotonic_probs(selection, estimator, prep, temp[name] if mode == "calibrated" else None)
            review[key] = stats(selection, scores)
            sel_p[key] = scores
    best = min(review, key=lambda key: review[key]["logloss"])
    name, mode = best.split("_")
    independent = {}
    for target in ["terminal", "mfe", "mae", "one_share_net"]:
        response = scenario_net(raw) if target == "one_share_net" else raw[target].to_numpy()
        good = np.isfinite(response)
        independent[target] = ledger.fit(f"ridge_{target}", Ridge(**options["ridge"]),
                                         x[good], response[good], date_weight(raw.loc[good]))
    prevalence, payoff, lookup = by_setup(raw)
    packed = dict(name=best, estimator=estimators[name], temperature=temp[name] if mode == "calibrated" else None,
                  preprocessing=prep, global_prob=prevalence, global_gross=payoff, tables=lookup,
                  independent=independent, classified_outcomes=EVENTS, study=plan["study"],
                  registered_policies=plan["policies"])
    return packed, selection, sel_p[best], dict(training_candidates=len(train), fitted_rows=len(raw),
        training_dates=raw.session.nunique(), calibration_rows=len(actual), calibration_dates=actual.session.nunique(),
        oof=oof_eval, candidates=review, model_variant=best,
        competing_estimator_types=["LogisticRegression", "LGBMClassifier", "Temperature", "Ridge"])


class H5Calibration:
    """One joint log-loss fit for target and conditional stop versus expiry."""
    name = "h5_conditional_logit"

    @staticmethod
    def _inputs(p):
        p = np.asarray(p, float)
        if (p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all()
                or (p <= 0).any() or not np.allclose(p.sum(1), 1., atol=1e-10, rtol=0)):
            raise ValueError("Expected positive normalized H5 probabilities")
        return np.column_stack((np.log(p[:, 0]/(1-p[:, 0])), np.log(p[:, 1]/p[:, 2])))

    def fit(self, frame, probabilities, regular, plan):
        from scipy.optimize import minimize
        days = allowed_days(regular, plan["windows"]["calibration"],
                            max(x["horizon"] for x in plan["policies"]), plan["embargo_regular_sessions"])
        idx = pd.Index(regular).get_indexer(frame.session)
        if (not frame.session.isin(days).all() or frame.duplicated(KEY).any()
                or not frame.policy.eq("h5_3_2").all()
                or not frame.planned_end.eq(np.asarray(regular)[idx+5]).all()
                or set(frame.event) != set(EVENTS)):
            raise ValueError("Invalid H5 calibration cohort")
        x = self._inputs(probabilities)
        y = frame.event.map(EVENT_CODE).to_numpy()
        if len(x) != len(y):
            raise ValueError("Calibration length mismatch")
        weights = date_weight(frame) / len(y)
        labels = np.column_stack((y == 0, y == 1)).astype(float)
        def loss(theta):
            logits = x * theta[:2] + theta[2:]
            terms = np.logaddexp(0, logits) - labels * logits
            return weights @ (terms[:, 0] + (y != 0)*terms[:, 1]) + .001*np.sum((theta[:2]-1)**2)
        result = minimize(loss, [1., 1., 0., 0.], bounds=[(.001, None)]*2 + [(None, None)]*2)
        if not result.success:
            raise ValueError(result.message)
        self.params = result.x
        return self

    def predict(self, probabilities):
        from scipy.special import expit
        hit, stop = expit(self._inputs(probabilities)*self.params[:2]+self.params[2:]).T
        return np.column_stack((hit, (1-hit)*stop, (1-hit)*(1-stop)))

