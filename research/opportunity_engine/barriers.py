"""Vectorized first-touch labels for conditional, long-only daily-bar scenarios."""
import numpy as np
import pandas as pd


def levels(entry, stop_pct, target_pct, tick):
    entry, down, up, tick = np.broadcast_arrays(entry, stop_pct, target_pct, tick)
    if not (np.isfinite(tick) & (tick > 0)).all():
        raise ValueError("Price increment must be positive")
    # Divide integer tick counts by 20 for the registered INR 0.05 tick.
    # Multiplication can put the result one ULP above an exact quoted high.
    per_unit = 1. / tick

    def price(count):
        return np.where(per_unit == np.floor(per_unit), count / per_unit, count * tick)

    stop = price(np.floor(entry * (1 - down) / tick + 1e-9))
    target = price(np.ceil(entry * (1 + up) / tick - 1e-9))
    valid = (stop > 0) & (stop < entry) & (target > entry)
    return np.where(valid, stop, np.nan), np.where(valid, target, np.nan)


def outside_gap(entry, reference, gap):
    """Keep both limits inclusive despite roundoff in the price ratio near one."""
    return np.abs(np.asarray(entry, dtype=float) / reference - 1.) > np.asarray(gap, dtype=float) + 2 * np.finfo(float).eps


def label_paths(bars, reference, stop_pct, target_pct, horizon, *, gap, tick, blocked=None):
    """Columns are open/high/low/close and verified previous-close continuity."""
    bars = np.asarray(bars, dtype=float)
    if horizon not in (1, 3, 5, 10, 20) or bars.ndim != 3 or bars.shape[1] < horizon or bars.shape[2] != 5:
        raise ValueError("Expected a supported path length and five bar fields")
    op, high, low, close, continuous = bars[:, :horizon].transpose((2, 0, 1))
    blocked = np.zeros(horizon, bool) if blocked is None else np.asarray(blocked, bool)[:horizon]
    valid = ((continuous == 1) & np.isfinite(bars[:, :horizon, :]).all(axis=2)
             & (low > 0) & (high >= np.maximum(op, close)) & (low <= np.minimum(op, close)) & ~blocked)
    entry = op[:, 0]
    stop, target = levels(entry, stop_pct, target_pct, tick)
    plan = np.isfinite(stop) & np.isfinite(target)
    cancelled = valid[:, 0] & outside_gap(entry, reference, gap)
    count = len(entry)
    event = np.full(count, "pending", dtype="<U10")
    event[~plan & valid[:, 0]] = "ineligible"
    event[cancelled & plan] = "cancel"
    when = np.zeros(count, np.int16)
    when[event != "pending"] = 1
    exit_price = np.full(count, np.nan)
    optimistic = np.full(count, np.nan)
    for k in range(horizon):
        pending = event == "pending"
        missing = pending & ~valid[:, k]
        active = pending & valid[:, k]
        at_stop = active & (op[:, k] <= stop)
        at_target = active & ~at_stop & (op[:, k] >= target)
        within = active & ~at_stop & ~at_target
        touched_stop = within & (low[:, k] <= stop)
        touched_target = within & (high[:, k] >= target)
        both = touched_stop & touched_target
        touched_only_stop = touched_stop & ~both
        touched_only_target = touched_target & ~both
        for mask, name, price in (
            (missing, "missing", np.nan), (at_stop, "stop", op[:, k]),
            (at_target | touched_only_target, "target", target),
            (touched_only_stop, "stop", stop), (both, "ambiguous", stop),
        ):
            event[mask] = name
            when[mask] = k + 1
            exit_price[mask] = price[mask] if isinstance(price, np.ndarray) else price
        optimistic[both] = target[both]
    expired = event == "pending"
    event[expired] = "expiry"
    when[expired] = horizon
    exit_price[expired] = close[expired, -1]
    optimistic = np.where(np.isfinite(optimistic), optimistic, exit_price)
    intact = valid.all(axis=1) & plan & ~cancelled
    return pd.DataFrame(dict(event=event, event_day=when, entry=np.where(valid[:, 0] & ~cancelled & plan, entry, np.nan),
        exit=exit_price, optimistic_exit=optimistic, mfe=np.where(intact, high.max(axis=1) / entry - 1, np.nan),
        mae=np.where(intact, low.min(axis=1) / entry - 1, np.nan),
        terminal=np.where(intact, close[:, -1] / entry - 1, np.nan),
        conservative_return=exit_price / entry - 1))


def setup_tags(atr, momentum, location, rvol):
    return np.select([(momentum > .02) & (location >= .8) & (rvol >= 1.25),
                      (momentum > .01) & (location <= .5),
                      (momentum < -.02) & (location >= .65),
                      (atr <= .025) & (rvol <= .9)],
                     ["breakout", "pullback", "reversal", "consolidation"], default="neutral")


def policy_distances(frame, policy):
    size = len(frame)
    if policy["kind"] == "atr":
        return np.clip(.8 * frame.atr14.to_numpy(), .01, .03), np.clip(1.6 * frame.atr14.to_numpy(), .02, .08)
    if policy["kind"] == "structural":
        down = 1 - frame.support.to_numpy() / frame.origin_close.to_numpy()
        up = frame.resistance.to_numpy() / frame.origin_close.to_numpy() - 1
        valid = (down >= .005) & (down <= .03) & (up >= .02) & (up <= .08) & (up >= 1.5 * down)
        return np.where(valid, down, np.nan), np.where(valid, up, np.nan)
    return np.full(size, policy["stop"]), np.full(size, policy["target"])

